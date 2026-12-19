// Vector search with the full vectors on a drive: FAISS GPU IVF-PQ gives each query's top R candidates, the pages that
// hold them are read into VRAM by one read path (the arm), and an exact float32 re-rank keeps the 10 nearest. Batches
// default to one at a time. VSEARCH_PIPELINE=2 enables two scored uring, gpu or xcache batches in flight (gpu: opt/pipeline_gpu.cuh,
// VSEARCH_FAISS_SYNC=stream|device, stream by default).
//   vsearch ARM FIRST LEN    the dataset is [FIRST, FIRST + LEN) bytes of the partition XMEM_PART, packed by
//                            `vsearch_host repack`; every arm only reads, only inside that range. XMEM_PART=A,B,...:
//                            several drives, each holding the same range (replicated layout, pages.h drive_of): arms
//                            uring and arb read page p from drive p % N; vram loads from the first;
//                            VSEARCH_FIRSTS=F0,F1,...: that range at a different offset on each drive (F0 = FIRST;
//                            arms uring and xcache)
//                            (VSEARCH_FILE=PATH: of that regular file instead, arms vram, uring and skip)
// ARM (only the read phase differs; the self-test is `vsearch_host --selftest`):
//   vram   all vectors in VRAM, loaded before the run           uring  io_uring O_DIRECT into pinned host RAM + copy
//   cpuq   a polled reserved queue into pinned host RAM + copy  gpu    xmem direct: GPU-issued P2P reads (root)
//   arb    a tenant of one arb_server per drive: requests pushed from the host, P2P by the servers
//   arbz   the same tenant, one or more drives, requests made on the GPU and handed over by the zero-SM channel
//   skip   no read: the other stages alone (recall not scored)
// env: VSEARCH_INDEX (FAISS index file), VSEARCH_QUERIES (.fbin), VSEARCH_GT (big-ann .bin; data.h),
//      VSEARCH_BATCH (queries per batch, 1000), VSEARCH_NPROBE (128), VSEARCH_R (candidates per query, 60, at most 1024),
//      VSEARCH_BATCHES (measured, 10; the queries are taken in blocks of BATCH, cyclically), VSEARCH_WARM (2, first, not measured),
//      VSEARCH_QPS (0: closed loop; else open loop, batch m arrives at m * BATCH / QPS s and its latency counts from then),
//      VSEARCH_SYNTH (0; P: no index and no re-rank, each batch reads the pages of P uniform random vectors of
//      VSEARCH_DIM (96) dims: the read phase alone), VSEARCH_DEPTH (reads in flight: io_uring entries, cpuq commands over
//      XMEM_QUEUES queues, gpu threads over XMEM_QUEUES queues in whole warps, at most XMEM_QUEUES x 63; 256),
//      VSEARCH_COPY (pages; records: uring and cpuq copy one vector per distinct candidate instead of its page),
//      VSEARCH_CHUNK (pages per staged copy, 1024), uring: VSEARCH_RINGS (1; rings, one thread each; VSEARCH_DEPTH is per
//      ring), VSEARCH_IOPOLL (0), VSEARCH_SQPOLL (0), VSEARCH_FIXED (1: registered buffer; 0: plain reads),
//      VSEARCH_DIRECT (1: O_DIRECT; 0: buffered reads through the page cache, readahead off), VSEARCH_URING_CACHE (0; 1:
//      pipelined uring with a VRAM page cache as xcache's, opt/uring_cache.h),
//      VSEARCH_WAVE (arbz: requests per wave, 512), VSEARCH_TOL (recall tie tolerance, 1e-5; recall.h),
//      XMEM_QUEUES, XMEM_QID, XMEM_NVME, XMEM_DEV (a claim's node: gpu's queues, arb's pin), ARB_SOCK (arb: one socket per
//      drive, in XMEM_PART's order), ARB_TENANT (0),
//      XMEM_LAT_DUMP (the batch latencies, us; bench/latency.h)
// stderr: window_start_epoch S (wall clock, s) when the first measured batch starts
// Stage clocks (host steady clock, each ends with the GPU idle): search = FAISS search on queries already in VRAM
// into VRAM; pages = candidates to the host, the page list and offsets (pages.h), both to VRAM; read = the arm, until
// its data are visible to kernels (staged copies done; gpu: the GPU write flush where needed; arb: the server flushes
// before it completes); rerank = the kernel and the top 10 back to the host. Recall and the end check are not timed.
// prints: a row per measured batch:
//   batch arrival_ms start_ms search_ms pages_ms read_ms rerank_ms total_ms latency_ms pages drive_bytes host_bytes recall_id recall_tie
// then: summary arm place (pages, records, packed) batch R nprobe batches queries seconds qps latency_p50/p99/p999_ms, each stage's p50/p99 ms,
//   pages_per_batch drive_bytes_per_query host_bytes_per_query recall_id recall_tie check_bad
// host_bytes: payload through host RAM (host_staging.h); check_bad: of up to 8 candidates of the last batch, those whose
// vector in VRAM differs from the bytes of the drive it was read from (pread O_DIRECT; -1: not checked, for skip or
// without read access to the partition); exit status 1 if any.
#include <cuda.h>
#include <cuda_runtime.h>
#include <faiss/gpu/GpuAutoTune.h>
#include <faiss/gpu/GpuCloner.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/index_io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../../bench/latency.h"
#include "allocation_diagnostics.h"
#include "data.h"
#include "diagnostics.h"
#include "pages.h"
#include "read_arb.cuh"
#include "read_cpuq.h"
#include "read_gpu.cuh"
#include "read_uring.h"
#include "read_vram.h"
#include "recall.h"
#include "uring_coordinator.h"
#include "xmem/doorbell.h"
#include "xmem/main.h"

using namespace vsearch;
using xmem::arbiter::check_rt;
constexpr unsigned K = 10;  // recall@10

// One block per query, one thread per candidate: the float32 squared L2 distance to its vector at base + off; then
// thread 0 keeps the K nearest by (distance, id); missing candidates come last.
__global__ void rerank(const float* q, unsigned dim, const int64_t* cand, const uint64_t* off, const char* base, unsigned r,
                       int64_t* top, float* top_d)
{
    extern __shared__ int64_t sm[];  // r ids, r distances, r taken flags
    int64_t* id = sm;
    float* d = reinterpret_cast<float*>(id + r);
    unsigned char* taken = reinterpret_cast<unsigned char*>(d + r);
    const float* x = q + uint64_t(blockIdx.x) * dim;
    for (unsigned c = threadIdx.x; c < r; c += blockDim.x) {
        const uint64_t at = uint64_t(blockIdx.x) * r + c;
        float s = INFINITY;
        if (cand[at] >= 0) {
            const float* v = reinterpret_cast<const float*>(base + off[at]);
            s = 0;
            for (unsigned k = 0; k < dim; k++) { const float t = v[k] - x[k]; s += t * t; }
        }
        id[c] = cand[at], d[c] = s, taken[c] = 0;
    }
    __syncthreads();
    if (threadIdx.x) return;
    for (unsigned k = 0; k < K; k++) {
        unsigned b = r;
        for (unsigned c = 0; c < r; c++)
            if (!taken[c] && (b == r || d[c] < d[b] || (d[c] == d[b] && id[c] < id[b]))) b = c;
        top[blockIdx.x * K + k] = b < r ? id[b] : -1;
        top_d[blockIdx.x * K + k] = b < r ? d[b] : INFINITY;
        if (b < r) taken[b] = 1;
    }
}

struct setup {  // what the readers are made from
    std::string arm;
    xmem::drive_options o;
    std::vector<std::string> dev;         // the drives' block devices (or one regular file)
    std::vector<xmem::namespace_info> ns;  // the same order
    uint64_t first, len, cap;
    std::vector<uint64_t> firsts;  // each drive's FIRST, the same order (VSEARCH_FIRSTS; else FIRST on every drive)
};

static std::unique_ptr<reader> make_reader(const setup& s, const layout& l, uint64_t ntotal)
{
    const unsigned depth = xmem::env_u64("VSEARCH_DEPTH", 256, 1, 1u << 16);
    const uint32_t chunk = xmem::env_u64("VSEARCH_CHUNK", 1024, 1, 1u << 20);
    const std::string copy = xmem::env_str("VSEARCH_COPY", "pages");
    if (copy != "pages" && (copy != "records" || (s.arm != "uring" && s.arm != "cpuq")))
        throw std::runtime_error("VSEARCH_COPY: pages, or records with uring or cpuq");
    const place how = copy == "pages" ? place::pages : place::records;
    if (s.arm == "vram") return std::make_unique<vram_reader>(s.dev[0], s.first, l.pages(ntotal) * PAGE);
    if (s.arm == "skip") return std::make_unique<skip_reader>(s.cap);
    if (s.arm == "uring") {
        uring_reader::knobs k{depth, unsigned(xmem::env_u64("VSEARCH_RINGS", 1, 1, 256)), xmem::env_u64("VSEARCH_IOPOLL", 0, 0, 1) == 1,
                              xmem::env_u64("VSEARCH_SQPOLL", 0, 0, 1) == 1, xmem::env_u64("VSEARCH_FIXED", 1, 0, 1) == 1,
                              xmem::env_u64("VSEARCH_DIRECT", 1, 0, 1) == 1};
        return std::make_unique<uring_reader>(s.dev, s.firsts, s.cap, k, chunk, how, l);
    }
    if (s.arm == "arb" || s.arm == "arbz") {
        const std::vector<std::string> sock = xmem::env_list("ARB_SOCK", xmem::DRIVES);
        if (sock.size() != s.dev.size()) throw std::runtime_error("arb: ARB_SOCK names one arb_server socket per drive of XMEM_PART");
        std::vector<arb_reader::server> sv;
        for (size_t d = 0; d < sock.size(); d++) sv.push_back({sock[d], s.ns[d].pci});
        return std::make_unique<arb_reader>(xmem::env_u64("ARB_TENANT", 0, 0, UINT32_MAX), s.cap, sv, s.o.dev.empty() ? "/dev/xmem" : s.o.dev,
                                            s.first, s.arm == "arbz", s.arm == "arbz" ? xmem::env_u64("VSEARCH_WAVE", 512, 1, 1024) : 0);
    }
    if (s.dev.size() != 1) throw std::runtime_error(s.arm + ": one drive (XMEM_PART)");
    if (s.arm == "cpuq") {
        const unsigned nq = xmem::checked_queues(s.o.queues, 1);
        if (s.ns[0].linux_queues < 0 && (s.o.qid.empty() || s.o.qid[0].empty())) throw std::runtime_error("set XMEM_QID: Linux's queue count is unknown");
        const uint64_t qid0 = s.o.qid.empty() || s.o.qid[0].empty() ? xmem_first_qid(uint32_t(s.ns[0].linux_queues)) : xmem::u64_in(s.o.qid[0], "XMEM_QID", 1, 0xffff - nq + 1);
        return std::make_unique<cpuq_reader>(s.ns[0], s.dev[0], s.first, s.len, s.cap, uint16_t(qid0), nq,
                                             std::min<unsigned>(xmem::IDS, (depth + nq - 1) / nq), chunk, how, l);
    }
    if (s.arm == "gpu") return std::make_unique<gpu_reader>(s.o, s.cap, depth, s.first);
    throw std::runtime_error("unknown ARM " + s.arm);
}

static uint64_t used_vector_bytes(place where, const layout& l, uint64_t ntotal, const plan& p)
{
    if (where == place::packed) return l.pages(ntotal) * PAGE;
    if (where == place::pages) return p.page.size() * PAGE;
    return p.id.size() * uint64_t(l.record);
}

static bool verification_address_valid(uint64_t id, uint64_t offset, uint64_t ntotal, uint64_t used, size_t record)
{
    return id < ntotal && used >= record && offset <= used - record && offset % sizeof(float) == 0;
}

// Up to 8 candidates spread over the batch: their vectors where the re-rank read them, against the drive; -1 when this
// process may not read the partition (an unprivileged arb tenant).
static int check(const int64_t* cand, const uint64_t* off, const char* base, place where,
                 const setup& s, const layout& l, uint64_t ntotal, const plan& p, uint64_t used_bytes = 0)
{
    std::vector<xmem::arbiter::FdGuard> fd;
    fd.reserve(s.dev.size());
    for (const std::string& d : s.dev) {
        const int f = open(d.c_str(), O_RDONLY | O_DIRECT), e = errno;
        if (f < 0 && (e == EACCES || e == EPERM)) return -1;
        if (f < 0) throw std::runtime_error("check: open " + d + ": " + strerror(e));
        fd.emplace_back(f);
    }
    const size_t from = where == place::packed ? 1 : s.dev.size();  // vram loaded from the first drive
    std::unique_ptr<char, decltype(&free)> page(static_cast<char*>(aligned_alloc(PAGE, PAGE)), &free);
    if (!page) throw std::runtime_error("check: host memory");
    std::vector<char> got(l.record);
    const uint64_t used = used_bytes ? used_bytes : used_vector_bytes(where, l, ntotal, p);
    int bad = 0;
    unsigned seen = 0;
    for (size_t c = 0; c < s.cap && seen < 8; c += std::max<uint64_t>(1, s.cap / 8)) {
        if (cand[c] < 0) continue;
        seen++;
        if (!verification_address_valid(uint64_t(cand[c]), off[c], ntotal, used, l.record)) {
            ++bad;
            continue;
        }
        check_rt(cudaMemcpy(got.data(), base + off[c], l.record, cudaMemcpyDeviceToHost), "check: copy from VRAM");
        const uint64_t pg = l.page_of(uint64_t(cand[c]));
        bad += pread(fd[drive_of(pg, from)].fd, page.get(), PAGE, off_t(s.firsts[drive_of(pg, from)] + pg * PAGE)) != ssize_t(PAGE) ||
               memcmp(page.get() + uint64_t(cand[c]) % l.per_page * l.record, got.data(), l.record);
    }
    return bad;
}

struct verification {
    uint64_t attempted = 0, valid = 0, compared = 0, failed_reads = 0, short_reads = 0, mismatches = 0, invalid_offsets = 0;
    const char* skipped = nullptr;

    bool passed() const
    {
        return compared && !skipped && !failed_reads && !short_reads && !mismatches && !invalid_offsets;
    }

    void report(const std::string& mode) const
    {
        const char* status = skipped ? "skipped" : compared == 0 ? "zero_compared" : passed() ? "pass" : "fail";
        fprintf(stderr, "vsearch: verify mode=%s status=%s reason=%s attempted=%llu valid=%llu compared=%llu"
                        " failed_reference_reads=%llu short_reference_reads=%llu byte_mismatches=%llu invalid_offsets=%llu\n",
                mode.c_str(), status, skipped ? skipped : "-", (unsigned long long) attempted, (unsigned long long) valid,
                (unsigned long long) compared, (unsigned long long) failed_reads, (unsigned long long) short_reads,
                (unsigned long long) mismatches, (unsigned long long) invalid_offsets);
    }
};

static void verify_batch(verification& v, bool exhaustive, const int64_t* cand, const uint64_t* off,
                         const char* base, place where, const setup& s, const layout& l, uint64_t ntotal, const plan& p,
                         uint64_t used_bytes = 0)
{
    if (s.arm == "skip") { v.skipped = "reader_does_not_load_vectors"; return; }
    if (v.skipped) return;
    const bool packed = where == place::packed;
    const size_t drives = packed ? 1 : s.dev.size();
    std::vector<xmem::arbiter::FdGuard> fd;
    fd.reserve(drives);
    for (size_t d = 0; d < drives; ++d) {
        const int f = open(s.dev[d].c_str(), O_RDONLY);
        if (f < 0) {
            const int error = errno;
            fprintf(stderr, "vsearch: verify reference open %s: %s\n", s.dev[d].c_str(), strerror(error));
            v.skipped = "reference_open_failed";
            return;
        }
        fd.emplace_back(f);
    }
    // Derive the reference address from the packed file format and the original ID.
    // Use the actual rerank offset for the VRAM side, including each duplicate occurrence.
    const size_t record = size_t(l.dim) * sizeof(float), per_page = PAGE / record;
    const uint64_t used = used_bytes ? used_bytes : used_vector_bytes(where, l, ntotal, p);
    std::vector<char> expected(record), actual(record);
    const size_t stride = exhaustive ? 1 : std::max<uint64_t>(1, s.cap / 8);
    for (size_t c = 0, checks = 0; c < s.cap && (exhaustive || checks < 8); c += stride, ++checks) {
        ++v.attempted;
        if (cand[c] < 0) continue;
        ++v.valid;
        if (!verification_address_valid(uint64_t(cand[c]), off[c], ntotal, used, record)) {
            ++v.invalid_offsets;
            continue;
        }
        const uint64_t id = uint64_t(cand[c]), pg = id / per_page;
        const uint64_t at = s.firsts[pg % drives] + pg * PAGE + (id % per_page) * record;
        ssize_t n;
        do { n = pread(fd[pg % drives].fd, expected.data(), record, off_t(at)); } while (n < 0 && errno == EINTR);
        if (n < 0) { ++v.failed_reads; continue; }
        if (size_t(n) != record) { ++v.short_reads; continue; }
        check_rt(cudaMemcpy(actual.data(), base + off[c], record, cudaMemcpyDeviceToHost), "verify: copy from VRAM");
        ++v.compared;
        v.mismatches += memcmp(expected.data(), actual.data(), record) != 0;
    }
}

static score collect_score(const matrix& queries, const truth& gt, result_dump& dump, uint64_t id, bool warm,
                           uint64_t b, uint64_t r, double tol, const int64_t* cand,
                           const int64_t* top, const float* distances)
{
    const uint64_t qb = id % (queries.n / b);
    score sum;
    for (uint64_t i = 0; i < b; ++i) {
        const uint64_t q = qb * b + i;
        const score sc = recall_at(top + i * K, distances + i * K, &gt.id[q * gt.k], gt.dist[q * gt.k + K - 1], K, tol);
        sum.by_id += sc.by_id;
        sum.with_ties += sc.with_ties;
        if (dump) dump.query(id, qb, q, warm, cand + i * r, r, top + i * K, distances + i * K, K, sc);
    }
    return sum;
}

struct run_measurements {
    xmem::bench::samples latency, stages[4];
    uint64_t completed = 0, pages = 0, drive = 0, host = 0;
    double start_ms = 0, recall_id = 0, recall_tie = 0;

    explicit run_measurements(uint64_t count)
        : latency(count), stages{xmem::bench::samples(count), xmem::bench::samples(count),
                                 xmem::bench::samples(count), xmem::bench::samples(count)}
    {
        printf("batch\tarrival_ms\tstart_ms\tsearch_ms\tpages_ms\tread_ms\trerank_ms\ttotal_ms\tlatency_ms\tpages\tdrive_bytes\thost_bytes\trecall_id\trecall_tie\n");
    }

    void start()
    {
        start_ms = now_ms();
        fprintf(stderr, "window_start_epoch %.6f\n",
                std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
    }

    void record(uint64_t id, double arrival, double begin, double end, const double (&times)[4],
                size_t page_count, uint64_t drive_bytes, uint64_t host_bytes, score sum, uint64_t b, bool scored)
    {
        ++completed;
        recall_id += sum.by_id;
        recall_tie += sum.with_ties;
        pages += page_count;
        drive += drive_bytes;
        host += host_bytes;
        for (int i = 0; i < 4; ++i) stages[i].add(float(times[i] * 1e3));
        latency.add(float((end - arrival) * 1e3));
        printf("%llu\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%zu\t%llu\t%llu\t%.4f\t%.4f\n",
               (unsigned long long) id, arrival - start_ms, begin - start_ms,
               times[0], times[1], times[2], times[3], end - begin, end - arrival, page_count,
               (unsigned long long) drive_bytes, (unsigned long long) host_bytes,
               scored ? sum.by_id / b : NAN, scored ? sum.with_ties / b : NAN);
    }

    int finish(double secs, const setup& s, place where, uint64_t b, uint64_t r, uint64_t nprobe,
               bool scored, const std::string& verify_mode, const verification& verified, int bad, result_dump& dump)
    {
        if (!verify_mode.empty()) {
            verified.report(verify_mode);
            bad = verified.skipped || !verified.valid ? -1 :
                  int(std::min<uint64_t>(INT32_MAX, verified.failed_reads + verified.short_reads + verified.mismatches + verified.invalid_offsets));
        }
        const double nq = double(completed * b);
        const xmem::bench::pct pl = xmem::bench::summarize(latency, xmem::env_str("XMEM_LAT_DUMP"));
        printf("summary\t%s\t%s\t%llu\t%llu\t%llu\t%llu\t%.0f\t%.3f\t%.1f\t%.3f\t%.3f\t%.3f",
               s.arm.c_str(), where == place::records ? "records" : where == place::packed ? "packed" : "pages",
               (unsigned long long) b, (unsigned long long) r, (unsigned long long) nprobe, (unsigned long long) completed,
               nq, secs, nq / secs, pl.p50 / 1e3, pl.p99 / 1e3, pl.p999 / 1e3);
        for (auto& stage : stages) {
            const auto pc = xmem::bench::summarize(stage, "");
            printf("\t%.3f\t%.3f", pc.p50 / 1e3, pc.p99 / 1e3);
        }
        printf("\t%.1f\t%.0f\t%.0f\t%.4f\t%.4f\t%d\n", double(pages) / completed, drive / nq, host / nq,
               scored ? recall_id / nq : NAN, scored ? recall_tie / nq : NAN, bad);
        const bool failed = bad > 0 || (!verify_mode.empty() && !verified.passed());
        if (dump && !failed) {
            if (fflush(stdout) || ferror(stdout)) throw std::runtime_error("benchmark output write failed");
            dump.finish();
        }
        return failed ? 1 : 0;
    }
};

#include "opt/uring_cache.h"
#include "pipeline_cuda.cuh"
#include "opt/pipeline_gpu.cuh"
#include "opt/xcache.cuh"

struct primary_context {
    CUdevice device{};
    CUcontext context = nullptr;

    primary_context()
    {
        using xmem::arbiter::check_cu;
        check_cu(cuInit(0), "initialize CUDA");
        check_cu(cuDeviceGet(&device, 0), "get CUDA device");
        check_cu(cuDevicePrimaryCtxRetain(&context, device), "retain CUDA primary context");
        const auto status = cuCtxSetCurrent(context);
        if (status != CUDA_SUCCESS) {
            xmem::arbiter::log_cu_err(cuDevicePrimaryCtxRelease(device), "release CUDA primary context");
            check_cu(status, "bind CUDA primary context");
        }
    }

    ~primary_context()
    {
        xmem::arbiter::log_cu_err(cuDevicePrimaryCtxRelease(device), "release CUDA primary context");
    }
};

static int run(int argc, char** argv)
{
    if (argc != 4) throw std::runtime_error("usage: vsearch vram|uring|cpuq|gpu|xcache|arb|arbz|skip FIRST LEN");
    setup s{argv[1], xmem::drive_options::from_env(), {}, {}, xmem::u64_in(argv[2], "FIRST"), xmem::u64_in(argv[3], "LEN", PAGE), 0};
    const std::string depth = xmem::process_env("VSEARCH_PIPELINE").value_or("1");
    if (depth != "1" && depth != "2") throw std::runtime_error("VSEARCH_PIPELINE must be 1 or 2");
    const bool pipelined = depth == "2";
    if (pipelined && s.arm != "uring" && s.arm != "gpu" && s.arm != "xcache")
        throw std::runtime_error("VSEARCH_PIPELINE=2 requires the uring, gpu or xcache arm");
    if (xmem::env_u64("VSEARCH_URING_CACHE", 0, 0, 1) == 1 && !(pipelined && s.arm == "uring"))
        throw std::runtime_error("VSEARCH_URING_CACHE=1 needs the uring arm with VSEARCH_PIPELINE=2");
    if (const std::string file = xmem::env_str("VSEARCH_FILE"); !file.empty()) {  // no drive of our own: the arms that only read a file
        struct stat sb;
        if (s.arm != "vram" && s.arm != "uring" && s.arm != "skip") throw std::runtime_error("VSEARCH_FILE: arms vram, uring and skip only");
        if (stat(file.c_str(), &sb) || !S_ISREG(sb.st_mode)) throw std::runtime_error("VSEARCH_FILE: " + file + " is not a regular file");
        s.dev = {file}, s.ns = {xmem::namespace_info{}}, s.ns[0].bytes = uint64_t(sb.st_size);
    } else {
        const std::vector<std::string> parts = xmem::checked_parts(s.o.parts);  // each holds the whole range
        for (size_t d = 0; d < parts.size(); d++) {
            s.ns.push_back(xmem::probe("/sys", parts[d], d < s.o.nvme.size() ? s.o.nvme[d] : ""));
            s.dev.push_back("/dev/" + parts[d]);
        }
    }
    // VSEARCH_FIRSTS=F0,F1,...: the replicated layout at a different offset on each drive of XMEM_PART (the first must be
    // FIRST). Only the arms that read every drive at its own offset (uring, xcache) accept offsets that differ.
    if (const std::vector<std::string> fs = xmem::env_list("VSEARCH_FIRSTS", xmem::DRIVES); !fs.empty()) {
        for (const std::string& f : fs) s.firsts.push_back(xmem::u64_in(f, "VSEARCH_FIRSTS"));
        if (s.firsts.size() != s.dev.size()) throw std::runtime_error("VSEARCH_FIRSTS: one offset per drive of XMEM_PART");
        if (s.firsts[0] != s.first) throw std::runtime_error("VSEARCH_FIRSTS: the first offset must equal FIRST");
        if (std::any_of(s.firsts.begin(), s.firsts.end(), [&](uint64_t f) { return f != s.first; }) && s.arm != "uring" && s.arm != "xcache")
            throw std::runtime_error("VSEARCH_FIRSTS with different offsets: arms uring and xcache only");
    } else {
        s.firsts.assign(s.dev.size(), s.first);
    }
    for (size_t d = 0; d < s.dev.size(); d++) {
        const uint64_t f = s.firsts[d];
        if (f % PAGE || s.len % PAGE || f + s.len < f || f + s.len > s.ns[d].bytes || f + s.len > uint64_t(std::numeric_limits<off_t>::max()))
            throw std::runtime_error("FIRST (VSEARCH_FIRSTS) and LEN multiples of 4096, [FIRST, FIRST + LEN) inside " + s.dev[d]);
    }
    const uint64_t synth = xmem::env_u64("VSEARCH_SYNTH", 0, 0, 1u << 18), warm = xmem::env_u64("VSEARCH_WARM", 2, 0, 1u << 20);
    const uint64_t batches = xmem::env_u64("VSEARCH_BATCHES", 10, 1, 1u << 20), nprobe = xmem::env_u64("VSEARCH_NPROBE", 128, 1, 2048);
    const double qps = xmem::env_f64("VSEARCH_QPS", 0, 0), tol = xmem::env_f64("VSEARCH_TOL", 1e-5, 0);
    const std::string dump_path = xmem::env_str("VSEARCH_RESULT_DUMP"), verify_mode = xmem::env_str("VSEARCH_VERIFY");
    if (!verify_mode.empty() && verify_mode != "sampled" && verify_mode != "exhaustive")
        throw std::runtime_error("VSEARCH_VERIFY must be empty, sampled, or exhaustive");
    if (!dump_path.empty() && (synth || s.arm == "skip"))
        throw std::runtime_error("VSEARCH_RESULT_DUMP requires a scored run");

    if (pipelined && synth) throw std::runtime_error("VSEARCH_PIPELINE=2 requires scored search");
    if (s.arm == "xcache" && synth) throw std::runtime_error("xcache: scored runs only (no VSEARCH_SYNTH)");
    const primary_context ctx;
    std::unique_ptr<faiss::Index> cpu;
    if (!synth) cpu.reset(allocation_stage("CPU FAISS index loading", 0, false,
                                          [&] { return faiss::read_index(xmem::env_str("VSEARCH_INDEX").c_str()); }));
    if (!synth && (!cpu || cpu->d <= 0 || cpu->d > int(PAGE / 4) || cpu->ntotal <= 0))
        throw std::runtime_error("FAISS index must have a valid dimension and at least one row");
    const layout l(synth ? xmem::env_u64("VSEARCH_DIM", 96, 1, PAGE / 4) : uint64_t(cpu->d));
    const uint64_t ntotal = synth ? s.len / PAGE * l.per_page : uint64_t(cpu->ntotal);
    const uint64_t b = synth ? synth : xmem::env_u64("VSEARCH_BATCH", 1000, 1, 1u << 18), r = synth ? 1 : xmem::env_u64("VSEARCH_R", 60, K, 1024);
    s.cap = b * r;
    if (l.pages(ntotal) > s.len / PAGE) throw std::runtime_error("the index holds more vectors than the range");
    if (s.cap * PAGE > (1ull << 30)) throw std::runtime_error("BATCH x R x 4 KiB must fit 1 GiB (one io_uring buffer, one arbiter extent)");

    matrix queries;
    truth gt;
    std::unique_ptr<faiss::gpu::StandardGpuResources> res;
    std::unique_ptr<faiss::Index> index;
    xmem::arbiter::RtDeviceMem<float> d_q;
    if (!synth) {
        queries = read_fbin(xmem::env_str("VSEARCH_QUERIES")), gt = read_truth(xmem::env_str("VSEARCH_GT"));
        if (queries.dim != l.dim || gt.nq != queries.n || gt.k < K || !queries.n || queries.n % b)
            throw std::runtime_error("queries of the index's dimension, a multiple of BATCH, each with at least 10 true neighbours");
        index.reset(allocation_stage("FAISS GPU index cloning", 0, true, [&] {
            res = std::make_unique<faiss::gpu::StandardGpuResources>();
            return faiss::gpu::index_cpu_to_gpu(res.get(), 0, cpu.get());
        }));
        faiss::gpu::GpuParameterSpace().set_index_parameter(index.get(), "nprobe", double(nprobe));
        cpu.reset();
        d_q = device_buffer<float>("query buffer allocation", queries.v.size());
        check_rt(cudaMemcpy(d_q.ptr, queries.v.data(), queries.v.size() * 4, cudaMemcpyHostToDevice), "queries to VRAM");
    }
    if (s.arm == "xcache")  // opt/xcache.cuh: the xmem page cache under the re-rank
        return run_xcache(s, l, ntotal, queries, gt, *index, d_q.ptr, b, r, warm, batches, nprobe, qps, tol, verify_mode, dump_path,
                          pipelined, res->getDefaultStream(0));
    if (pipelined) {
        const double interval = qps > 0 ? double(b) * 1e3 / qps : 0;
        if (!std::isfinite(interval * batches)) throw std::runtime_error("pipeline arrival interval is too large");
        check_rt(cudaDeviceSynchronize(), "pipeline FAISS and query initialization");
        const pipeline_parameters cfg{b, r, warm, batches, nprobe, interval, tol, verify_mode, dump_path};
        if (s.arm == "gpu") {  // before make_reader: one xmem::device (and one set of queues) only
            const std::string sync = xmem::env_str("VSEARCH_FAISS_SYNC", "stream");
            if (sync != "stream" && sync != "device") throw std::runtime_error("VSEARCH_FAISS_SYNC must be stream or device");
            if (s.dev.size() != 1) throw std::runtime_error("gpu: one drive (XMEM_PART)");
            gpu_pipe_reader gr(s.o, s.cap, unsigned(xmem::env_u64("VSEARCH_DEPTH", 256, 1, 1u << 16)), s.first);
            gpu_pipeline pipeline(s, l, ntotal, queries, gt, *index, d_q.ptr, gr, res->getDefaultStream(0), sync == "device", cfg);
            return pipeline.run();
        }
        const auto reader = make_reader(s, l, ntotal);
        cuda_pipeline pipeline(s, l, ntotal, queries, gt, *index, d_q.ptr, ctx.context,
                               static_cast<uring_reader&>(*reader), cfg);
        return pipeline.run();
    }
    auto d_cand = device_buffer<int64_t>("batch buffer allocation d_cand", s.cap);
    auto d_top = device_buffer<int64_t>("batch buffer allocation d_top", b * K);
    auto d_dist = device_buffer<float>("batch buffer allocation d_dist", s.cap);
    auto d_top_d = device_buffer<float>("batch buffer allocation d_top_d", b * K);
    auto d_off = device_buffer<uint64_t>("batch buffer allocation d_off", s.cap);
    auto d_page = device_buffer<uint64_t>("batch buffer allocation d_page", s.cap);
    std::vector<int64_t> cand(s.cap), top(b * K);
    std::vector<float> top_d(b * K);
    std::vector<uint64_t> off;
    plan p;
    const std::unique_ptr<reader> rd = make_reader(s, l, ntotal);
    const bool scored = !synth && s.arm != "skip";
    result_dump dump;
    if (!dump_path.empty()) dump.open(dump_path, warm, batches, b, queries.n / b, r, K);
    const bool exhaustive = verify_mode == "exhaustive";
    verification verified;

    std::mt19937_64 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): fixed seed, so runs read the same pages
    run_measurements metrics(batches);
    for (uint64_t k = 0; k < warm + batches; k++) {
        if (k == warm) metrics.start();
        const uint64_t qb = synth ? 0 : k % (queries.n / b);  // the batch's block of queries
        if (synth) for (int64_t& c : cand) c = int64_t(rng() % ntotal);
        const double arrival = k >= warm && qps > 0 ? metrics.start_ms + double(k - warm) * b * 1e3 / qps : now_ms();
        while (now_ms() < arrival) std::this_thread::yield();
        const double t_start = now_ms();
        if (!synth) {
            allocation_stage("FAISS search (including GPU workspace)", 0, true, [&] {
                index->search(int64_t(b), d_q.ptr + qb * b * l.dim, int64_t(r), d_dist.ptr, d_cand.ptr);
                check_rt(cudaDeviceSynchronize(), "search");
            });
        }
        const double t1 = now_ms();
        if (!synth) check_rt(cudaMemcpy(cand.data(), d_cand.ptr, s.cap * 8, cudaMemcpyDeviceToHost), "candidates to the host");
        make_plan(cand.data(), s.cap, ntotal, l, p);
        if (!p.page.empty() && p.page.back() >= s.len / PAGE) throw std::logic_error("a page outside the range");  // ascending
        offsets(p, l, rd->where(), off);
        if (!p.page.empty()) check_rt(cudaMemcpy(d_page.ptr, p.page.data(), p.page.size() * 8, cudaMemcpyHostToDevice), "page list to VRAM");
        check_rt(cudaMemcpy(d_off.ptr, off.data(), s.cap * 8, cudaMemcpyHostToDevice), "offsets to VRAM");
        check_rt(cudaDeviceSynchronize(), "page list");  // the arb arm's channel streams do not wait for the default stream
        const double t2 = now_ms();
        rd->read(p, d_page.ptr);
        const double t3 = now_ms();
        if (!synth) {
            const unsigned threads = std::min<unsigned>(256, unsigned(r + 31) / 32 * 32);
            rerank<<<unsigned(b), threads, r * 13>>>(d_q.ptr + qb * b * l.dim, l.dim, d_cand.ptr, d_off.ptr, rd->base(), unsigned(r),
                                                     d_top.ptr, d_top_d.ptr);
            check_rt(cudaGetLastError(), "rerank launch");
            check_rt(cudaMemcpy(top.data(), d_top.ptr, b * K * 8, cudaMemcpyDeviceToHost), "top 10 to the host");
            check_rt(cudaMemcpy(top_d.data(), d_top_d.ptr, b * K * 4, cudaMemcpyDeviceToHost), "top 10 to the host");
        }
        const double t4 = now_ms();
        if (exhaustive)
            verify_batch(verified, true, cand.data(), off.data(), rd->base(), rd->where(), s, l, ntotal, p);
        if (k < warm && !dump) continue;
        const score sum = scored ? collect_score(queries, gt, dump, k, k < warm, b, r, tol,
                                                 cand.data(), top.data(), top_d.data()) : score{};
        if (k < warm) continue;
        const double times[4] = {t1 - t_start, t2 - t1, t3 - t2, t4 - t3};
        metrics.record(k - warm, arrival, t_start, t4, times, p.page.size(), rd->drive_bytes, rd->host_bytes, sum, b, scored);
    }
    const double secs = (now_ms() - metrics.start_ms) / 1e3;
    int bad = -1;
    if (verify_mode.empty() && s.arm != "skip")
        bad = check(cand.data(), off.data(), rd->base(), rd->where(), s, l, ntotal, p);
    if (verify_mode == "sampled")
        verify_batch(verified, false, cand.data(), off.data(), rd->base(), rd->where(), s, l, ntotal, p);
    return metrics.finish(secs, s, rd->where(), b, r, synth ? 0 : nprobe, scored, verify_mode, verified, bad, dump);
}

int main(int argc, char** argv) { return xmem::guarded("vsearch", run, argc, argv); }
