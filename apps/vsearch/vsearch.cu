// Vector search with the full vectors on a drive: FAISS GPU IVF-PQ gives each query's top R candidates, the pages that
// hold them are read into VRAM by one read path (the arm), and an exact float32 re-rank keeps the 10 nearest. Batches
// run one at a time, each stage after the previous one (no overlap between stages, no cache), each timed on its own.
//   vsearch ARM FIRST LEN    the dataset is [FIRST, FIRST + LEN) bytes of the partition XMEM_PART, packed by
//                            `vsearch_host repack`; every arm only reads, only inside that range. XMEM_PART=A,B,...:
//                            several drives, each holding the same range (replicated layout, pages.h drive_of): arms
//                            uring and arb read page p from drive p % N; vram loads from the first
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
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../../bench/latency.h"
#include "data.h"
#include "pages.h"
#include "read_arb.cuh"
#include "read_cpuq.h"
#include "read_gpu.cuh"
#include "read_uring.h"
#include "read_vram.h"
#include "recall.h"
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

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct setup {  // what the readers are made from
    std::string arm;
    xmem::drive_options o;
    std::vector<std::string> dev;         // the drives' block devices (or one regular file)
    std::vector<xmem::namespace_info> ns;  // the same order
    uint64_t first, len, cap;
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
                              xmem::env_u64("VSEARCH_SQPOLL", 0, 0, 1) == 1, xmem::env_u64("VSEARCH_FIXED", 1, 0, 1) == 1};
        return std::make_unique<uring_reader>(s.dev, s.first, s.cap, k, chunk, how, l);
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

// Up to 8 candidates spread over the batch: their vectors where the re-rank read them, against the drive; -1 when this
// process may not read the partition (an unprivileged arb tenant).
static int check(const std::vector<int64_t>& cand, const std::vector<uint64_t>& off, const reader& rd, const setup& s, const layout& l)
{
    std::vector<xmem::arbiter::FdGuard> fd;
    for (const std::string& d : s.dev) {
        const int f = open(d.c_str(), O_RDONLY | O_DIRECT), e = errno;
        if (f < 0 && (e == EACCES || e == EPERM)) return -1;
        if (f < 0) throw std::runtime_error("check: open " + d + ": " + strerror(e));
        fd.emplace_back(f);
    }
    const size_t from = rd.where() == place::packed ? 1 : s.dev.size();  // vram loaded from the first drive
    std::unique_ptr<char, decltype(&free)> page(static_cast<char*>(aligned_alloc(PAGE, PAGE)), &free);
    if (!page) throw std::runtime_error("check: host memory");
    std::vector<char> got(l.record);
    int bad = 0;
    unsigned seen = 0;
    for (size_t c = 0; c < cand.size() && seen < 8; c += std::max<size_t>(1, cand.size() / 8)) {
        if (cand[c] < 0) continue;
        seen++;
        check_rt(cudaMemcpy(got.data(), rd.base() + off[c], l.record, cudaMemcpyDeviceToHost), "check: copy from VRAM");
        const uint64_t pg = l.page_of(uint64_t(cand[c]));
        bad += pread(fd[drive_of(pg, from)].fd, page.get(), PAGE, off_t(s.first + pg * PAGE)) != ssize_t(PAGE) ||
               memcmp(page.get() + uint64_t(cand[c]) % l.per_page * l.record, got.data(), l.record);
    }
    return bad;
}

static int run(int argc, char** argv)
{
    if (argc != 4) throw std::runtime_error("usage: vsearch vram|uring|cpuq|gpu|arb|arbz|skip FIRST LEN");
    setup s{argv[1], xmem::drive_options::from_env(), {}, {}, xmem::u64_in(argv[2], "FIRST"), xmem::u64_in(argv[3], "LEN", PAGE), 0};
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
    for (size_t d = 0; d < s.dev.size(); d++)
        if (s.first % PAGE || s.len % PAGE || s.first + s.len < s.first || s.first + s.len > s.ns[d].bytes)
            throw std::runtime_error("FIRST and LEN multiples of 4096, [FIRST, FIRST + LEN) inside " + s.dev[d]);
    const uint64_t synth = xmem::env_u64("VSEARCH_SYNTH", 0, 0, 1u << 18), warm = xmem::env_u64("VSEARCH_WARM", 2, 0, 1u << 20);
    const uint64_t batches = xmem::env_u64("VSEARCH_BATCHES", 10, 1, 1u << 20), nprobe = xmem::env_u64("VSEARCH_NPROBE", 128, 1, 2048);
    const double qps = xmem::env_f64("VSEARCH_QPS", 0, 0), tol = xmem::env_f64("VSEARCH_TOL", 1e-5, 0);

    CUdevice cd; CUcontext ctx;  // the primary context, shared with the runtime and FAISS
    if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&ctx, cd) || cuCtxSetCurrent(ctx)) throw std::runtime_error("CUDA context");
    std::unique_ptr<faiss::Index> cpu;
    if (!synth) cpu.reset(faiss::read_index(xmem::env_str("VSEARCH_INDEX").c_str()));
    const layout l(synth ? xmem::env_u64("VSEARCH_DIM", 96, 1, PAGE / 4) : uint64_t(cpu->d));
    const uint64_t ntotal = synth ? s.len / PAGE * l.per_page : uint64_t(cpu->ntotal);
    const uint64_t b = synth ? synth : xmem::env_u64("VSEARCH_BATCH", 1000, 1, 1u << 18), r = synth ? 1 : xmem::env_u64("VSEARCH_R", 60, K, 1024);
    s.cap = b * r;
    if (l.pages(ntotal) * PAGE > s.len) throw std::runtime_error("the index holds more vectors than the range");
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
        res = std::make_unique<faiss::gpu::StandardGpuResources>();
        index.reset(faiss::gpu::index_cpu_to_gpu(res.get(), 0, cpu.get()));
        faiss::gpu::GpuParameterSpace().set_index_parameter(index.get(), "nprobe", double(nprobe));
        cpu.reset();
        d_q = xmem::arbiter::RtDeviceMem<float>(queries.v.size());
        check_rt(cudaMemcpy(d_q.ptr, queries.v.data(), queries.v.size() * 4, cudaMemcpyHostToDevice), "queries to VRAM");
    }
    xmem::arbiter::RtDeviceMem<int64_t> d_cand(s.cap), d_top(b * K);
    xmem::arbiter::RtDeviceMem<float> d_dist(s.cap), d_top_d(b * K);
    xmem::arbiter::RtDeviceMem<uint64_t> d_off(s.cap), d_page(s.cap);
    std::vector<int64_t> cand(s.cap), top(b * K);
    std::vector<float> top_d(b * K);
    std::vector<uint64_t> off;
    plan p;
    const std::unique_ptr<reader> rd = make_reader(s, l, ntotal);
    const bool scored = !synth && s.arm != "skip";

    std::mt19937_64 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): fixed seed, so runs read the same pages
    xmem::bench::samples lat(batches), st[4] = {xmem::bench::samples(batches), xmem::bench::samples(batches),
                                                xmem::bench::samples(batches), xmem::bench::samples(batches)};
    double rec_id = 0, rec_tie = 0, t0 = 0;
    uint64_t pages = 0, drive = 0, host = 0;
    printf("batch\tarrival_ms\tstart_ms\tsearch_ms\tpages_ms\tread_ms\trerank_ms\ttotal_ms\tlatency_ms\tpages\tdrive_bytes\thost_bytes\trecall_id\trecall_tie\n");
    for (uint64_t k = 0; k < warm + batches; k++) {
        if (k == warm) {  // the window's start on the wall clock: the harness aligns its 100 ms GPU / CPU / DRAM ticks with it
            t0 = now_ms();
            fprintf(stderr, "window_start_epoch %.6f\n", std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
        }
        const uint64_t qb = synth ? 0 : k % (queries.n / b);  // the batch's block of queries
        if (synth) for (int64_t& c : cand) c = int64_t(rng() % ntotal);
        const double arrival = k >= warm && qps > 0 ? t0 + double(k - warm) * b * 1e3 / qps : now_ms();
        while (now_ms() < arrival) std::this_thread::yield();
        const double t_start = now_ms();
        if (!synth) {
            index->search(int64_t(b), d_q.ptr + qb * b * l.dim, int64_t(r), d_dist.ptr, d_cand.ptr);
            check_rt(cudaDeviceSynchronize(), "search");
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
        if (k < warm) continue;
        score sum;
        for (uint64_t i = 0; scored && i < b; i++) {
            const uint64_t q = qb * b + i;
            const score sc = recall_at(&top[i * K], &top_d[i * K], &gt.id[q * gt.k], gt.dist[q * gt.k + K - 1], K, tol);
            sum.by_id += sc.by_id, sum.with_ties += sc.with_ties;
        }
        rec_id += sum.by_id, rec_tie += sum.with_ties;
        pages += p.page.size(), drive += rd->drive_bytes, host += rd->host_bytes;
        const double times[4] = {t1 - t_start, t2 - t1, t3 - t2, t4 - t3};
        for (int i = 0; i < 4; i++) st[i].add(float(times[i] * 1e3));
        lat.add(float((t4 - arrival) * 1e3));
        printf("%llu\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%zu\t%llu\t%llu\t%.4f\t%.4f\n", (unsigned long long) (k - warm), arrival - t0,
               t_start - t0, times[0], times[1], times[2], times[3], t4 - t_start, t4 - arrival, p.page.size(),
               (unsigned long long) rd->drive_bytes, (unsigned long long) rd->host_bytes, scored ? sum.by_id / b : NAN, scored ? sum.with_ties / b : NAN);
    }
    const double secs = (now_ms() - t0) / 1e3, nq = double(batches * b);
    const int bad = s.arm == "skip" ? -1 : check(cand, off, *rd, s, l);
    const xmem::bench::pct pl = xmem::bench::summarize(lat, xmem::env_str("XMEM_LAT_DUMP"));
    printf("summary\t%s\t%s\t%llu\t%llu\t%llu\t%llu\t%.0f\t%.3f\t%.1f\t%.3f\t%.3f\t%.3f", s.arm.c_str(), rd->where() == place::records ? "records" : rd->where() == place::packed ? "packed" : "pages",
           (unsigned long long) b, (unsigned long long) r, (unsigned long long) (synth ? 0 : nprobe), (unsigned long long) batches, nq, secs, nq / secs,
           pl.p50 / 1e3, pl.p99 / 1e3, pl.p999 / 1e3);
    for (xmem::bench::samples& x : st) {
        const xmem::bench::pct pc = xmem::bench::summarize(x, "");
        printf("\t%.3f\t%.3f", pc.p50 / 1e3, pc.p99 / 1e3);
    }
    printf("\t%.1f\t%.0f\t%.0f\t%.4f\t%.4f\t%d\n", double(pages) / batches, drive / nq, host / nq, scored ? rec_id / nq : NAN,
           scored ? rec_tie / nq : NAN, bad);
    return bad > 0 ? 1 : 0;
}

int main(int argc, char** argv) { return xmem::guarded("vsearch", run, argc, argv); }
