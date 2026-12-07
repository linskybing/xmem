// xmem on a real SSD (environment: see include/xmem/host.h). Run as root.
// XMEM_SOFT=1: no NVMe; a CPU thread plays the controller on the partitions of XMEM_PART (tests/softnvme.h), so pages
// really reach the disks, through Linux, but timings are the CPU's; XMEM_SOFT=DIR: on files of those names in DIR. It
// checks the queue protocol (a doorbell watcher, completions out of order over passes) and fails the run on a break.
//   ssd fill PAGES [L1 L2]       GPU writes a pattern into every page of the partition's first PAGES pages
//   ssd check PAGES L1 L2        GPU reads every word back and counts mismatches
//   ssd rand PAGES L1 L2 THREADS READS HOT
//                                random 8-byte reads, HOT% from a set that fits L1, the rest uniform;
//                                prints CSV: pages,l1,l2,threads,reads,us,reads_per_s,l1_hits,l2_hits,ssd_reads,ssd_writes,error
//   ssd io DEPTH SECONDS FIRST LEN [WARM]
//                                per-read latency with the cache off, reads only: DEPTH GPU threads (at most XMEM_QUEUES x
//                                63), spread evenly over the queues in whole warps (a warp writes one queue's
//                                doorbells), each keep one XMEM_PAGE read in flight into a slot of their own, pages
//                                uniform in [FIRST, FIRST + LEN) bytes of the one partition of XMEM_PART
//                                (XMEM_DEV: through a claim's node); WARM seconds (2) first, then SECONDS measured;
//                                latency: GPU global timer from asking for a command id to the completion, per read that
//                                completes in the window (closed loop; XMEM_LAT_SAMPLES, XMEM_LAT_DUMP: bench/latency.h);
//                                prints CSV: page,depth,first,len,seconds,reads,iops,p50_us,p99_us,p999_us,errors;
//                                XMEM_IO_BLOCK: threads per block (128, a multiple of 32); XMEM_IO_BELL: who rings
//                                the doorbells: gpu (each lane, per command), batch (the GPU, once per warp batch, as the
//                                cache path) or host (a CPU thread, same values per queue; its writes go to stderr)
//                                XMEM_IO_VERIFY (0): every completed read's bytes, checked on the GPU where they landed,
//                                against a reference taken before the run (the range must not change meanwhile): 1 reads
//                                the range through Linux first, fill expects what `ssd fill` wrote (same XMEM_PAGE), else
//                                a file from `ssd digest`. Each lane fills its slot with a pattern before a read, so a
//                                completion without data shows. Adds a line: verify,reads,mismatches,unwritten,
//                                check_us_per_read,lane_time_share (the share of the lanes' time spent filling and
//                                digesting their slots: in this closed loop, the reads it costs); the first mismatches
//                                go to stderr; a mismatch, or no read checked, fails the run. 8 B of VRAM per page
//   ssd digest FIRST LEN         the digests of [FIRST, FIRST + LEN) read through Linux, to stdout (no GPU, no queue)
#include <fcntl.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <utility>

#include "xmem/options.h"
#include "io_reads.cuh"
#include "latency.h"
#include "../arbiter/queue_pair.h"
#include "../tests/softnvme.h"
#include "xmem/host.h"
#include "xmem/main.h"

using xmem::bench::fill_word;
__device__ inline unsigned words(const xmem::cache& c) { return xmem::page_bytes(c) / 8; }

__global__ void fill(xmem::cache c, uint64_t pages)
{
    const uint64_t warps = gridDim.x * blockDim.x / 32;
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < pages; p += warps)
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            xmem::write<uint64_t>(c, p * words(c) + w, fill_word(p, w));
}

__global__ void check(xmem::cache c, uint64_t pages, unsigned long long* wrong)
{
    const uint64_t warps = gridDim.x * blockDim.x / 32;
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < pages; p += warps)
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            if (xmem::read<uint64_t>(c, p * words(c) + w) != fill_word(p, w))
                atomicAdd(wrong, 1ull);
}

__global__ void rand_reads(xmem::cache c, uint64_t pages, unsigned reads, unsigned hot, unsigned long long* sum)
{
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) * 0x9E3779B97F4A7C15ull + 1, s = 0;
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t p = (x >> 8) % (x % 100 < hot ? c.n1 / 2 : pages);
        s += xmem::read<uint64_t>(c, p * words(c) + (x >> 40) % words(c));
    }
    atomicAdd(sum, (unsigned long long) s);  // keeps the reads
}

// XMEM_IO_BELL=host: the lanes write their queues' SQ tails and CQ heads into host RAM instead of the doorbells, and a CPU
// thread writes each new value to the doorbell it stands for, in order per doorbell. The thread rings through the
// arbiter's QueuePair::kick (release fence, one write per changed value); no flush: the GPU still reads the CQ itself.
// The queues keep pointing at the values after it is gone: no kernel may use them then.
class host_bells {
public:
    explicit host_bells(const xmem::nvme_backend::state& s) : n_(size_t{s.nd} * s.nq), bells_(2 * n_)
    {
        std::vector<xmem::nvme_queue> q(n_);
        uint32_t* dev = nullptr;
        ck(cudaMemcpy(q.data(), s.q, n_ * sizeof(q[0]), cudaMemcpyDeviceToHost), "read the queues");
        for (size_t k = 0; k < n_; k++)
            bells_[2 * k].sq_db = host_of(q[k].sq_db), bells_[2 * k + 1].sq_db = host_of(q[k].cq_db);
        ck(cudaHostAlloc(&shadow_, bells_.size() * sizeof(uint32_t), cudaHostAllocMapped), "host RAM for the doorbell values");
        memset(const_cast<uint32_t*>(shadow_), 0, bells_.size() * sizeof(uint32_t));
        ck(cudaHostGetDevicePointer(&dev, const_cast<uint32_t*>(shadow_), 0), "doorbell values' device pointer");
        for (size_t k = 0; k < n_; k++)
            q[k].sq_db = dev + 2 * k, q[k].cq_db = dev + 2 * k + 1;
        ck(cudaMemcpy(s.q, q.data(), n_ * sizeof(q[0]), cudaMemcpyHostToDevice), "write the queues");
        thread_ = std::thread([this] { ring(); });
    }
    ~host_bells()
    {
        stop();
        cudaFreeHost(const_cast<uint32_t*>(shadow_));
    }
    host_bells(const host_bells&) = delete;
    host_bells& operator=(const host_bells&) = delete;
    // Ends the thread (after the kernel); the doorbell writes it made: SQ, CQ.
    std::pair<uint64_t, uint64_t> stop()
    {
        stop_ = true;
        if (thread_.joinable())
            thread_.join();
        return {writes_[0], writes_[1]};
    }

private:
    using bell = xmem::arbiter::QueuePair<xmem::QD>;  // only its doorbell: tail = the value to write, rung = the last one

    static void ck(cudaError_t e, const char* what)
    {
        if (e)
            throw std::runtime_error(std::string("ssd io: ") + what + ": " + cudaGetErrorString(e));
    }
    // The CPU address of a mapped doorbell the GPU writes at dev (BAR0, or the soft controller's host RAM), checked both ways.
    static volatile uint32_t* host_of(volatile uint32_t* dev)
    {
        cudaPointerAttributes a{};
        void* back = nullptr;
        ck(cudaPointerGetAttributes(&a, const_cast<uint32_t*>(dev)), "doorbell attributes");
        if (!a.hostPointer || cudaHostGetDevicePointer(&back, a.hostPointer, 0) || back != const_cast<uint32_t*>(dev))
            throw std::runtime_error("ssd io: no CPU address of a doorbell");
        return static_cast<volatile uint32_t*>(a.hostPointer);
    }
    void ring()  // one full sweep after the stop is seen: the last values are written too
    {
        for (bool last = false; !last;) {
            last = stop_.load(std::memory_order_relaxed);
            for (size_t b = 0; b < bells_.size(); b++) {
                const uint32_t v = shadow_[b];
                std::atomic_thread_fence(std::memory_order_acquire);  // the entries the GPU wrote before v, before the doorbell
                writes_[b & 1] += v != bells_[b].rung;
                bells_[b].tail = v;
                bells_[b].kick();
            }
        }
    }

    size_t n_;
    std::vector<bell> bells_;  // per queue: SQ tail, then CQ head
    volatile uint32_t* shadow_ = nullptr;  // the values the GPU writes, in the order of bells_
    uint64_t writes_[2] = {};  // SQ, CQ; read after the thread is joined
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

// Where Linux reads a partition: /dev/PART, or the file XMEM_SOFT=DIR plays it with, DIR/PART.
static std::string part_path(const std::string& part)
{
    const std::string soft = xmem::env_str("XMEM_SOFT");
    return (soft.empty() || soft == "1" ? "/dev" : soft) + "/" + part;
}

// The files XMEM_SOFT plays the partitions with.
static std::vector<int> soft_fds(const std::vector<std::string>& parts)
{
    std::vector<int> fds;
    for (const std::string& part : parts) {
        const std::string dev = part_path(part);
        fds.push_back(open(dev.c_str(), O_RDWR | O_EXCL));  // a mounted partition is busy
        if (fds.back() < 0)
            throw std::runtime_error("xmem: " + dev + ": " + strerror(errno));
    }
    return fds;
}

// The soft controller of a run: checks on, completions spread over passes.
static void strict(soft_device& sw)
{
    sw.controller().defer = true;
    sw.controller().watch();
}

// The one partition `ssd io` and `ssd digest` work on.
static std::vector<std::string> one_part(const xmem::drive_options& o)
{
    std::vector<std::string> parts = xmem::checked_parts(o.parts);
    if (parts.size() != 1)
        throw std::runtime_error("ssd io: set XMEM_PART to one partition");
    return parts;
}

// The reference digests of the pages of [first, first + pages * page) of part, from where XMEM_IO_VERIFY says (how).
static std::vector<uint64_t> reference(const std::string& how, const std::string& part, uint64_t first, uint64_t pages, uint64_t page)
{
    if (how == "fill")
        return xmem::bench::digests_fill(first / page, pages, page);
    if (how != "1")
        return xmem::bench::digests_file(how, pages);
    const std::string path = part_path(part);
    // a drive: O_DIRECT, what it holds now (xmem's own writes pass Linux's page cache by)
    xmem::detail::unique_fd fd;
    if (fd.reset(open(path.c_str(), xmem::env_str("XMEM_SOFT").empty() ? O_RDONLY | O_DIRECT : O_RDONLY)) < 0)
        throw std::runtime_error("ssd: reference read of " + path + ": " + strerror(errno));
    return xmem::bench::digests_read(fd, first, pages * page, page);
}

static int digest(int argc, char** argv)
{
    if (argc != 4)
        throw std::runtime_error("usage: ssd digest FIRST LEN");
    const xmem::drive_options o = xmem::drive_options::from_env();
    const uint64_t page = uint64_t{1} << xmem::page_shift_of(o.page), first = xmem::u64_in(argv[2], "FIRST"),
                   len = xmem::u64_in(argv[3], "LEN", page);
    if (first % page || len % page)
        throw std::runtime_error("ssd digest: FIRST and LEN multiples of XMEM_PAGE");
    xmem::bench::write_digests(stdout, reference("1", one_part(o)[0], first, len / page, page));
    return 0;
}

static int io(int argc, char** argv)
{
    using xmem::bench::io_reads;
    if (argc != 6 && argc != 7)
        throw std::runtime_error("usage: ssd io DEPTH SECONDS FIRST LEN [WARM]");
    const xmem::drive_options o = xmem::drive_options::from_env();
    const std::vector<std::string> parts = one_part(o);
    const bool soft = !xmem::env_str("XMEM_SOFT").empty();
    const std::vector<int> fds = soft ? soft_fds(parts) : std::vector<int>{};
    const off_t end = soft ? lseek(fds[0], 0, SEEK_END) : 0;
    if (end < 0)
        throw std::runtime_error("ssd io: size of " + parts[0] + ": " + strerror(errno));
    const uint64_t bytes = soft ? end : xmem::probe("/sys", parts[0], o.nvme.empty() ? "" : o.nvme[0]).bytes;
    const uint64_t page = uint64_t{1} << xmem::page_shift_of(o.page), first = xmem::u64_in(argv[4], "FIRST"),
                   len = xmem::u64_in(argv[5], "LEN", page);
    const double secs = xmem::f64_in(argv[3], "SECONDS", 1e-3), warm = argc == 7 ? xmem::f64_in(argv[6], "WARM", 0) : 2;
    if (first % page || first + len < first || first + len > bytes)
        throw std::runtime_error("ssd io: FIRST a multiple of XMEM_PAGE, [FIRST, FIRST + LEN) inside " + parts[0]);
    const unsigned nq = xmem::checked_queues(o.queues, 1), depth = xmem::u64_in(argv[2], "DEPTH", 1, nq * xmem::IDS);
    const unsigned threads = nq * xmem::warp_queue_threads(depth, nq), block = xmem::env_u64("XMEM_IO_BLOCK", 128, 32, 1024);
    if (block % 32)
        throw std::runtime_error("ssd io: XMEM_IO_BLOCK a multiple of 32");
    const std::string bell = xmem::env_str("XMEM_IO_BELL", "gpu");
    if (bell != "gpu" && bell != "batch" && bell != "host")
        throw std::runtime_error("ssd io: XMEM_IO_BELL gpu, batch or host");
    const std::string how = xmem::env_str("XMEM_IO_VERIFY", "0");
    std::vector<uint64_t> ref = how == "0" ? std::vector<uint64_t>{} : reference(how, parts[0], first, len / page, page);
    // L1 = one slot per thread; no page table (the cache is not used)
    std::unique_ptr<xmem::device> hw;
    std::unique_ptr<soft_device> sw;
    if (soft) {
        sw = std::make_unique<soft_device>(fds, 512, threads, 0, 0, xmem::page_shift_of(o.page), 0, nq);
        strict(*sw);
    } else
        hw = std::make_unique<xmem::device>(threads, 0, 0, nullptr, o);
    const xmem::cache& c = sw ? sw->get() : hw->get();
    const size_t room = xmem::bench::sample_room();
    float* lat;
    unsigned long long* n;  // origin, done, failed
    if (cudaMalloc(&lat, room * sizeof(float)) || cudaMallocManaged(&n, 3 * sizeof(*n)))
        throw std::runtime_error("ssd io: GPU memory for the samples");
    n[0] = n[1] = n[2] = 0;
    const std::unique_ptr<xmem::bench::io_verify> check = ref.empty() ? nullptr : std::make_unique<xmem::bench::io_verify>(ref, page);
    std::vector<uint64_t>().swap(ref);  // on the GPU now
    std::unique_ptr<host_bells> host = bell == "host" ? std::make_unique<host_bells>(c.dev) : nullptr;  // stops before sw
    const auto t0 = std::chrono::steady_clock::now();
    const auto kernel = bell == "batch" ? (check ? io_reads<true, true> : io_reads<true, false>)
                                        : (check ? io_reads<false, true> : io_reads<false, false>);
    kernel<<<(threads + block - 1) / block, std::min(threads, block)>>>(
        c, depth, first / page, len / page, uint64_t(warm * 1e9), uint64_t(secs * 1e9), n, lat, room, n + 1, n + 2,
        check ? check->state() : xmem::bench::verify_state{});
    if (cudaError_t e = cudaDeviceSynchronize())
        throw std::runtime_error(std::string("kernel: ") + cudaGetErrorString(e));
    const double ran = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto [sq_writes, cq_writes] = host ? host->stop() : std::pair<uint64_t, uint64_t>{};
    xmem::bench::samples s(room);
    s.n = n[1];
    if (cudaMemcpy(s.v.data(), lat, std::min<uint64_t>(s.n, room) * sizeof(float), cudaMemcpyDeviceToHost))
        throw std::runtime_error("ssd io: copy the samples");
    const xmem::bench::pct p = xmem::bench::summarize(s, xmem::env_str("XMEM_LAT_DUMP"));
    printf("%llu,%u,%llu,%llu,%.3f,%llu,%.0f,%.1f,%.1f,%.1f,%llu\n", (unsigned long long) page, depth, (unsigned long long) first,
           (unsigned long long) len, secs, n[1], n[1] / secs, p.p50, p.p99, p.p999, n[2]);
    bool wrong = false;
    if (check) {
        const xmem::bench::io_verify::result r = check->read();
        wrong = r.mismatches || !r.verified;  // nothing checked proves nothing
        printf("verify,%llu,%llu,%llu,%.2f,%.4f\n", (unsigned long long) r.verified, (unsigned long long) r.mismatches,
               (unsigned long long) r.unwritten, r.verified ? r.check_ns * 1e-3 / r.verified : 0, r.check_ns / (threads * (warm + secs) * 1e9));
        for (const xmem::bench::mismatch& m : r.first)
            fprintf(stderr, "ssd io: mismatch: lane %u, queue %u of %u, LBA %llu: expected digest %016llx, got %016llx%s\n", m.lane,
                    m.queue, nq, (unsigned long long) m.lba, (unsigned long long) m.expected, (unsigned long long) m.got,
                    m.got == check->state().poison ? " (buffer not written)" : "");
    }
    if (bell == "host")
        fprintf(stderr, "ssd io: host doorbell writes in %.3f s: SQ %llu, CQ %llu (%.0f per s)\n", ran,
                (unsigned long long) sq_writes, (unsigned long long) cq_writes, (sq_writes + cq_writes) / ran);
    if (sw)
        fprintf(stderr, "ssd io: soft controller read %llu pages\n", (unsigned long long) (sw->controller().read_bytes / page));
    return n[2] || wrong || (sw && sw->controller().violations()) ? 1 : 0;
}

static int run(int argc, char** argv)
{
    if (argc > 1 && strcmp(argv[1], "io") == 0)
        return io(argc, argv);
    if (argc > 1 && strcmp(argv[1], "digest") == 0)
        return digest(argc, argv);
    const char* mode = argc > 2 ? argv[1] : "";
    if (strcmp(mode, "fill") != 0 && strcmp(mode, "check") != 0 && strcmp(mode, "rand") != 0) {
        fprintf(stderr, "usage: ssd fill|check|rand PAGES [L1 L2 THREADS READS HOT], ssd io DEPTH SECONDS FIRST LEN [WARM], or ssd digest FIRST LEN\n");
        return 2;
    }
    const uint64_t pages = xmem::arg_u64(argc, argv, 2, 0);
    const auto n1 = xmem::arg_u32(argc, argv, 3, 4096, 1),
               n2 = xmem::arg_u32(argc, argv, 4, 16384, 0);
    const auto threads = xmem::arg_u32(argc, argv, 5, 16384, 1),
               reads = xmem::arg_u32(argc, argv, 6, 256, 0),
               hot = xmem::arg_u32(argc, argv, 7, 50, 0, 100);
    const bool soft = !xmem::env_str("XMEM_SOFT").empty();
    std::unique_ptr<xmem::device> hw;
    std::unique_ptr<soft_device> sw;
    if (soft) {
        const xmem::drive_options o = xmem::options::from_env().drives;
        const std::vector<int> fds = soft_fds(xmem::checked_parts(o.parts));
        for (int fd : fds)
            if (lseek(fd, 0, SEEK_END) < (off_t) ((pages + fds.size() - 1) / fds.size() << xmem::page_shift()))
                throw std::runtime_error("xmem: a partition of XMEM_PART is smaller than its share of the array");
        // pages from block 0, as the SSD path
        sw = std::make_unique<soft_device>(fds, 512, n1, n2, pages, xmem::page_shift(), 0, xmem::checked_queues(o.queues, fds.size()));
        strict(*sw);
    } else
        hw = std::make_unique<xmem::device>(n1, n2, pages, nullptr, xmem::drive_options::from_env());
    const xmem::cache& c = sw ? sw->get() : hw->get();
    unsigned long long* out;
    cudaMallocManaged(&out, 8);
    *out = 0;
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0), cudaEventCreate(&t1);
    cudaEventRecord(t0);
    if (strcmp(mode, "fill") == 0)
        fill<<<1024, 128>>>(c, pages);
    else if (strcmp(mode, "check") == 0)
        check<<<1024, 128>>>(c, pages, out);
    else
        rand_reads<<<(threads + 127) / 128, 128>>>(c, pages, reads, hot, out);
    xmem::flush(c, 0);
    cudaEventRecord(t1);
    if (cudaError_t e = cudaDeviceSynchronize()) {
        fprintf(stderr, "kernel: %s\n", cudaGetErrorString(e));
        return 1;
    }
    unsigned long long n[4];
    unsigned err;
    float ms;
    xmem::counters(c, n);
    cudaMemcpy(&err, c.error, sizeof(err), cudaMemcpyDeviceToHost);
    cudaEventElapsedTime(&ms, t0, t1);
    if (strcmp(mode, "rand") == 0)
        printf("%llu,%u,%u,%u,%u,%.0f,%.0f,%llu,%llu,%llu,%llu,0x%x\n", (unsigned long long) pages, n1, n2, threads,
               reads, ms * 1e3, (double) threads * reads / ms * 1e3, n[0], n[1], n[2], n[3], err);
    else
        printf("%s %llu pages: %.0f ms (%.2f GB/s), SSD reads %llu, SSD writes %llu, wrong words %llu, NVMe error 0x%x\n",
               mode, (unsigned long long) pages, ms, static_cast<double>(pages * xmem::page_bytes(c)) / (ms * 1e6), n[2], n[3], *out, err);
    return err || (strcmp(mode, "rand") != 0 && *out) || (sw && sw->controller().violations()) ? 1 : 0;  // rand: out is a checksum
}

int main(int argc, char** argv) { return xmem::guarded("ssd", run, argc, argv); }
