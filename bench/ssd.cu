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
//                                XMEM_IO_BLOCK: threads per block (128, a multiple of 32)
#include <fcntl.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "xmem/options.h"
#include "latency.h"
#include "../tests/softnvme.h"
#include "xmem/host.h"
#include "xmem/main.h"

__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }
__device__ inline unsigned words(const xmem::cache& c) { return xmem::page_bytes(c) / 8; }

__global__ void fill(xmem::cache c, uint64_t pages)
{
    const uint64_t warps = gridDim.x * blockDim.x / 32;
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < pages; p += warps)
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            xmem::write<uint64_t>(c, p * words(c) + w, word(p, w));
}

__global__ void check(xmem::cache c, uint64_t pages, unsigned long long* wrong)
{
    const uint64_t warps = gridDim.x * blockDim.x / 32;
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < pages; p += warps)
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            if (xmem::read<uint64_t>(c, p * words(c) + w) != word(p, w))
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

// One clock origin for all threads (the first to start sets it); completions at [origin + warm, + run) are counted.
// The threads share the queues in whole warps (xmem::warp_queue).
__global__ void io_reads(xmem::cache c, unsigned depth, uint64_t page0, uint64_t span, uint64_t warm_ns, uint64_t run_ns,
                         unsigned long long* origin, float* lat, unsigned long long room, unsigned long long* done,
                         unsigned long long* failed)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned rank = 0;
    xmem::nvme_queue* q = xmem::warp_queue(c.dev, depth, i, rank);
    if (!q)
        return;
    const unsigned long long t = xmem::now(), o = atomicCAS(origin, 0ull, t);
    const uint64_t m0 = (o ? o : t) + warm_ns, m1 = m0 + run_ns;
    uint64_t x = i * 0x9E3779B97F4A7C15ull + 1;
    for (uint64_t t1 = t; t1 < m1;) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t page = page0 + (x >> 8) % span, t0 = xmem::now();
        const unsigned st = xmem::nvme_io(*q, c.dev.nsid[0], xmem::NVME_READ, c.dev.lba0[0] + page * c.dev.lbas, c.dev.lbas,
                                          c.dev.bus[i], c.dev.bus[c.dev.slots + i]);
        t1 = xmem::now();
        if (st) {
            atomicAdd(failed, 1ull);
            return;
        }
        if (t1 >= m0 && t1 < m1) {
            const unsigned long long k = atomicAdd(done, 1ull);
            if (k < room)
                lat[k] = (t1 - t0) * 1e-3f;
        }
    }
}

// The files XMEM_SOFT plays the partitions with: /dev/PART for XMEM_SOFT=1, else XMEM_SOFT/PART.
static std::vector<int> soft_fds(const std::vector<std::string>& parts)
{
    const std::string soft = xmem::env_str("XMEM_SOFT"), dir = soft == "1" ? "/dev" : soft;
    std::vector<int> fds;
    for (const std::string& part : parts) {
        const std::string dev = dir + "/" + part;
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

static int io(int argc, char** argv)
{
    if (argc != 6 && argc != 7)
        throw std::runtime_error("usage: ssd io DEPTH SECONDS FIRST LEN [WARM]");
    const xmem::drive_options o = xmem::drive_options::from_env();
    const std::vector<std::string> parts = xmem::checked_parts(o.parts);
    if (parts.size() != 1)
        throw std::runtime_error("ssd io: set XMEM_PART to one partition");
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
    io_reads<<<(threads + block - 1) / block, std::min(threads, block)>>>(
        c, depth, first / page, len / page, uint64_t(warm * 1e9), uint64_t(secs * 1e9), n, lat, room, n + 1, n + 2);
    if (cudaError_t e = cudaDeviceSynchronize())
        throw std::runtime_error(std::string("kernel: ") + cudaGetErrorString(e));
    xmem::bench::samples s(room);
    s.n = n[1];
    if (cudaMemcpy(s.v.data(), lat, std::min<uint64_t>(s.n, room) * sizeof(float), cudaMemcpyDeviceToHost))
        throw std::runtime_error("ssd io: copy the samples");
    const xmem::bench::pct p = xmem::bench::summarize(s, xmem::env_str("XMEM_LAT_DUMP"));
    printf("%llu,%u,%llu,%llu,%.3f,%llu,%.0f,%.1f,%.1f,%.1f,%llu\n", (unsigned long long) page, depth, (unsigned long long) first,
           (unsigned long long) len, secs, n[1], n[1] / secs, p.p50, p.p99, p.p999, n[2]);
    return n[2] || (sw && sw->controller().violations()) ? 1 : 0;
}

static int run(int argc, char** argv)
{
    if (argc > 1 && strcmp(argv[1], "io") == 0)
        return io(argc, argv);
    const char* mode = argc > 2 ? argv[1] : "";
    if (strcmp(mode, "fill") != 0 && strcmp(mode, "check") != 0 && strcmp(mode, "rand") != 0) {
        fprintf(stderr, "usage: ssd fill|check|rand PAGES [L1 L2 THREADS READS HOT], or ssd io DEPTH SECONDS FIRST LEN [WARM]\n");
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
