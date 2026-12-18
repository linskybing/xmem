// xmem without an SSD: the GPU plays the controller (xmem/nvme/emu.cuh), so this measures the GPU side of the
// three tiers. A warm-up reads every page of the working set once (a set that fits L1 is preloaded and
// no controller runs); then THREADS threads each make READS
// random 8-byte reads, checked against the disk pattern. The working set picks the tier: <= L1 slots
// hits VRAM, <= L1 + L2 hits host RAM, larger reaches the emulated SSD.
//   vm same|lane|mix|mixw|io|page[-a] L1 L2 WS THREADS READS QUEUES LAT_NS REPS [IOPS [MBPS [DRIVES]]]   (page size: XMEM_PAGE)
//     same: a warp reads one page (lane = word); lane: every lane reads its own random page;
//     mix: every lane its own page, 50% from the first WS/128 pages, 30% from the first WS/16, 20% uniform;
//     mixw: mix with every 5th access a write (of the value already there, so reads stay checkable);
//     io: no cache, each thread reads pages into its own slot through the queues (needs THREADS <= L1);
//         XMEM_IO_BLOCK: threads per block (128, a multiple of 32)
//     page: each warp reads READS whole pages (mix's distribution) through cursor::page with 16-byte loads
//     -a (same, lane, mix, mixw): the same accesses through an xmem::array instead of the cache's own calls
//     IOPS, MBPS: ceilings of each emulated SSD (0: none); DRIVES: emulated SSDs (default 1), QUEUES each
// One CSV row per repetition (late_ns: mean time the emulator posted completions after they were due, since it started):
//   pattern,l1,l2,ws,threads,reads,queues,lat_ns,rep,us,reads_per_s,l1_hits,l2_hits,ssd_reads,ssd_writes,wrong,error,page,drives,late_ns
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "xmem/array.cuh"
#include "xmem/nvme/emu.cuh"
#include "xmem/main.h"

__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }
__host__ __device__ inline unsigned words(const xmem::cache& c) { return xmem::page_bytes(c) / 8; }

__global__ void pattern(xmem::cache c, uint8_t* disk, uint64_t pages)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pages * words(c); i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        reinterpret_cast<uint64_t*>(disk)[i] = word(i / words(c), i % words(c));
}

// A working set that fits L1 is placed there directly (no controller needed, e.g. under ncu, which serializes kernels).
__global__ void preload(xmem::cache c, const uint8_t* disk, uint64_t ws)
{
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < ws; p += gridDim.x * blockDim.x / 32) {
        for (unsigned k = xmem::lane_id(); k < xmem::page_bytes(c) / 16; k += 32)
            reinterpret_cast<uint4*>(c.l1 + (p << c.shift))[k] = reinterpret_cast<const uint4*>(disk + (p << c.shift))[k];
        if (xmem::lane_id() == 0)
            c.where[p] = xmem::L1 | p, c.l1_owner[p] = p + 1;
    }
}

__global__ void warm(xmem::cache c, uint64_t ws, unsigned long long* wrong)
{
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < ws; p += gridDim.x * blockDim.x / 32)
        if (xmem::read<uint64_t>(c, p * words(c) + xmem::lane_id()) != word(p, xmem::lane_id()))
            atomicAdd(wrong, 1ull);
}

template <int MODE, bool ARRAY>
__global__ void work(xmem::array<uint64_t, xmem::cache> a, uint64_t ws, unsigned threads, unsigned reads, unsigned seed, unsigned long long* wrong)
{
    const xmem::cache& c = a.accessor().cache();
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads)
        return;
    uint64_t x = (MODE ? t : t / 32) * 0x9E3779B97F4A7C15ull + seed;  // MODE 0 same, 1 lane, 2 mix, 3 mixw
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const unsigned kind = x % 10;
        const uint64_t p = (x >> 8) % (MODE >= 2 && kind < 5 ? ws / 128 : MODE >= 2 && kind < 8 ? ws / 16 : ws);
        const unsigned w = MODE ? (x >> 40) % words(c) : xmem::lane_id();
        uint64_t v = word(p, w);
        const bool store = MODE == 3 && (x >> 50) % 5 == 0;
        if (ARRAY)
            xmem::access(a, p * words(c) + w, v, store);
        else
            xmem::access<uint64_t>(c, p * words(c) + w, v, store);  // one call for readers and writers
        if (!store && v != word(p, w))
            atomicAdd(wrong, 1ull);
    }
}

// Whole pages through cursor::page, every word checked (reads_per_s counts lanes x pages).
__global__ void work_page(xmem::cache c, uint64_t ws, unsigned threads, unsigned reads, unsigned seed, unsigned long long* wrong)
{
    if (blockIdx.x * blockDim.x + threadIdx.x >= threads)
        return;
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 0x9E3779B97F4A7C15ull + seed;
    xmem::cursor cur(c);
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const unsigned kind = x % 10;
        const uint64_t p = (x >> 8) % (kind < 5 ? ws / 128 : kind < 8 ? ws / 16 : ws);
        const ulonglong2* d = cur.page<ulonglong2>(p * words(c) / 2);
        for (unsigned w = xmem::lane_id(); w < words(c) / 2; w += 32) {
            const ulonglong2 v = d[w];
            if (v.x != word(p, 2 * w) || v.y != word(p, 2 * w + 1))
                atomicAdd(wrong, 1ull);
        }
    }
}

// The queue layer alone: each thread reads random pages into its own L1 slot (no cache), one command at a time.
__global__ void work_io(xmem::cache c, uint64_t ws, unsigned threads, unsigned reads, unsigned seed, unsigned long long* wrong)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x, slot = t % c.n1;
    if (t >= threads)
        return;
    uint64_t x = t * 0x9E3779B97F4A7C15ull + seed;
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t p = (x >> 8) % ws;
        xmem::io(c, xmem::rw::read, p, slot);
        const uint64_t* got = reinterpret_cast<const uint64_t*>(c.l1 + (static_cast<size_t>(slot) << c.shift));
        if (xmem::vload(got[1]) != word(p, 1) || xmem::vload(got[words(c) - 1]) != word(p, words(c) - 1))
            atomicAdd(wrong, 1ull);
    }
}

// work<MODE, ARRAY> for a mode and access path chosen at run time.
template <class... A> void launch_work(int mode, bool through_array, unsigned blocks, cudaStream_t s, A... args)
{
    using kernel = void (*)(A...);
    const kernel k[2][4] = {{work<0, false>, work<1, false>, work<2, false>, work<3, false>},
                                   {work<0, true>, work<1, true>, work<2, true>, work<3, true>}};
    k[through_array][mode]<<<blocks, 128, 0, s>>>(args...);
}

static int run(int argc, char** argv)
{
    xmem::require_eager_loading();  // kernels launch while the controller kernel runs
    const char* modes[] = {"same", "lane", "mix", "mixw", "io", "page"};
    int mode = -1;
    const size_t len = argc > 1 ? strlen(argv[1]) : 0;
    const bool through_array = len > 2 && !strcmp(argv[1] + len - 2, "-a");
    for (int m = 0; m < 6 && argc > 1; m++)
        if (!strncmp(argv[1], modes[m], through_array ? len - 2 : len + 1) && strlen(modes[m]) == (through_array ? len - 2 : len))
            mode = m;
    if (argc < 10 || mode < 0 || (through_array && mode > 3)) {
        fprintf(stderr, "usage: vm same|lane|mix|mixw|io|page[-a] L1 L2 WS THREADS READS QUEUES LAT_NS REPS [IOPS [MBPS [DRIVES]]]\n");
        return 2;
    }
    const bool io = mode == 4;
    const uint64_t iops = xmem::arg_u64(argc, argv, 10, 0), mbps = xmem::arg_u64(argc, argv, 11, 0);
    const auto n1 = xmem::arg_u32(argc, argv, 2, 0, 1),
               n2 = xmem::arg_u32(argc, argv, 3, 0, 0),
               nq = xmem::arg_u32(argc, argv, 7, 0, 1),
               reps = xmem::arg_u32(argc, argv, 9, 0, 1),
               nd = xmem::arg_u32(argc, argv, 12, 1, 1);
    const uint64_t ws = xmem::arg_u64(argc, argv, 4, 0, 1), lat = xmem::arg_u64(argc, argv, 8, 0);
    const auto threads = xmem::arg_u32(argc, argv, 5, 0, 1),
               reads = xmem::arg_u32(argc, argv, 6, 0, 0);
    emu_device d(n1, n2, nq, ws, xmem::page_shift(), false, nullptr, nullptr, nd);
    pattern<<<1024, 256>>>(d.c, d.disk, ws);
    unsigned long long* wrong;
    cudaMalloc(&wrong, 8), cudaMemset(wrong, 0, 8);
    cudaDeviceSynchronize();
    cudaStream_t s;  // not the legacy stream: device-wide syncs would wait for the controller kernel
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    const bool fits = ws <= n1 && !io;
    if (fits)
        preload<<<256, 128, 0, s>>>(d.c, d.disk, ws);
    else {
        d.start(lat, iops, mbps * 1000000);
        if (!io)
            warm<<<256, 128, 0, s>>>(d.c, ws, wrong);
    }
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0), cudaEventCreate(&t1);
    const unsigned block = xmem::env_u64("XMEM_IO_BLOCK", 128, 32, 1024) / 32 * 32;
    for (uint32_t rep = 0; rep < reps; rep++) {
        unsigned long long a[4], b[4], bad;
        cudaStreamSynchronize(s);
        xmem::counters(d.c, a);
        cudaEventRecord(t0, s);
        if (io)
            work_io<<<(threads + block - 1) / block, block, 0, s>>>(d.c, ws, threads, reads, rep + 1, wrong);
        else if (mode == 5)
            work_page<<<(threads + 127) / 128, 128, 0, s>>>(d.c, ws, threads, reads, rep + 1, wrong);
        else
            launch_work(mode, through_array, (threads + 127) / 128, s, xmem::make_array<uint64_t>(d.c, 0, ws * words(d.c)), ws, threads,
                        reads, rep + 1, wrong);
        cudaEventRecord(t1, s);
        if (cudaError_t e = cudaEventSynchronize(t1)) {
            fprintf(stderr, "kernel: %s\n", cudaGetErrorString(e));
            return 1;
        }
        float ms;
        unsigned err;
        cudaEventElapsedTime(&ms, t0, t1);
        xmem::counters(d.c, b);
        cudaMemcpy(&bad, wrong, 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(&err, d.c.error, 4, cudaMemcpyDeviceToHost);
        const auto e = d.totals();
        const double late = e[1] ? static_cast<double>(e[0]) / e[1] : 0;
        printf("%s,%u,%u,%llu,%u,%u,%u,%llu,%u,%.0f,%.0f,%llu,%llu,%llu,%llu,%llu,0x%x,%zu,%u,%.0f\n", argv[1], n1, n2,
               (unsigned long long) ws, threads, reads, nq, (unsigned long long) lat, rep, ms * 1e3,
               (double) threads * reads / ms * 1e3, b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3], bad, err,
               xmem::page_bytes(d.c), nd, late);
        fflush(stdout);
    }
    if (!fits)
        d.stop_controller();
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("vm", run, argc, argv); }
