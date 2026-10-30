// xmem without an SSD: the GPU plays the controller (bench/emu.cuh), so this measures the GPU side of the
// three tiers. A warm-up reads every page of the working set once (a set that fits L1 is preloaded and
// no controller runs); then THREADS threads each make READS
// random 8-byte reads, checked against the disk pattern. The working set picks the tier: <= L1 slots
// hits VRAM, <= L1 + L2 hits host RAM, larger reaches the emulated SSD.
//   vm same|lane|mix|mixw|io L1 L2 WS THREADS READS QUEUES LAT_NS REPS [IOPS]
//     same: a warp reads one page (lane = word); lane: every lane reads its own random page;
//     mix: every lane its own page, 50% from the first WS/128 pages, 30% from the first WS/16, 20% uniform;
//     mixw: mix with every 5th access a write (of the value already there, so reads stay checkable);
//     io: no cache, each thread reads pages into its own slot through the queues (needs THREADS <= L1)
//     IOPS: ceiling of the emulated SSD (0: none)
// One CSV row per repetition:
//   pattern,l1,l2,ws,threads,reads,queues,lat_ns,rep,us,reads_per_s,l1_hits,l2_hits,ssd_reads,ssd_writes,wrong,error
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "emu.cuh"

constexpr unsigned WORDS = xmem::PAGE / 8;
__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }

__global__ void pattern(uint8_t* disk, uint64_t pages)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pages * WORDS; i += gridDim.x * blockDim.x)
        ((uint64_t*) disk)[i] = word(i / WORDS, i % WORDS);
}

// A working set that fits L1 is placed there directly (no controller needed, e.g. under ncu, which serializes kernels).
__global__ void preload(xmem::cache c, const uint8_t* disk, uint64_t ws)
{
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < ws; p += gridDim.x * blockDim.x / 32) {
        for (unsigned k = xmem::lane_id(); k < xmem::PAGE / 16; k += 32)
            ((uint4*) (c.l1 + p * xmem::PAGE))[k] = ((const uint4*) (disk + p * xmem::PAGE))[k];
        if (xmem::lane_id() == 0)
            c.where[p] = xmem::L1 | p, c.l1_state[p] = (p + 1) << 32;
    }
}

__global__ void warm(xmem::cache c, uint64_t ws, unsigned long long* wrong)
{
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < ws; p += gridDim.x * blockDim.x / 32)
        if (xmem::read<uint64_t>(c, p * WORDS + xmem::lane_id()) != word(p, xmem::lane_id()))
            atomicAdd(wrong, 1ull);
}

template <int MODE> __global__ void work(xmem::cache c, uint64_t ws, unsigned threads, unsigned reads, unsigned seed, unsigned long long* wrong)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads)
        return;
    uint64_t x = (MODE ? t : t / 32) * 0x9E3779B97F4A7C15ull + seed;  // MODE 0 same, 1 lane, 2 mix, 3 mixw
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const unsigned kind = x % 10;
        const uint64_t p = (x >> 8) % (MODE >= 2 && kind < 5 ? ws / 128 : MODE >= 2 && kind < 8 ? ws / 16 : ws);
        const unsigned w = MODE ? (x >> 40) % WORDS : xmem::lane_id();
        uint64_t v = word(p, w);
        const bool store = MODE == 3 && (x >> 50) % 5 == 0;
        xmem::access<uint64_t>(c, p * WORDS + w, v, store);  // one call for readers and writers
        if (!store && v != word(p, w))
            atomicAdd(wrong, 1ull);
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
        xmem::io(c, xmem::NVME_READ, p, c.l1_bus[slot]);
        if (xmem::vload(((const uint64_t*) (c.l1 + (size_t) slot * xmem::PAGE))[1]) != word(p, 1))
            atomicAdd(wrong, 1ull);
    }
}

int main(int argc, char** argv)
{
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // kernels launch while the controller kernel runs
    const char* modes[] = {"same", "lane", "mix", "mixw", "io"};
    int mode = -1;
    for (int m = 0; m < 5 && argc > 1; m++)
        if (!strcmp(argv[1], modes[m]))
            mode = m;
    if (argc < 10 || mode < 0) {
        fprintf(stderr, "usage: vm same|lane|mix|mixw|io L1 L2 WS THREADS READS QUEUES LAT_NS REPS [IOPS]\n");
        return 2;
    }
    const bool io = mode == 4;
    const uint64_t iops = argc > 10 ? atoll(argv[10]) : 0;
    const uint32_t n1 = atoi(argv[2]), n2 = atoi(argv[3]), nq = atoi(argv[7]), reps = atoi(argv[9]);
    const uint64_t ws = atoll(argv[4]), lat = atoll(argv[8]);
    const unsigned threads = atoi(argv[5]), reads = atoi(argv[6]);
    try {
        emu_device d(n1, n2, nq, ws);
        pattern<<<1024, 256>>>(d.disk, ws);
        unsigned long long* wrong;
        cudaMalloc(&wrong, 8), cudaMemset(wrong, 0, 8);
        cudaDeviceSynchronize();
        cudaStream_t s;  // not the legacy stream: device-wide syncs would wait for the controller kernel
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        const bool fits = ws <= n1 && !io;
        if (fits)
            preload<<<256, 128, 0, s>>>(d.c, d.disk, ws);
        else {
            d.start(lat, iops);
            if (!io)
                warm<<<256, 128, 0, s>>>(d.c, ws, wrong);
        }
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0), cudaEventCreate(&t1);
        for (uint32_t rep = 0; rep < reps; rep++) {
            unsigned long long a[4], b[4], bad;
            cudaStreamSynchronize(s);
            xmem::counters(d.c, a);
            cudaEventRecord(t0, s);
            if (io)
                work_io<<<(threads + 127) / 128, 128, 0, s>>>(d.c, ws, threads, reads, rep + 1, wrong);
            else if (mode == 1)
                work<1><<<(threads + 127) / 128, 128, 0, s>>>(d.c, ws, threads, reads, rep + 1, wrong);
            else if (mode == 2)
                work<2><<<(threads + 127) / 128, 128, 0, s>>>(d.c, ws, threads, reads, rep + 1, wrong);
            else if (mode == 3)
                work<3><<<(threads + 127) / 128, 128, 0, s>>>(d.c, ws, threads, reads, rep + 1, wrong);
            else
                work<0><<<(threads + 127) / 128, 128, 0, s>>>(d.c, ws, threads, reads, rep + 1, wrong);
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
            printf("%s,%u,%u,%llu,%u,%u,%u,%llu,%u,%.0f,%.0f,%llu,%llu,%llu,%llu,%llu,0x%x\n", argv[1], n1, n2,
                   (unsigned long long) ws, threads, reads, nq, (unsigned long long) lat, rep, ms * 1e3,
                   (double) threads * reads / ms * 1e3, b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3], bad, err);
            fflush(stdout);
        }
        if (!fits)
            d.stop_controller();
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
