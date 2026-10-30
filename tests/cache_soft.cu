// xmem::cache against the soft controller: a patterned file far larger than L1 + L2 is read at
// random with a hot, a warm and a cold part (so pages hit in VRAM, in host RAM and on the SSD),
// written, read again, flushed, and checked in the file. Every read is checked on the GPU.
// Usage: cache_soft [L1_SLOTS=256 L2_SLOTS=1024 PAGES=8192 THREADS=4096 READS=64]  (L2_SLOTS=0: no host tier)
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "softnvme.h"
#include "xmem/cache.cuh"

#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

constexpr unsigned WORDS = xmem::PAGE / 8;
constexpr uint64_t BUS1 = 0x7e0000000000ull, BUS2 = 0x7f0000000000ull;  // made-up bus addresses of L1 and L2
__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }
__host__ __device__ inline bool written(uint64_t p, unsigned w, unsigned writers) { return p < writers && w == p % WORDS; }
__host__ __device__ inline uint64_t expect(uint64_t p, unsigned w, unsigned writers, bool after)
{
    return after && written(p, w, writers) ? ~word(p, w) : word(p, w);
}

__global__ void reads(xmem::cache c, uint64_t pages, unsigned reads, unsigned writers, bool after, unsigned long long* wrong)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t x = t * 0x9E3779B97F4A7C15ull + after + 1;
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const unsigned kind = x % 10;  // 50% hot (fits L1), 30% warm (fits L2), 20% anywhere
        const uint64_t p = (x >> 8) % (kind < 5 ? c.n1 / 2 : kind < 8 ? c.n1 + c.n2 / 2 : pages);
        const unsigned w = after && r % 4 == 0 && p < writers ? p % WORDS : (x >> 40) % WORDS;
        if (xmem::read<uint64_t>(c, p * WORDS + w) != expect(p, w, writers, after))
            atomicAdd(wrong, 1ull);
    }
}

// Every lane reads or writes (the value already there) a random page, in one call: writes keep pages dirty and
// moving while reads check that no lane ever sees another page's data.
__global__ void mixed(xmem::cache c, uint64_t pages, unsigned reads, unsigned writers, unsigned long long* wrong)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t x = t * 0x2545F4914F6CDD1Dull + 3;
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t p = (x >> 8) % (x % 4 ? c.n1 + c.n2 / 2 : pages);
        const unsigned w = (x >> 40) % WORDS;
        uint64_t v = expect(p, w, writers, true);
        const bool store = (x >> 50) % 3 == 0;
        xmem::access<uint64_t>(c, p * WORDS + w, v, store);
        if (!store && v != expect(p, w, writers, true))
            atomicAdd(wrong, 1ull);
    }
}

__global__ void writes(xmem::cache c, unsigned writers)
{
    const unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < writers)
        xmem::write<uint64_t>(c, (uint64_t) p * WORDS + p % WORDS, ~word(p, p % WORDS));
}

int main(int argc, char** argv)
{
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // see softnvme.h
    xmem::cache c{};
    c.n1 = argc > 1 ? atoi(argv[1]) : 256;
    c.n2 = argc > 2 ? atoi(argv[2]) : 1024;
    const uint64_t pages = argc > 3 ? atoll(argv[3]) : 8192;
    const unsigned threads = argc > 4 ? atoi(argv[4]) : 4096, nreads = argc > 5 ? atoi(argv[5]) : 64,
                   writers = std::min<uint64_t>(pages, 2 * (c.n1 + c.n2));
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/xmem-cache-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> page(WORDS);
    for (uint64_t p = 0; p < pages; p++) {
        for (unsigned w = 0; w < WORDS; w++)
            page[w] = word(p, w);
        CK(pwrite(fd, page.data(), xmem::PAGE, p * xmem::PAGE) == xmem::PAGE);
    }

    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    uint64_t *bus1, *bus2;
    CK(cudaMalloc(&c.l1, (size_t) c.n1 * xmem::PAGE) == cudaSuccess);
    CK(cudaHostAlloc(&c.l2, (size_t) std::max(c.n2, 1u) * xmem::PAGE, cudaHostAllocMapped) == cudaSuccess);
    CK(cudaMallocManaged(&bus1, c.n1 * 8) == cudaSuccess && cudaMallocManaged(&bus2, std::max(c.n2, 1u) * 8) == cudaSuccess);
    for (unsigned i = 0; i < c.n1; i++)
        bus1[i] = BUS1 + (uint64_t) i * xmem::PAGE;
    for (unsigned j = 0; j < c.n2; j++)
        bus2[j] = BUS2 + (uint64_t) j * xmem::PAGE;
    c.l1_bus = bus1, c.l2_bus = bus2;
    c.lba0 = 0, c.lbas = 1, c.nsid = 1, c.nq = 4;
    std::unique_ptr<soft_nvme> ctrl;
    c.q = soft_queues(c.nq, fd, xmem::PAGE,
                      {{BUS1, (uint64_t) c.n1 * xmem::PAGE, nullptr, (CUdeviceptr) c.l1},
                       {BUS2, (uint64_t) c.n2 * xmem::PAGE, c.l2, 0}}, ctrl);
    uint8_t* l2_dev;
    CK(cudaHostGetDevicePointer(&l2_dev, c.l2, 0) == cudaSuccess);
    c.l2 = l2_dev;
    CK(c.q && xmem::alloc_state(c, pages) == cudaSuccess);
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, 16) == cudaSuccess);
    wrong[0] = wrong[1] = 0;

    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    reads<<<threads / 128, 128, 0, s>>>(c, pages, nreads, writers, false, wrong);
    writes<<<(writers + 127) / 128, 128, 0, s>>>(c, writers);
    reads<<<threads / 128, 128, 0, s>>>(c, pages, nreads, writers, true, wrong + 1);
    mixed<<<threads / 128, 128, 0, s>>>(c, pages, nreads, writers, wrong + 1);
    xmem::flush(c, s);
    CK(cudaStreamSynchronize(s) == cudaSuccess);
    unsigned long long n[4];
    unsigned err;
    CK(xmem::counters(c, n) == cudaSuccess);
    CK(cudaMemcpy(&err, c.error, sizeof(err), cudaMemcpyDeviceToHost) == cudaSuccess);
    ctrl.reset();

    size_t file_wrong = 0;
    for (uint64_t p = 0; p < pages; p++) {
        CK(pread(fd, page.data(), xmem::PAGE, p * xmem::PAGE) == xmem::PAGE);
        for (unsigned w = 0; w < WORDS; w++)
            file_wrong += page[w] != expect(p, w, writers, true);
    }
    printf("L1 %u + L2 %u slots over %llu pages: L1 hits %llu, L2 hits %llu, SSD reads %llu, SSD writes %llu\n", c.n1,
           c.n2, (unsigned long long) pages, n[0], n[1], n[2], n[3]);
    printf("wrong reads before/after writes %llu/%llu, wrong words in the file %zu, NVMe error 0x%x\n", wrong[0],
           wrong[1], file_wrong, err);
    const bool ok = !wrong[0] && !wrong[1] && !file_wrong && !err && n[0] && (n[1] || !c.n2) && n[2] && n[3];
    printf("%s\n", ok ? "CACHE OK" : "CACHE FAILED");
    return !ok;
}
