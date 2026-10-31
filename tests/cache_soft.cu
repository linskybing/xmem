// xmem::cache against the soft controller: a patterned file far larger than L1 + L2 is read at
// random with a hot, a warm and a cold part (so pages hit in VRAM, in host RAM and on the SSD),
// written, read again (also in runs through xmem::cursor), flushed, and checked in the file. Every read is
// checked on the GPU.
// Usage: cache_soft [L1_SLOTS=256 L2_SLOTS=1024 PAGES=8192 THREADS=4096 READS=64]  (L2_SLOTS=0: no host tier)
// Page size: XMEM_PAGE (pages over 8 KiB go through PRP lists).
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "softnvme.h"
#include "xmem/cache.cuh"

#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

// Made-up bus addresses of L1, L2 and the PRP lists.
constexpr uint64_t BUS1 = 0x7e0000000000ull, BUS2 = 0x7f0000000000ull, BUS3 = 0x7d0000000000ull;
__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }
__host__ __device__ inline unsigned words(const xmem::cache& c) { return xmem::page_bytes(c) / 8; }
__host__ __device__ inline bool written(const xmem::cache& c, uint64_t p, unsigned w, unsigned writers)
{
    return p < writers && w == p % words(c);
}
__host__ __device__ inline uint64_t expect(const xmem::cache& c, uint64_t p, unsigned w, unsigned writers, bool after)
{
    return after && written(c, p, w, writers) ? ~word(p, w) : word(p, w);
}

__global__ void reads(xmem::cache c, uint64_t pages, unsigned reads, unsigned writers, bool after, unsigned long long* wrong)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t x = t * 0x9E3779B97F4A7C15ull + after + 1;
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const unsigned kind = x % 10;  // 50% hot (fits L1), 30% warm (fits L2), 20% anywhere
        const uint64_t p = (x >> 8) % (kind < 5 ? c.n1 / 2 : kind < 8 ? c.n1 + c.n2 / 2 : pages);
        const unsigned w = after && r % 4 == 0 && p < writers ? p % words(c) : (x >> 40) % words(c);
        if (xmem::read<uint64_t>(c, p * words(c) + w) != expect(c, p, w, writers, after))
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
        const unsigned w = (x >> 40) % words(c);
        uint64_t v = expect(c, p, w, writers, true);
        const bool store = (x >> 50) % 3 == 0;
        xmem::access<uint64_t>(c, p * words(c) + w, v, store);
        if (!store && v != expect(c, p, w, writers, true))
            atomicAdd(wrong, 1ull);
    }
}

// Warps read runs of three pages of consecutive words through a cursor, which holds each page (in L1, or in place
// in L2) while its lanes move along it and across page boundaries.
__global__ void runs(xmem::cache c, uint64_t pages, unsigned n, unsigned writers, unsigned long long* wrong)
{
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 0x9E3779B97F4A7C15ull + 7;  // one per warp
    xmem::cursor cur(c);
    for (unsigned r = 0; r < n; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t first = (x >> 8) % (x % 4 ? c.n1 + c.n2 / 2 : pages) * words(c);
        for (uint64_t k = first + xmem::lane_id(); k < first + 3 * words(c) && k < pages * words(c); k += 32)
            if (cur.read<uint64_t>(k) != expect(c, k / words(c), k % words(c), writers, true))
                atomicAdd(wrong, 1ull);
    }
}

__global__ void writes(xmem::cache c, unsigned writers)
{
    const unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < writers)
        xmem::write<uint64_t>(c, (uint64_t) p * words(c) + p % words(c), ~word(p, p % words(c)));
}

int main(int argc, char** argv)
{
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // see softnvme.h
    xmem::cache c{};
    c.shift = xmem::page_shift();
    const size_t page_len = xmem::page_bytes(c), per = page_len / xmem::MPS;
    c.n1 = argc > 1 ? atoi(argv[1]) : 256;
    c.n2 = argc > 2 ? atoi(argv[2]) : 1024;
    const uint64_t pages = argc > 3 ? atoll(argv[3]) : 8192;
    const unsigned threads = argc > 4 ? atoi(argv[4]) : 4096, nreads = argc > 5 ? atoi(argv[5]) : 64,
                   writers = std::min<uint64_t>(pages, 2 * (c.n1 + c.n2));
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/xmem-cache-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> page(words(c));
    for (uint64_t p = 0; p < pages; p++) {
        for (unsigned w = 0; w < words(c); w++)
            page[w] = word(p, w);
        CK(pwrite(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
    }

    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    CK(cudaMalloc(&c.l1, c.n1 * page_len) == cudaSuccess);
    CK(cudaHostAlloc(&c.l2, std::max(c.n2, 1u) * page_len, cudaHostAllocMapped) == cudaSuccess);
    std::vector<uint64_t> piece((c.n1 + c.n2) * per), lists(xmem::prp_list_bytes(c) / 8), lists_bus(lists.size() * 8 / xmem::MPS);
    for (size_t k = 0; k < c.n1 * per; k++)
        piece[k] = BUS1 + k * xmem::MPS;
    for (size_t k = 0; k < c.n2 * per; k++)
        piece[c.n1 * per + k] = BUS2 + k * xmem::MPS;
    for (size_t k = 0; k < lists_bus.size(); k++)
        lists_bus[k] = BUS3 + k * xmem::MPS;
    CK(xmem::set_slots(c, piece, lists.data(), lists_bus.data()) == cudaSuccess);
    c.lba0 = 0, c.lbas = 1, c.nsid = 1, c.nq = 4;
    std::unique_ptr<soft_nvme> ctrl;
    c.q = soft_queues(c.nq, fd, page_len,
                      {{BUS1, c.n1 * page_len, nullptr, (CUdeviceptr) c.l1},
                       {BUS2, c.n2 * page_len, c.l2, 0},
                       {BUS3, lists.size() * 8, (uint8_t*) lists.data(), 0}}, ctrl);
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
    runs<<<threads / 128, 128, 0, s>>>(c, pages, nreads / 8, writers, wrong + 1);
    xmem::flush(c, s);
    CK(cudaStreamSynchronize(s) == cudaSuccess);
    unsigned long long n[4];
    unsigned err;
    CK(xmem::counters(c, n) == cudaSuccess);
    CK(cudaMemcpy(&err, c.error, sizeof(err), cudaMemcpyDeviceToHost) == cudaSuccess);
    ctrl.reset();

    size_t file_wrong = 0;
    for (uint64_t p = 0; p < pages; p++) {
        CK(pread(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
        for (unsigned w = 0; w < words(c); w++)
            file_wrong += page[w] != expect(c, p, w, writers, true);
    }
    printf("L1 %u + L2 %u slots over %llu pages: L1 hits %llu, L2 hits %llu, SSD reads %llu, SSD writes %llu\n", c.n1,
           c.n2, (unsigned long long) pages, n[0], n[1], n[2], n[3]);
    printf("wrong reads before/after writes %llu/%llu, wrong words in the file %zu, NVMe error 0x%x\n", wrong[0],
           wrong[1], file_wrong, err);
    const bool ok = !wrong[0] && !wrong[1] && !file_wrong && !err && n[0] && (n[1] || !c.n2) && n[2] && n[3];
    printf("%s\n", ok ? "CACHE OK" : "CACHE FAILED");
    return !ok;
}
