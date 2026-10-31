// xmem::cache against the soft controller: a patterned file far larger than L1 + L2 is read at
// random with a hot, a warm and a cold part (so pages hit in VRAM, in host RAM and on the SSD),
// written (words, and whole pages through cursor::fill), read again (also in runs through xmem::cursor and whole
// pages through cursor::page, with and without prefetch), flushed, and checked in the file. Every read is checked on the GPU.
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

__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }
__host__ __device__ inline unsigned words(const xmem::cache& c) { return xmem::page_bytes(c) / 8; }
__host__ __device__ inline bool written(const xmem::cache& c, uint64_t p, unsigned w, unsigned writers)
{
    return p < writers && w == p % words(c);
}
__host__ __device__ inline uint64_t expect(const xmem::cache& c, uint64_t p, unsigned w, unsigned writers, bool after)
{
    const bool filled = p >= writers && p < 2 * writers;  // by fills
    return after && (written(c, p, w, writers) || filled) ? ~word(p, w) : word(p, w);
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

// Warps read whole random pages through cursor::page with their own 16-byte loads (the page must stay put while held);
// hint: prefetch each page first.
__global__ void whole(xmem::cache c, uint64_t pages, unsigned n, unsigned writers, bool hint, unsigned long long* wrong)
{
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 0x2545F4914F6CDD1Dull + 11;  // one per warp
    xmem::cursor cur(c);
    for (unsigned r = 0; r < n; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t p = (x >> 8) % (x % 4 ? c.n1 + c.n2 / 2 : pages);
        if (hint)
            xmem::prefetch<ulonglong2>(c, p * words(c) / 2);
        const ulonglong2* d = cur.page<ulonglong2>(p * words(c) / 2);
        for (unsigned w = xmem::lane_id(); w < words(c) / 2; w += 32) {
            const ulonglong2 v = d[w];
            if (v.x != expect(c, p, 2 * w, writers, true) || v.y != expect(c, p, 2 * w + 1, writers, true))
                atomicAdd(wrong, 1ull);
        }
    }
}

// Warps overwrite pages writers .. 2 * writers - 1 whole through cursor::fill (not read from the SSD first).
__global__ void fills(xmem::cache c, unsigned writers)
{
    const unsigned warps = gridDim.x * blockDim.x / 32;
    xmem::cursor cur(c);
    for (uint64_t p = writers + (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < 2 * writers; p += warps) {
        uint64_t* d = cur.fill<uint64_t>(p * words(c));
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            d[w] = ~word(p, w);
        __syncwarp();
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
    const size_t page_len = (size_t) 1 << xmem::page_shift();
    const uint32_t n1 = argc > 1 ? atoi(argv[1]) : 256, n2 = argc > 2 ? atoi(argv[2]) : 1024;
    const uint64_t pages = argc > 3 ? atoll(argv[3]) : 8192;
    const unsigned threads = argc > 4 ? atoi(argv[4]) : 4096, nreads = argc > 5 ? atoi(argv[5]) : 64,
                   writers = std::min<uint64_t>(pages / 2, 2 * (n1 + n2));  // fills take the next as many
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/xmem-cache-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> page(page_len / 8);
    for (uint64_t p = 0; p < pages; p++) {
        for (unsigned w = 0; w < page.size(); w++)
            page[w] = word(p, w);
        CK(pwrite(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
    }

    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    soft_device d(fd, page_len, n1, n2, pages);
    const xmem::cache& c = d.get();
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, 16) == cudaSuccess);
    wrong[0] = wrong[1] = 0;

    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    reads<<<threads / 128, 128, 0, s>>>(c, pages, nreads, writers, false, wrong);
    writes<<<(writers + 127) / 128, 128, 0, s>>>(c, writers);
    fills<<<threads / 128, 128, 0, s>>>(c, writers);
    reads<<<threads / 128, 128, 0, s>>>(c, pages, nreads, writers, true, wrong + 1);
    mixed<<<threads / 128, 128, 0, s>>>(c, pages, nreads, writers, wrong + 1);
    runs<<<threads / 128, 128, 0, s>>>(c, pages, nreads / 8, writers, wrong + 1);
    whole<<<threads / 128, 128, 0, s>>>(c, pages, nreads / 8, writers, false, wrong + 1);
    whole<<<threads / 128, 128, 0, s>>>(c, pages, nreads / 8, writers, true, wrong + 1);
    xmem::flush(c, s);
    CK(cudaStreamSynchronize(s) == cudaSuccess);
    unsigned long long n[4];
    unsigned err;
    CK(xmem::counters(c, n) == cudaSuccess);
    CK(cudaMemcpy(&err, c.error, sizeof(err), cudaMemcpyDeviceToHost) == cudaSuccess);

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
