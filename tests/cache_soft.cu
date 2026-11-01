// xmem::cache against the soft controller: a patterned file far larger than L1 + L2 is read at
// random with a hot, a warm and a cold part (so pages hit in VRAM, in host RAM and on the SSD),
// written (words, and whole pages through cursor::fill), read again (also in runs through xmem::cursor and whole
// pages through cursor::page), flushed, and checked in the file. Every read is checked on the GPU. Then a warm start
// (xmem::adopt_l2) on a file of its own: pages written straight into L2 are read with no SSD read; flushed, dirty ones
// reach the file and clean ones are not written. Then I/O errors, on a file of their own (see faults).
// Usage: cache_soft [L1_SLOTS=256 L2_SLOTS=1024 PAGES=8192 THREADS=4096 READS=64]  (L2_SLOTS=0: no host tier)
// Page size: XMEM_PAGE (pages over 8 KiB go through PRP lists).
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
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

// Warps read whole random pages with their own 16-byte loads (the page must stay put while held): through
// cursor::try_page when the page is in L1, else (try_page holding nothing) through cursor::page.
__global__ void whole(xmem::cache c, uint64_t pages, unsigned n, unsigned writers, unsigned long long* wrong)
{
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 0x2545F4914F6CDD1Dull + 11;  // one per warp
    xmem::cursor cur(c);
    for (unsigned r = 0; r < n; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t p = (x >> 8) % (x % 4 ? c.n1 + c.n2 / 2 : pages);
        const ulonglong2* d = cur.try_page<ulonglong2>(p * words(c) / 2);
        if (!d)
            d = cur.page<ulonglong2>(p * words(c) / 2);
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

// Pages [first, first + n) through the cache: every word set to ~word (flipped) or checked against ~word or word.
__global__ void flip(xmem::cache c, uint64_t first, uint64_t n)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n * words(c); i += gridDim.x * blockDim.x) {
        const uint64_t p = first + i / words(c);
        xmem::write<uint64_t>(c, p * words(c) + i % words(c), ~word(p, i % words(c)));
    }
}
__global__ void check(xmem::cache c, uint64_t first, uint64_t n, bool flipped, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n * words(c); i += gridDim.x * blockDim.x) {
        const uint64_t p = first + i / words(c), w = word(p, i % words(c));
        if (xmem::read<uint64_t>(c, p * words(c) + i % words(c)) != (flipped ? ~w : w))
            atomicAdd(wrong, 1);
    }
}

// Every word of pages 0 .. m-1, which L2 slots 0 .. m-1 hold from the start: ~word if dirty, else the file's word.
__global__ void adopted(xmem::cache c, uint32_t m, bool dirty, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (uint64_t) m * words(c); i += gridDim.x * blockDim.x)
        if (xmem::read<uint64_t>(c, i) != (dirty ? ~word(i / words(c), i % words(c)) : word(i / words(c), i % words(c))))
            atomicAdd(wrong, 1);
}

// Warm start over a file of 4 * n2 pages, dirty then clean: true if every read was right, no SSD read served pages the
// cache held, the dirty pages reached the file and the clean ones were not written.
bool warm_start(size_t page_len, uint32_t n1, uint32_t n2)
{
    const uint64_t pages = 4ull * n2;
    const uint32_t m = n2 / 2;
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/xmem-warm-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> page(page_len / 8), slot_page(m);
    for (uint32_t j = 0; j < m; j++)
        slot_page[j] = j;
    bool ok = true;
    for (bool dirty : {true, false}) {
        for (uint64_t p = 0; p < pages; p++) {  // the file as made, before each pass
            for (unsigned w = 0; w < page.size(); w++)
                page[w] = word(p, w);
            CK(pwrite(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
        }
        soft_device d(fd, page_len, n1, n2, pages);
        const xmem::cache& c = d.get();
        for (uint32_t j = 0; j < m; j++)  // L2 is mapped host memory: the host writes it directly (UVA)
            for (unsigned w = 0; w < words(c); w++)
                ((uint64_t*) c.l2)[(uint64_t) j * words(c) + w] = dirty ? ~word(j, w) : word(j, w);
        CK(xmem::adopt_l2(c, slot_page.data(), m, dirty) == cudaSuccess);
        unsigned long long* wrong;
        CK(cudaMallocManaged(&wrong, 8) == cudaSuccess);
        *wrong = 0;
        adopted<<<64, 256>>>(c, m, dirty, wrong);
        xmem::flush(c, 0);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        unsigned long long n[4];
        CK(xmem::counters(c, n) == cudaSuccess);
        size_t file_wrong = 0;
        for (uint32_t p = 0; p < m; p++) {
            CK(pread(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
            for (unsigned w = 0; w < words(c); w++)
                file_wrong += page[w] != (dirty ? ~word(p, w) : word(p, w));
        }
        printf("warm start (%s): %u pages adopted, wrong reads %llu, SSD reads %llu, SSD writes %llu, wrong words %zu\n",
               dirty ? "dirty" : "clean", m, *wrong, n[2], n[3], file_wrong);
        ok = ok && !*wrong && !n[2] && n[3] == (dirty ? m : 0) && !file_wrong;
        cudaFree(wrong);
    }
    close(fd);
    return ok;
}

// Words of pages [first, first + n) in the file that are not ~word (flipped) or word.
size_t wrong_in_file(int fd, size_t page_len, uint64_t first, uint64_t n, bool flipped)
{
    std::vector<uint64_t> page(page_len / 8);
    size_t bad = 0;
    for (uint64_t p = first; p < first + n; p++) {
        CK(pread(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
        for (unsigned w = 0; w < page.size(); w++)
            bad += page[w] != (flipped ? ~word(p, w) : word(p, w));
    }
    return bad;
}

// I/O errors from the soft controller, with L1 64 and L2 256 slots over a file of 4096 pages: (1) a flush whose writes
// fail reports the error and keeps the pages dirty in the cache (still read right), so a flush after the faults stop
// writes them; (2) a page whose read failed is dropped when it leaves L1, not moved to L2 (where it would be served
// later), so once reads work again it reads right; (3) a controller that stops answering times the warps out (TIMEOUT) instead of hanging them, and I/O on the
// queues after that fails at once. True if all hold.
bool faults(size_t page_len)
{
    const uint64_t pages = 4096;
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/xmem-faults-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> page(page_len / 8);
    for (uint64_t p = 0; p < pages; p++) {
        for (unsigned w = 0; w < page.size(); w++)
            page[w] = word(p, w);
        CK(pwrite(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
    }
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, 16) == cudaSuccess);
    auto seconds = [](auto t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    bool ok = true;
    {
        soft_device d(fd, page_len, 64, 256, pages);
        const xmem::cache& c = d.get();
        flip<<<64, 256>>>(c, 0, 200);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        d.controller().fail_writes = true;
        xmem::flush(c, 0);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const unsigned e = xmem::error(c);
        wrong[0] = 0;
        check<<<64, 256>>>(c, 0, 200, true, wrong);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const size_t written = wrong_in_file(fd, page_len, 0, 200, false);  // words that changed while writes failed
        d.controller().fail_writes = false;
        xmem::flush(c, 0);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const size_t left = wrong_in_file(fd, page_len, 0, 200, true);
        printf("faults, writes: error 0x%x, wrong reads after the failed flush %llu, words written by it %zu, "
               "words not written by the next flush %zu\n", e, wrong[0], written, left);
        ok = ok && e == 0x4 && !wrong[0] && !written && !left;
    }
    {
        soft_device d(fd, page_len, 64, 256, pages);
        const xmem::cache& c = d.get();
        d.controller().fail_reads = true;
        check<<<64, 256>>>(c, 1000, 32, false, wrong + 1);  // what it reads is not checked
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const unsigned e = xmem::error(c);
        d.controller().fail_reads = false;
        wrong[0] = 0;
        check<<<64, 256>>>(c, 2000, 128, false, wrong);  // more pages than L1, fewer than L2: the failed ones leave L1
        check<<<64, 256>>>(c, 1000, 32, false, wrong);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        printf("faults, reads: error 0x%x, wrong reads once they work again %llu\n", e, wrong[0]);
        ok = ok && e == 0x4 && !wrong[0];
    }
    {
        soft_device d(fd, page_len, 256, 256, pages);
        const xmem::cache& c = d.get();
        d.controller().stalled = true;  // and left so: the commands it took are never answered
        auto t0 = std::chrono::steady_clock::now();
        check<<<64, 256>>>(c, 3000, 64, false, wrong + 1);  // 512 warps: every queue times out
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const double first = seconds(t0);
        const unsigned e = xmem::error(c);
        t0 = std::chrono::steady_clock::now();
        check<<<64, 256>>>(c, 3100, 64, false, wrong + 1);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const double next = seconds(t0);
        printf("faults, no answer: error 0x%x after %.1f s, the next reads returned in %.2f s\n", e, first, next);
        ok = ok && e == xmem::TIMEOUT && first >= xmem::TIMEOUT_NS * 1e-9 && next < 1;
    }
    cudaFree(wrong);
    close(fd);
    return ok;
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
    whole<<<threads / 128, 128, 0, s>>>(c, pages, nreads / 8, writers, wrong + 1);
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
    const bool ok = !wrong[0] && !wrong[1] && !file_wrong && !err && n[0] && (n[1] || !c.n2) && n[2] && n[3] &&
                    (!n2 || warm_start(page_len, n1, n2)) && faults(page_len);
    printf("%s\n", ok ? "CACHE OK" : "CACHE FAILED");
    return !ok;
}
