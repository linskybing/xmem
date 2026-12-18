// test_cache against the soft controller: a patterned file far larger than L1 + L2 is read at
// random with a hot, a warm and a cold part (so pages hit in VRAM, in host RAM and on the SSD),
// written (words, and whole pages through cursor::fill), read again (also in runs through xmem::cursor and whole
// pages through cursor::page), flushed, and checked in the file. Every read is checked on the GPU. Then a warm start
// (xmem::adopt_l2) on a file of its own: pages written straight into L2 are read with no SSD read; flushed, dirty ones
// reach the file and clean ones are not written. Then three files as three drives (see striped), read-ahead (see
// read_ahead), groups of one warp in the cache together (see parted), and I/O errors and controller faults, on a file
// of their own (see faults).
// Usage: cache_soft [L1_SLOTS=256 L2_SLOTS=1024 PAGES=8192 THREADS=4096 READS=64]  (L2_SLOTS=0: no host tier)
// Page size: XMEM_PAGE (pages over 8 KiB go through PRP lists).
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <thread>
#include <type_traits>
#include <cstdlib>
#include <string>

#define XMEM_TIMEOUT_NS 5'000'000'000ull  // faults() times commands out several times; 1 s made a 64 KiB run time out
#include "../check.h"
#include "../softnvme.h"
#include "xmem/main.h"

#ifndef CACHE_SOFT_POLICY  // cache_plain.cu names another
#define CACHE_SOFT_POLICY xmem::clock_policy
#endif
using test_cache = xmem::basic_cache<CACHE_SOFT_POLICY, xmem::nvme_backend>;

static uint32_t shift_of(size_t page_len) { return static_cast<uint32_t>(__builtin_ctzll(page_len)); }


__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }
__host__ __device__ inline unsigned words(const test_cache& c) { return xmem::page_bytes(c) / 8; }
__host__ __device__ inline bool written(const test_cache& c, uint64_t p, unsigned w, unsigned writers)
{
    return p < writers && w == p % words(c);
}
__host__ __device__ inline uint64_t expect(const test_cache& c, uint64_t p, unsigned w, unsigned writers, bool after)
{
    const bool filled = p >= writers && p < 2ull * writers;  // by fills
    return after && (written(c, p, w, writers) || filled) ? ~word(p, w) : word(p, w);
}

__global__ void reads(test_cache c, uint64_t pages, unsigned reads, unsigned writers, bool after, unsigned long long* wrong)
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
__global__ void mixed(test_cache c, uint64_t pages, unsigned reads, unsigned writers, unsigned long long* wrong)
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
__global__ void runs(test_cache c, uint64_t pages, unsigned n, unsigned writers, unsigned long long* wrong)
{
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 0x9E3779B97F4A7C15ull + 7;  // one per warp
    xmem::cursor cur(c);
    for (unsigned r = 0; r < n; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t first = (x >> 8) % (x % 4 ? c.n1 + c.n2 / 2 : pages) * words(c);
        for (uint64_t k = first + xmem::lane_id(); k < first + 3ull * words(c) && k < pages * words(c); k += 32)
            if (cur.read<uint64_t>(k) != expect(c, k / words(c), k % words(c), writers, true))
                atomicAdd(wrong, 1ull);
    }
}

// As a graph traversal reads adjacency lists: each warp walks n runs of words, of lengths and from starts that vary,
// its lanes reading consecutive words through a cursor. At a page boundary and at the end of a run the lanes part, and
// each group then calls the cache with its own lanes while the others do the same. store: every fourth run is written
// instead (the word already there, no cursor), so pages that move between L1, L2 and the SSD turn dirty; a copy made
// with another group's slot numbers would put wrong words in the file. With the write branch compiled in, lanes of one
// call left an eviction out of step (each read the slot's state itself; see evict_l1): run read-only, it hung.
__global__ void walks(test_cache c, uint64_t pages, unsigned n, unsigned long long* wrong, bool store = false)
{
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 0x9E3779B97F4A7C15ull + 7;  // one per warp
    for (unsigned r = 0; r < n; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t first = (x >> 8) % (pages * words(c)),
                       end = min(first + 1 + (x >> 44) % words(c), pages * words(c));
        xmem::cursor cur(c);
        for (uint64_t k = first + xmem::lane_id(); k < end; k += 32)
            if (store && r % 4 == 0)
                xmem::write<uint64_t>(c, k, word(k / words(c), k % words(c)));
            else if (cur.read<uint64_t>(k) != word(k / words(c), k % words(c)))
                atomicAdd(wrong, 1ull);
    }
}

// Warps read whole random pages with their own 16-byte loads (the page must stay put while held): through
// cursor::try_page when the page is in L1, else (try_page holding nothing) through cursor::page.
__global__ void whole(test_cache c, uint64_t pages, unsigned n, unsigned writers, unsigned long long* wrong)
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

// Warps scan equal runs of the pages through a cursor, sending the read of the next page (xmem::ahead) before they
// check the one they hold.
__global__ void scans(test_cache c, uint64_t pages, unsigned long long* wrong, bool flipped = false)
{
    const uint64_t run = pages / (gridDim.x * blockDim.x / 32), first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * run;
    xmem::cursor cur(c);
    xmem::ahead next(c);
    for (uint64_t p = first; p < first + run; p++) {
        const uint64_t* d = cur.page<uint64_t>(p * words(c));
        next.start<uint64_t>((p + 1) * words(c));
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            if (d[w] != (flipped ? ~word(p, w) : word(p, w)))
                atomicAdd(wrong, 1ull);
        next.finish();
    }
}

// Every lane sends the read of its own page ahead, computes, and reads the page; the lanes of every other warp first
// read another page the usual way, so commands that are taken and commands nobody takes wait for the same ids. apart:
// lanes that were not running together with their whole warp after sending or after waiting (they would compute one
// group after another).
__global__ void bursts(test_cache c, unsigned long long* wrong, unsigned long long* apart)
{
    const uint64_t p = blockIdx.x * blockDim.x + threadIdx.x, other = static_cast<uint64_t>(gridDim.x) * blockDim.x + p;
    if (p / 32 % 2 && xmem::read<uint64_t>(c, other * words(c) + 1) != word(other, 1))
        atomicAdd(wrong, 1ull);
    xmem::ahead next(c);
    next.start<uint64_t>(p * words(c));
    bool together = __activemask() == ~0u;
    uint64_t x = p + 1;
    for (unsigned k = 0; k < 4096; k++)
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    next.finish();
    together = together && __activemask() == ~0u;
    if (!together)
        atomicAdd(apart, 1ull);
    if (xmem::read<uint64_t>(c, p * words(c) + 1) != word(p, 1) || !x)
        atomicAdd(wrong, 1ull);
}

// Thread t writes ~word into the first `per` words of each of the first `pages` pages (the same work at any page size),
// in a scattered order, reading a random word between writes so pages keep moving through L1 and L2 (a clean L2 page is
// written in place while the L2 hand evicts it): every write must reach the file.
__global__ void rewrites(test_cache c, uint64_t pages, unsigned per, unsigned long long* wrong)
{
    const uint64_t t = blockIdx.x * blockDim.x + threadIdx.x, threads = static_cast<uint64_t>(gridDim.x) * blockDim.x, all = pages * per;
    const uint64_t mine = (all - t + threads - 1) / threads;
    uint64_t x = t * 0x9E3779B97F4A7C15ull + 5;
    for (uint64_t r = 0; r < mine; r++) {
        const uint64_t n = t + (r * 167 % mine) * threads, k = n / per * words(c) + n % per;  // 167: prime to the counts here
        xmem::write<uint64_t>(c, k, ~word(k / words(c), k % words(c)));
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t j = (x >> 8) % (pages * words(c));
        const uint64_t v = xmem::read<uint64_t>(c, j);
        if (v != word(j / words(c), j % words(c)) && v != ~word(j / words(c), j % words(c)))
            atomicAdd(wrong, 1ull);
    }
}

// Each warp's page (adopted into L2) is held in place by lanes 16..31, whose take lifts its count to PROMOTE, while
// lanes 0..15, once the page is held (held[warp]), read it before the warp meets again: they must be served in place,
// not wait for the holders to let go.
static_assert(test_cache::policy::PROMOTE == 64, "held_across: three visits of 16 lanes reach 48, the holders' take 64");
__global__ void held_across(test_cache c, int* held, unsigned long long* wrong)
{
    const uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = xmem::lane_id(), w = lane % 16;
    xmem::cursor hold(c);
    uint64_t v = word(p, w);
    if (lane >= 16) {
        for (int r = 0; r < 3; r++) {  // three visits of 16 lanes: 48 of PROMOTE's 64
            xmem::cursor once(c);
            v = once.read<uint64_t>(p * words(c) + w);
        }
        v = hold.read<uint64_t>(p * words(c) + w);  // in place, and the count reaches 64
        __syncwarp(0xffff0000u);
        if (lane == 16)
            atomicExch(&held[p], 1);
    } else {
        for (const uint64_t t0 = xmem::now(); !xmem::vload(held[p]);)
            if (xmem::now() - t0 > xmem::TIMEOUT_NS) {  // the holders never got there: an error, not a hang
                atomicAdd(wrong, 1ull);
                break;
            }
        xmem::cursor late(c);
        v = late.read<uint64_t>(p * words(c) + w);  // past PROMOTE while held: served in place
    }
    __syncwarp();
    if (v != word(p, w))
        atomicAdd(wrong, 1ull);
}

// A page read in place through a cursor and then asked for whole: page() must bring it into L1.
__global__ void read_then_page(test_cache c, unsigned long long* wrong)
{
    const uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    xmem::cursor cur(c);
    if (cur.read<uint64_t>(p * words(c) + xmem::lane_id()) != word(p, xmem::lane_id()))
        atomicAdd(wrong, 1ull);
    const uint64_t* d = cur.page<uint64_t>(p * words(c));
    if (reinterpret_cast<const uint8_t*>(d) < c.l1 || reinterpret_cast<const uint8_t*>(d) >= c.l1 + (static_cast<size_t>(c.n1) << c.shift))
        atomicAdd(wrong + 1, 1ull);  // not in L1
    else if (d[xmem::lane_id()] != word(p, xmem::lane_id()))
        atomicAdd(wrong, 1ull);
}

static_assert(!std::is_copy_constructible<xmem::cursor<test_cache>>::value && !std::is_copy_constructible<xmem::ahead<test_cache>>::value,
              "a copy would release a page or take a completion twice");

// Warps overwrite pages writers .. 2 * writers - 1 whole through cursor::fill (not read from the SSD first); odd pages
// in two turns of half a warp, as lanes that diverge do: the second turn must leave the first one's words alone.
__global__ void fills(test_cache c, unsigned writers)
{
    const unsigned warps = gridDim.x * blockDim.x / 32, lane = xmem::lane_id();
    xmem::cursor cur(c);
    for (uint64_t p = writers + (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < 2ull * writers; p += warps) {
        const unsigned turns = p % 2 ? 2 : 1;
        for (unsigned t = 0; t < turns; t++) {
            if (lane * turns / 32 == t) {
                uint64_t* d = cur.fill<uint64_t>(p * words(c));
                for (unsigned w = lane; w < words(c); w += 32)
                    d[w] = ~word(p, w);
            }
            __syncwarp();
        }
    }
}

__global__ void writes(test_cache c, unsigned writers)
{
    const unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < writers)
        xmem::write<uint64_t>(c, (uint64_t) p * words(c) + p % words(c), ~word(p, p % words(c)));
}

// Pages [first, first + n) through the cache: every word set to ~word (flipped) or checked against ~word or word.
__global__ void flip(test_cache c, uint64_t first, uint64_t n)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n * words(c); i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t p = first + i / words(c);
        xmem::write<uint64_t>(c, p * words(c) + i % words(c), ~word(p, i % words(c)));
    }
}
__global__ void check(test_cache c, uint64_t first, uint64_t n, bool flipped, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n * words(c); i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t p = first + i / words(c), w = word(p, i % words(c));
        if (xmem::read<uint64_t>(c, p * words(c) + i % words(c)) != (flipped ? ~w : w))
            atomicAdd(wrong, 1);
    }
}

// Threads t < n each write L1 slot t to page t on queue 0 and keep the status.
__global__ void sends(test_cache c, unsigned n, unsigned* status)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n)
        status[t] = xmem::nvme_io(c.dev.q[0], c.dev.nsid[0], xmem::NVME_WRITE, static_cast<uint64_t>(t) * c.dev.lbas, c.dev.lbas, c.dev.bus[t], c.dev.bus[c.dev.slots + t]);
}

__global__ void one_read(test_cache c, unsigned* status)
{
    *status = xmem::nvme_io(c.dev.q[0], c.dev.nsid[0], xmem::NVME_READ, 0, c.dev.lbas, c.dev.bus[0], c.dev.bus[c.dev.slots]);
}

// Each page of [first, first + n) read `times` times in a row by one warp (warps take distinct pages), so its L2 hit
// count rises by one per read: concurrent readers of one page lose most of those updates.
__global__ void reread(test_cache c, uint64_t first, uint64_t n, unsigned times)
{
    const unsigned warps = gridDim.x * blockDim.x / 32;
    for (uint64_t p = first + (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < first + n; p += warps)
        for (unsigned k = 0; k < times; k++)
            (void) xmem::read<uint64_t>(c, p * words(c) + xmem::lane_id());
}

// One warp per page from first, all at once whatever the page size: reads its first word, or flips it.
__global__ void touches(test_cache c, uint64_t first, bool flips)
{
    const uint64_t i = (first + blockIdx.x) * words(c);
    if (flips)
        xmem::write<uint64_t>(c, i, ~word(first + blockIdx.x, 0));
    else
        (void) xmem::read<uint64_t>(c, i);
}

// One warp asks a cursor for page p; got_page: whether it got it.
__global__ void one_page(test_cache c, uint64_t p, unsigned long long* got_page)
{
    xmem::cursor cur(c);
    *got_page = cur.page<uint64_t>(p * words(c)) != nullptr;
}

// One warp asks for an element of the page just past the array and for the page after it through a cursor.
__global__ void past_end(test_cache c, unsigned long long* got_page)
{
    (void) xmem::read<uint64_t>(c, c.pages * words(c));
    xmem::cursor cur(c);
    *got_page = cur.page<uint64_t>((c.pages + 1) * words(c)) != nullptr;
    (void) cur.read<uint64_t>((c.pages + 1) * words(c));
}

// Every word of pages 0 .. m-1, which L2 slots 0 .. m-1 hold from the start: ~word if dirty, else the file's word.
__global__ void adopted(test_cache c, uint32_t m, bool dirty, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < static_cast<uint64_t>(m) * words(c); i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        if (xmem::read<uint64_t>(c, i) != (dirty ? ~word(i / words(c), i % words(c)) : word(i / words(c), i % words(c))))
            atomicAdd(wrong, 1);
}

constexpr size_t ALL = SIZE_MAX;

// Words of pages [first, first + n) in the file not as expected: the first `flipped` words of each page ~word (ALL:
// every word), the rest word.
size_t wrong_in_file(int fd, size_t page_len, uint64_t first, uint64_t n, size_t flipped)
{
    std::vector<uint64_t> page(page_len / 8);
    size_t bad = 0;
    for (uint64_t p = first; p < first + n; p++) {
        CK(pread(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
        for (unsigned w = 0; w < page.size(); w++)
            bad += page[w] != (w < flipped ? ~word(p, w) : word(p, w));
    }
    return bad;
}

// A temporary file of pages pages, word w of page p holding word(p, w); unlinked.
int patterned(uint64_t pages, size_t page_len)
{
    std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-cache-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> page(page_len / 8);
    for (uint64_t p = 0; p < pages; p++) {
        for (unsigned w = 0; w < page.size(); w++)
            page[w] = word(p, w);
        CK(pwrite(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
    }
    return fd;
}

// Waits up to 60 s for the kernels launched so far; a warp left waiting forever (its kernel never ends) fails the run
// at once, as nothing after it could run.
void finishes(const char* what)
{
    for (const auto t0 = std::chrono::steady_clock::now();
         cudaStreamQuery(0) == cudaErrorNotReady && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60);)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (cudaStreamQuery(0) != cudaSuccess) {
        printf("%s: HUNG\nCACHE FAILED\n", what);
        fflush(stdout);
        _exit(1);
    }
}

// Read-ahead with 256 L1 slots and no L2 over 1024 pages, each scanned once by one of 64 warps: true if every word
// read right and the warps found most pages in L1 when they reached them (without read-ahead, none); then 2048 lanes
// each send a read ahead before any is waited for, half of them after a usual read, on 4 queues of 63 command ids:
// true if all came, none timed out and every warp went on with its lanes together.
bool read_ahead(size_t page_len)
{
    const uint64_t pages = 1024;
    const int fd = patterned(pages, page_len);
    unsigned long long *wrong, n[4];
    CK(cudaMallocManaged(&wrong, 16) == cudaSuccess);
    wrong[0] = wrong[1] = 0;
    unsigned e;
    {
        soft_device d(fd, page_len, 256, 0, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        scans<<<16, 128>>>(c, pages, wrong);
        finishes("read-ahead");
        CK(xmem::counters(c, n) == cudaSuccess);
        e = xmem::error(c);
    }
    printf("read-ahead: wrong words %llu, L1 hits %llu, SSD reads %llu, NVMe error 0x%x\n", *wrong, n[0], n[2], e);
    bool ok = !*wrong && !e && n[0] >= pages / 2 && n[2] >= pages;
    {  // with an L2 tier and dirty pages: start() promotes from L2, evicts to L2 and writes dirty pages back
        soft_device d(fd, page_len, 256, 512, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        flip<<<64, 256>>>(c, 0, pages);
        scans<<<16, 128>>>(c, pages, wrong, true);
        scans<<<16, 128>>>(c, pages, wrong, true);
        xmem::flush(c, 0);
        finishes("read-ahead with L2");
        CK(xmem::counters(c, n) == cudaSuccess);
        e = xmem::error(c);
    }
    const size_t file_wrong = wrong_in_file(fd, page_len, 0, pages, ALL);
    printf("read-ahead with L2 and dirty pages: wrong words %llu, L2 hits %llu, SSD writes %llu, wrong words in the file "
           "%zu, NVMe error 0x%x\n", *wrong, n[1], n[3], file_wrong, e);
    ok = ok && !*wrong && !e && n[1] && n[3] && !file_wrong;
    close(fd);
    const uint64_t lanes = 2048;
    const int wide = patterned(2 * lanes, page_len);
    {
        soft_device d(wide, page_len, 2 * lanes, 0, 2 * lanes, shift_of(page_len));
        bursts<<<lanes / 128, 128>>>(d.as<test_cache>(), wrong, wrong + 1);
        finishes("read-ahead, all at once");
        CK(xmem::counters(d.as<test_cache>(), n) == cudaSuccess);
        e = xmem::error(d.as<test_cache>());
    }
    printf("read-ahead, %llu at once: wrong words %llu, lanes left apart %llu, SSD reads %llu, NVMe error 0x%x\n",
           (unsigned long long) lanes, wrong[0], wrong[1], n[2], e);
    ok = ok && !wrong[0] && !wrong[1] && !e && n[2] == lanes + lanes / 2;
    cudaFree(wrong);
    close(wide);
    return ok;
}

// Groups of one warp in the cache at the same time (see walks), with L1 a quarter of the pages and L2 holding all, so
// pages keep moving between the two: reading, reading and writing, reading again: true if every word read right, the
// file holds what was written and no warp was left waiting.
bool parted(size_t page_len)
{
    const uint64_t pages = 2048;
    const int fd = patterned(pages, page_len);
    unsigned long long *wrong, n[4];
    CK(cudaMallocManaged(&wrong, 8) == cudaSuccess);
    *wrong = 0;
    unsigned e;
    {
        soft_device d(fd, page_len, pages / 4, pages, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        walks<<<1024, 128>>>(c, pages, 256, wrong);
        walks<<<1024, 128>>>(c, pages, 256, wrong, true);
        walks<<<1024, 128>>>(c, pages, 256, wrong);
        xmem::flush(c, 0);
        finishes("groups of one warp");
        CK(xmem::counters(c, n) == cudaSuccess);
        e = xmem::error(c);
    }
    const size_t file_wrong = wrong_in_file(fd, page_len, 0, pages, 0);
    printf("groups of one warp: wrong words %llu, L1 hits %llu, L2 hits %llu, SSD reads %llu, SSD writes %llu, wrong words "
           "in the file %zu, NVMe error 0x%x\n", *wrong, n[0], n[1], n[2], n[3], file_wrong, e);
    const bool ok = !*wrong && !e && n[1] && n[3] && !file_wrong;
    cudaFree(wrong);
    close(fd);
    return ok;
}

// Warm start over a file of 4 * n2 pages, dirty then clean: true if every read was right, no SSD read served pages the
// cache held, the dirty pages reached the file and the clean ones were not written.
bool warm_start(size_t page_len, uint32_t n1, uint32_t n2)
{
    const uint64_t pages = 4ull * n2;
    const uint32_t m = n2 / 2;
    std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-warm-XXXXXX";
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
        soft_device d(fd, page_len, n1, n2, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        for (uint32_t j = 0; j < m; j++)  // L2 is mapped host memory: the host writes it directly (UVA)
            for (unsigned w = 0; w < words(c); w++)
                reinterpret_cast<uint64_t*>(c.l2)[static_cast<uint64_t>(j) * words(c) + w] = dirty ? ~word(j, w) : word(j, w);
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

// Pages 0 .. m - 1 (word(p, w), clean) adopted into L2 slots 0 .. m - 1.
void adopt_clean(const test_cache& c, uint32_t m)
{
    std::vector<uint64_t> slot_page(m);
    for (uint32_t j = 0; j < m; j++) {
        slot_page[j] = j;
        for (unsigned w = 0; w < words(c); w++)
            reinterpret_cast<uint64_t*>(c.l2)[static_cast<uint64_t>(j) * words(c) + w] = word(j, w);
    }
    CK(xmem::adopt_l2(c, slot_page.data(), m, false) == cudaSuccess);
}

// Races between warps and the hand, each with its own cache: (1) L2 full of clean pages and every word of 4x as many
// written once, scattered, with reads between, so clean L2 pages are written in place while the L2 hand evicts them:
// every write reaches the file; (2) a page held in place across a warp barrier (held_across) does not hang; (3) a page
// read in place and then asked for whole comes from L1 (read_then_page).
bool races(size_t page_len)
{
    const uint32_t n1 = 64, n2 = 256;
    const uint64_t pages = 4ull * n2;
    constexpr size_t TRAFFIC = 2 << 20;  // words written per page x page bytes: the soft controller moves the same at any page size
    const unsigned per = std::min(page_len / 8, TRAFFIC / page_len);
    const int fd = patterned(pages, page_len);
    unsigned long long* wrong;
    int* held;
    CK(cudaMallocManaged(&wrong, 16) == cudaSuccess && cudaMalloc(&held, 64 * sizeof(int)) == cudaSuccess &&
       cudaMemset(held, 0, 64 * sizeof(int)) == cudaSuccess);
    wrong[0] = wrong[1] = 0;
    unsigned e;
    {
        soft_device d(fd, page_len, n1, n2, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        adopt_clean(c, n2);
        rewrites<<<16, 128>>>(c, pages, per, wrong);
        xmem::flush(c, 0);
        finishes("in-place writes beside the L2 hand");
        e = xmem::error(c);
    }
    const size_t lost = wrong_in_file(fd, page_len, 0, pages, per);  // the first `per` words of each page written
    printf("in-place writes beside the L2 hand: wrong reads %llu, writes lost %zu, NVMe error 0x%x\n", *wrong, lost, e);
    bool ok = !*wrong && !lost && !e;
    close(fd);
    const int few = patterned(64, page_len);
    {
        soft_device d(few, page_len, 64, 64, 64, shift_of(page_len));
        adopt_clean(d.as<test_cache>(), 64);
        held_across<<<16, 128>>>(d.as<test_cache>(), held, wrong);
        finishes("a page held in place across a warp barrier");
        e = xmem::error(d.as<test_cache>());
    }
    printf("a page held in place across a warp barrier: wrong reads %llu, NVMe error 0x%x\n", *wrong, e);
    ok = ok && !*wrong && !e;
    {
        soft_device d(few, page_len, 64, 64, 64, shift_of(page_len));
        adopt_clean(d.as<test_cache>(), 64);
        read_then_page<<<16, 128>>>(d.as<test_cache>(), wrong);
        finishes("page() after an in-place read");
        e = xmem::error(d.as<test_cache>());
    }
    printf("page() after an in-place read: wrong reads %llu, pages not in L1 %llu, NVMe error 0x%x\n", wrong[0], wrong[1], e);
    ok = ok && !wrong[0] && !wrong[1] && !e;
    close(few);
    cudaFree(wrong), cudaFree(held);
    return ok;
}

// L2 smaller than L1 (8 slots beside 64): whole pages promoted from L2 leave shadows until none is left to take, then
// every page is written, read back and flushed: nothing waits forever and every write reaches the file.
bool small_l2(size_t page_len)
{
    const uint64_t pages = 512;
    const int fd = patterned(pages, page_len);
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, 8) == cudaSuccess);
    *wrong = 0;
    unsigned e;
    unsigned long long n[4];
    {
        soft_device d(fd, page_len, 64, 8, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        whole<<<8, 128>>>(c, pages, 64, 0, wrong);
        flip<<<64, 256>>>(c, 0, pages);
        check<<<64, 256>>>(c, 0, pages, true, wrong);
        xmem::flush(c, 0);
        finishes("L2 smaller than L1");
        CK(xmem::counters(c, n) == cudaSuccess);
        e = xmem::error(c);
    }
    const size_t file_wrong = wrong_in_file(fd, page_len, 0, pages, ALL);
    printf("L2 smaller than L1: wrong reads %llu, L2 hits %llu, wrong words in the file %zu, NVMe error 0x%x\n", *wrong,
           n[1], file_wrong, e);
    cudaFree(wrong);
    close(fd);
    return !*wrong && !file_wrong && !e;
}

// I/O errors from the soft controller, with L1 64 and L2 256 slots over a file of 4096 pages: (1) a flush whose writes
// fail reports the error and keeps the pages dirty in the cache (still read right), so a flush after the faults stop
// writes them; (2) a page whose read failed is dropped when it leaves L1, not moved to L2 (where it would be served
// later), so once reads work again it reads right; (3) a controller that stops answering times the warps out (TIMEOUT) instead of hanging them, and I/O on the
// queues after that fails at once; (4)-(8) controller faults and a bad index, below. True if all hold.
bool faults(size_t page_len)
{
    const uint64_t pages = 4096;
    const int fd = patterned(pages, page_len);
    std::vector<uint64_t> page(page_len / 8);
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, 16) == cudaSuccess);
    auto seconds = [](auto t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    bool ok = true;
    {
        soft_device d(fd, page_len, 64, 256, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        flip<<<64, 256>>>(c, 0, 200);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        d.controller().fail_writes = true;
        xmem::flush(c, 0);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const unsigned e = xmem::error(c);
        wrong[0] = 0;
        check<<<64, 256>>>(c, 0, 200, true, wrong);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const size_t written = wrong_in_file(fd, page_len, 0, 200, 0);  // words that changed while writes failed
        d.controller().fail_writes = false;
        xmem::flush(c, 0);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const size_t left = wrong_in_file(fd, page_len, 0, 200, ALL);
        printf("faults, writes: error 0x%x, wrong reads after the failed flush %llu, words written by it %zu, "
               "words not written by the next flush %zu\n", e, wrong[0], written, left);
        ok = ok && e == 0x4 && !wrong[0] && !written && !left;
    }
    {
        soft_device d(fd, page_len, 64, 256, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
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
        soft_device d(fd, page_len, 256, 256, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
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
        constexpr double CLOCK_SKEW = 1e-3;  // the GPU timer the timeout counts and the host clock differ by tens of ppm
        ok = ok && e == xmem::TIMEOUT && first >= (1 - CLOCK_SKEW) * xmem::TIMEOUT_NS * 1e-9 && next < 1;
    }
    // (4) late writes: the controller takes the first write and runs it only after its waiter timed out, reading the
    // source then, while other pages are written through the slots (so L2 stays full of dirty pages, which the hand drops
    // once there is an error); from an eviction and from a flush, with and without L2. No word of the dirty pages may end
    // up in the file as another page's.
    const double hold = 1.5e-9 * xmem::TIMEOUT_NS;
    for (uint32_t n2 : {0u, 256u})
        for (bool flush : {false, true}) {
            const uint64_t first = 200 + (n2 ? 640 : 0) + (flush ? 320 : 0), dirty = 64 + n2;
            {
                soft_device d(fd, page_len, 64, n2, pages, shift_of(page_len));
                const test_cache c = d.as<test_cache>();
                flip<<<64, 256>>>(c, first, dirty);  // L1 and L2 full of dirty pages
                CK(cudaDeviceSynchronize() == cudaSuccess);
                d.controller().late_ns = (uint64_t) (hold * 1e9);
                d.controller().late = 1;
                if (flush)
                    xmem::flush(c, 0);
                for (auto t0 = std::chrono::steady_clock::now(); seconds(t0) < 1.5 * hold;) {  // until the late write ran
                    flip<<<64, 256>>>(c, 2600, 4 * dirty);
                    CK(cudaDeviceSynchronize() == cudaSuccess);
                }
                const unsigned e = xmem::error(c);
                size_t foreign = 0;
                for (uint64_t p = first; p < first + dirty; p++) {
                    CK(pread(fd, page.data(), page_len, p * page_len) == (ssize_t) page_len);
                    for (unsigned w = 0; w < page.size(); w++)
                        foreign += page[w] != word(p, w) && page[w] != ~word(p, w);
                }
                // the dirty pages (and the churn's: the write that timed out may be any of them) read again past
                // PROMOTE in-place reads: the page whose write timed out must not make its readers wait forever (what
                // they read is not checked: that page may be lost)
                reread<<<64, 256>>>(c, first, dirty, test_cache::policy::PROMOTE + 1);
                reread<<<64, 256>>>(c, 2600, 4 * dirty, test_cache::policy::PROMOTE + 1);
                const auto t1 = std::chrono::steady_clock::now();
                while (cudaStreamQuery(0) == cudaErrorNotReady && seconds(t1) < 2e-9 * xmem::TIMEOUT_NS)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                const bool live = cudaStreamQuery(0) == cudaSuccess;
                printf("faults, late write (%s, %s): error 0x%x, words of other pages in the file %zu, read again %s\n",
                       n2 ? "L2" : "no L2", flush ? "flush" : "eviction", e, foreign, live ? "ok" : "HUNG");
                if (!live) {  // its kernel spins: nothing after this can run
                    printf("CACHE FAILED\n");
                    fflush(stdout);
                    _exit(1);
                }
                ok = ok && e && !foreign;
            }
        }
    // (5) an entry left unpublished behind a hole: the first write is held, so its id stays busy and the command after
    // the 63rd waits for it unwritten; the 32 after that are written but never published. Their waiters return
    // NOT_SENT (never sent), not TIMEOUT, and the queue's tail never passes the hole.
    {
        soft_device d(fd, page_len, 128, 0, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        unsigned* status;
        CK(cudaMallocManaged(&status, 96 * sizeof(unsigned)) == cudaSuccess);
        d.controller().late_ns = (uint64_t) (hold * 1e9);
        d.controller().late = 1;
        sends<<<3, 32>>>(c, 96, status);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        xmem::nvme_queue q;
        CK(cudaMemcpy(&q, c.dev.q, sizeof(q), cudaMemcpyDeviceToHost) == cudaSuccess);
        unsigned done = 0, timeouts = 0, unsent = 0;
        for (unsigned t = 0; t < 96; t++)
            done += !status[t], timeouts += status[t] == xmem::TIMEOUT, unsent += status[t] == xmem::NOT_SENT;
        printf("faults, unpublished entries: %u done, %u timed out, %u not sent, tail %llu\n", done, timeouts, unsent, q.tail);
        ok = ok && done == 62 && timeouts == 1 && unsent == 33 && q.tail == 63;
        std::this_thread::sleep_for(std::chrono::duration<double>(hold));  // the late write runs before the controller goes
        cudaFree(status);
    }
    // (6) a completion naming a CID past the queue's ids, or an id with no command sent: no id's state may change, and
    // the queue is dead (its controller cannot be trusted).
    for (int cid : {(int) xmem::IDS, 5}) {
        soft_device d(fd, page_len, 64, 0, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        unsigned* status;
        CK(cudaMallocManaged(&status, sizeof(unsigned)) == cudaSuccess);
        d.controller().wrong_cid = cid;
        one_read<<<1, 1>>>(c, status);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        xmem::nvme_queue q;
        CK(cudaMemcpy(&q, c.dev.q, sizeof(q), cudaMemcpyDeviceToHost) == cudaSuccess);
        unsigned changed = 0;
        for (unsigned id = 1; id < xmem::IDS; id++)  // the command itself has id 0
            changed += q.status[id] != 0 || q.done[id] != 0;
        printf("faults, CID %d of no command sent: status 0x%x, queue dead %d, words of other ids changed %u\n", cid, *status,
               q.dead, changed);
        ok = ok && *status == xmem::TIMEOUT && q.dead && !changed;
        cudaFree(status);
    }
    // (7) an index past the array: OUT_OF_RANGE, nothing written past the page table (where[pages] and where[pages + 1]
    // would be freq[0, 16)), and cursor::page returns nullptr.
    {
        soft_device d(fd, page_len, 64, 256, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        wrong[0] = 0;
        past_end<<<1, 32>>>(c, wrong);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        uint8_t freq[16];
        CK(cudaMemcpy(freq, c.freq, sizeof(freq), cudaMemcpyDeviceToHost) == cudaSuccess);
        unsigned touched = 0;
        for (uint8_t f : freq)
            touched += f != 0;
        const unsigned e = xmem::error(c);
        printf("faults, past the array: error 0x%x, bytes past the page table changed %u, page() gave a page %llu\n", e,
               touched, wrong[0]);
        ok = ok && e == xmem::OUT_OF_RANGE && !touched && !wrong[0];
    }
    // (8) every slot kept by a command that timed out (the controller stops answering): reads fill L1 (32 slots, no L2;
    // a cursor's page() then returns nullptr), or L1 evictions write back L2's 8 dirty pages. Warps that then find no
    // slot give up after TIMEOUT_NS (the cache has an error) instead of waiting forever.
    for (uint32_t n2 : {0u, 8u}) {
        soft_device d(fd, page_len, n2 ? 64 : 32, n2, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        if (n2) {
            flip<<<64, 256>>>(c, 3200, 72);  // L1 and L2 full of dirty pages
            CK(cudaDeviceSynchronize() == cudaSuccess);
        }
        d.controller().stalled = true;
        wrong[0] = 0;
        if (n2)
            touches<<<64, 32>>>(c, 3300, true);
        else {
            touches<<<32, 32>>>(c, 3300, false);
            one_page<<<1, 32>>>(c, 3400, wrong);
        }
        const auto t0 = std::chrono::steady_clock::now();
        while (cudaStreamQuery(0) == cudaErrorNotReady && seconds(t0) < 6e-9 * xmem::TIMEOUT_NS)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (cudaStreamQuery(0) != cudaSuccess) {  // its kernel spins: nothing after this can run (error() would wait too)
            printf("faults, no slot left (%s): HUNG\nCACHE FAILED\n", n2 ? "L2" : "no L2");
            fflush(stdout);
            _exit(1);
        }
        const unsigned e = xmem::error(c);
        printf("faults, no slot left (%s): error 0x%x after %.1f s, page() gave a page %llu\n", n2 ? "L2" : "no L2", e,
               seconds(t0), wrong[0]);
        ok = ok && e == xmem::TIMEOUT && !wrong[0];
    }
    cudaFree(wrong);
    close(fd);
    return ok;
}

// Striping: 2050 pages over three files as three drives (page p is page p / 3 of file p % 3, after the drive's first
// block) are all read, the first 300 flipped and flushed. True if every read was right, each file holds exactly its own
// pages, flipped or as made, and each drive got one Flush.
bool striped(size_t page_len)
{
    const uint64_t pages = 2050, flipped = 300;
    const unsigned nd = 3;
    auto at = [&](uint64_t p) { return (p % nd * soft_device::LBA0 + p / nd) * page_len; };  // page p in file p % nd
    std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-stripe-XXXXXX";
    std::vector<uint64_t> page(page_len / 8);
    int fd[nd];
    unsigned flushes[nd];
    for (unsigned d = 0; d < nd; d++) {
        std::string name = path;
        fd[d] = mkstemp(name.data());
        CK(fd[d] >= 0);
        unlink(name.c_str());
        for (uint64_t p = d; p < pages; p += nd) {
            for (unsigned w = 0; w < page.size(); w++)
                page[w] = word(p, w);
            CK(pwrite(fd[d], page.data(), page_len, at(p)) == (ssize_t) page_len);
        }
    }
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, 8) == cudaSuccess);
    *wrong = 0;
    size_t file_wrong = 0;
    unsigned e;
    {
        soft_device d(std::vector<int>(fd, fd + nd), page_len, 64, 256, pages, shift_of(page_len));
        const test_cache c = d.as<test_cache>();
        check<<<64, 256>>>(c, 0, pages, false, wrong);
        flip<<<64, 256>>>(c, 0, flipped);
        xmem::flush(c, 0);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        e = xmem::error(c);
        for (unsigned k = 0; k < nd; k++)
            flushes[k] = d.controller().flushes[k];
    }
    for (uint64_t p = 0; p < pages; p++) {
        CK(pread(fd[p % nd], page.data(), page_len, at(p)) == (ssize_t) page_len);
        for (unsigned w = 0; w < page.size(); w++)
            file_wrong += page[w] != (p < flipped ? ~word(p, w) : word(p, w));
    }
    printf("striped over 3 drives: wrong reads %llu, wrong words in the files %zu, flushes %u %u %u, NVMe error 0x%x\n",
           *wrong, file_wrong, flushes[0], flushes[1], flushes[2], e);
    const bool ok = !*wrong && !file_wrong && !e && flushes[0] == 1 && flushes[1] == 1 && flushes[2] == 1;
    cudaFree(wrong);
    for (int f : fd)
        close(f);
    return ok;
}

static int run(int argc, char** argv)
{
    const size_t page_len = (size_t) 1 << xmem::page_shift();
    const uint32_t n1 = xmem::arg_u32(argc, argv, 1, 256, 1), n2 = xmem::arg_u32(argc, argv, 2, 1024);  // n2 0: no L2
    const uint64_t pages = xmem::arg_u64(argc, argv, 3, 8192, 1);
    const unsigned threads = xmem::arg_u32(argc, argv, 4, 4096, 1), nreads = xmem::arg_u32(argc, argv, 5, 64, 1),
                   writers = std::min<uint64_t>(pages / 2, 2ull * (n1 + n2));  // fills take the next as many
    const int fd = patterned(pages, page_len);
    std::vector<uint64_t> page(page_len / 8);

    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    soft_device d(fd, page_len, n1, n2, pages, shift_of(page_len));
    const test_cache c = d.as<test_cache>();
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
    // no redundant bytes: the controller moved exactly the pages the cache counted
    const bool exact = d.controller().read_bytes == n[2] * page_len && d.controller().write_bytes == n[3] * page_len;
    printf("bytes the controller moved: read %llu (SSD reads x page %llu), written %llu (SSD writes x page %llu)\n",
           (unsigned long long) d.controller().read_bytes, n[2] * page_len, (unsigned long long) d.controller().write_bytes,
           n[3] * page_len);
    const bool ok = !wrong[0] && !wrong[1] && !file_wrong && !err && exact && n[0] && (n[1] || !c.n2) && n[2] && n[3] &&
                    (!n2 || warm_start(page_len, n1, n2)) && striped(page_len) && read_ahead(page_len) && parted(page_len) &&
                    races(page_len) && small_l2(page_len) && faults(page_len);
    printf("%s\n", ok ? "CACHE OK" : "CACHE FAILED");
    cudaFree(wrong);
    return !ok;
}

int main(int argc, char** argv) { return xmem::guarded("cache_soft", run, argc, argv); }
