// The cache core over every backend through one suite: a backend written against xmem/core/backend.h alone (pages of an
// image in VRAM, moved by the waiting lane in wait, or at submit for a read with a notify word) and the NVMe backend
// over a CPU-played controller (softnvme.h). Every word of an array far larger than L1 and L2 is read, written and read
// again, pages are read ahead, the cache is flushed: every word must read right and the device must hold what was
// written (and the image backend must have seen every submitted move waited for). Then a read-only backend (reads
// right; a written page NOT_SENT) and failing ones (a device status, or a move that never completes, on some reads): the
// cache keeps the first failure and every other page reads right. A path plugin (the path emulator) behind the Level A
// ring passes the same suite (no read-ahead).
// Usage: contract   (page size: XMEM_PAGE)
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../check.h"
#include "../softnvme.h"
#include "xmem/cache.cuh"
#include "xmem/main.h"
#include "xmem/options.h"
#include "xmem/paths/emu.h"
#include "xmem/paths/ring.cuh"

enum { SUBMITS, WAITS, FLUSHES };
enum class fault : uint8_t { none, status, timeout };  // what the image backend answers for a faulty page's read
constexpr uint64_t FAULT_EVERY = 97;                     // every this many pages a faulty one
constexpr unsigned FAULT_STATUS = 0x2;                   // a device status (any nonzero value below NOT_SENT)

struct image_backend {
    struct state {
        uint8_t* image;  // pages, in VRAM
        uint8_t *l1, *l2;
        uint32_t n1, shift;
        unsigned long long* count;  // SUBMITS .. FLUSHES
        fault faults;
    };
    struct ticket {
        uint64_t page;
        uint32_t slot;
        bool write;
    };

    __device__ static ticket submit_read(const state& s, uint64_t page, uint32_t slot, unsigned* notify = nullptr)
    {
        atomicAdd(&s.count[SUBMITS], 1ull);
        if (notify) {
            move(s, page, slot, false);
            atomicExch(notify, 1u);  // status 0, + 1
        }
        return {page, slot, false};
    }
    __device__ static ticket submit_write(const state& s, uint64_t page, uint32_t slot)
    {
        atomicAdd(&s.count[SUBMITS], 1ull);
        return {page, slot, true};
    }
    __device__ static unsigned wait(const state& s, ticket t)
    {
        atomicAdd(&s.count[WAITS], 1ull);
        if (s.faults != fault::none && !t.write && t.page % FAULT_EVERY == 0)
            return s.faults == fault::status ? FAULT_STATUS : xmem::TIMEOUT;
        move(s, t.page, t.slot, t.write);
        return 0;
    }
    __device__ static unsigned wait_ahead(const state& s, ticket, const unsigned* notify)
    {
        atomicAdd(&s.count[WAITS], 1ull);
        const unsigned v = xmem::vload(*notify);
        return v ? v - 1 : xmem::TIMEOUT;  // set at submit, so never unset here
    }
    __device__ static unsigned flush(const state& s)
    {
        atomicAdd(&s.count[FLUSHES], 1ull);
        return 0;
    }

private:
    __device__ static void move(const state& s, uint64_t page, uint32_t slot, bool write)
    {
        uint4* mem = reinterpret_cast<uint4*>((slot < s.n1 ? s.l1 + (size_t{slot} << s.shift) : s.l2 + (size_t{slot - s.n1} << s.shift)));
        uint4* disk = reinterpret_cast<uint4*>(s.image + (page << s.shift));
        const uint4* from = write ? mem : disk;
        uint4* to = write ? disk : mem;
        for (size_t k = 0; k < (size_t{1} << s.shift) / sizeof(uint4); k++)
            to[k] = from[k];
        __threadfence_system();
    }
};
static_assert(xmem::can_write<image_backend> && xmem::can_read_ahead<image_backend>, "write and read-ahead detected");

// The same device without writes or read-ahead (backend.h's optional capabilities).
// Forwarders, not a private base: GCC before 12 makes the traits' access check on a private base a hard error.
struct image_reader {
    using state = image_backend::state;
    using ticket = image_backend::ticket;
    __device__ static ticket submit_read(const state& s, uint64_t page, uint32_t slot) { return image_backend::submit_read(s, page, slot); }
    __device__ static unsigned wait(const state& s, ticket t) { return image_backend::wait(s, t); }
};
static_assert(!xmem::can_write<image_reader> && !xmem::can_read_ahead<image_reader>, "a reader detected as one");

using image_cache = xmem::basic_cache<xmem::clock_policy, image_backend>;
using reader_cache = xmem::basic_cache<xmem::clock_policy, image_reader>;
using nvme_cache = xmem::basic_cache<xmem::clock_policy, xmem::nvme_backend>;

__host__ __device__ inline uint64_t word(uint64_t i) { return i * 0x9E3779B97F4A7C15ull + 1; }

template <class Cache> __global__ void read_write(Cache c, uint64_t words, bool after, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        uint64_t v = after ? ~word(i) : word(i);
        if (xmem::read<uint64_t>(c, i) != v)
            atomicAdd(wrong, 1ull);
        if (!after)
            xmem::write<uint64_t>(c, i, ~v);
    }
}

// Every word read and checked against flipped ? ~word : word, except on the pages a faulty backend fails.
template <class Cache> __global__ void reads(Cache c, uint64_t words, bool flipped, bool skip_faulty, unsigned long long* wrong)
{
    const uint64_t per = xmem::page_bytes(c) / 8;
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        if (xmem::read<uint64_t>(c, i) != (flipped ? ~word(i) : word(i)) && !(skip_faulty && i / per % FAULT_EVERY == 0))
            atomicAdd(wrong, 1ull);
}
template <class Cache> __global__ void write_first(Cache c) { xmem::write<uint64_t>(c, 0, 0); }

// Each warp holds page p through a cursor while the read of page p + 1 goes ahead.
template <class Cache> __global__ void ahead_reads(Cache c, uint64_t pages, unsigned long long* wrong)
{
    const uint64_t per = xmem::page_bytes(c) / 8, warps = static_cast<uint64_t>(gridDim.x) * blockDim.x / 32;
    xmem::cursor cur(c);
    xmem::ahead next(c);
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p + 1 < pages; p += warps) {
        const uint64_t* d = cur.template page<uint64_t>(p * per);
        next.template start<uint64_t>((p + 1) * per);
        for (uint64_t k = xmem::lane_id(); d && k < per; k += 32)
            if (d[k] != ~word(p * per + k))
                atomicAdd(wrong, 1ull);
        next.finish();
    }
}

constexpr uint32_t N1 = 64, N2 = 128;
constexpr uint64_t PAGES = 1024;

// The suite every writing backend passes; device(): the words it holds after the flush.
template <class Cache, class Device>
bool suite(const char* name, const Cache& c, unsigned long long* wrong, Device device)
{
    const uint64_t words = c.pages * xmem::page_bytes(c) / 8;
    wrong[0] = wrong[1] = wrong[2] = 0;
    read_write<<<64, 256>>>(c, words, false, wrong);
    read_write<<<64, 256>>>(c, words, true, wrong + 1);
    if constexpr (xmem::can_read_ahead<typename Cache::backend>)
        ahead_reads<<<8, 128>>>(c, c.pages, wrong + 2);
    xmem::flush(c, 0);
    CK(cudaDeviceSynchronize() == cudaSuccess);
    unsigned long long n[4];
    CK(xmem::counters(c, n) == cudaSuccess);
    const std::vector<uint64_t> held = device();
    uint64_t on_device = 0;
    for (uint64_t i = 0; i < words; i++)
        on_device += held[i] != ~word(i);
    const unsigned e = xmem::error(c);
    printf("%s: wrong reads %llu / %llu / %llu (ahead), wrong words on the device %llu, error 0x%x; L1 hits %llu, L2 hits "
           "%llu, reads %llu, writes %llu\n", name, wrong[0], wrong[1], wrong[2], (unsigned long long) on_device, e, n[0],
           n[1], n[2], n[3]);
    return !wrong[0] && !wrong[1] && !wrong[2] && !on_device && !e && n[2] && n[3];
}

// The image backend's memory and a cache over it; freed on destruction.
struct image_device {
    image_cache c{};
    uint8_t* l2_host = nullptr;
    explicit image_device(fault f)
    {
        const uint32_t shift = xmem::page_shift();
        const uint64_t page = uint64_t{1} << shift, words = PAGES * page / 8;
        c.shift = shift, c.n1 = N1, c.n2 = N2;
        std::vector<uint64_t> img(words);
        for (uint64_t i = 0; i < words; i++)
            img[i] = word(i);
        CK(cudaMalloc(&c.l1, N1 * page) == cudaSuccess && cudaHostAlloc(&l2_host, N2 * page, cudaHostAllocMapped) == cudaSuccess &&
           cudaHostGetDevicePointer(&c.l2, l2_host, 0) == cudaSuccess && xmem::alloc_state(c, PAGES) == cudaSuccess &&
           cudaMalloc(&c.dev.image, PAGES * page) == cudaSuccess && cudaMalloc(&c.dev.count, sizeof(unsigned long long[3])) == cudaSuccess &&
           cudaMemset(c.dev.count, 0, sizeof(unsigned long long[3])) == cudaSuccess &&
           cudaMemcpy(c.dev.image, img.data(), PAGES * page, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemset(c.l1, 0, N1 * page) == cudaSuccess);  // a page whose fill fails is served from its slot as it is
        memset(l2_host, 0, N2 * page);
        c.dev.l1 = c.l1, c.dev.l2 = c.l2, c.dev.n1 = N1, c.dev.shift = shift, c.dev.faults = f;
    }
    ~image_device()
    {
        xmem::freed(xmem::free_state(c), "the page table");
        xmem::freed(cudaFree(c.l1), "L1");
        xmem::freed(cudaFreeHost(l2_host), "L2");
        xmem::freed(cudaFree(c.dev.image), "the image");
        xmem::freed(cudaFree(c.dev.count), "the counters");
    }
    image_device(const image_device&) = delete;
    image_device& operator=(const image_device&) = delete;
    std::vector<uint64_t> words() const
    {
        std::vector<uint64_t> v(PAGES * xmem::page_bytes(c) / 8);
        CK(cudaMemcpy(v.data(), c.dev.image, v.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess);
        return v;
    }
};

constexpr uint32_t RING_ENTRIES = 64;
constexpr uint64_t RING_PAGES = 512;  // each move a host round: fewer pages keep the sanitizers' runs short

// The path's pages through its own rounds: written with word(i) (fill), else read back.
static std::vector<uint64_t> through_path(xmem::emu_path& p, bool fill)
{
    const xmem::caps& c = p.capabilities();
    const uint64_t per = c.page_bytes / 8;
    std::vector<uint64_t> words(c.pages * per);
    std::vector<xmem::move> m(c.batch);
    for (uint64_t first = 0; first < c.pages; first += c.batch) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(c.batch, c.pages - first));
        for (size_t k = 0; k < n; k++) {
            m[k] = {first + k, static_cast<uint32_t>(k)};
            uint64_t* slot = reinterpret_cast<uint64_t*>(p.slots() + k * c.page_bytes);
            for (uint64_t w = 0; fill && w < per; w++)
                slot[w] = word((first + k) * per + w);
        }
        fill ? p.write(m.data(), n) : p.read(m.data(), n);
        CK(p.wait() == 0);
        for (size_t k = 0; !fill && k < n; k++)
            std::memcpy(&words[(first + k) * per], p.slots() + k * c.page_bytes, c.page_bytes);
    }
    return words;
}

// A read-only cache over the image as d holds it, or a cache over a failing image; the first error, wrong reads.
template <class Cache> static unsigned checked_reads(const Cache& c, bool flipped, bool skip_faulty, unsigned long long* wrong)
{
    *wrong = 0;
    reads<<<64, 256>>>(c, c.pages * xmem::page_bytes(c) / 8, flipped, skip_faulty, wrong);
    xmem::flush(c, 0);
    CK(cudaDeviceSynchronize() == cudaSuccess);
    return xmem::error(c);
}

static int run()
{
    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    const uint32_t shift = xmem::page_shift();
    const size_t page = size_t{1} << shift;
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, sizeof(unsigned long long[4])) == cudaSuccess);
    bool ok = true;
    {
        image_device d(fault::none);
        ok = suite("image backend", d.c, wrong, [&] { return d.words(); });
        unsigned long long count[3];
        CK(cudaMemcpy(count, d.c.dev.count, sizeof count, cudaMemcpyDeviceToHost) == cudaSuccess);
        printf("image backend: submits %llu, waits %llu, flushes %llu\n", count[SUBMITS], count[WAITS], count[FLUSHES]);
        ok = ok && count[SUBMITS] && count[WAITS] == count[SUBMITS] && count[FLUSHES] == 1;
        reader_cache r{};  // the image as written above, read through a cache that cannot write it back
        r.shift = d.c.shift, r.n1 = N1, r.n2 = N2, r.l1 = d.c.l1, r.l2 = d.c.l2, r.dev = d.c.dev;
        CK(xmem::alloc_state(r, PAGES) == cudaSuccess);
        const unsigned e_read = checked_reads(r, true, false, wrong);
        const unsigned long long reader_wrong = *wrong;
        write_first<<<1, 32>>>(r);
        xmem::flush(r, 0);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        const unsigned e_write = xmem::error(r);
        xmem::freed(xmem::free_state(r), "the reader's page table");
        printf("read-only backend: wrong reads %llu, error 0x%x after reads and a flush, 0x%x after a write and a flush\n",
               reader_wrong, e_read, e_write);
        ok = ok && !reader_wrong && !e_read && e_write == xmem::NOT_SENT;
    }
    {
        std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-contract-XXXXXX";
        const int fd = mkstemp(path.data());
        CK(fd >= 0 && unlink(path.c_str()) == 0);
        std::vector<uint64_t> img(PAGES * page / 8);
        for (uint64_t i = 0; i < img.size(); i++)
            img[i] = word(i);
        CK(pwrite(fd, img.data(), img.size() * 8, 0) == static_cast<ssize_t>(img.size() * 8));
        {
            soft_device d(fd, static_cast<unsigned>(page), N1, N2, PAGES, shift);
            ok = suite("NVMe backend", d.as<nvme_cache>(), wrong, [&] {
                std::vector<uint64_t> v(img.size());
                CK(pread(fd, v.data(), v.size() * 8, 0) == static_cast<ssize_t>(v.size() * 8));  // drive 0 starts at block 0
                return v;
            }) && ok;
        }
        CK(close(fd) == 0);
    }
    {
        xmem::config cfg = {{"pages", std::to_string(RING_PAGES)}, {"page", std::to_string(page)}, {"slots", "64"}, {"batch", "32"}};
        xmem::emu_path p(cfg);
        through_path(p, true);
        uint64_t rounds = 0, moves = 0;
        {
            xmem::ring_device<> d(p, &p, N1, N2, RING_ENTRIES);
            ok = suite("ring backend (path emulator)", d.cache(), wrong, [&] {
                const std::vector<uint64_t> h = d.pump().rounds_by_size();
                for (size_t k = 0; k < h.size(); k++)
                    rounds += h[k], moves += h[k] * k;
                d.stop();
                return through_path(p, false);
            }) && ok;
        }
        printf("ring backend: %llu rounds, %.1f moves per round\n", (unsigned long long) rounds, rounds ? double(moves) / double(rounds) : 0.0);
        {
            xmem::ring_device<> ro(p, nullptr, N1, N2, RING_ENTRIES);
            const unsigned e_read = checked_reads(ro.cache(), true, false, wrong);
            const unsigned long long ro_wrong = *wrong;
            write_first<<<1, 32>>>(ro.cache());
            xmem::flush(ro.cache(), 0);
            CK(cudaDeviceSynchronize() == cudaSuccess);
            const unsigned e_write = xmem::error(ro.cache());
            printf("read-only ring: wrong reads %llu, error 0x%x after reads and flush, 0x%x after write\n",
                   ro_wrong, e_read, e_write);
            ok = ok && !ro_wrong && !e_read && e_write == xmem::NOT_SENT;
        }
    }
    for (fault f : {fault::status, fault::timeout}) {
        image_device d(f);
        const unsigned e = checked_reads(d.c, false, true, wrong);
        const unsigned want = f == fault::status ? FAULT_STATUS : xmem::TIMEOUT;
        printf("failing backend (%s on every %lluth page's read): error 0x%x, wrong reads of the other pages %llu\n",
               f == fault::status ? "a status" : "no completion", (unsigned long long) FAULT_EVERY, e, *wrong);
        ok = ok && e == want && !*wrong;
    }
    CK(cudaFree(wrong) == cudaSuccess);
    printf("%s\n", ok ? "CONTRACT OK" : "CONTRACT FAILED");
    return !ok;
}

int main() { return xmem::guarded("contract", run); }
