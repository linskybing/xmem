// Per-tenant request and completion rings between a tenant process and the arbiter: single producer, single consumer,
// fixed capacity, in shared memory (the caller maps it, e.g. shm_open + mmap; the layout is trivially copyable).
// Requests name an extent the tenant registered and an offset in it, never a bus address.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "xmem/nvme/opcode.h"

namespace xmem::arbiter {

struct Req {
    uint64_t tag;     // the tenant's id, returned in its completion
    uint64_t lba;     // relative to the tenant's drive extent
    uint64_t offset;  // bytes into the VRAM extent
    uint32_t extent;  // an extent id the tenant registered
    uint32_t bytes;
    uint8_t op;       // NVME_READ or NVME_WRITE
};

struct Cpl {
    uint64_t tag;
    uint16_t status;  // NVMe status, or 0xffff: rejected by the arbiter's checks
};

constexpr uint16_t REJECTED = 0xffff;

template <class T, unsigned N> struct Ring {
    static_assert((N & (N - 1)) == 0 && std::is_trivially_copyable_v<T>, "power-of-two capacity, plain entries");
    static_assert(std::atomic<uint64_t>::is_always_lock_free &&
                      sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) &&
                      alignof(std::atomic<uint64_t>) >= sizeof(uint64_t),
                  "Ring counters must be lock-free 64-bit atomics");
    alignas(64) std::atomic<uint64_t> head{0};  // consumer advances head (cache-line isolated for CPU/GPU sharing)
    alignas(64) std::atomic<uint64_t> tail{0};  // producer advances tail
    alignas(64) T slot[N] = {};

    bool push(const T& x)
    {
        const uint64_t t = tail.load(std::memory_order_relaxed);
        if (t - head.load(std::memory_order_acquire) >= N)
            return false;
        slot[t % N] = x;
        tail.store(t + 1, std::memory_order_release);
        return true;
    }
    bool pop(T& x)
    {
        const uint64_t h = head.load(std::memory_order_relaxed);
        if (h == tail.load(std::memory_order_acquire))
            return false;
        x = slot[h % N];
        head.store(h + 1, std::memory_order_release);
        return true;
    }
    unsigned pop_batch(T* out, unsigned max)
    {
        const uint64_t h = head.load(std::memory_order_relaxed);
        const uint64_t avail = tail.load(std::memory_order_acquire) - h;
        if (!avail || !max) return 0;
        const unsigned n = avail < max ? unsigned(avail) : max;
        const unsigned idx = unsigned(h & (N - 1));
        const unsigned first = std::min(n, N - idx);
        std::memcpy(out, &slot[idx], first * sizeof(T));
        if (n > first) std::memcpy(out + first, &slot[0], (n - first) * sizeof(T));
        head.store(h + n, std::memory_order_release);
        return n;
    }
    unsigned push_batch(const T* in, unsigned n)
    {
        const uint64_t t = tail.load(std::memory_order_relaxed);
        const uint64_t used = t - head.load(std::memory_order_acquire);
        if (used >= N || !n) return 0;
        const uint64_t avail = N - used;
        const unsigned k = avail < n ? unsigned(avail) : n;
        const unsigned idx = unsigned(t & (N - 1));
        const unsigned first = std::min(k, N - idx);
        std::memcpy(&slot[idx], in, first * sizeof(T));
        if (k > first) std::memcpy(&slot[0], in + first, (k - first) * sizeof(T));
        tail.store(t + k, std::memory_order_release);
        return k;
    }
};

// One tenant's shared region: requests in, completions out, the server's need-wakeup flag (xproc.h: wake, doze), and
// the completions with a non-zero status, counted before each is posted (for a tenant that waits on cpl.tail alone).
// The server and its tenants map this layout: build them from one tree.
template <unsigned N = 1024> struct TenantRings {
    Ring<Req, N> req;
    Ring<Cpl, N> cpl;
    alignas(64) std::atomic<uint32_t> sleeping{0};
    alignas(64) std::atomic<uint64_t> failed{0};
};

// The rings' size between processes: arb_server, its tenants and apps/vsearch.
constexpr unsigned XRING = 4096;
using XRings = TenantRings<XRING>;

}  // namespace xmem::arbiter
