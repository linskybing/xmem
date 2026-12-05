// Level A backend: any path plugin serves a cache through a ring in pinned host memory that GPU lanes post moves
// into and a host pump drains (xmem/ring_pump.h). Pages move between path slots and cache tiers via hardware copy
// engines without launching GPU kernels so user kernels never contend for SMs. Protocol: tests/tla/ring.tla.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "xmem/backend.h"
#include "xmem/cache.cuh"
#include "xmem/process.h"
#include "xmem/ptx.cuh"
#include "xmem/ring_pump.h"

namespace xmem {

struct ring_backend {
    struct state {
        ring_entry* ring = nullptr;             // mapped pinned host memory
        unsigned long long* tickets = nullptr;  // VRAM: the next ticket (GPU atomics do not reach host memory)
        unsigned* dead = nullptr;               // VRAM: a lane gave up, so the pump may be stopped at its ticket
        uint32_t entries = 0;
        bool writable = false;                  // false when the underlying path has no writable interface
    };
    struct ticket {
        unsigned long long t;
        bool sent;   // false: nothing was published
        bool timed;  // with !sent: the entry never came free in time (TIMEOUT), else the ring was dead (NOT_SENT)
    };
    __device__ static ticket gave_up(const state& s, unsigned long long t)
    {
        atomicExch(s.dead, 1u);
        return {t, false, true};
    }

    // After a timeout the ring is dead, as an NVMe queue: nothing more is sent (a lane that gave up before publishing
    // stops the pump at its ticket; tests/tla/ring.tla). Active lanes in one warp allocate consecutive tickets via
    // one atomicAdd so they never collide on the same entry before reaching wait() (entries >= WARP).
    __device__ static ticket post(const state& s, uint32_t op, uint64_t page, uint32_t slot)
    {
        if (vload(*s.dead))
            return {0, false, false};
        const unsigned mask = __activemask(), lane = lane_id(), head = first_lane(mask);
        unsigned long long base = 0;
        if (lane == head)
            base = atomicAdd(s.tickets, static_cast<unsigned long long>(__popc(mask)));
        base = shfl(mask, base, head);
        const unsigned long long t = base + __popc(mask & ((1u << lane) - 1));
        ring_entry& e = s.ring[t % s.entries];
        const uint64_t t0 = now();
        while (vload(e.seq) != t) {  // its last user frees it once it has read its done word
            if (vload(*s.dead))
                return {t, false, false};
            if (now() - t0 > TIMEOUT_NS)
                return gave_up(s, t);
            __nanosleep(BACKOFF_NS);
        }
        e.page = page, e.slot = slot, e.op = op;
        __threadfence_system();  // the fields before the publication the pump reads
        *static_cast<volatile unsigned long long*>(&e.seq) = t + 1;
        return {t, true, false};
    }
    __device__ static ticket submit_read(const state& s, uint64_t page, uint32_t slot) { return post(s, RING_READ, page, slot); }
    __device__ static ticket submit_write(const state& s, uint64_t page, uint32_t slot)
    {
        return s.writable ? post(s, RING_WRITE, page, slot) : ticket{0, false, false};
    }

    __device__ static unsigned wait(const state& s, ticket k)
    {
        if (!k.sent)
            return k.timed ? TIMEOUT : NOT_SENT;
        ring_entry& e = s.ring[k.t % s.entries];
        const uint64_t t0 = now();
        unsigned pause = BACKOFF_NS;
        while (vload(e.done) != k.t) {
            if (now() - t0 > TIMEOUT_NS) {
                atomicExch(s.dead, 1u);
                return TIMEOUT;  // the entry stays taken
            }
            __nanosleep(pause);
            pause = min(pause * 2, 8 * BACKOFF_NS);  // a move costs a host round: poll PCIe less often
        }
        __threadfence_system();  // the done word before the status and the page
        const unsigned status = vload(e.status);
        __threadfence_system();  // finish reading status before releasing the entry for reuse
        *static_cast<volatile unsigned long long*>(&e.seq) = k.t + s.entries;
        return status;
    }
    __device__ static unsigned flush(const state&) { return 0; }  // a write is complete when its wait returns
};

namespace detail {

// The cache's slots as the pump sees them: L1 pages move via async Copy Engine transfers (zero SMs), coalescing
// consecutive slot runs; L2 pages (pinned host RAM) move via host memcpy for host paths or coalesced Copy Engine
// transfers for GPU paths.
class ring_slots : public ring_copier {
public:
    ring_slots(int device, uint8_t* l1, uint32_t n1, uint8_t* l2_host, size_t page)
        : device_(device), l1_(l1), n1_(n1), l2_(l2_host), page_(page)
    {
    }
    ~ring_slots() override
    {
        freed(stream_ ? cudaStreamDestroy(stream_) : cudaSuccess, "the ring's copy stream");
    }
    ring_slots(const ring_slots&) = delete;
    ring_slots& operator=(const ring_slots&) = delete;

    void started() override
    {
        ck(cudaSetDevice(device_));
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    void into_cache(const uint32_t* slots, size_t n, const uint8_t* p, dest at) override { move(slots, n, const_cast<uint8_t*>(p), at, true); }
    void from_cache(const uint32_t* slots, size_t n, uint8_t* p, dest at) override { move(slots, n, p, at, false); }

private:
    void move(const uint32_t* slots, size_t n, uint8_t* p, dest at, bool into)
    {
        bool queued = false;
        const cudaMemcpyKind l1_kind = at == dest::host ? (into ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost) : cudaMemcpyDefault;
        const cudaMemcpyKind l2_kind = into ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        for (size_t k = 0; k < n;) {
            const bool is_l1 = slots[k] < n1_;
            size_t run = 1;
            if (is_l1 || at != dest::host) {
                while (k + run < n && slots[k + run] == slots[k] + run && (slots[k + run] < n1_) == is_l1)
                    run++;
            }
            uint8_t* cache = is_l1 ? (l1_ + size_t{slots[k]} * page_) : (l2_ + size_t{slots[k] - n1_} * page_);
            uint8_t* path_ptr = p + k * page_;
            if (!is_l1 && at == dest::host) {
                std::memcpy(into ? cache : path_ptr, into ? path_ptr : cache, page_);
            } else {
                ck(cudaMemcpyAsync(into ? cache : path_ptr, into ? path_ptr : cache, run * page_, is_l1 ? l1_kind : l2_kind, stream_));
                queued = true;
            }
            k += run;
        }
        if (queued)
            ck(cudaStreamSynchronize(stream_));
    }
    static void ck(cudaError_t e)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("xmem: ring: ") + cudaGetErrorString(e));
    }
    int device_;
    uint8_t* l1_;
    uint32_t n1_;
    uint8_t* l2_;
    size_t page_;
    cudaStream_t stream_ = nullptr;
};

}  // namespace detail

// A cache over a path through a ring: its tiers (n1 VRAM and n2 pinned host slots of the path's page size), the ring
// of `entries` (>= WARP) entries and the pump; freed on destruction, which must follow the last kernel using the cache.
template <class Policy = clock_policy> class ring_device {
public:
    using cache_type = basic_cache<Policy, ring_backend>;

    ring_device(path& p, writable* w, uint32_t n1, uint32_t n2, uint32_t entries)
    {
        try {
            open(p, w, n1, n2, entries);
        } catch (...) {
            release();
            throw;
        }
    }
    ~ring_device() { release(); }
    ring_device(const ring_device&) = delete;
    ring_device& operator=(const ring_device&) = delete;

    const cache_type& cache() const { return c_; }
    const ring_pump& pump() const
    {
        if (!pump_)
            throw std::logic_error("xmem: ring: stopped");
        return *pump_;
    }
    void stop()  // joins the pump: the path is the caller's again, the cache moves no more pages
    {
        if (!pump_)
            return;
        auto p = std::move(pump_);
        p.reset();
    }

private:
    void open(path& p, writable* w, uint32_t n1, uint32_t n2, uint32_t entries)
    {
        const caps& c = p.capabilities();
        const size_t page = c.page_bytes;
        if (!page || (page & (page - 1)) || page < 512 || page > MAX_PAGE || !n1 || entries < WARP)
            throw std::invalid_argument("xmem: ring: a path page of 512 B to 64 KiB (a power of two), L1 slots and entries >= 32");
        c_.pages = c.pages, c_.shift = static_cast<uint32_t>(__builtin_ctzll(page)), c_.n1 = n1, c_.n2 = n2;
        int device = 0;
        ck(cudaGetDevice(&device), "cudaGetDevice");
        ck(cudaMalloc(&c_.l1, size_t{n1} * page), "L1");
        ck(cudaMemset(c_.l1, 0, size_t{n1} * page), "L1 zero");
        if (n2) {
            ck(cudaHostAlloc(&l2_host_, size_t{n2} * page, cudaHostAllocMapped), "L2");
            std::memset(l2_host_, 0, size_t{n2} * page);
            ck(cudaHostGetDevicePointer(&c_.l2, l2_host_, 0), "L2 device pointer");
        }
        ck(alloc_state(c_, c_.pages), "cache state");
        ck(cudaHostAlloc(&ring_host_, size_t{entries} * sizeof(ring_entry), cudaHostAllocMapped), "ring");
        for (uint32_t i = 0; i < entries; i++)
            ring_host_[i] = ring_entry{i, RING_NONE, 0, 0, 0, 0};
        ck(cudaHostGetDevicePointer(&c_.dev.ring, ring_host_, 0), "ring device pointer");
        ck(cudaMalloc(&c_.dev.tickets, sizeof(unsigned long long)), "tickets");
        ck(cudaMemset(c_.dev.tickets, 0, sizeof(unsigned long long)), "tickets");
        ck(cudaMalloc(&c_.dev.dead, sizeof(unsigned)), "dead word");
        ck(cudaMemset(c_.dev.dead, 0, sizeof(unsigned)), "dead word");
        c_.dev.entries = entries;
        c_.dev.writable = w != nullptr;

        if (c.dest == dest::host) {  // pin host path slots so async H2D/D2H transfers run non-blocking
            const cudaError_t r = cudaHostRegister(p.slots(), size_t{c.slots} * page, cudaHostRegisterDefault);
            registered_ = r == cudaSuccess ? p.slots() : nullptr;
            if (r == cudaErrorHostMemoryAlreadyRegistered)
                (void) cudaGetLastError();
            else
                ck(r, "registering the path's slots");
        }
        slots_ = std::make_unique<detail::ring_slots>(device, c_.l1, n1, l2_host_, page);
        pump_ = std::make_unique<ring_pump>(p, w, ring_host_, entries, *slots_);
    }
    static void ck(cudaError_t e, const char* what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("xmem: ring: ") + what + ": " + cudaGetErrorString(e));
    }
    void release() noexcept
    {
        pump_.reset();  // joins the pump before the memory it uses goes
        slots_.reset();
        if (registered_)
            freed(cudaHostUnregister(registered_), "the path's slots");
        registered_ = nullptr;
        if (c_.where)
            freed(free_state(c_), "the ring cache's state");
        freed(cudaFree(c_.dev.tickets), "the ring's tickets");
        freed(cudaFree(c_.dev.dead), "the ring's dead word");
        freed(cudaFreeHost(ring_host_), "the ring");
        freed(cudaFreeHost(l2_host_), "the ring cache's L2");
        freed(cudaFree(c_.l1), "the ring cache's L1");
        c_ = cache_type{}, ring_host_ = nullptr, l2_host_ = nullptr;
    }

    cache_type c_{};
    ring_entry* ring_host_ = nullptr;
    uint8_t* l2_host_ = nullptr;
    uint8_t* registered_ = nullptr;  // the path's slots, if this device pinned them
    std::unique_ptr<detail::ring_slots> slots_;
    std::unique_ptr<ring_pump> pump_;
};

}  // namespace xmem
