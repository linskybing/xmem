// Pages of a large array live in VRAM slots (L1), pinned host RAM slots (L2, an exclusive victim
// tier) or on the SSD. Lanes that access the same page in a warp share one lookup: one lane decides,
// the whole warp copies pages between tiers. Dirty pages reach the SSD from host RAM, never from VRAM
// (an SSD reading VRAM is a peer read that consumer root complexes may not route).
#pragma once
#include "xmem/nvme.cuh"

namespace xmem {

constexpr unsigned PAGE = 4096;  // shortcut: one PRP per command; larger pages need PRP lists for L2 slots
constexpr uint32_t SSD = 0, L1 = 1u << 30, L2 = 2u << 30, BUSY = 3u << 30, TIER = 3u << 30, CLAIMED = ~0u;
enum { L1_HITS, L2_HITS, SSD_READS, SSD_WRITES };

struct cache {                 // passed by value to kernels
    uint64_t lba0;             // LBA of page 0
    uint32_t lbas;             // LBAs per page
    uint32_t nsid, n1, n2, nq; // n2 = 0: no host tier, dirty pages are written from VRAM
    uint8_t* l1;               // n1 pages of VRAM
    uint8_t* l2;               // n2 pages of host RAM mapped into the GPU
    const uint64_t* l1_bus;    // bus address of each slot
    const uint64_t* l2_bus;
    nvme_queue* q;
    // GPU state, zeroed: every page starts on the SSD
    uint32_t* where;           // per page: tier | slot
    uint32_t* l1_owner;        // per slot: page + 1, 0 free, CLAIMED
    uint32_t* l1_ref;          // warps using the slot
    uint8_t* l1_used;          // second chance for the clock
    uint8_t* l1_dirty;
    uint32_t* l2_owner;
    uint8_t* l2_dirty;
    unsigned long long* hand;  // [2] clock hands
    unsigned long long* count; // [4] L1_HITS .. SSD_WRITES
    unsigned* error;           // first NVMe status or TIMEOUT
};

__device__ inline unsigned lane_id()
{
    unsigned l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}

__device__ inline void io(const cache& c, uint8_t op, uint64_t page, uint64_t bus)
{
    unsigned sm;
    asm("mov.u32 %0, %%smid;" : "=r"(sm));
    const unsigned s = nvme_io(c.q[sm % c.nq], c.nsid, op, c.lba0 + page * c.lbas, c.lbas, bus, 0);
    if (s)
        atomicCAS(c.error, 0, s);
}

// All lanes in mask copy one page; 8 loads in flight per lane (a lone thread is latency bound).
// sys: the SSD will read dst (a dirty page in host RAM), so the copy must be visible system-wide.
__device__ inline void copy_page(uint8_t* dst, const uint8_t* src, unsigned mask, bool sys)
{
    const unsigned n = __popc(mask), r = __popc(mask & ((1u << lane_id()) - 1));
    const uint4* s = (const uint4*) src;
    uint4* d = (uint4*) dst;
    for (unsigned k = r * 8; k < PAGE / 16; k += n * 8) {
        uint4 v[8];
#pragma unroll
        for (int u = 0; u < 8; u++)
            v[u] = __ldcg(s + k + u);
#pragma unroll
        for (int u = 0; u < 8; u++)
            __stcg(d + k + u, v[u]);
    }
    sys ? __threadfence_system() : __threadfence();
    __syncwarp(mask);
}

// Exchanges an L1 page and an L2 page through registers, so an L2 hit needs no free slot; sys as for copy_page.
__device__ inline void swap_pages(uint8_t* a, uint8_t* b, unsigned mask, bool sys)
{
    const unsigned n = __popc(mask), r = __popc(mask & ((1u << lane_id()) - 1));
    uint4 *x = (uint4*) a, *y = (uint4*) b;
    for (unsigned k = r * 8; k < PAGE / 16; k += n * 8) {
        uint4 u[8], v[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            u[i] = __ldcg(x + k + i), v[i] = __ldcg(y + k + i);
#pragma unroll
        for (int i = 0; i < 8; i++)
            __stcg(x + k + i, v[i]), __stcg(y + k + i, u[i]);
    }
    sys ? __threadfence_system() : __threadfence();
    __syncwarp(mask);
}

// A free L2 slot; a dirty victim is written to the SSD first.
__device__ inline uint32_t l2_victim(const cache& c, unsigned mask, unsigned leader)
{
    for (;;) {
        uint32_t j = 0, got = 0;
        if (lane_id() == leader) {
            j = atomicAdd(&c.hand[1], 1ull) % c.n2;
            const uint32_t o = vload(c.l2_owner[j]);
            if (o == 0)
                got = atomicCAS(&c.l2_owner[j], 0, CLAIMED) == 0;
            else if (o != CLAIMED && atomicCAS(&c.where[o - 1], L2 | j, BUSY) == (L2 | j)) {
                if (c.l2_dirty[j]) {
                    io(c, NVME_WRITE, o - 1, c.l2_bus[j]);
                    atomicAdd(&c.count[SSD_WRITES], 1ull);
                }
                c.l2_owner[j] = CLAIMED;
                __threadfence();
                atomicExch(&c.where[o - 1], SSD);
                got = 1;
            }
        }
        if (__shfl_sync(mask, got, leader))
            return __shfl_sync(mask, j, leader);
    }
}

// Moves page q out of L1 slot i (held BUSY, no references) to L2, or to the SSD without a host tier.
__device__ inline void evict_l1(const cache& c, uint32_t i, uint32_t q, unsigned mask, unsigned leader)
{
    uint32_t to = SSD;
    if (c.n2) {
        const uint32_t j = l2_victim(c, mask, leader);
        copy_page(c.l2 + (size_t) j * PAGE, c.l1 + (size_t) i * PAGE, mask, c.l1_dirty[i]);
        to = L2 | j;
        if (lane_id() == leader) {
            c.l2_dirty[j] = c.l1_dirty[i];
            c.l2_owner[j] = q + 1;
        }
    } else if (lane_id() == leader && c.l1_dirty[i]) {
        io(c, NVME_WRITE, q, c.l1_bus[i]);
        atomicAdd(&c.count[SSD_WRITES], 1ull);
    }
    if (lane_id() == leader) {
        c.l1_dirty[i] = 0;
        c.l1_owner[i] = CLAIMED;
        __threadfence();
        atomicExch(&c.where[q], to);
    }
    __syncwarp(mask);
}

// An L1 slot by clock with second chance; q = the page still in it (held BUSY, no references) or CLAIMED if free.
__device__ inline uint32_t l1_victim(const cache& c, unsigned mask, unsigned leader, uint32_t& q)
{
    for (;;) {
        uint32_t i = 0, act = 0;  // 1: free slot, 2: slot holds page q
        q = CLAIMED;
        if (lane_id() == leader) {
            i = atomicAdd(&c.hand[0], 1ull) % c.n1;
            const uint32_t o = vload(c.l1_owner[i]);
            if (o == 0)
                act = atomicCAS(&c.l1_owner[i], 0, CLAIMED) == 0;
            else if (o != CLAIMED && vload(c.l1_used[i]))
                c.l1_used[i] = 0;
            else if (o != CLAIMED && atomicCAS(&c.where[o - 1], L1 | i, BUSY) == (L1 | i)) {
                __threadfence();
                if (vload(c.l1_ref[i]) == 0)
                    act = 2, q = o - 1;
                else
                    atomicExch(&c.where[o - 1], L1 | i);
            }
        }
        q = __shfl_sync(mask, q, leader);
        if (__shfl_sync(mask, act, leader))
            return __shfl_sync(mask, i, leader);
    }
}

// The L1 slot holding page p, with one reference taken for the warp.
__device__ inline uint32_t acquire(const cache& c, uint64_t p, unsigned mask, unsigned leader)
{
    for (;;) {
        uint32_t s = 0, act = 0;  // 1: hit, 2: this warp fills the page
        if (lane_id() == leader) {
            s = vload(c.where[p]);
            if ((s & TIER) == L1) {
                atomicAdd(&c.l1_ref[s & ~TIER], 1u);
                __threadfence();
                if (vload(c.where[p]) == s)
                    act = 1;
                else
                    atomicSub(&c.l1_ref[s & ~TIER], 1u);
            } else if ((s & TIER) != BUSY && atomicCAS(&c.where[p], s, BUSY) == s)
                act = 2;
            if (act == 1) {
                c.l1_used[s & ~TIER] = 1;
                atomicAdd(&c.count[L1_HITS], 1ull);
            }
            if (!act)
                __nanosleep(256);
        }
        act = __shfl_sync(mask, act, leader);
        s = __shfl_sync(mask, s, leader);
        if (act == 1)
            return s & ~TIER;
        if (act == 2) {
            uint32_t q;
            const uint32_t i = l1_victim(c, mask, leader, q), j = s & ~TIER;
            if ((s & TIER) == L2 && q != CLAIMED)  // the victim takes the L2 slot p leaves
                swap_pages(c.l1 + (size_t) i * PAGE, c.l2 + (size_t) j * PAGE, mask, c.l1_dirty[i]);
            else if ((s & TIER) == L2)
                copy_page(c.l1 + (size_t) i * PAGE, c.l2 + (size_t) j * PAGE, mask, false);
            else if (q != CLAIMED)
                evict_l1(c, i, q, mask, leader);
            if (lane_id() == leader) {
                if ((s & TIER) == L2) {
                    const uint8_t d = c.l2_dirty[j];
                    if (q != CLAIMED) {
                        c.l2_dirty[j] = c.l1_dirty[i];
                        c.l2_owner[j] = q + 1;
                        __threadfence();
                        atomicExch(&c.where[q], L2 | j);
                    } else
                        atomicExch(&c.l2_owner[j], 0u);
                    c.l1_dirty[i] = d;
                    atomicAdd(&c.count[L2_HITS], 1ull);
                } else {
                    io(c, NVME_READ, p, c.l1_bus[i]);
                    atomicAdd(&c.count[SSD_READS], 1ull);
                }
                c.l1_used[i] = 1;
                c.l1_ref[i] = 1;
                c.l1_owner[i] = p + 1;
                __threadfence();
                atomicExch(&c.where[p], L1 | i);
            }
            __syncwarp(mask);
            return i;
        }
    }
}

// Element idx of an array of scalar T; any subset of a warp may call. Needs more L1 slots than resident warps.
template <class T> __device__ inline void access(const cache& c, uint64_t idx, T& v, bool store)
{
    const uint64_t byte = idx * sizeof(T), p = byte / PAGE;
    const unsigned mask = __activemask(), lane = lane_id();
    for (unsigned todo = mask; todo;) {
        const unsigned leader = __ffs(todo) - 1;
        const uint64_t lp = __shfl_sync(mask, p, leader);
        const unsigned same = __ballot_sync(mask, p == lp) & todo;
        const uint32_t i = acquire(c, lp, mask, leader);
        if (same >> lane & 1) {
            volatile T* x = (volatile T*) (c.l1 + (size_t) i * PAGE + byte % PAGE);
            if (store) {
                *x = v;
                c.l1_dirty[i] = 1;
                __threadfence();
            } else
                v = *x;
        }
        __syncwarp(mask);
        if (lane == leader)
            atomicSub(&c.l1_ref[i], 1u);
        todo &= ~same;
    }
}

template <class T> __device__ inline T read(const cache& c, uint64_t idx)
{
    T v;
    access(c, idx, v, false);
    return v;
}

template <class T> __device__ inline void write(const cache& c, uint64_t idx, T v) { access(c, idx, v, true); }

// Dirty L1 pages move to L2 (or straight to the SSD without a host tier); one warp per slot.
__global__ void flush_l1(cache c)
{
    const unsigned warps = gridDim.x * blockDim.x / 32;
    for (uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < c.n1; i += warps) {
        const uint32_t o = vload(c.l1_owner[i]);
        uint32_t got = 0;
        if (lane_id() == 0 && o && o != CLAIMED && c.l1_dirty[i])
            got = atomicCAS(&c.where[o - 1], L1 | i, BUSY) == (L1 | i);
        if (__shfl_sync(~0u, got, 0)) {
            evict_l1(c, i, o - 1, ~0u, 0);
            if (lane_id() == 0)
                atomicExch(&c.l1_owner[i], 0u);
        }
    }
}

// Dirty L2 pages are written to the SSD and stay in L2, clean.
__global__ void flush_l2(cache c)
{
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < c.n2; j += gridDim.x * blockDim.x) {
        const uint32_t o = vload(c.l2_owner[j]);
        if (o && o != CLAIMED && c.l2_dirty[j] && atomicCAS(&c.where[o - 1], L2 | j, BUSY) == (L2 | j)) {
            io(c, NVME_WRITE, o - 1, c.l2_bus[j]);
            atomicAdd(&c.count[SSD_WRITES], 1ull);
            c.l2_dirty[j] = 0;
            __threadfence();
            atomicExch(&c.where[o - 1], L2 | j);
        }
    }
}

// Writes every dirty page to the SSD; run when no kernel is accessing the cache.
inline void flush(const cache& c, cudaStream_t s)
{
    flush_l1<<<(c.n1 + 7) / 8, 256, 0, s>>>(c);
    if (c.n2)
        flush_l2<<<(c.n2 + 255) / 256, 256, 0, s>>>(c);
}

// Allocates the zeroed GPU state for a cache over pages logical pages (n1, n2 set).
inline cudaError_t alloc_state(cache& c, uint64_t pages)
{
    void** field[] = {(void**) &c.where, (void**) &c.l1_owner, (void**) &c.l1_ref, (void**) &c.l1_used,
                      (void**) &c.l1_dirty, (void**) &c.l2_owner, (void**) &c.l2_dirty, (void**) &c.hand,
                      (void**) &c.count, (void**) &c.error};
    const size_t bytes[] = {pages * 4, c.n1 * 4ull, c.n1 * 4ull, c.n1, c.n1, c.n2 * 4ull, c.n2, 16, 32, 4};
    size_t total = 0;
    for (size_t b : bytes)
        total += (b + 15) / 16 * 16;
    uint8_t* m;
    if (cudaError_t e = cudaMalloc(&m, total))
        return e;
    for (int k = 0; k < 10; k++) {
        *field[k] = m;
        m += (bytes[k] + 15) / 16 * 16;
    }
    return cudaMemset(m - total, 0, total);
}

}  // namespace xmem
