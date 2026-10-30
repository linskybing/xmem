// Pages of a large array live in VRAM slots (L1), pinned host RAM slots (L2, an exclusive victim
// tier) or on the SSD. Each lane looks up its own page; lanes that miss share one fill per page, in
// which one lane decides and the whole warp copies pages between tiers. Reads of a page in L2 are served
// there, over PCIe, until it has been hit PROMOTE times; then it moves to L1. Dirty pages reach the SSD from
// host RAM, never from VRAM (an SSD reading VRAM is a peer read that consumer root complexes may not route).
#pragma once
#include "xmem/nvme.cuh"

namespace xmem {

constexpr unsigned PAGE = 4096;  // shortcut: one PRP per command; larger pages need PRP lists for L2 slots
constexpr uint32_t SSD = 0, L1 = 1u << 30, L2 = 2u << 30, BUSY = 3u << 30, TIER = 3u << 30, CLAIMED = ~0u;
constexpr unsigned SHARDS = 128;  // counter sets, one per SM (mod SHARDS), so hits do not contend on one address
constexpr uint8_t PROMOTE = 64;   // L2 hits read in place before the page moves to L1 (EXP-opt-vm promote sweep)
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
    unsigned long long* l1_state; // per slot: owner << 32 | references; owner = page + 1, 0 free, CLAIMED
    uint8_t* l1_used;          // second chance for the clock
    uint8_t* l1_dirty;         // dirty flags are read with vload: another SM's L1 may hold a stale copy
    unsigned long long* l2_state; // as l1_state; references are readers served in place
    uint8_t* l2_dirty;
    uint8_t* l2_hits;          // in-place reads since the page came to this slot
    unsigned long long* hand;  // [2] clock hands
    unsigned long long* count; // [SHARDS][4] L1_HITS .. SSD_WRITES; sum with counters()
    unsigned* error;           // first NVMe status or TIMEOUT
};

__device__ inline unsigned lane_id()
{
    unsigned l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}

__device__ inline unsigned sm_id()
{
    unsigned s;
    asm("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ inline void count(const cache& c, int k, unsigned long long n = 1)
{
    atomicAdd(&c.count[sm_id() % SHARDS * 4 + k], n);
}

// Queue for the calling warp: its SM and warp slot together, so small grids (which the block scheduler
// places on every other SM first) still use every queue.
__device__ inline nvme_queue& queue(const cache& c)
{
    unsigned w;
    asm("mov.u32 %0, %%warpid;" : "=r"(w));
    return c.q[((sm_id() * 0x9E3779B1u + w * 0x85EBCA77u) >> 16) % c.nq];
}

__device__ inline void io(const cache& c, uint8_t op, uint64_t page, uint64_t bus)
{
    const unsigned s = nvme_io(queue(c), c.nsid, op, c.lba0 + page * c.lbas, c.lbas, bus, 0);
    if (s)
        atomicCAS(c.error, 0, s);
}

// Slot states (l1_state, l2_state) are owner << 32 | references.
// Adds to the owner field without touching references that readers hold for a moment.
__device__ inline void set_owner(unsigned long long* st, uint32_t i, uint32_t from, uint32_t to, unsigned refs)
{
    atomicAdd(&st[i], (unsigned long long) (uint32_t) (to - from) << 32 | refs);
}

// One reference on slot i if it holds page p; the owner check makes a stale `where` harmless. The data must be
// read after this succeeds: read earlier, a slot recycled away from p and back passes the check with stale data.
__device__ inline bool try_ref(unsigned long long* st, uint32_t i, uint64_t p)
{
    if (atomicAdd(&st[i], 1ull) >> 32 == p + 1)
        return true;
    atomicAdd(&st[i], ~0ull);
    return false;
}

__device__ inline void unref(unsigned long long* st, uint32_t i) { atomicAdd(&st[i], ~0ull); }

// Takes slot i of a tier for its owner o when nobody holds a reference.
__device__ inline bool take(unsigned long long* st, uint32_t i, uint32_t o)
{
    const unsigned long long s = (unsigned long long) o << 32;
    return atomicCAS(&st[i], s, (unsigned long long) CLAIMED << 32) == s;
}

// Makes claimed slot i hold page p with one reference for the caller, then publishes where[p].
__device__ inline void install(const cache& c, uint32_t i, uint64_t p)
{
    c.l1_used[i] = 1;
    set_owner(c.l1_state, i, CLAIMED, p + 1, 1);
    __threadfence();
    atomicExch(&c.where[p], L1 | i);
}

// All lanes in mask copy one page; 8 loads in flight per lane (a lone thread is latency bound), and
// each load instruction covers consecutive 16-byte pieces across the lanes, so over PCIe it becomes whole
// 128-byte requests rather than one 32-byte sector per lane (EMOGI's merged vs strided pattern).
// sys: the SSD will read dst (a dirty page in host RAM), so the copy must be visible system-wide.
__device__ inline void copy_page(uint8_t* dst, const uint8_t* src, unsigned mask, bool sys)
{
    const unsigned n = __popc(mask), r = __popc(mask & ((1u << lane_id()) - 1));
    const uint4* s = (const uint4*) src;
    uint4* d = (uint4*) dst;
    for (unsigned k = r; k < PAGE / 16; k += n * 8) {
        uint4 v[8];
#pragma unroll
        for (int u = 0; u < 8; u++)
            if (k + u * n < PAGE / 16)
                v[u] = __ldcg(s + k + u * n);
#pragma unroll
        for (int u = 0; u < 8; u++)
            if (k + u * n < PAGE / 16)
                __stcg(d + k + u * n, v[u]);
    }
    sys ? __threadfence_system() : __threadfence();
    __syncwarp(mask);
}

// Exchanges an L1 page and an L2 page through registers, so an L2 hit needs no free slot; sys as for copy_page.
__device__ inline void swap_pages(uint8_t* a, uint8_t* b, unsigned mask, bool sys)
{
    const unsigned n = __popc(mask), r = __popc(mask & ((1u << lane_id()) - 1));
    uint4 *x = (uint4*) a, *y = (uint4*) b;
    for (unsigned k = r; k < PAGE / 16; k += n * 4) {  // lanes interleaved as in copy_page; 4 + 4 loads in flight
        uint4 u[4], v[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (k + i * n < PAGE / 16)
                u[i] = __ldcg(x + k + i * n), v[i] = __ldcg(y + k + i * n);
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (k + i * n < PAGE / 16)
                __stcg(x + k + i * n, v[i]), __stcg(y + k + i * n, u[i]);
    }
    sys ? __threadfence_system() : __threadfence();
    __syncwarp(mask);
}

// A free L2 slot. Clean victims come first: a dirty one costs a synchronous SSD write, so it is taken only
// after 64 steps of the hand found nothing clean.
__device__ inline uint32_t l2_victim(const cache& c, unsigned mask, unsigned leader)
{
    for (uint32_t step = 0;; step++) {
        uint32_t j = 0, got = 0;
        if (lane_id() == leader) {
            j = atomicAdd(&c.hand[1], 1ull) % c.n2;
            const unsigned long long st = vload(c.l2_state[j]);
            const uint32_t o = st >> 32;
            if (o == 0)
                got = atomicCAS(&c.l2_state[j], st, (unsigned long long) CLAIMED << 32 | (uint32_t) st) == st;
            else if (o != CLAIMED && (uint32_t) st == 0 && (step >= 64 || !vload(c.l2_dirty[j])) &&
                     atomicCAS(&c.where[o - 1], L2 | j, BUSY) == (L2 | j)) {
                if (!take(c.l2_state, j, o))  // a reader came in between: leave it
                    atomicExch(&c.where[o - 1], L2 | j);
                else {
                    if (vload(c.l2_dirty[j])) {
                        io(c, NVME_WRITE, o - 1, c.l2_bus[j]);
                        count(c, SSD_WRITES);
                    }
                    __threadfence();
                    atomicExch(&c.where[o - 1], SSD);
                    got = 1;
                }
            }
        }
        if (__shfl_sync(mask, got, leader))
            return __shfl_sync(mask, j, leader);
    }
}

// Moves page q out of L1 slot i (claimed, no references) to L2, or to the SSD without a host tier.
__device__ inline void evict_l1(const cache& c, uint32_t i, uint32_t q, unsigned mask, unsigned leader)
{
    uint32_t to = SSD;
    if (c.n2) {
        const uint32_t j = l2_victim(c, mask, leader);
        copy_page(c.l2 + (size_t) j * PAGE, c.l1 + (size_t) i * PAGE, mask, vload(c.l1_dirty[i]));
        to = L2 | j;
        if (lane_id() == leader) {
            c.l2_dirty[j] = vload(c.l1_dirty[i]);
            c.l2_hits[j] = 0;
            set_owner(c.l2_state, j, CLAIMED, q + 1, 0);
        }
    } else if (lane_id() == leader && vload(c.l1_dirty[i])) {
        io(c, NVME_WRITE, q, c.l1_bus[i]);
        count(c, SSD_WRITES);
    }
    if (lane_id() == leader) {
        c.l1_dirty[i] = 0;
        __threadfence();
        atomicExch(&c.where[q], to);
    }
    __syncwarp(mask);
}

// Claims an L1 slot by clock with second chance, within 2 * n1 steps of the hand; q = the page still in it
// (readers of q now fail to take a reference and wait for where[q] to change) or CLAIMED if the slot was free.
// Returns CLAIMED when no slot could be taken (all claimed or referenced), so a warp never waits holding claims.
__device__ inline uint32_t l1_victim(const cache& c, unsigned mask, unsigned leader, uint32_t& q)
{
    for (uint32_t step = 0; step < 2 * c.n1; step++) {
        uint32_t i = 0, got = 0;
        q = CLAIMED;
        if (lane_id() == leader) {
            i = atomicAdd(&c.hand[0], 1ull) % c.n1;
            const unsigned long long s = vload(c.l1_state[i]);
            const uint32_t o = s >> 32;
            if (o == 0)
                got = atomicCAS(&c.l1_state[i], s, (unsigned long long) CLAIMED << 32 | (uint32_t) s) == s;
            else if (o != CLAIMED && vload(c.l1_used[i]))
                c.l1_used[i] = 0;
            else if (o != CLAIMED && (uint32_t) s == 0 &&
                     atomicCAS(&c.l1_state[i], s, (unsigned long long) CLAIMED << 32) == s)
                got = 1, q = o - 1;
        }
        q = __shfl_sync(mask, q, leader);
        if (__shfl_sync(mask, got, leader))
            return __shfl_sync(mask, i, leader);
    }
    return CLAIMED;
}

enum { BUSY_NOW, IN_L1, CLAIMED_FOR_READ, NO_SLOT };

// One step of a warp's misses, for the page of head lane h (all lanes in mask call it): IN_L1 = the page is
// in L1 with a reference taken (already there, or just moved from L2 by the warp); CLAIMED_FOR_READ = slot i
// of head h is claimed and the page must be read from the SSD; BUSY_NOW = another warp is moving it;
// NO_SLOT = nothing can be evicted right now. The head's slot is in its i.
__device__ inline unsigned claim(const cache& c, uint64_t p, unsigned mask, unsigned h, uint32_t& i)
{
    const unsigned lane = lane_id();
    uint32_t s = 0, act = 0;  // 1: hit, 2: claimed for filling
    if (lane == h) {
        s = vload(c.where[p]);
        if ((s & TIER) == L1)
            act = try_ref(c.l1_state, s & ~TIER, p);
        else if ((s & TIER) != BUSY && atomicCAS(&c.where[p], s, BUSY) == s) {
            act = 2;
            if ((s & TIER) == L2 && !take(c.l2_state, s & ~TIER, p + 1)) {  // readers in place: try later
                atomicExch(&c.where[p], s);
                act = 0;
            }
        }
        if (act == 1) {
            i = s & ~TIER;
            count(c, L1_HITS);
        }
    }
    act = __shfl_sync(mask, act, h);
    s = __shfl_sync(mask, s, h);
    if (act != 2)
        return act ? IN_L1 : BUSY_NOW;
    uint32_t q;
    const uint32_t slot = l1_victim(c, mask, h, q), j = s & ~TIER;
    if (slot == CLAIMED) {  // give the page (and its L2 slot) back; the warp retries later
        if (lane == h) {
            if ((s & TIER) == L2)
                set_owner(c.l2_state, j, CLAIMED, p + 1, 0);
            atomicExch(&c.where[p], s);
        }
        return NO_SLOT;
    }
    if (lane == h)
        i = slot;
    if ((s & TIER) != L2) {
        if (q != CLAIMED)
            evict_l1(c, slot, q, mask, h);
        return CLAIMED_FOR_READ;
    }
    if (q != CLAIMED)  // the victim takes the L2 slot p leaves
        swap_pages(c.l1 + (size_t) slot * PAGE, c.l2 + (size_t) j * PAGE, mask, vload(c.l1_dirty[slot]));
    else
        copy_page(c.l1 + (size_t) slot * PAGE, c.l2 + (size_t) j * PAGE, mask, false);
    if (lane == h) {
        const uint8_t d = vload(c.l2_dirty[j]);
        c.l2_hits[j] = 0;
        if (q != CLAIMED) {
            c.l2_dirty[j] = vload(c.l1_dirty[slot]);
            set_owner(c.l2_state, j, CLAIMED, q + 1, 0);
            __threadfence();
            atomicExch(&c.where[q], L2 | j);
        } else
            set_owner(c.l2_state, j, CLAIMED, 0, 0);
        c.l1_dirty[slot] = d;
        count(c, L2_HITS);
        install(c, slot, p);
    }
    __syncwarp(mask);
    return IN_L1;
}

template <class T> __device__ inline void touch(const cache& c, uint32_t i, uint64_t byte, T& v, bool store)
{
    volatile T* x = (volatile T*) (c.l1 + (size_t) i * PAGE + byte % PAGE);
    if (store) {
        *x = v;
        c.l1_dirty[i] = 1;
        __threadfence();  // the data before the reference goes: an evictor copies it next
    } else
        v = *x;
}

// Element idx of an array of scalar T; any subset of a warp may call. Hits are looked up by all lanes at
// once and released; then the warp moves missing pages one at a time (L2 pages are used and released at
// once) and keeps several SSD reads in flight together. KEEP (for cursor): the references stay taken, one
// per page, held by the page's head lane; slot and owner say which.
template <class T, bool KEEP = false>
__device__ inline void access(const cache& c, uint64_t idx, T& v, bool store, uint32_t& slot, bool& owner)
{
    const uint64_t byte = idx * sizeof(T), p = byte / PAGE;
    const unsigned mask = __activemask(), lane = lane_id();
    const unsigned group = __match_any_sync(mask, p), head = __ffs(group) - 1;  // lanes on the same page
    // SSD reads a warp keeps in flight: its share of L1 (each holds a claimed slot), between 4 and 32
    const unsigned batch = max(4u, min(32u, c.n1 / (8 * (gridDim.x * blockDim.x / 32 + 1))));
    const uint32_t s = __shfl_sync(mask, lane == head ? vload(c.where[p]) : 0, head);
    const bool all_read = !KEEP && !(__ballot_sync(mask, store) & group);  // the whole group reads: L2 may serve it
    uint32_t i = CLAIMED;
    bool in_l2 = false;
    if (lane == head && (s & TIER) == L1 && try_ref(c.l1_state, s & ~TIER, p)) {
        i = s & ~TIER;
        if (!c.l1_used[i])
            c.l1_used[i] = 1;
    } else if (lane == head && all_read && (s & TIER) == L2 && vload(c.l2_hits[s & ~TIER]) < PROMOTE &&
               try_ref(c.l2_state, s & ~TIER, p)) {
        i = s & ~TIER, in_l2 = true;
        c.l2_hits[i]++;  // a hint: a lost increment only delays promotion
    }
    i = __shfl_sync(mask, i, head);
    in_l2 = __shfl_sync(mask, in_l2, head);
    const unsigned hits = __ballot_sync(mask, lane == head && i != CLAIMED && !in_l2),
                   l2hits = __ballot_sync(mask, lane == head && in_l2);
    if (lane == __ffs(mask) - 1 && hits)
        count(c, L1_HITS, __popc(hits));
    if (lane == __ffs(mask) - 1 && l2hits)
        count(c, L2_HITS, __popc(l2hits));
    if (in_l2)
        v = *(volatile T*) (c.l2 + (size_t) i * PAGE + byte % PAGE);
    else if (i != CLAIMED)
        touch(c, i, byte, v, store);
    __syncwarp(mask);
    if (lane == head && in_l2)
        unref(c.l2_state, i);
    else if (!KEEP && lane == head && i != CLAIMED)
        unref(c.l1_state, i);
    for (unsigned miss = __ballot_sync(mask, lane == head && i == CLAIMED); miss;) {
        unsigned got = 0, reads = 0;
        for (unsigned t = miss; t && __popc(reads) < batch; t &= t - 1) {
            const unsigned h = __ffs(t) - 1, r = claim(c, p, mask, h, i);
            if (r == NO_SLOT)
                break;
            if (r == IN_L1) {  // use it and let it go at once, so the warp never pins many slots
                const uint32_t s = __shfl_sync(mask, i, h);
                if (head == h)
                    touch(c, s, byte, v, store);
                __syncwarp(mask);
                if (!KEEP && lane == h)
                    unref(c.l1_state, s);
                got |= 1u << h;
            } else if (r == CLAIMED_FOR_READ)
                reads |= 1u << h;
        }
        if (reads >> lane & 1) {  // the warp's SSD reads, all in flight together
            io(c, NVME_READ, p, c.l1_bus[i]);
            count(c, SSD_READS);
            install(c, i, p);
        }
        const uint32_t s = __shfl_sync(mask, i, head);
        if (reads >> head & 1)
            touch(c, s, byte, v, store);
        __syncwarp(mask);
        if (!KEEP && reads >> lane & 1)
            unref(c.l1_state, i);
        miss &= ~(got | reads);
        if (miss && !(got | reads))
            __nanosleep(256);
    }
    slot = __shfl_sync(mask, i, head);
    owner = lane == head;
}

// Reads (store false) or writes (store true) element idx, chosen per lane, in one warp-wide call. Prefer this
// to lanes that diverge into separate read and write calls: each group then copies pages with only its own
// lanes and waits apart (mixed reads and writes on the VM ran 4.5x slower that way).
template <class T> __device__ inline void access(const cache& c, uint64_t idx, T& v, bool store)
{
    uint32_t slot;
    bool owner;
    access(c, idx, v, store, slot, owner);
}

template <class T> __device__ inline T read(const cache& c, uint64_t idx)
{
    T v;
    uint32_t slot;
    bool owner;
    access(c, idx, v, false, slot, owner);
    return v;
}

template <class T> __device__ inline void write(const cache& c, uint64_t idx, T v)
{
    uint32_t slot;
    bool owner;
    access(c, idx, v, true, slot, owner);
}

// A warp's hold on the pages its lanes last read through it, so reading them again needs no lookup and no
// atomics (BaM's reference reuse). One reference per distinct page of the last read stays taken until a lane
// group moves to another page or the cursor ends: L1 needs more slots than that times the warps holding cursors.
class cursor {
public:
    __device__ explicit cursor(const cache& c) : c_(c) {}
    __device__ ~cursor()
    {
        if (owner_)
            unref(c_.l1_state, slot_);
    }
    template <class T> __device__ T read(uint64_t idx)
    {
        const uint64_t byte = idx * sizeof(T);
        if (__all_sync(__activemask(), byte / PAGE == page_))
            return *(volatile T*) (c_.l1 + (size_t) slot_ * PAGE + byte % PAGE);
        if (owner_)
            unref(c_.l1_state, slot_);
        T v;
        access<T, true>(c_, idx, v, false, slot_, owner_);
        page_ = byte / PAGE;
        return v;
    }

private:
    const cache& c_;
    uint64_t page_ = ~0ull;
    uint32_t slot_ = CLAIMED;
    bool owner_ = false;
};

// Dirty L1 pages move to L2 (or straight to the SSD without a host tier); one warp per slot.
__global__ void flush_l1(cache c)
{
    const unsigned warps = gridDim.x * blockDim.x / 32;
    for (uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < c.n1; i += warps) {
        const unsigned long long s = vload(c.l1_state[i]);
        const uint32_t o = s >> 32;
        uint32_t got = 0;
        if (lane_id() == 0 && o && o != CLAIMED && vload(c.l1_dirty[i]) && (uint32_t) s == 0)
            got = atomicCAS(&c.l1_state[i], s, (unsigned long long) CLAIMED << 32) == s;
        if (__shfl_sync(~0u, got, 0)) {
            evict_l1(c, i, o - 1, ~0u, 0);
            if (lane_id() == 0)
                set_owner(c.l1_state, i, CLAIMED, 0, 0);
        }
    }
}

// Dirty L2 pages are written to the SSD and stay in L2, clean.
__global__ void flush_l2(cache c)
{
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < c.n2; j += gridDim.x * blockDim.x) {
        const uint32_t o = vload(c.l2_state[j]) >> 32;
        if (o && o != CLAIMED && vload(c.l2_dirty[j]) && atomicCAS(&c.where[o - 1], L2 | j, BUSY) == (L2 | j)) {
            io(c, NVME_WRITE, o - 1, c.l2_bus[j]);
            count(c, SSD_WRITES);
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

// Totals of L1_HITS .. SSD_WRITES over the shards.
inline cudaError_t counters(const cache& c, unsigned long long out[4])
{
    unsigned long long s[SHARDS * 4];
    const cudaError_t e = cudaMemcpy(s, c.count, sizeof(s), cudaMemcpyDeviceToHost);
    for (int k = 0; k < 4; k++) {
        out[k] = 0;
        for (unsigned h = 0; h < SHARDS; h++)
            out[k] += s[h * 4 + k];
    }
    return e;
}

// Allocates the zeroed GPU state for a cache over pages logical pages (n1, n2 set).
inline cudaError_t alloc_state(cache& c, uint64_t pages)
{
    void** field[] = {(void**) &c.where, (void**) &c.l1_state, (void**) &c.l1_used, (void**) &c.l1_dirty,
                      (void**) &c.l2_state, (void**) &c.l2_dirty, (void**) &c.l2_hits, (void**) &c.hand,
                      (void**) &c.count, (void**) &c.error};
    const size_t bytes[] = {pages * 4, c.n1 * 8ull, c.n1, c.n1, c.n2 * 8ull, c.n2, c.n2, 16, SHARDS * 32, 4};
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
