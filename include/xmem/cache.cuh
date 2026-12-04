// Pages of a large array live in VRAM slots (L1), pinned host RAM slots (L2, a victim tier that keeps
// a promoted page's slot as its shadow) or on the SSD. Each lane looks up its own page; lanes that miss share one fill per page, in
// which one lane decides and the whole warp copies pages between tiers. Reads and writes of a page in L2 are
// served there, over PCIe, until the policy (policy.cuh) promotes it; then it is copied to L1 and its L2 slot stays
// as a shadow, so evicting it again costs nothing unless it was written. With a host tier, dirty pages reach the SSD
// from host RAM (an SSD reading VRAM is a peer read that some root complexes do not route); without one, from VRAM.
#pragma once
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "xmem/cuda_compat.h"
#include "xmem/drives.h"
#include "xmem/nvme.cuh"
#include "xmem/policy.cuh"

#ifndef XMEM_POLICY
#define XMEM_POLICY clock_policy
#endif

namespace xmem {

constexpr unsigned MPS = 4096;       // NVMe memory page: PRP entries point at pieces of this size
constexpr unsigned PRP_LIST = 128;   // bytes of PRP list per slot: 15 entries after PRP1, pages up to 64 KiB
constexpr uint32_t SSD = 0, L1 = 1u << 30, L2 = 2u << 30, BUSY = 3u << 30, TIER = 3u << 30, CLAIMED = ~0u;
constexpr uint32_t NO_ROOM = CLAIMED - 1;  // l2_victim: no L2 slot can be taken now
constexpr unsigned SHARDS = 128;  // counter sets, one per SM (mod SHARDS), so hits do not contend on one address
constexpr uint8_t L2_REF = 0x80;  // l2_hits bit: hit since the L2 hand last passed
constexpr unsigned VISIT_MAX = 32;  // the most hits one visit adds: PROMOTE (<= 96) plus one visit fits l2_hits' 7 bits
using policy = XMEM_POLICY;       // replacement, admission and promotion decisions (policy.cuh)
static_assert(policy::PROMOTE <= 96, "l2_hits counts up to PROMOTE - 1 + 32 below L2_REF");
constexpr uint8_t BAD = 2;        // l1_dirty: the page's SSD read failed: never written back or kept in L2
constexpr unsigned OUT_OF_RANGE = 0x80;  // io() status for a page past the array (NVMe "LBA Out of Range")
enum { L1_HITS, L2_HITS, SSD_READS, SSD_WRITES };

struct cache {                 // passed by value to kernels
    uint64_t lba0[DRIVES];     // per drive: LBA of its first page
    uint64_t pages;            // logical pages; io() refuses others so no LBA leaves the partitions
    uint32_t shift;            // page = 1 << shift bytes, 512 B to 64 KiB
    uint32_t lbas;             // LBAs per page
    uint32_t nsid[DRIVES];
    uint32_t nd;               // drives: page p is page p / nd of drive p % nd (striped by page, as BaM does)
    uint32_t n1, n2, nq;       // n2 = 0: no host tier, dirty pages are written from VRAM; nq: queues per drive
    uint8_t* l1;               // n1 pages of VRAM
    uint8_t* l2;               // n2 pages of host RAM mapped into the GPU
    const uint64_t* bus;       // per drive, as it addresses them: PRP1 of each slot (n1 of L1, then n2 of L2), then
                               // each slot's PRP2 (0 up to 4 KiB pages, the second 4 KiB for 8 KiB, else a PRP list)
    nvme_queue* q;             // nd * nq: each drive's queues together
    // GPU state, zeroed: every page starts on the SSD
    unsigned long long* where; // per page: references << 32 | tier | slot; one atomic finds a page and pins it
    uint8_t* freq;             // per page: accesses outside L1, halved when the L2 hand passes (admission to L2)
    uint32_t* l1_owner;        // per slot: page + 1, 0 free, CLAIMED
    uint32_t* l1_shadow;       // per slot: L2 slot + 1 still holding the page's copy (it came from there), 0 none
    uint8_t* l1_used;          // second chance for the clock
    uint8_t* l1_dirty;         // dirty flags are read with vload: another SM's L1 may hold a stale copy
    unsigned* l1_ahead;        // per slot: status + 1 of the read sent ahead into it, 0 until its completion is reaped
    uint32_t* l2_owner;
    uint8_t* l2_dirty;
    uint8_t* l2_hits;          // in-place accesses since the page came to this slot, | L2_REF
    unsigned long long* hand;  // [2] clock hands
    unsigned long long* count; // [SHARDS][4] L1_HITS .. SSD_WRITES; sum with counters()
    unsigned* error;           // the first failed I/O's status (xmem::error)
};

// The lanes of mask where pred holds. Masked here: when another group of the warp runs the same call with a mask of
// its own at that moment, the intrinsic's result can name that group's lanes, and a caller that then waits for such a
// lane waits forever.
__device__ inline unsigned ballot(unsigned mask, bool pred) { return __ballot_sync(mask, pred) & mask; }

// The intrinsics take lane numbers as int; ours are unsigned.
__device__ inline unsigned first_lane(unsigned mask) { return __ffs(static_cast<int>(mask)) - 1; }
template <class T> __device__ inline T shfl(unsigned mask, T v, unsigned lane) { return __shfl_sync(mask, v, static_cast<int>(lane)); }

__device__ inline void count(const cache& c, int k, unsigned long long n = 1)
{
    atomicAdd(&c.count[sm_id() % SHARDS * 4 + k], n);
}

// Queue of drive d for the calling warp: its SM and warp slot together, so small grids (which the block scheduler
// places on every other SM first) still use every queue.
__device__ inline nvme_queue& queue(const cache& c, uint32_t d)
{
    const unsigned w = warp_slot();
    return c.q[d * c.nq + ((sm_id() * 0x9E3779B1u + w * 0x85EBCA77u) >> 16) % c.nq];
}

__host__ __device__ inline size_t page_bytes(const cache& c) { return size_t(1) << c.shift; }

constexpr unsigned long long REF = 1ull << 32, LOC = 0xffffffffull;

// False for a page past the array (where[] ends there), with OUT_OF_RANGE in c.error.
__device__ inline bool in_range(const cache& c, uint64_t p)
{
    if (p < c.pages)
        return true;
    atomicCAS(c.error, 0, OUT_OF_RANGE);
    return false;
}

// A command sent for a page: its queue and ring position (see nvme_submit).
struct sent { nvme_queue* q; unsigned long long pos; };

// Sends one NVMe command between page (in range) and slot (L1 slot i: i; L2 slot j: n1 + j), on the page's drive.
// result: see nvme_submit.
__device__ inline sent send(const cache& c, uint8_t op, uint64_t page, uint32_t slot, unsigned* result = nullptr)
{
    const uint32_t d = page % c.nd, slots = c.n1 + c.n2;
    nvme_queue& q = queue(c, d);
    const unsigned long long pos = nvme_claim(q);  // first: see nvme_claim
    const uint64_t* bus = c.bus + (size_t) d * 2 * slots;
    return {&q, nvme_submit(q, pos, c.nsid[d], op, c.lba0[d] + page / c.nd * c.lbas, c.lbas, bus[slot], bus[slots + slot], result)};
}

// Waits for a sent command; returns its status (0: done). The first failure stays in c.error (see xmem::error).
__device__ inline unsigned taken(const cache& c, sent x, const unsigned* result = nullptr)
{
    const unsigned s = x.pos == NO_POS ? NOT_SENT : result ? nvme_result(*x.q, result) : nvme_take(*x.q, x.pos);
    if (s)
        atomicCAS(c.error, 0, s);
    return s;
}

// One NVMe command between page and slot, waited for in place; returns its status.
__device__ inline unsigned io(const cache& c, uint8_t op, uint64_t page, uint32_t slot)
{
    return in_range(c, page) ? taken(c, send(c, op, page, slot)) : OUT_OF_RANGE;
}

// n references on page p, wherever it is; returns its location. A page with references is not moved, so its
// data is read after this (read before, a slot recycled away from p and back would pass with stale data). acquire: for
// callers that read the page with plain loads, which this SM's L1 could serve from the slot's previous page (an acquire
// invalidates the L1; cursor::release's fence does too, but before the reference).
__device__ inline uint32_t ref(const cache& c, uint64_t p, unsigned n = 1, bool acquire = false)
{
    unsigned long long w;
    if (acquire)
        w = add_acquire(&c.where[p], n * REF);
    else
        w = atomicAdd(&c.where[p], n * REF);
    return (uint32_t) w;
}
__device__ inline void unref(const cache& c, uint64_t p, unsigned n = 1) { atomicAdd(&c.where[p], 0ull - n * REF); }

// Takes page p, found at location s with no references, for moving it (where[p] becomes BUSY).
__device__ inline bool lock(const cache& c, uint64_t p, uint32_t s)
{
    return atomicCAS(&c.where[p], (unsigned long long) s, (unsigned long long) BUSY) == s;
}

// Moves page p (BUSY) to location to, keeping the references readers hold for a moment and adding refs.
__device__ inline void publish(const cache& c, uint64_t p, uint32_t to, unsigned refs = 0)
{
    __threadfence();
    for (unsigned long long w = vload(c.where[p]);;) {
        const unsigned long long seen = atomicCAS(&c.where[p], w, ((w & ~LOC) + refs * REF) | to);
        if (seen == w)
            return;
        w = seen;
    }
}

// Makes claimed slot i hold page p with n references for the caller; used: the clock's second chance.
__device__ inline void install(const cache& c, uint32_t i, uint64_t p, unsigned n, bool used = true)
{
    c.l1_used[i] = used;
    c.l1_owner[i] = p + 1;
    publish(c, p, L1 | i, n);
}

// All lanes in mask copy one page; 8 loads in flight per lane (a lone thread is latency bound), and
// each load instruction covers consecutive 16-byte pieces across the lanes, so over PCIe it becomes whole
// 128-byte requests rather than one 32-byte sector per lane (EMOGI's merged vs strided pattern).
// sys: the SSD will read dst (a dirty page in host RAM), so the copy must be visible system-wide.
__device__ inline void copy_page(uint8_t* dst, const uint8_t* src, size_t bytes, unsigned mask, bool sys)
{
    const unsigned n = __popc(mask), r = __popc(mask & ((1u << lane_id()) - 1));
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    const size_t chunks = bytes / 16;
    for (size_t k = r; k < chunks; k += static_cast<size_t>(n * 8)) {
        uint4 v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const size_t at = k + static_cast<size_t>(u * n);  // u * n <= 7 * 32
            if (at < chunks)
                v[u] = __ldcg(s + at);
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const size_t at = k + static_cast<size_t>(u * n);
            if (at < chunks)
                __stcg(d + at, v[u]);
        }
    }
    sys ? __threadfence_system() : __threadfence();
    __syncwarp(mask);
}

// Counts an access to page p outside L1 (a hint: a lost update only blurs the count).
__device__ inline void seen(const cache& c, uint64_t p)
{
    const uint8_t f = vload(c.freq[p]);
    if (f < policy::FREQ_MAX)
        c.freq[p] = f + 1;
}

// For a warp that keeps finding no slot (one lane calls it, t0 = 0 at first): true once the cache has an error and
// the warp has waited TIMEOUT_NS. Slots kept by commands that timed out are never freed: when all are, it would wait
// forever; without an error every slot comes free again, so waiting is safe.
__device__ inline bool give_up(const cache& c, uint64_t& t0)
{
    const uint64_t t = now();
    if (!t0)
        t0 = t;
    return t - t0 > TIMEOUT_NS && vload(*c.error);
}

// A free L2 slot for page q, by clock: the policy says which pages the hand passes (l2_spare), how it ages the freq of
// each page it passes (aged) and whether a clean q (admit) enters at all, given the first page the hand meets; if
// not, returns CLAIMED. A dirty page whose write fails stays in its slot, dirty, and the hand moves on; once the
// cache has an error, dirty pages are passed over (their writes would fail too) for two turns of this warp's hand and
// only then dropped unwritten, a loss c.error already reports. One whose write timed out is dropped at once and its
// slot is never used again (kept in place with a reference, it could never be locked, and a reader promoting it would
// wait forever). When none is left, CLAIMED (see give_up); when two turns of the hand find none to take without an
// error (every slot a shadow, being promoted or read in place), NO_ROOM.
__device__ inline uint32_t l2_victim(const cache& c, unsigned mask, unsigned leader, uint64_t q, bool admit)
{
    enum : uint32_t { NOT_YET, TOOK, NOT_ADMITTED, NONE_NOW };  // the leader's outcome of a step
    const uint32_t two_turns = 2 * c.n2 + 64;
    uint64_t t0 = 0;
    for (uint32_t step = 0;; step++) {
        uint32_t j = 0, got = NOT_YET;
        if (lane_id() == leader) {
            j = atomicAdd(&c.hand[1], 1ull) % c.n2;
            const uint32_t o = vload(c.l2_owner[j]);
            const uint8_t h = vload(c.l2_hits[j]), f = o && o != CLAIMED ? vload(c.freq[o - 1]) : 0;
            const bool dirty = o && o != CLAIMED && vload(c.l2_dirty[j]), failed = vload(*c.error);
            const bool spare = policy::l2_spare(step, h & L2_REF, dirty);
            if (f)
                c.freq[o - 1] = policy::aged(f);
            if (o == 0)
                got = atomicCAS(&c.l2_owner[j], 0, CLAIMED) == 0 ? TOOK : NOT_YET;
            else if (o != CLAIMED && step == 0 && admit && !policy::admit(vload(c.freq[q]), f))
                got = NOT_ADMITTED;  // nothing evicted
            else if (o != CLAIMED && spare && (h & L2_REF))
                c.l2_hits[j] = h & ~L2_REF;
            else if (o != CLAIMED && !spare && (!dirty || !failed || step >= two_turns) &&
                     lock(c, o - 1, L2 | j)) {
                unsigned s = 0;
                __threadfence();  // after the lock: an in-place writer's flag, set before its reference went, is seen
                if (!dirty && vload(c.l2_dirty[j]))  // written in place after the load above: the hand comes back to it
                    s = 1;
                else if (dirty && !failed) {
                    __threadfence_system();  // in-place writes, fenced at GPU scope, before the SSD reads the page
                    s = io(c, NVME_WRITE, o - 1, c.n1 + j);
                    if (!s)
                        count(c, SSD_WRITES);
                }
                if (s && s != TIMEOUT)
                    publish(c, o - 1, L2 | j);  // not written: it stays, dirty
                else {  // timed out: the SSD may still read slot j, so it is never used again (left CLAIMED)
                    c.l2_owner[j] = CLAIMED;
                    publish(c, o - 1, SSD);
                    got = s ? NOT_YET : TOOK;
                }
            }
            if (!got && step >= two_turns && give_up(c, t0))
                got = NOT_ADMITTED;  // a dirty q is then dropped (evict_l1), a loss c.error already reports
            else if (!got && step >= two_turns && !vload(*c.error))
                got = NONE_NOW;  // two turns found none to take (shadows, promotions, readers)
        }
        got = shfl(mask, got, leader);
        if (got)
            return got == NOT_ADMITTED ? CLAIMED : got == NONE_NOW ? NO_ROOM : shfl(mask, j, leader);
    }
}

// Moves page q out of L1 slot i (claimed, no references) to L2, or to the SSD without a host tier or when L2 does not
// admit it (clean: its data is there). A shadow (the L2 slot q was promoted from; no one else can take it while q is
// not there) is reused: written back only if q is dirty. With no L2 slot to take (l2_victim's NO_ROOM) a dirty page is
// written from VRAM. A page whose read failed (BAD) is dropped; so is a dirty page written from VRAM whose write fails
// (no host tier, or no L2 slot: c.error reports it), unless the write timed out: the SSD may still read slot i, so q
// stays there, dirty, with a reference never given back (as a read that timed out keeps its slot). Returns false then
// (slot i is not free).
__device__ inline bool evict_l1(const cache& c, uint32_t i, uint32_t q, unsigned mask, unsigned leader)
{
    uint32_t to = SSD;
    unsigned s = 0;
    // The leader's reads decide for the warp: it rewrites both words below, and a lane that read them after that would
    // take another path, whose barriers on mask (matched by mask, not by place) would release the others out of step.
    // (Every lane loads, so no lane-dependent select: the variant that loaded in the leader only took 5 more registers.)
    const unsigned d = shfl(mask, unsigned{vload(c.l1_dirty[i])}, leader);
    const bool dirty = d == 1;
    bool from_vram = !c.n2 || d == BAD;  // BAD: never written (dirty is false)
    if (!from_vram) {
        const uint32_t shadow = shfl(mask, vload(c.l1_shadow[i]), leader);
        const uint32_t j = shadow ? shadow - 1 : l2_victim(c, mask, leader, q, !dirty);
        if (j == NO_ROOM)
            from_vram = true;  // no L2 slot now: a dirty page is written from VRAM, as without a host tier
        else if (j != CLAIMED) {
            if (dirty || !shadow)
                copy_page(c.l2 + ((size_t) j << c.shift), c.l1 + ((size_t) i << c.shift), page_bytes(c), mask, dirty);
            to = L2 | j;
            if (lane_id() == leader) {
                if (dirty || !shadow)
                    c.l2_dirty[j] = dirty;
                c.l2_hits[j] = 0;
                c.l2_owner[j] = q + 1;
                c.l1_shadow[i] = 0;
            }
        }
    }
    if (from_vram && lane_id() == leader && dirty) {
        s = io(c, NVME_WRITE, q, i);
        if (!s)
            count(c, SSD_WRITES);
    }
    if (lane_id() == leader && s == TIMEOUT) {
        c.l1_owner[i] = q + 1;
        publish(c, q, L1 | i, 1);
    } else if (lane_id() == leader) {
        c.l1_dirty[i] = 0;
        publish(c, q, to);
    }
    __syncwarp(mask);
    return shfl(mask, s, leader) != TIMEOUT;
}

// Claims an L1 slot by clock (the policy says which pages the hand passes: l1_spare), within 2 * n1 steps of the
// hand; q = the page still in it, locked (BUSY; it had no references) for the caller to move out, or CLAIMED if the
// slot was free.
// Returns CLAIMED when no slot could be taken (all claimed or referenced), so a warp never waits holding claims.
__device__ inline uint32_t l1_victim(const cache& c, unsigned mask, unsigned leader, uint32_t& q)
{
    for (uint32_t step = 0; step < 2 * c.n1; step++) {
        uint32_t i = 0, got = 0;
        q = CLAIMED;
        if (lane_id() == leader) {
            i = atomicAdd(&c.hand[0], 1ull) % c.n1;
            const uint32_t o = vload(c.l1_owner[i]);
            if (o == 0)
                got = atomicCAS(&c.l1_owner[i], 0, CLAIMED) == 0;
            else if (o != CLAIMED && policy::l1_spare(vload(c.l1_used[i])))
                c.l1_used[i] = 0;
            else if (o != CLAIMED && lock(c, o - 1, L1 | i)) {
                c.l1_owner[i] = CLAIMED;
                got = 1, q = o - 1;
            }
        }
        q = shfl(mask, q, leader);
        if (shfl(mask, got, leader))
            return shfl(mask, i, leader);
    }
    return CLAIMED;
}

// The SSD read of page p into claimed slot i ended with status s: the page goes in L1 with n references.
__device__ inline void filled(const cache& c, uint64_t p, uint32_t i, unsigned s, unsigned n)
{
    for (int r = 0; s && s < NOT_SENT && r < 2; r++)  // an error the SSD answered may pass on a retry
        s = io(c, NVME_READ, p, i);
    seen(c, p);
    if (s)  // served as it is until evicted (c.error tells), then dropped and read again when next used
        c.l1_dirty[i] = BAD;
    // after a timeout the SSD may still write slot i, so one more reference keeps it from being given to another page
    install(c, i, p, n + (s == TIMEOUT), policy::l1_fresh(c.n2));
}

enum { BUSY_NOW, IN_L1, IN_L2, CLAIMED_FOR_READ, NO_SLOT };

// One step of a warp's misses, for the page of head lane h (all lanes in mask call it): IN_L1 = the page is
// in L1 with the head's n references taken (already there, or just moved from L2 by the warp); IN_L2 = in_place and
// the page is in L2 held by readers (it cannot move while they hold it; they may wait on this warp across a barrier),
// so it is served there with the head's n references; CLAIMED_FOR_READ = slot i of head h is claimed and the page must
// be read from the SSD; BUSY_NOW = another warp is moving it; NO_SLOT = nothing can be evicted right now. The head's
// slot is in its i.
__device__ inline unsigned claim(const cache& c, uint64_t p, unsigned mask, unsigned h, uint32_t& i, unsigned n,
                                 bool acquire, bool in_place = false)
{
    const unsigned lane = lane_id();
    enum : uint32_t { NOTHING, HIT_L1, FILL, HIT_L2 };  // what lane h found
    uint32_t s = 0, act = NOTHING;
    if (lane == h) {
        s = (uint32_t) vload(c.where[p]);
        if ((s & TIER) == L1) {
            s = ref(c, p, n, acquire);
            act = (s & TIER) == L1 ? HIT_L1 : NOTHING;
            if (!act)
                unref(c, p, n);
        } else if ((s & TIER) != BUSY && lock(c, p, s))  // fails while L2 readers hold references
            act = FILL;
        else if (in_place && (s & TIER) == L2) {
            s = ref(c, p, n);
            act = (s & TIER) == L2 ? HIT_L2 : NOTHING;
            if (!act)
                unref(c, p, n);
        }
        if (act == HIT_L1 || act == HIT_L2) {
            i = s & ~TIER;
            count(c, act == HIT_L1 ? L1_HITS : L2_HITS);
        }
    }
    act = shfl(mask, act, h);
    s = shfl(mask, s, h);
    if (act != FILL)
        return act == HIT_L1 ? IN_L1 : act == HIT_L2 ? IN_L2 : BUSY_NOW;
    uint32_t q, slot = l1_victim(c, mask, h, q);
    const uint32_t j = s & ~TIER;
    if (slot != CLAIMED && q != CLAIMED && !evict_l1(c, slot, q, mask, h))
        slot = CLAIMED;  // q's write timed out: it keeps the slot
    if (slot == CLAIMED) {  // give the page back; the warp retries later
        if (lane == h)
            publish(c, p, s);
        return NO_SLOT;
    }
    if (lane == h)
        i = slot;
    if ((s & TIER) != L2)
        return CLAIMED_FOR_READ;
    copy_page(c.l1 + ((size_t) slot << c.shift), c.l2 + ((size_t) j << c.shift), page_bytes(c), mask, false);  // j: shadow
    if (lane == h) {
        seen(c, p);
        c.l1_dirty[slot] = vload(c.l2_dirty[j]);
        c.l1_shadow[slot] = j + 1;
        count(c, L2_HITS);
        install(c, slot, p, n);
    }
    __syncwarp(mask);
    return IN_L1;
}

// v once its load has returned: the shuffle needs the value, so the lane waits for the load before the warp syncs
// and the reference goes (a load still in flight would read the slot after an evictor refilled it; a fence does
// the same at a fraction of the L1-hit throughput).
template <class T> __device__ inline T landed(T v)
{
    static_assert(sizeof(T) <= 8, "scalar T");
    unsigned long long b = 0;
    memcpy(&b, &v, sizeof(T));
    b = shfl(__activemask(), b, lane_id());
    memcpy(&v, &b, sizeof(T));
    return v;
}

// Element `byte` of the page in slot i of L1 (or of L2: in place, over PCIe).
template <class T>
__device__ inline void touch(const cache& c, uint32_t i, uint64_t byte, T& v, bool store, bool l2 = false)
{
    volatile T* x = reinterpret_cast<volatile T*>((l2 ? c.l2 : c.l1) + (static_cast<size_t>(i) << c.shift) + (byte & (page_bytes(c) - 1)));
    if (store) {
        *x = v;
        if (l2 || vload(c.l1_dirty[i]) != BAD)  // the rest of a page that was not read is not data to write back
            (l2 ? c.l2_dirty : c.l1_dirty)[i] = 1;
        __threadfence();  // the data before the reference goes: an evictor copies it next
    } else
        v = landed((T) *x);
}

// Element idx of an array of scalar T (past the array: nothing done, OUT_OF_RANGE); any subset of a warp may call. Hits
// are looked up by all lanes at once and released; then the warp moves missing pages one at a time (L2 pages are used
// and released at once) and keeps several SSD reads in flight together. KEEP (for cursor): each lane keeps one
// reference on its page, at `slot` (an L1 slot, or L2 | j for a page read in place; taken by the head for its group in
// one atomic; each lane gives its own back, so lanes may diverge later). If the warp has to wait for a slot they are
// dropped (slot CLAIMED), so warps that each hold some pages cannot block one another. A warp that gives up waiting
// for a slot (give_up) does nothing for the lanes still missing, as past the array, and gives them slot BUSY. use: what
// the caller does with the page.
enum page_use : uint8_t {
    ELEMENT,    // an element: an L2 page is read in place until it earns promotion
    WHOLE,      // reads all of it: an L2 page is promoted at once (reading it in place would move as many bytes)
    OVERWRITE,  // writes all of it: as WHOLE, and a page in neither tier gets a slot without an SSD read
};
template <class T, bool KEEP = false>
__device__ inline void access(const cache& c, uint64_t idx, T& v, bool store, uint32_t& slot, page_use use = ELEMENT)
{
    const uint64_t byte = idx * sizeof(T), p = byte >> c.shift;
    if (!KEEP && !in_range(c, p)) {  // the cursor checks before it takes; a second check slows its hit path
        slot = CLAIMED;
        return;
    }
    const unsigned mask = __activemask(), lane = lane_id();
    const unsigned group = __match_any_sync(mask, p), head = first_lane(group);  // lanes on the same page
    // SSD reads a warp keeps in flight: its share of L1 (each holds a claimed slot), between 4 and 32
    const unsigned batch = max(4u, min(32u, c.n1 / (8 * (gridDim.x * blockDim.x / 32 + 1))));
    const unsigned refs = KEEP ? __popc(group) : 1;
    uint32_t i = CLAIMED;
    bool in_l2 = false;
    uint8_t h, f = policy::FREQ_MAX;  // f: p's freq when L2 serves it, loaded beside the element and counted after it
    if (lane == head) {
        const uint32_t s = ref(c, p, refs, use == WHOLE);  // pinned wherever it is; let go below unless it is used
        if ((s & TIER) == L1) {
            i = s & ~TIER;
            if (!c.l1_used[i])
                c.l1_used[i] = 1;
        } else {
            const bool l2_element = (s & TIER) == L2 && use == ELEMENT;
            if (l2_element)
                h = vload(c.l2_hits[s & ~TIER]);
            if (l2_element && h % L2_REF < policy::PROMOTE) {
                i = s & ~TIER, in_l2 = true;
                c.l2_hits[i] = (h + min(VISIT_MAX, policy::visit(KEEP, refs))) | L2_REF;  // a lost update only delays the promotion
                f = vload(c.freq[p]);
            } else
                unref(c, p, refs);
        }
    }
    i = shfl(mask, i, head);
    in_l2 = shfl(mask, in_l2, head);
    const unsigned hits = ballot(mask, lane == head && i != CLAIMED && !in_l2),
                   l2hits = ballot(mask, lane == head && in_l2);
    if (lane == first_lane(mask) && hits)
        count(c, L1_HITS, __popc(hits));
    if (lane == first_lane(mask) && l2hits)
        count(c, L2_HITS, __popc(l2hits));
    if (i != CLAIMED)
        touch(c, i, byte, v, store, in_l2);
    __syncwarp(mask);
    if (lane == head && f < policy::FREQ_MAX)
        c.freq[p] = f + 1;
    if (lane == head && !KEEP && i != CLAIMED)
        unref(c, p);
    uint64_t t0 = 0;  // when the warp began finding no slot (see give_up)
    for (unsigned miss = ballot(mask, lane == head && i == CLAIMED); miss;) {
        unsigned got = 0, reads = 0;
        for (unsigned t = miss; t && __popc(reads) < batch; t &= t - 1) {
            const unsigned h = first_lane(t), r = claim(c, p, mask, h, i, refs, use == WHOLE, use == ELEMENT);
            if (r == NO_SLOT)
                break;
            if (r == IN_L1 || r == IN_L2) {  // use it and let it go at once, so the warp never pins many slots
                const uint32_t s = shfl(mask, i, h);
                if (head == h)
                    touch(c, s, byte, v, store, r == IN_L2);
                if (lane == h)
                    in_l2 = r == IN_L2;
                __syncwarp(mask);
                if (!KEEP && lane == h)
                    unref(c, p);
                got |= 1u << h;
            } else if (r == CLAIMED_FOR_READ)
                reads |= 1u << h;
        }
        if (reads >> lane & 1) {  // the warp's SSD reads, all in flight together
            unsigned s = 0;
            if (use != OVERWRITE) {
                s = io(c, NVME_READ, p, i);
                if (s != NOT_SENT)
                    count(c, SSD_READS);
            }
            filled(c, p, i, s, refs);
        }
        const uint32_t s = __shfl_sync(mask, i, head);
        if (reads >> head & 1)
            touch(c, s, byte, v, store);
        __syncwarp(mask);
        if (!KEEP && reads >> lane & 1)
            unref(c, p);
        miss &= ~(got | reads);
        if (got | reads)
            t0 = 0;
        else if (miss) {
            if (KEEP && lane == head && i != CLAIMED) {  // never wait holding pages: the slot another warp needs
                unref(c, p, refs);
                i = CLAIMED;
            }
            bool stop = false;
            if (lane == first_lane(mask))
                stop = give_up(c, t0);
            if (shfl(mask, stop, first_lane(mask))) {
                if (miss >> lane & 1)
                    i = BUSY;  // nothing done for its group
                break;
            }
            __nanosleep(256);
        }
    }
    slot = __shfl_sync(mask, in_l2 ? L2 | i : i, head);  // L2 | CLAIMED is CLAIMED
}

// Reads (store false) or writes (store true) element idx, chosen per lane, in one warp-wide call. Prefer this
// to lanes that diverge into separate read and write calls: each group then copies pages with only its own
// lanes and waits apart (mixed reads and writes on the VM ran 4.5x slower that way).
template <class T> __device__ inline void access(const cache& c, uint64_t idx, T& v, bool store)
{
    uint32_t slot;
    access(c, idx, v, store, slot);
}

template <class T> __device__ inline T read(const cache& c, uint64_t idx)
{
    T v;
    uint32_t slot;
    access(c, idx, v, false, slot);
    return v;
}

template <class T> __device__ inline void write(const cache& c, uint64_t idx, T v)
{
    uint32_t slot;
    access(c, idx, v, true, slot);
}

// A lane's hold on the page it last read through it, so reading it again needs no lookup and no atomics
// (BaM's reference reuse). Each lane holds its own reference, so lanes may diverge between reads; lanes that move
// together take and give back references in one atomic per page. A page in L2 is held and read there (promoting
// it first would make every warp on it wait for the copy). L1 and L2 need more slots than the distinct pages that
// warps holding cursors keep. An element read of a page held in place is served in place even past PROMOTE (the page
// cannot move while held), but page() and fill() wait until every holder lets go: never call them for a page that
// another lane or warp holds in place while that holder waits for this one (a warp or block barrier).
class cursor {
public:
    __device__ explicit cursor(const cache& c) : c_(c) {}
    __device__ ~cursor() { release(); }
    cursor(const cursor&) = delete;  // a copy would give the page's references back twice
    cursor& operator=(const cursor&) = delete;
    template <class T> __device__ T read(uint64_t idx)
    {
        const uint64_t byte = idx * sizeof(T);
        if (byte >> c_.shift == page_)
            return *reinterpret_cast<volatile T*>(data_ + (byte & (page_bytes(c_) - 1)));
        T v{};
        if (in_range(c_, byte >> c_.shift))
            take(idx, v, ELEMENT);
        return v;
    }

    // The page holding element idx, held as by read and brought into L1, for the caller's own loads over all of it
    // (e.g. 16-byte vectors, close to plain VRAM speed); returns its first element (nullptr past the array, or
    // when the warp gave up waiting for a slot: see access). No kernel may write the page meanwhile.
    template <class T> __device__ const T* page(uint64_t idx)
    {
        const uint64_t byte = idx * sizeof(T);
        uint8_t v;
        if (!in_range(c_, byte >> c_.shift))
            return nullptr;
        while (byte >> c_.shift != page_ || in_l2_)  // a page held in place in L2 is taken again, into L1
            if (!take(byte, v, WHOLE))  // retried while L1 has no slot to give
                return nullptr;
        return reinterpret_cast<const T*>(data_);
    }

    // The page holding element idx if it is in L1 now, held as by page; nullptr (holding nothing) otherwise, for a
    // caller with other work to do before it waits on page(). Any subset of a warp may call.
    template <class T> __device__ const T* try_page(uint64_t idx)
    {
        const uint64_t p = idx * sizeof(T) >> c_.shift;
        if (p == page_ && !in_l2_)
            return reinterpret_cast<const T*>(data_);
        release();
        if (!in_range(c_, p))
            return nullptr;
        const unsigned mask = __activemask(), g = __match_any_sync(mask, p), head = first_lane(g);
        uint32_t s = 0;
        if (lane_id() == head) {
            s = ref(c_, p, __popc(g), true);
            if ((s & TIER) != L1)
                unref(c_, p, __popc(g));
            else if (!c_.l1_used[s & ~TIER])
                c_.l1_used[s & ~TIER] = 1;
        }
        s = shfl(mask, s, head);
        const unsigned hits = ballot(mask, lane_id() == head && (s & TIER) == L1);
        if (hits && lane_id() == first_lane(mask))
            count(c_, L1_HITS, __popc(hits));
        if ((s & TIER) != L1)
            return nullptr;
        page_ = p, data_ = c_.l1 + ((size_t) (s & ~TIER) << c_.shift), in_l2_ = false;
        return reinterpret_cast<const T*>(data_);
    }

    // The page holding element idx, held as by page and marked dirty, for the caller to overwrite whole with its own
    // stores before the cursor moves on (appends, output pages): one not cached is not read from the SSD first.
    // nullptr as for page.
    template <class T> __device__ T* fill(uint64_t idx)
    {
        const uint64_t byte = idx * sizeof(T);
        uint8_t v = 0;
        if (!in_range(c_, byte >> c_.shift))
            return nullptr;
        do
            if (!take(byte, v, OVERWRITE))
                return nullptr;
        while (byte >> c_.shift != page_);
        return reinterpret_cast<T*>(data_);
    }

private:
    static constexpr uint64_t NONE = ~0ull;

    // Holds element idx's page (writing v there to OVERWRITE it, which marks it dirty); false if the warp gave up.
    template <class T> __device__ bool take(uint64_t idx, T& v, page_use use)
    {
        release();
        uint32_t slot;
        access<T, true>(c_, idx, v, use == OVERWRITE, slot, use);
        page_ = slot == CLAIMED || slot == BUSY ? NONE : idx * sizeof(T) >> c_.shift;  // CLAIMED: let go to wait
        in_l2_ = (slot & TIER) == L2;
        data_ = in_l2_ ? c_.l2 + ((size_t) (slot & ~TIER) << c_.shift) : c_.l1 + ((size_t) slot << c_.shift);
        return slot != BUSY;
    }

    __device__ void release()
    {
        __threadfence();  // this lane's reads of the page have returned (see landed)
        const unsigned g = __match_any_sync(__activemask(), page_);
        if (page_ != NONE && lane_id() == first_lane(g))
            unref(c_, page_, __popc(g));
        page_ = NONE;
    }

    const cache& c_;
    uint64_t page_ = NONE;
    uint8_t* data_ = nullptr;  // the page, in L1 or L2 (in_l2_)
    bool in_l2_ = false;
};

// A warp's read-ahead (AGILE's asynchronous read): start() sends the SSD reads of the lanes' pages and returns, the
// lanes compute meanwhile, and finish() (also the destructor) waits for the reads and leaves the pages in L1, unheld,
// to be read as usual. A hint: nothing is sent for a page that is cached, being moved, past the array, or when no slot
// is free. The reads hold no command id or queue entry past their completion (whoever reaps it frees them), so any
// number may be outstanding. Until finish() the pages' slots stay claimed and a warp that needs one of the pages waits
// for this one, so between start() and finish() the warp must not use the cache, except pages its cursor holds.
// start() itself may wait: making room can move a page to L2 or write a dirty one back first.
class ahead {
public:
    __device__ explicit ahead(const cache& c) : c_(c) {}
    __device__ ~ahead() { finish(); }
    ahead(const ahead&) = delete;  // a copy would put the page in L1 twice
    ahead& operator=(const ahead&) = delete;

    // The page of element idx, chosen per lane; any subset of a warp may call.
    template <class T> __device__ void start(uint64_t idx)
    {
        finish();
        const uint64_t p = idx * sizeof(T) >> c_.shift;
        const unsigned mask = __activemask(), lane = lane_id(), head = first_lane(__match_any_sync(mask, p));
        const bool on_ssd = lane == head && p < c_.pages && (uint32_t) vload(c_.where[p]) == SSD;
        for (unsigned t = ballot(mask, on_ssd); t; t &= t - 1) {
            const unsigned h = first_lane(t);
            uint32_t i = CLAIMED;
            const unsigned r = claim(c_, p, mask, h, i, 1, false);
            if (lane == h && r == IN_L1)  // cached meanwhile: claim took a reference
                unref(c_, p);
            if (lane == h && r == CLAIMED_FOR_READ) {
                c_.l1_ahead[i] = 0;
                page_ = p, slot_ = i, sent_ = send(c_, NVME_READ, p, i, &c_.l1_ahead[i]);
            }
            __syncwarp(mask);  // the sender waited alone: left apart, the lanes would compute one group after another
        }
    }

    __device__ void finish()
    {
        const unsigned mask = __activemask();
        if (page_ != NONE) {
            const unsigned s = taken(c_, sent_, &c_.l1_ahead[slot_]);
            if (s != NOT_SENT)
                count(c_, SSD_READS);
            filled(c_, page_, slot_, s, 0);
            page_ = NONE;
        }
        __syncwarp(mask);  // each lane waited for its own read: as in start
    }

private:
    static constexpr uint64_t NONE = ~0ull;
    const cache& c_;
    uint64_t page_ = NONE;  // the page this lane sent a read for
    uint32_t slot_ = 0;
    sent sent_{};
};

// Dirty L1 pages move to L2; without a host tier they are written to the SSD and stay in L1, clean (dirty if the
// write failed). One warp per slot.
__global__ void flush_l1(cache c)
{
    const unsigned warps = gridDim.x * blockDim.x / WARP;
    for (uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) / WARP; i < c.n1; i += warps) {
        uint32_t o = 0, got = 0, bad = 0;  // lane 0 reads and decides for the warp (see evict_l1)
        if (lane_id() == 0) {
            o = vload(c.l1_owner[i]);
            if (o && o != CLAIMED && vload(c.l1_dirty[i]) && lock(c, o - 1, L1 | i))
                got = 1, bad = vload(c.l1_dirty[i]) == BAD, c.l1_owner[i] = CLAIMED;
        }
        if (!__shfl_sync(~0u, got, 0))
            continue;
        o = __shfl_sync(~0u, o, 0);
        if (c.n2 || __shfl_sync(~0u, bad, 0)) {
            if (evict_l1(c, i, o - 1, ~0u, 0) && lane_id() == 0)  // false: a write timed out, the page keeps the slot
                atomicExch(&c.l1_owner[i], 0u);
        } else if (lane_id() == 0) {
            const unsigned s = io(c, NVME_WRITE, o - 1, i);
            if (!s) {
                count(c, SSD_WRITES);
                c.l1_dirty[i] = 0;
            }
            c.l1_owner[i] = o;
            publish(c, o - 1, L1 | i, s == TIMEOUT);  // see evict_l1
        }
    }
}

// Dirty L2 pages are written to the SSD and stay in L2, clean (dirty if the write failed).
__global__ void flush_l2(cache c)
{
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < c.n2; j += gridDim.x * blockDim.x) {
        const uint32_t o = vload(c.l2_owner[j]);
        if (o && o != CLAIMED && vload(c.l2_dirty[j]) && lock(c, o - 1, L2 | j)) {
            __threadfence_system();  // see l2_victim
            const unsigned s = io(c, NVME_WRITE, o - 1, c.n1 + j);
            if (!s) {
                count(c, SSD_WRITES);
                c.l2_dirty[j] = 0;
            }
            if (s == TIMEOUT) {  // see l2_victim
                c.l2_owner[j] = CLAIMED;
                publish(c, o - 1, SSD);
            } else
                publish(c, o - 1, L2 | j);  // failed: it stays dirty for a later flush
        }
    }
}

// Commits each drive's volatile write cache, after the writes before it completed. One thread per drive.
__global__ void flush_ssd(cache c)
{
    if (const unsigned s = nvme_io(c.q[static_cast<size_t>(threadIdx.x * c.nq)], c.nsid[threadIdx.x], NVME_FLUSH, 0, 1, 0, 0))
        atomicCAS(c.error, 0, s);
}

// Writes every dirty page to its SSD and makes it durable (NVMe Flush); run when no kernel is accessing the cache.
inline void flush(const cache& c, cudaStream_t s)
{
    flush_l1<<<(c.n1 + 7) / 8, 256, 0, s>>>(c);
    if (c.n2)
        flush_l2<<<(c.n2 + 255) / 256, 256, 0, s>>>(c);
    flush_ssd<<<1, c.nd, 0, s>>>(c);
}

// The first failed I/O's status since the cache was made: 0 none, TIMEOUT, NOT_SENT, OUT_OF_RANGE, else the NVMe
// status (TIMEOUT also if it cannot be read). After one, data read through the cache may be wrong (a page whose read
// failed is served until evicted) and a dirty page may have been dropped unwritten; the app should stop and report it.
inline unsigned error(const cache& c)
{
    unsigned e = 0;
    return cudaMemcpy(&e, c.error, sizeof(e), cudaMemcpyDeviceToHost) == cudaSuccess ? e : TIMEOUT;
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

// Logs CUDA's GPUDirect RDMA writes ordering of the current GPU: below OWNER (100) a running kernel may see a peer's
// writes out of order, so a page could be read stale after its completion (xmem does not flush reads yet).
inline void log_write_ordering()
{
    int dev = 0, v = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrGPUDirectRDMAWritesOrdering, dev);
    fprintf(stderr, "xmem: GPU %d GPUDirect RDMA writes ordering %d (%s)\n", dev, v,
            v >= cudaGPUDirectRDMAWritesOrderingOwner ? "in order for this GPU"
                                                       : "none: peer writes may be seen out of order");
}

// Page bytes (a power of two from 512 B to 64 KiB, unset: 4 KiB; not below the drive's block) as a shift.
inline uint32_t page_shift_of(std::optional<uint64_t> bytes)
{
    const uint64_t b = bytes.value_or(MPS);
    if (b < 512 || b > uint64_t{PRP_LIST} / 8 * MPS || (b & (b - 1)))
        throw std::runtime_error("xmem: XMEM_PAGE must be a power of two from 512 to 65536");
    return __builtin_ctzl(b);
}

// Page size from XMEM_PAGE, as a shift.
inline uint32_t page_shift() { return page_shift_of(env_opt("XMEM_PAGE")); }

// 4 KiB pieces of memory that n slots take (pages under 4 KiB share them).
inline size_t pieces(const cache& c, size_t n)
{
    return (n * page_bytes(c) + MPS - 1) / MPS;
}

// Host RAM the PRP lists need: none up to 8 KiB pages (PRP1 and PRP2 cover them), else PRP_LIST per slot and drive.
inline size_t prp_list_bytes(const cache& c)
{
    return c.shift > 13 ? (size_t{PRP_LIST} * c.nd * (c.n1 + c.n2) + MPS - 1) / MPS * MPS : 0;
}

// Uploads each slot's PRP1 and PRP2 for every drive (nd, n1, n2, shift set). piece: per drive, as it addresses them,
// every 4 KiB piece of the L1 slots' memory, then of the L2 slots' (pieces(c, n1) and pieces(c, n2)); a page under
// 4 KiB is one piece's part (PRP1 with an offset). lists: prp_list_bytes(c) of host RAM for the PRP lists; lists_bus:
// per drive, the address of each of its 4 KiB pieces.
inline cudaError_t set_slots(cache& c, const std::vector<uint64_t>& piece, uint64_t* lists, const uint64_t* lists_bus)
{
    const size_t page = page_bytes(c), n = page / MPS, slots = c.n1 + c.n2, per = piece.size() / c.nd;
    const size_t list_pieces = prp_list_bytes(c) / MPS;
    std::vector<uint64_t> v(2 * slots * c.nd);
    for (size_t d = 0; d < c.nd; d++)
        for (size_t s = 0; s < slots; s++) {
            const size_t at = (s < c.n1 ? s : s - c.n1) * page, k = d * per + (s < c.n1 ? 0 : pieces(c, c.n1)) + at / MPS;
            const size_t list = (d * slots + s) * PRP_LIST;  // this drive's list for the slot holds its own addresses
            uint64_t* prp = &v[d * 2 * slots + s];
            prp[0] = piece[k] + at % MPS;
            if (n == 2)
                prp[slots] = piece[k + 1];
            else if (n > 2) {
                std::copy(&piece[k + 1], &piece[k + n], lists + list / 8);
                prp[slots] = lists_bus[d * list_pieces + list / MPS] + list % MPS;
            }
        }
    uint64_t* bus;
    if (cudaError_t e = cudaMalloc(&bus, v.size() * 8))
        return e;
    c.bus = bus;
    return cudaMemcpy(bus, v.data(), v.size() * 8, cudaMemcpyHostToDevice);
}

// Bytes of each array alloc_state allocates, in its order, for pages pages and n1 / n2 slots.
inline std::array<size_t, 13> state_arrays(uint64_t pages, size_t n1, size_t n2)
{
    return {pages * 8, pages, n1 * 4, n1 * 4, n1, n1, n1 * 4, n2 * 4, n2, n2, 16, 32ul * SHARDS, 4};
}

// VRAM the cache state takes: alloc_state's arrays (16 B aligned each) and set_slots' PRP1 and PRP2 of every slot,
// per drive; for sizing the tiers before the cache exists.
inline size_t state_bytes(uint64_t pages, size_t n1, size_t n2, size_t nd)
{
    size_t total = 16 * nd * (n1 + n2);
    for (size_t b : state_arrays(pages, n1, n2))
        total += (b + 15) / 16 * 16;
    return total;
}

// Allocates the zeroed GPU state for a cache over pages logical pages (n1, n2 set).
inline cudaError_t alloc_state(cache& c, uint64_t pages)
{
    // owners hold page + 1 below CLAIMED; where[] holds a slot below the tier bits
    if (pages >= CLAIMED || c.n1 >= L1 || c.n2 >= L1)
        return cudaErrorInvalidValue;
    c.pages = pages;
    void** field[] = {(void**) &c.where, (void**) &c.freq, (void**) &c.l1_owner, (void**) &c.l1_shadow,
                      (void**) &c.l1_used, (void**) &c.l1_dirty, (void**) &c.l1_ahead, (void**) &c.l2_owner,
                      (void**) &c.l2_dirty,
                      (void**) &c.l2_hits, (void**) &c.hand, (void**) &c.count, (void**) &c.error};
    const std::array<size_t, 13> bytes = state_arrays(pages, c.n1, c.n2);
    size_t total = 0;
    for (size_t b : bytes)
        total += (b + 15) / 16 * 16;
    uint8_t* m;
    if (cudaError_t e = cudaMalloc(&m, total))
        return e;
    for (int k = 0; k < 13; k++) {
        *field[k] = m;
        m += (bytes[k] + 15) / 16 * 16;
    }
    return cudaMemset(m - total, 0, total);
}

// Frees what alloc_state and set_slots allocated (alloc_state's arrays are one block starting at where).
inline void free_state(cache& c)
{
    cudaFree(c.where);
    cudaFree((void*) c.bus);
    c.where = nullptr, c.bus = nullptr;
}

// Warm start: L2 slots 0..m-1 already hold logical pages page[0..m-1] (written into c.l2 by the caller). dirty: the SSD
// does not hold them (they reach it only if evicted or flushed). The L2 hand starts at m, so free slots go first. Call
// after alloc_state and before any kernel uses the cache.
inline cudaError_t adopt_l2(const cache& c, const uint64_t* page, uint32_t m, bool dirty)
{
    if (m > c.n2)
        return cudaErrorInvalidValue;
    std::vector<unsigned long long> where(c.pages, 0);
    std::vector<uint32_t> owner(m);
    for (uint32_t j = 0; j < m; j++) {
        if (page[j] >= c.pages || where[page[j]])  // past the array or twice: two slots would own one page
            return cudaErrorInvalidValue;
        where[page[j]] = L2 | j, owner[j] = (uint32_t) page[j] + 1;
    }
    const unsigned long long hand = c.n2 ? m % c.n2 : 0;
    if (cudaError_t e = cudaMemcpy(c.where, where.data(), c.pages * 8, cudaMemcpyHostToDevice))
        return e;
    if (cudaError_t e = cudaMemcpy(c.l2_owner, owner.data(), m * 4ull, cudaMemcpyHostToDevice))
        return e;
    if (cudaError_t e = cudaMemset(c.l2_dirty, dirty, m))
        return e;
    return cudaMemcpy(c.hand + 1, &hand, 8, cudaMemcpyHostToDevice);
}

}  // namespace xmem
