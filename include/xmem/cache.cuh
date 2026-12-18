// Pages of a large array live in VRAM slots (L1), pinned host RAM slots (L2, a victim tier) or on the SSD.
// Each lane looks up its own page; lanes that miss share one fill per page (docs/design.md, "Access", "Eviction").
// Dirty pages reach the SSD from host RAM when there is an L2, else from VRAM.
#pragma once
#include <array>
#include <cstring>
#include <vector>

#include "xmem/core/backend.h"
#include "xmem/core/cuda_compat.h"
#include "xmem/policy.cuh"

namespace xmem {

constexpr uint32_t SSD = 0, L1 = 1u << 30, L2 = 2u << 30, BUSY = 3u << 30, TIER = 3u << 30, CLAIMED = ~0u;
constexpr uint32_t NO_ROOM = CLAIMED - 1;  // l2_victim: no L2 slot can be taken now
constexpr uint32_t ZERO = SSD | 1;  // where[]: a page never written: it reads as zeros and has no copy anywhere
constexpr unsigned ERROR_WORDS = 2;  // error: [0] the first failed I/O's status, [1] misuses
constexpr unsigned SHARDS = 128;  // counter sets, one per SM (mod SHARDS), so hits do not contend on one address
constexpr uint8_t L2_REF = 0x80;  // l2_hits bit: hit since the L2 hand last passed
constexpr unsigned VISIT_MAX = 32;  // the most hits one visit adds: PROMOTE (<= 96) plus one visit fits l2_hits' 7 bits
constexpr uint8_t BAD = 2;        // l1_dirty: the page's read failed: never written back or kept in L2
constexpr uint8_t ZEROS = 3;      // l1_dirty: filled from the page of zeros and not written since: evicted, it is ZERO
enum { L1_HITS, L2_HITS, SSD_READS, SSD_WRITES };

struct tiers {                 // the cache's own state, inside basic_cache
    uint64_t pages = 0;                  // logical pages; io() refuses others, so no move leaves the device's span
    uint32_t shift = 0;                  // page = 1 << shift bytes, 512 B to 64 KiB
    uint32_t n1 = 0, n2 = 0;             // n2 = 0: no host tier, dirty pages are written from VRAM
    uint8_t* l1 = nullptr;               // n1 pages of VRAM
    uint8_t* l2 = nullptr;               // n2 pages of host RAM mapped into the GPU
    // GPU state, zeroed: every page starts on the device
    unsigned long long* where = nullptr; // per page: references << 32 | tier | slot; one atomic finds a page and pins it
    uint8_t* freq = nullptr;             // per page: accesses outside L1, halved when the L2 hand passes (admission to L2)
    uint32_t* l1_owner = nullptr;        // per slot: page + 1, 0 free, CLAIMED
    uint32_t* l1_shadow = nullptr;       // per slot: L2 slot + 1 still holding the page's copy (it came from there), 0 none
    uint8_t* l1_used = nullptr;          // second chance for the clock
    uint8_t* l1_dirty = nullptr;         // dirty flags are read with vload: another SM's L1 may hold a stale copy
    unsigned* l1_ahead = nullptr;        // per slot: status + 1 of the read sent ahead into it, 0 until its completion is reaped
    uint32_t* l2_owner = nullptr;
    uint8_t* l2_dirty = nullptr;
    uint8_t* l2_hits = nullptr;          // in-place accesses since the page came to this slot, | L2_REF
    unsigned long long* hand = nullptr;  // [2] clock hands
    unsigned long long* count = nullptr; // [SHARDS][4] L1_HITS .. SSD_WRITES; sum with counters()
    unsigned* error = nullptr;           // [0] the first failed I/O's status (xmem::error); [1] misuses (xmem::misuse)
};

struct zero_page {                 // a cache whose policy has never-written pages: what such a page first holds
    const uint8_t* zeros = nullptr;
};
struct no_zero_page {};

// A cache: its tiers and a backend's state. Policy decides what stays where (policy.cuh), Backend moves pages between
// a device and the slots (backend.h); both are resolved at compile time. Passed by value to kernels.
template <class Policy, class Backend> struct basic_cache : tiers, std::conditional_t<zero_pages<Policy>, zero_page, no_zero_page> {
    static_assert(is_policy<Policy>, "Policy: see clock_policy (policy.cuh)");
    static_assert(is_backend<Backend>, "Backend: see backend.h");
    static_assert(Policy::PROMOTE <= 96, "l2_hits counts up to PROMOTE - 1 + 32 below L2_REF");
    using policy = Policy;
    using backend = Backend;
    typename Backend::state dev{};  // the backend's side of the device
    basic_cache() = default;
    // The same cache under another policy, for a caller that owns the cache (one policy per cache at a time).
    template <class Other> explicit basic_cache(const basic_cache<Other, Backend>& c) : tiers(c), dev(c.dev) {}
};

// The lanes of mask where pred holds. Masked here: with another group's call running at once, the intrinsic's result
// can name that group's lanes, and a wait for such a lane never ends.
__device__ inline unsigned ballot(unsigned mask, bool pred) { return __ballot_sync(mask, pred) & mask; }

// __syncwarp(mask); CHECK: every lane of mask must have come from the same barrier (site).
template <bool CHECK = false> __device__ inline void barrier(unsigned mask, unsigned site)
{
    __syncwarp(mask);
    if constexpr (CHECK) {
        int same = 0;
        (void) __match_all_sync(mask, site, &same);
        if (!same)
            __trap();
    }
}

// The intrinsics take lane numbers as int; ours are unsigned.
__device__ inline unsigned first_lane(unsigned mask) { return __ffs(static_cast<int>(mask)) - 1; }
template <class T> __device__ inline T shfl(unsigned mask, T v, unsigned lane) { return __shfl_sync(mask, v, static_cast<int>(lane)); }

__device__ inline void count(const tiers& c, int k, unsigned long long n = 1)
{
    atomicAdd(&c.count[sm_id() % SHARDS * 4 + k], n);
}

__host__ __device__ inline size_t page_bytes(const tiers& c) { return size_t(1) << c.shift; }

constexpr unsigned long long REF = 1ull << 32, LOC = 0xffffffffull;

// Whether page p has never been written (it reads as zeros); a hint while kernels may write it.
template <class P, class B> __device__ inline bool never_written(const basic_cache<P, B>& c, uint64_t p)
{
    static_assert(zero_pages<P>, "never-written pages: with_zero_pages<Policy>");
    return static_cast<uint32_t>(vload(c.where[p])) == ZERO;
}

// Counts a misuse a container refused (an index past its array): the run goes on, xmem::misuse reports it. Out of
// line, so the error path takes nothing from its callers' hit path. error: the cache's error words.
static __device__ __noinline__ void misused(unsigned* error) { atomicAdd(error + 1, 1u); }

// False for a page past the array (where[] ends there), with OUT_OF_RANGE in c.error.
__device__ inline bool in_range(const tiers& c, uint64_t p)
{
    if (p < c.pages)
        return true;
    atomicCAS(c.error, 0, OUT_OF_RANGE);
    return false;
}

enum class rw : uint8_t { read, write };  // device -> slot, slot -> device

// The first failure stays in c.error (see xmem::error); returns s.
__device__ inline unsigned noted(const tiers& c, unsigned s)
{
    if (s)
        atomicCAS(c.error, 0, s);
    return s;
}

// One move between page and slot (L1 slot i: i; L2 slot j: n1 + j), waited for in place; returns its status. A write
// to a read-only backend never starts (NOT_SENT).
template <class P, class B> __device__ inline unsigned io(const basic_cache<P, B>& c, rw m, uint64_t page, uint32_t slot)
{
    if (!in_range(c, page))
        return OUT_OF_RANGE;
    if (m == rw::read)
        return noted(c, B::wait(c.dev, B::submit_read(c.dev, page, slot)));
    else if constexpr (can_write<B>)
        return noted(c, B::wait(c.dev, B::submit_write(c.dev, page, slot)));
    else
        return noted(c, NOT_SENT);
}

// n references on page p, wherever it is; returns its location. A page with references is not moved, so read its data
// after this call. acquire: for plain loads, which this SM's L1 could serve from the slot's previous page.
__device__ inline uint32_t ref(const tiers& c, uint64_t p, unsigned n = 1, bool acquire = false)
{
    unsigned long long w;
    if (acquire)
        w = add_acquire(&c.where[p], n * REF);
    else
        w = atomicAdd(&c.where[p], n * REF);
    return (uint32_t) w;
}
__device__ inline void unref(const tiers& c, uint64_t p, unsigned n = 1) { atomicAdd(&c.where[p], 0ull - n * REF); }

// Takes page p, found at location s with no references, for moving it (where[p] becomes BUSY).
__device__ inline bool lock(const tiers& c, uint64_t p, uint32_t s)
{
    return atomicCAS(&c.where[p], (unsigned long long) s, (unsigned long long) BUSY) == s;
}

// Moves page p (BUSY) to location to, keeping the references readers hold for a moment and adding refs.
__device__ inline void publish(const tiers& c, uint64_t p, uint32_t to, unsigned refs = 0)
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
__device__ inline void install(const tiers& c, uint32_t i, uint64_t p, unsigned n, bool used = true)
{
    c.l1_used[i] = used;
    c.l1_owner[i] = p + 1;
    publish(c, p, L1 | i, n);
}

// All lanes in mask copy one page, 8 loads in flight per lane; each load covers consecutive 16-byte pieces across the
// lanes, so over PCIe it is whole 128-byte requests. sys: the SSD will read dst, so the copy must be visible system-wide.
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
template <class P, class B> __device__ inline void seen(const basic_cache<P, B>& c, uint64_t p)
{
    const uint8_t f = vload(c.freq[p]);
    if (f < P::FREQ_MAX)
        c.freq[p] = f + 1;
}

// For a warp that keeps finding no slot (one lane calls it, t0 = 0 at first): true once the cache has an error and the
// warp has waited TIMEOUT_NS. Slots of timed-out commands are never freed, so waiting could be forever; without an error
// every slot comes free again.
__device__ inline bool give_up(const tiers& c, uint64_t& t0)
{
    const uint64_t t = now();
    if (!t0)
        t0 = t;
    return t - t0 > TIMEOUT_NS && vload(*c.error);
}

// A free L2 slot for page q, by clock, or CLAIMED (the policy does not admit q, or none is left: see give_up), or NO_ROOM
// (none can be taken now). See docs/design.md, "Eviction".
template <class P, class B>
__device__ inline uint32_t l2_victim(const basic_cache<P, B>& c, unsigned mask, unsigned leader, uint64_t q, bool admit)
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
            const bool spare = P::l2_spare(step, h & L2_REF, dirty);
            if (f)
                c.freq[o - 1] = P::aged(f);
            if (o == 0)
                got = atomicCAS(&c.l2_owner[j], 0, CLAIMED) == 0 ? TOOK : NOT_YET;
            else if (o != CLAIMED && step == 0 && admit && !P::admit(vload(c.freq[q]), f))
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
                    s = io(c, rw::write, o - 1, c.n1 + j);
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

// Moves page q out of L1 slot i (claimed, no references) to L2, or to the SSD when L2 has no slot for it or does not
// admit it (a clean page is just dropped). Returns false if slot i stays taken (a write timed out); see docs/design.md,
// "Eviction".
template <class P, class B>
__device__ inline bool evict_l1(const basic_cache<P, B>& c, uint32_t i, uint32_t q, unsigned mask, unsigned leader)
{
    uint32_t to = SSD;
    unsigned s = 0;
    // The leader's reads decide for the warp: it rewrites both words below, and a lane that read them after that would take
    // another path, whose barriers on mask would release the others out of step. Every lane loads, so no lane-dependent select.
    const unsigned d = shfl(mask, unsigned{vload(c.l1_dirty[i])}, leader);
    const bool dirty = d == 1;
    bool from_vram = !c.n2 || (zero_pages<P> ? d >= BAD : d == BAD);  // BAD, ZEROS: nothing to keep (dirty is false)
    if (zero_pages<P> && d == ZEROS)
        to = ZERO;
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
        s = io(c, rw::write, q, i);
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
    barrier<protocol_checks<P>>(mask, __LINE__);
    return shfl(mask, s, leader) != TIMEOUT;
}

// Claims an L1 slot by clock (l1_spare says which pages the hand passes), within 2 * n1 steps of the hand; q = the page
// still in it, locked (BUSY) for the caller to move out, or CLAIMED if the slot was free. Returns CLAIMED when none could
// be taken, so a warp never waits holding claims.
template <class P, class B>
__device__ inline uint32_t l1_victim(const basic_cache<P, B>& c, unsigned mask, unsigned leader, uint32_t& q)
{
    for (uint32_t step = 0; step < 2 * c.n1; step++) {
        uint32_t i = 0, got = 0;
        q = CLAIMED;
        if (lane_id() == leader) {
            i = atomicAdd(&c.hand[0], 1ull) % c.n1;
            const uint32_t o = vload(c.l1_owner[i]);
            if (o == 0)
                got = atomicCAS(&c.l1_owner[i], 0, CLAIMED) == 0;
            else if (o != CLAIMED && P::l1_spare(vload(c.l1_used[i])))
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
template <class P, class B>
__device__ inline void filled(const basic_cache<P, B>& c, uint64_t p, uint32_t i, unsigned s, unsigned n)
{
    for (int r = 0; s && s < NOT_SENT && r < 2; r++)  // an error the SSD answered may pass on a retry
        s = io(c, rw::read, p, i);
    seen(c, p);
    if (s)  // served as it is until evicted (c.error tells), then dropped and read again when next used
        c.l1_dirty[i] = BAD;
    // after a timeout the SSD may still write slot i, so one more reference keeps it from being given to another page
    install(c, i, p, n + (s == TIMEOUT), P::l1_fresh(c.n2));
}

// For a host write of page p whole: p locked with the L2 slot to write (its own, or with new_slot one from the clock);
// CLAIMED: the caller moves it the usual way. Finish with written_by_host. See docs/design.md, "Store".
template <class P, class B> __device__ inline uint32_t take_for_host_write(const basic_cache<P, B>& c, uint64_t p, bool new_slot)
{
    static_assert(zero_pages<P>, "a store's cache: with_zero_pages<Policy>");
    const uint32_t s = static_cast<uint32_t>(vload(c.where[p]));
    if ((s & TIER) == L1 || (s & TIER) == BUSY || (!new_slot && (s & TIER) != L2) || !lock(c, p, s))  // lock: no reader
        return CLAIMED;
    if ((s & TIER) == L2)
        return s & ~TIER;
    const uint32_t j = l2_victim(c, 1u << lane_id(), lane_id(), p, false);
    if (j == CLAIMED || j == NO_ROOM) {
        publish(c, p, s);
        return CLAIMED;
    }
    return j;
}

// The host wrote page p whole into L2 slot j (take_for_host_write): p is there, dirty (the device does not have it).
__device__ inline void written_by_host(const tiers& c, uint64_t p, uint32_t j)
{
    c.l2_dirty[j] = 1;
    c.l2_hits[j] = 0;
    c.l2_owner[j] = static_cast<uint32_t>(p) + 1;
    publish(c, p, L2 | j);
}

// For a host read of page p: L2 | j with a reference held (give it back with unref after the copy) when p is in L2
// slot j; ZERO when p was never written (nothing held: it reads as zeros); else CLAIMED: in L1 (newer than any copy in
// L2), on the device or moving, for the caller to read the usual way.
template <class P, class B> __device__ inline uint32_t take_for_host_read(const basic_cache<P, B>& c, uint64_t p)
{
    static_assert(zero_pages<P>, "a store's cache: with_zero_pages<Policy>");
    const uint32_t s = ref(c, p);
    if ((s & TIER) == L2)
        return s;
    unref(c, p);
    return s == ZERO ? ZERO : CLAIMED;
}

// Page p back to never written (its buffer was freed): its slots freed without a write. A page still referenced is left
// as it is and counted as a misuse; one being moved is waited for, up to TIMEOUT_NS.
template <class P, class B> __device__ inline void forget(const basic_cache<P, B>& c, uint64_t p)
{
    static_assert(zero_pages<P>, "never-written pages: with_zero_pages<Policy>");
    uint32_t s = BUSY;
    for (const uint64_t t0 = now(); (s = static_cast<uint32_t>(vload(c.where[p]))) == BUSY || !lock(c, p, s);) {
        if (vload(c.where[p]) >= REF || now() - t0 > TIMEOUT_NS) {
            misused(c.error);
            return;
        }
        __nanosleep(BACKOFF_NS);
    }
    if ((s & TIER) == L1) {
        const uint32_t i = s & ~TIER, shadow = c.l1_shadow[i];
        if (shadow) {
            c.l2_dirty[shadow - 1] = 0;
            atomicExch(&c.l2_owner[shadow - 1], 0u);
        }
        c.l1_shadow[i] = 0, c.l1_dirty[i] = 0;
        atomicExch(&c.l1_owner[i], 0u);
    } else if ((s & TIER) == L2) {
        c.l2_dirty[s & ~TIER] = 0;
        atomicExch(&c.l2_owner[s & ~TIER], 0u);
    }
    publish(c, p, ZERO);
}

enum page_use : uint8_t {  // what a caller does with the page it asks for
    ELEMENT,    // an element: an L2 page is read in place until it earns promotion
    WHOLE,      // reads all of it: an L2 page is promoted at once (reading it in place would move as many bytes)
    OVERWRITE,  // writes all of it: as WHOLE, and a page in neither tier gets a slot without an SSD read
};

enum { BUSY_NOW, IN_L1, IN_L2, CLAIMED_FOR_READ, NO_SLOT };

// One step of a warp's misses, for the page of head lane h (all lanes in mask call it). Result: IN_L1 (head's n references
// taken), IN_L2 (served in place, readers hold it), CLAIMED_FOR_READ (slot i claimed, read it from the SSD), BUSY_NOW
// (another warp is moving it), NO_SLOT (nothing can be evicted now). A never-written page gets a slot
// filled from the page of zeros, clean (ZERO again if evicted unwritten). The head's slot is in its i.
template <class P, class B>
__device__ inline unsigned claim(const basic_cache<P, B>& c, uint64_t p, unsigned mask, unsigned h, uint32_t& i, unsigned n,
                                 page_use use)
{
    const unsigned lane = lane_id();
    const bool acquire = use == WHOLE, in_place = use == ELEMENT;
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
    const bool zero = zero_pages<P> && s == ZERO;  // its first use: zeros unless overwritten, then a page like any other
    if (!zero && (s & TIER) != L2)
        return CLAIMED_FOR_READ;
    const uint8_t* from = c.l2 + ((size_t) j << c.shift);  // L2 slot j stays the shadow
    if constexpr (zero_pages<P>)
        if (zero)
            from = c.zeros;
    if (!zero || use != OVERWRITE)
        copy_page(c.l1 + ((size_t) slot << c.shift), from, page_bytes(c), mask, false);
    if (lane == h) {
        seen(c, p);
        c.l1_dirty[slot] = zero ? ZEROS : vload(c.l2_dirty[j]);
        if (!zero) {
            c.l1_shadow[slot] = j + 1;
            count(c, L2_HITS);
        }
        install(c, slot, p, n, !zero || P::l1_fresh(c.n2));
    }
    barrier<protocol_checks<P>>(mask, __LINE__);
    return IN_L1;
}

// v once its load has returned: a load still in flight could read the slot after an evictor refilled it, so the lane
// waits for the value before the warp syncs and the reference goes (a fence costs more).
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
__device__ inline void touch(const tiers& c, uint32_t i, uint64_t byte, T& v, bool store, bool l2 = false)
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

// Element idx of an array of scalar T (past the array: OUT_OF_RANGE); any subset of a warp may call. KEEP (cursor):
// each lane keeps a reference on its page at `slot`, dropped (CLAIMED) before the warp waits for a slot; a warp that
// gives up leaves BUSY. See docs/design.md, "Access".
template <class T, bool KEEP = false, class P, class B>
__device__ inline void access(const basic_cache<P, B>& c, uint64_t idx, T& v, bool store, uint32_t& slot, page_use use = ELEMENT)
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
    const bool touches = store || use != OVERWRITE;  // fill wants the page, and its new slot holds nothing yet to read
    uint32_t i = CLAIMED;
    bool in_l2 = false;
    uint8_t h, f = P::FREQ_MAX;  // f: p's freq when L2 serves it, loaded beside the element and counted after it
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
            if (l2_element && h % L2_REF < P::PROMOTE) {
                i = s & ~TIER, in_l2 = true;
                c.l2_hits[i] = (h + min(VISIT_MAX, P::visit(KEEP, refs))) | L2_REF;  // a lost update only delays the promotion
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
    if (i != CLAIMED && touches)
        touch(c, i, byte, v, store, in_l2);
    barrier<protocol_checks<P>>(mask, __LINE__);
    if (lane == head && f < P::FREQ_MAX)
        c.freq[p] = f + 1;
    if (lane == head && !KEEP && i != CLAIMED)
        unref(c, p);
    uint64_t t0 = 0;  // when the warp began finding no slot (see give_up)
    for (unsigned miss = ballot(mask, lane == head && i == CLAIMED); miss;) {
        unsigned got = 0, reads = 0;
        for (unsigned t = miss; t && __popc(reads) < batch; t &= t - 1) {
            const unsigned h = first_lane(t);
            const unsigned r = claim(c, p, mask, h, i, refs, use);
            if (r == NO_SLOT)
                break;
            if (r == IN_L1 || r == IN_L2) {  // use it and let it go at once, so the warp never pins many slots
                const uint32_t s = shfl(mask, i, h);
                if (head == h && touches)
                    touch(c, s, byte, v, store, r == IN_L2);
                if (lane == h)
                    in_l2 = r == IN_L2;
                barrier<protocol_checks<P>>(mask, __LINE__);
                if (!KEEP && lane == h)
                    unref(c, p);
                got |= 1u << h;
            } else if (r == CLAIMED_FOR_READ)
                reads |= 1u << h;
        }
        if (reads >> lane & 1) {  // the warp's SSD reads, all in flight together
            unsigned s = 0;
            if (use != OVERWRITE) {
                s = io(c, rw::read, p, i);
                if (s != NOT_SENT)
                    count(c, SSD_READS);
            }
            filled(c, p, i, s, refs);
        }
        const uint32_t s = __shfl_sync(mask, i, head);
        if (reads >> head & 1 && touches)
            touch(c, s, byte, v, store);
        barrier<protocol_checks<P>>(mask, __LINE__);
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
            __nanosleep(2 * BACKOFF_NS);  // no slot anywhere: longer than a reap
        }
    }
    slot = __shfl_sync(mask, in_l2 ? L2 | i : i, head);  // L2 | CLAIMED is CLAIMED
}

// Reads (store false) or writes (store true) element idx, chosen per lane, in one warp-wide call: lanes that diverge into
// separate read and write calls each copy pages with only their own lanes and wait apart.
template <class T, class P, class B> __device__ inline void access(const basic_cache<P, B>& c, uint64_t idx, T& v, bool store)
{
    uint32_t slot;
    access(c, idx, v, store, slot);
}

template <class T, class P, class B> __device__ inline T read(const basic_cache<P, B>& c, uint64_t idx)
{
    T v;
    uint32_t slot;
    access(c, idx, v, false, slot);
    return v;
}

template <class T, class P, class B> __device__ inline void write(const basic_cache<P, B>& c, uint64_t idx, T v)
{
    uint32_t slot;
    access(c, idx, v, true, slot);
}

// A lane's hold on the page it last read, so reading it again needs no lookup. page() and fill() wait until every
// holder of an in-place page lets go: never call them while such a holder waits for this warp (a barrier). See
// docs/design.md, "Cursor".
template <class C> class cursor {
public:
    __device__ explicit cursor(const C& c) : c_(c) {}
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

    // The page holding element idx, held as by read and brought into L1, for the caller's own loads over all of it; returns
    // its first element (nullptr past the array or when the warp gave up waiting for a slot). No kernel may write it meanwhile.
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

    // The page holding element idx, held where it is (L2 read in place; never written: the page of zeros); read it with
    // vload, __ldcg or copy_page (the reference does not acquire). No kernel may write the page meanwhile.
    template <class T> __device__ const T* hold(uint64_t idx)
    {
        const uint64_t byte = idx * sizeof(T), p = byte >> c_.shift;
        uint8_t v;
        if (!in_range(c_, p))
            return nullptr;
        if constexpr (zero_pages<typename C::policy>)
            if (never_written(c_, p)) {  // a page once written never reads as ZERO again
                release();
                return reinterpret_cast<const T*>(c_.zeros);
            }
        while (p != page_)
            if (!take(byte, v, ELEMENT))  // retried while L1 has no slot to give
                return nullptr;
        return reinterpret_cast<const T*>(data_);
    }

    // The page holding element idx if it is in L1 now, held as by page; else nullptr and nothing held, for a caller with
    // other work before it waits on page(). Any subset of a warp may call.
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

    // The page holding element idx, held as by page and marked dirty, for the caller to overwrite whole before the cursor
    // moves on; one not cached is not read from the SSD first. nullptr as for page.
    template <class T> __device__ T* fill(uint64_t idx)
    {
        const uint64_t byte = idx * sizeof(T);
        uint8_t v;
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

    // Holds element idx's page (OVERWRITE: in L1, marked dirty, no data written: lanes that fill one page in turns
    // would overwrite what the others wrote); false if the warp gave up.
    template <class T> __device__ bool take(uint64_t idx, T& v, page_use use)
    {
        release();
        uint32_t slot;
        access<T, true>(c_, idx, v, false, slot, use);
        if (use == OVERWRITE && slot != CLAIMED && slot != BUSY)
            c_.l1_dirty[slot] = 1;  // the caller writes all of it: data again, even where a read had failed (BAD)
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

    const C& c_;
    uint64_t page_ = NONE;
    uint8_t* data_ = nullptr;  // the page, in L1 or L2 (in_l2_)
    bool in_l2_ = false;
};

// A warp's read-ahead (a hint): start() sends the SSD reads of the lanes' pages, finish() (also the destructor) waits
// and leaves them in L1. Between the two the warp uses no page but those its cursor holds. See docs/design.md,
// "Read-ahead".
template <class C> class ahead {
    static_assert(can_read_ahead<typename C::backend>, "xmem::ahead needs a backend that reads ahead (backend.h)");
public:
    __device__ explicit ahead(const C& c) : c_(c) {}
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
            const unsigned r = claim(c_, p, mask, h, i, 1, WHOLE);  // pages on the device only: never served in place
            if (lane == h && r == IN_L1)  // cached meanwhile: claim took a reference
                unref(c_, p);
            if (lane == h && r == CLAIMED_FOR_READ) {
                c_.l1_ahead[i] = 0;
                page_ = p, slot_ = i, ticket_ = C::backend::submit_read(c_.dev, p, i, &c_.l1_ahead[i]);
            }
            barrier<protocol_checks<typename C::policy>>(mask, __LINE__);  // the sender waited alone: left apart, the lanes would compute one group after another
        }
    }

    __device__ void finish()
    {
        const unsigned mask = __activemask();
        if (page_ != NONE) {
            const unsigned s = noted(c_, C::backend::wait_ahead(c_.dev, ticket_, &c_.l1_ahead[slot_]));
            if (s != NOT_SENT)
                count(c_, SSD_READS);
            filled(c_, page_, slot_, s, 0);
            page_ = NONE;
        }
        barrier<protocol_checks<typename C::policy>>(mask, __LINE__);  // each lane waited for its own read: as in start
    }

private:
    static constexpr uint64_t NONE = ~0ull;
    const C& c_;
    uint64_t page_ = NONE;  // the page this lane sent a read for
    uint32_t slot_ = 0;
    typename C::backend::ticket ticket_{};
};

// Dirty L1 pages move to L2; without a host tier they are written to the SSD and stay in L1, clean (dirty if the
// write failed). One warp per slot.
template <class P, class B> __global__ void flush_l1(basic_cache<P, B> c)
{
    const unsigned warps = gridDim.x * blockDim.x / WARP;
    for (uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) / WARP; i < c.n1; i += warps) {
        uint32_t o = 0, got = 0, bad = 0;  // lane 0 reads and decides for the warp (see evict_l1)
        if (lane_id() == 0) {
            o = vload(c.l1_owner[i]);
            const uint8_t d = vload(c.l1_dirty[i]);
            if (o && o != CLAIMED && (d == 1 || d == BAD) && lock(c, o - 1, L1 | i))
                got = 1, bad = d == BAD, c.l1_owner[i] = CLAIMED;
        }
        if (!__shfl_sync(~0u, got, 0))
            continue;
        o = __shfl_sync(~0u, o, 0);
        if (c.n2 || __shfl_sync(~0u, bad, 0)) {
            if (evict_l1(c, i, o - 1, ~0u, 0) && lane_id() == 0)  // false: a write timed out, the page keeps the slot
                atomicExch(&c.l1_owner[i], 0u);
        } else if (lane_id() == 0) {
            const unsigned s = io(c, rw::write, o - 1, i);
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
template <class P, class B> __global__ void flush_l2(basic_cache<P, B> c)
{
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < c.n2; j += gridDim.x * blockDim.x) {
        const uint32_t o = vload(c.l2_owner[j]);
        if (o && o != CLAIMED && vload(c.l2_dirty[j]) && lock(c, o - 1, L2 | j)) {
            __threadfence_system();  // see l2_victim
            const unsigned s = io(c, rw::write, o - 1, c.n1 + j);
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

// Makes the device keep what was written to it, after the writes before it completed. One thread.
template <class P, class B> __global__ void flush_device(basic_cache<P, B> c)
{
    if constexpr (can_write<B>)
        if (const unsigned s = B::flush(c.dev))
            atomicCAS(c.error, 0, s);
}

// Writes every dirty page to the device and makes it durable; run when no kernel is accessing the cache.
template <class P, class B> inline void flush(const basic_cache<P, B>& c, cudaStream_t s)
{
    flush_l1<<<(c.n1 + 7) / 8, 256, 0, s>>>(c);
    if (c.n2)
        flush_l2<<<(c.n2 + 255) / 256, 256, 0, s>>>(c);
    flush_device<<<1, 1, 0, s>>>(c);
}

// Indices a checked container refused since the cache was made; ~0u if it cannot be read.
inline unsigned misuse(const tiers& c)
{
    unsigned m = 0;
    return cudaMemcpy(&m, c.error + 1, sizeof(m), cudaMemcpyDeviceToHost) == cudaSuccess ? m : ~0u;
}

// The first failed I/O's status since the cache was made: 0 none, TIMEOUT, NOT_SENT, OUT_OF_RANGE, else the NVMe status
// (TIMEOUT also if it cannot be read). After one, data read may be wrong and a dirty page dropped: stop and report it.
inline unsigned error(const tiers& c)
{
    unsigned e = 0;
    return cudaMemcpy(&e, c.error, sizeof(e), cudaMemcpyDeviceToHost) == cudaSuccess ? e : TIMEOUT;
}

// Totals of L1_HITS .. SSD_WRITES over the shards.
inline cudaError_t counters(const tiers& c, unsigned long long out[4])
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

// Bytes of each array alloc_state allocates, in its order, for pages pages of page bytes and n1 / n2 slots.
inline std::array<size_t, 13> state_arrays(uint64_t pages, size_t n1, size_t n2)
{
    return {pages * 8, pages, n1 * 4, n1 * 4, n1, n1, n1 * 4, n2 * 4, n2, n2, 16, 32ul * SHARDS, ERROR_WORDS * sizeof(unsigned)};
}

// VRAM alloc_state's arrays take (16 B aligned each); for sizing the tiers before the cache exists.
inline size_t state_bytes(uint64_t pages, size_t n1, size_t n2)
{
    size_t total = 0;
    for (size_t b : state_arrays(pages, n1, n2))
        total += (b + 15) / 16 * 16;
    return total;
}

// Allocates the zeroed GPU state for a cache over pages logical pages (shift, n1, n2 set).
inline cudaError_t alloc_state(tiers& c, uint64_t pages)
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
    const size_t total = state_bytes(pages, c.n1, c.n2);
    uint8_t* m;
    if (cudaError_t e = cudaMalloc(&m, total))
        return e;
    for (size_t k = 0; k < bytes.size(); k++) {
        *field[k] = m;
        m += (bytes[k] + 15) / 16 * 16;
    }
    return cudaMemset(m - total, 0, total);
}

// Frees what alloc_state allocated (one block starting at where).
inline cudaError_t free_state(tiers& c)
{
    const cudaError_t e = cudaFree(c.where);
    c.where = nullptr;
    return e;
}

// Warm start: L2 slots 0..m-1 already hold logical pages page[0..m-1] (written into c.l2 by the caller). dirty: the SSD
// does not hold them (they reach it only if evicted or flushed). The L2 hand starts at m, so free slots go first.
// rest_zero: the pages not adopted were never written: they read as zeros without I/O until written (ZERO); else they
// are on the device. Call after alloc_state and before any kernel uses the cache.
inline cudaError_t adopt_l2(const tiers& c, const uint64_t* page, uint32_t m, bool dirty, bool rest_zero = false)
{
    if (m > c.n2)
        return cudaErrorInvalidValue;
    std::vector<unsigned long long> where(c.pages, rest_zero ? ZERO : SSD);
    std::vector<uint32_t> owner(m);
    for (uint32_t j = 0; j < m; j++) {
        if (page[j] >= c.pages || (where[page[j]] & TIER) == L2)  // past the array or twice: two slots would own one page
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
