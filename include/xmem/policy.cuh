// The cache's replacement, admission and promotion decisions; cache.cuh applies them. Another policy is a type derived
// from clock_policy (or with the same members), named in the cache's type: basic_cache<Policy, Backend>. The calls are
// resolved at compile time; one cache has one policy (one clock), several caches in a process may differ.
// A policy must keep to this: l1_spare(false) is false and l2_spare turns false for every page as step grows (a hand
// takes only pages that are not spared: else a warp looks for an L1 slot forever, and an L2 search ends without a slot);
// PROMOTE is at most 96 (a slot's hits are counted in 7 bits; visit is taken as at most VISIT_MAX). Not the policy's, fixed in
// cache.cuh: a hit marks its page and a hand clears the mark of a page it passes; admit is asked at most once per search,
// at the first page the L2 hand meets if that slot holds one; an L2 search that finds no slot in two turns of the hand
// (2 * slots + 64 steps: shadows, promotions, pages read in place) sends the page to the SSD (a dirty one written from
// VRAM); after an I/O error dirty pages are dropped unwritten only after as many steps.
#pragma once
#include <cstdint>
#include <type_traits>

namespace xmem {

// Clock with second chance in both tiers; in L2 also frequency admission (as in TinyLFU) and dirty pages passed over
// at first; an L2 page is read in place until it has earned a place in L1.
struct clock_policy {
    static constexpr uint8_t PROMOTE = 64;   // L2 hits read in place before the page moves to L1; at most 96
    static constexpr uint8_t FREQ_MAX = 15;  // a page's count of accesses outside L1 saturates here

    // The L1 hand at a page; used: hit since the hand last passed. True: the hand passes it this once.
    __device__ static bool l1_spare(bool used) { return used; }

    // Whether a page read from the SSD enters L1 as used: without a host tier a page read once goes first (fewer SSD
    // reads).
    __device__ static bool l1_fresh(bool host_tier) { return host_tier; }

    // The L2 hand, `step` slots into one search, at a page; hit: since the hand last passed. True: the hand passes it.
    // For 64 steps a hit page gets a second chance (fewer SSD reads) and a dirty one is passed over (it costs a
    // synchronous SSD write); after that any page not in use goes.
    __device__ static bool l2_spare(uint32_t step, bool hit, bool dirty) { return step < 64 && (hit || dirty); }

    // A page's count after the L2 hand passed it.
    __device__ static uint8_t aged(uint8_t freq) { return freq >> 1; }

    // Whether a clean page leaving L1 enters L2; at_hand: the count of the first page the L2 hand meets (compared with
    // the page actually evicted, always the least used one, admission would save no reads).
    __device__ static bool admit(uint8_t freq, uint8_t at_hand) { return freq >= at_hand; }

    // L2 hits one access counts toward PROMOTE (at most 32). A cursor's lanes read the page over PCIe until they move
    // on, so its visit counts them: a page that warps read whole is promoted on its third visit (1.5-1.9x for such
    // readers).
    __device__ static unsigned visit(bool cursor, unsigned lanes) { return cursor ? lanes : 1; }
};

// Never-written pages (ZERO: read as zeros, no I/O until written) cost the access path a little, so a policy opts in;
// a store's cache does.
template <class P, class = void> constexpr bool zero_pages = false;
template <class P> constexpr bool zero_pages<P, std::void_t<decltype(P::ZERO_PAGES)>> = P::ZERO_PAGES;
template <class P> struct with_zero_pages : P {
    static constexpr bool ZERO_PAGES = true;
};

// A checked build, for development: lanes of a mask meeting at different barriers trap (a dump shows where). Off by
// default.
template <class P, class = void> constexpr bool protocol_checks = false;
template <class P> constexpr bool protocol_checks<P, std::void_t<decltype(P::CHECKS)>> = P::CHECKS;
template <class P> struct with_checks : P {
    static constexpr bool CHECKS = true;
};

// Whether P provides what the cache asks of a policy (clock_policy's members).
template <class P, class = void> constexpr bool is_policy = false;
template <class P>
constexpr bool is_policy<P, std::void_t<decltype(P::PROMOTE), decltype(P::FREQ_MAX), decltype(P::l1_spare(true)), decltype(P::l1_fresh(true)),
                                        decltype(P::l2_spare(0u, true, true)), decltype(P::aged(uint8_t{})),
                                        decltype(P::admit(uint8_t{}, uint8_t{})), decltype(P::visit(true, 0u))>> = true;

}  // namespace xmem
