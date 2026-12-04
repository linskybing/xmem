// Backend contract (docs/design.md, "Backend"): moves pages between a device and the cache's slots.
// A type B with B::state (trivially copyable, kept in the cache) and B::ticket (a started move) and static __device__
// calls, each made by the one lane that moves a page:
//   ticket submit_read(const state&, uint64_t page, uint32_t slot)    page -> slot
//   unsigned wait(const state&, ticket)                 status: 0 done, NOT_SENT, TIMEOUT (after TIMEOUT_NS)
// Writing (can_write<B>): ticket submit_write(const state&, uint64_t page, uint32_t slot), slot -> page, and
//   unsigned flush(const state&), completed writes made durable; plain non-template functions.
// Read-ahead (can_read_ahead<B>, for xmem::ahead): ticket submit_read(const state&, page, slot, unsigned* notify) and
//   unsigned wait_ahead(const state&, ticket, const unsigned* notify).
// Rules: logical pages only; the slot's bytes are visible to the GPU once wait returns 0; submit and wait never wait on
// anything a waiter may hold (they complete moves for other lanes); a failed move is reported by its status; no
// process-wide state.
#pragma once
#include <cstdint>
#include <type_traits>
#include <utility>

namespace xmem {

constexpr unsigned TIMEOUT = ~0u;        // status: not completed in time; the device may still move the page
constexpr unsigned NOT_SENT = ~1u;       // status: the device was gone, so the move never started
constexpr unsigned OUT_OF_RANGE = 0x80;  // status: a page past the array (NVMe's "LBA Out of Range")
#ifndef XMEM_TIMEOUT_NS
#define XMEM_TIMEOUT_NS 10'000'000'000ull  // tests set it lower to time moves out quickly
#endif
constexpr uint64_t TIMEOUT_NS = XMEM_TIMEOUT_NS;  // how long a wait lasts before it gives up
constexpr unsigned BACKOFF_NS = 128;              // a waiter's pause while another lane makes progress

// Whether B meets the contract above for reads (writing: can_write).
template <class B, class = void> constexpr bool is_backend = false;
template <class B>
constexpr bool is_backend<B, std::void_t<typename B::state, typename B::ticket,
                                         decltype(B::submit_read(std::declval<const typename B::state&>(), uint64_t{}, uint32_t{})),
                                         decltype(B::wait(std::declval<const typename B::state&>(), std::declval<typename B::ticket>()))>> =
    std::is_trivially_copyable<typename B::state>::value && std::is_trivially_copyable<typename B::ticket>::value;

template <class B, class = void> constexpr bool can_write = false;  // whether backend B writes (see above)
template <class B> constexpr bool can_write<B, std::void_t<decltype(&B::submit_write), decltype(&B::flush)>> = true;
template <class B, class = void> constexpr bool can_read_ahead = false;  // whether backend B reads ahead (see above)
template <class B>
constexpr bool can_read_ahead<B, std::void_t<decltype(B::submit_read(std::declval<const typename B::state&>(), uint64_t{}, uint32_t{},
                                                                     static_cast<unsigned*>(nullptr))),
                                             decltype(B::wait_ahead(std::declval<const typename B::state&>(),
                                                                    std::declval<typename B::ticket>(), static_cast<const unsigned*>(nullptr)))>> = true;

}  // namespace xmem
