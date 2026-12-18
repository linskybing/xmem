// One NVMe queue pair driven by a CPU thread: an SQ of Depth 64-B entries in host memory and a CQ of Depth 16-B entries,
// in host memory too unless the thread never reaps (the relay arm), doorbells written through Db (BAR0 in CpuP2P, a counter in the tests), CQ entries read through Cq (a counting view in
// the relay arm's tests, whose host reads none). The caller keeps at most Depth - 1 commands outstanding (its command
// ids), so entries added between two kicks never reach an entry the controller has not fetched, and the tail never comes
// back to the value last written.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace xmem::arbiter {

template <unsigned Depth, class Db = volatile uint32_t, class Cq = const volatile uint32_t*> struct QueuePair {
    uint32_t* sq = nullptr;
    Cq cq{};
    Db *sq_db = nullptr, *cq_db = nullptr;
    unsigned tail = 0, rung = 0, head = 0, phase = 1;  // rung: the SQ tail last written to the doorbell
    unsigned freed = 0;  // oldest(): the SQ entry of the oldest command it has not given out
    unsigned long long reads = 0;  // CQ entries loaded by reap, those not posted yet included

    // The next SQ entry, zeroed; the controller fetches it only after kick().
    uint32_t* entry()
    {
        uint32_t* e = sq + 16ul * tail;
        memset(e, 0, 64);
        tail = (tail + 1) % Depth;
        return e;
    }
    // One doorbell write for every entry added since the last kick, after they are all in memory.
    void kick()
    {
        if (tail == rung) return;
        std::atomic_thread_fence(std::memory_order_release);
        rung = tail;
        *sq_db = tail;
    }
    // f(command id, status) for each new completion in order, at most max, then one CQ head doorbell write.
    template <class F> unsigned reap(unsigned max, F&& f)
    {
        unsigned got = 0;
        for (; got < max; got++) {
            const uint32_t dw3 = cq[head * 4 + 3];
            if ((dw3 >> 16 & 1) != phase) break;
            if (++head == Depth) head = 0, phase ^= 1;
            f(dw3 & 0xffff, uint16_t(dw3 >> 17));
        }
        reads += got + (got < max);
        if (got) *cq_db = head;
        return got;
    }
    // f(command id) for each of the n oldest commands not given out before, read from their SQ entries: the relay arm frees
    // a wave's ids by count, its CQ entries unread.
    template <class F> void oldest(unsigned n, F&& f)
    {
        if (n > (tail + Depth - freed) % Depth) throw std::logic_error("queue pair: more ids freed than commands added");
        for (; n; n--, freed = (freed + 1) % Depth) f(sq[16ul * freed] >> 16);
    }
    // Moves the head past n completions without reading them (the relay arm: its CQ is in GPU memory), then one CQ
    // head doorbell write.
    void release(unsigned n)
    {
        const uint64_t p = (position() + n) % (2 * Depth);
        head = unsigned(p % Depth), phase = p < Depth;
        if (n) *cq_db = head;
    }
    // Ring position of the next completion, modulo two laps (the phase tells which): cq_mark_at's argument.
    uint64_t position() const { return head + (phase ? 0 : Depth); }
};

}  // namespace xmem::arbiter
