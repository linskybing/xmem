// One NVMe queue pair driven by a CPU thread: an SQ of Depth 64-B entries and a CQ of Depth 16-B entries in host memory,
// doorbells written through Db (BAR0 in CpuP2P, a counter in the tests). The caller keeps at most Depth - 1 commands
// outstanding (its command ids), so entries added between two kicks never reach an entry the controller has not fetched,
// and the tail never comes back to the value last written.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstring>

namespace xmem::arbiter {

template <unsigned Depth, class Db = volatile uint32_t> struct QueuePair {
    uint32_t* sq = nullptr;
    const volatile uint32_t* cq = nullptr;
    Db *sq_db = nullptr, *cq_db = nullptr;
    unsigned tail = 0, rung = 0, head = 0, phase = 1;  // rung: the SQ tail last written to the doorbell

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
        if (got) *cq_db = head;
        return got;
    }
};

}  // namespace xmem::arbiter
