// Relay arm of the zero-SM read path (WaveIssuer<Dev, CqRelay<Ops>>): no host thread polls a CQ. Once wave s is issued,
// the issuing thread parks on one stream, for each queue the wave used, a wait for the CQ entry its last completion
// there fills, then done[w] = s. The drive fills a CQ in arrival order, so that entry carrying this lap's phase means
// all of the wave's completions on the queue arrived, in any order (cq_mark.h); then the queue may take another wave.
// An error completion flips the phase too, so the consumer checks the wave's entries itself (cq_failed): close() first
// hands each queue's span of them to span(s, i, queue, position, n). The host reads no CQ entry (it is in GPU
// memory): it frees the wave's ids once done is written; once the consumer ended, it takes its count and moves the CQ
// head. The head, not the ids, keeps the drive off entries still to be read. A wave past its deadline stops the arm
// (WaveIssuer::watch).
// Ops: span, wait(queue, mark, last) and done(s) on that stream (RelayOps in zerosm_channel.h; a fake in
// test_wave_done.cpp). No CUDA calls here.
// Only the drive's CQ writes release a relay wait, and each done write sits behind its wave's waits on the same stream.
// Streams share FIFO work queues (2 by default for an MPS client), so every stream wait is enqueued after the write
// that releases it: the consumer's done wait after this done write (WaveChannel::can_compute); launches wait on the host.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <vector>

#include "xmem/nvme/cq_mark.h"

namespace xmem::arbiter {

// Wave s's completions in one queue's CQ, per wave slot in memory its consumer reads.
struct CqSpan {
    uint64_t cq;       // the CQ's address for the reader
    uint32_t entries;  // its size
    uint32_t first;    // ring position of the wave's first completion there, modulo two laps
    uint32_t n;        // the wave's completions there
};
struct CqSpans {  // a slot's header: n spans of wave s; any other wave of the slot (published by the host) has none
    uint64_t s = 0;
    uint32_t n = 0;
};

// Counted once per entry with another lap's phase: not posted or overwritten too early, so the controller or the relay
// broke a rule and the host stops.
constexpr uint32_t CQ_STALE = 1u << 16;

// The consumer's check, after done: of wave s's CQ entries t, t + of, ... (the threads t < of of a CTA share them),
// those with an error status, plus CQ_STALE for each with another lap's phase.
XMEM_CQ_HD inline uint32_t cq_failed(const CqSpans& h, const CqSpan* span, uint64_t s, uint32_t t, uint32_t of)
{
    if (h.s != s) return 0;
    uint32_t bad = 0;
    for (uint32_t i = 0, base = 0, g = t;; g += of) {
        while (i < h.n && g >= base + span[i].n) base += span[i++].n;
        if (i == h.n) return bad;
        const uint64_t p = span[i].first + uint64_t{g - base};
        const cq_mark m = cq_mark_at(p, span[i].entries);
        const uint32_t dw3 = *reinterpret_cast<const volatile uint32_t*>(span[i].cq + m.dw3_offset());
        const bool stale = ((dw3 & CQE_PHASE) != 0) != m.phase;
        bad += stale ? CQ_STALE : (dw3 >> 17) != 0;
    }
}

template <class Ops> class CqRelay {
public:
    // queues: the issuer's queues, each with a CQ of `entries` entries
    CqRelay(Ops& ops, unsigned queues, uint32_t entries) : ops_(ops), q_(queues), entries_(entries)
    {
        if (!queues || entries < 2) throw std::invalid_argument("wave relay: no queues, or a CQ of fewer than 2 entries");
    }

    // R4, the arm's one place for it: warm() launches once each kernel later enqueued behind a wait and waits for them
    // to end. Call it before the first wait and before any long-running kernel: a first launch behind a parked wait, or
    // beside a running kernel, may not return (lazy loading).
    template <class Warm> void start(Warm&& warm)
    {
        warm();
        started_ = true;
    }

    // R3: a wave of `batch` fits in the `reach` queues one command may go to (all of them, or its drive's), at most
    // min(depth ids, entries - 1) of it on each: the rest of a larger one would wait for its own done to free them.
    bool holds(uint32_t batch, unsigned reach, unsigned depth) const
    {
        return batch <= uint64_t{reach} * std::min<uint64_t>(depth, entries_ - 1);
    }
    // R1: queue q takes a command of wave s only while it carries no other wave (the entry of its last completion
    // counts only that wave's); R3/R5: and while fewer than entries - 1 of its commands hold entries the CQ head has not
    // passed. The head passes a wave's entries only once its consumer ended, so no completion overflows the CQ or
    // overwrites an entry still to be read, and a wave never laps its queue.
    bool usable(unsigned q, uint64_t s) const
    {
        const Queue& x = q_.at(q);
        return (!x.s || x.s == s) && x.held + 1 < entries_;
    }
    void issued(unsigned q, uint64_t s)
    {
        if (!usable(q, s)) throw std::logic_error("wave relay: a command on a queue its wave may not use");
        Queue& x = q_[q];
        if (x.s != s) x.live.push_back({s, 0});
        x.s = s, x.live.back().n++, x.held++;
    }
    // Wave s is fully issued; head(q): the ring position of queue q's next completion. Per queue it used, in queue
    // order, its span for the consumer and one wait, then a single done write: a write-value has no counter, so a done
    // after each wait would release the wave early. A wave on no queue parks nothing: the host publishes it (WaveDone).
    // Returns whether it parked any.
    template <class Head> bool close(uint64_t s, Head&& head)
    {
        unsigned last = unsigned(q_.size()), i = 0;
        for (unsigned q = 0; q < q_.size(); q++)
            if (q_[q].s == s) last = q;
        if (last == q_.size()) return false;
        if (!started_) throw std::logic_error("wave relay: a wait parked before start() (R4)");
        for (unsigned q = 0; q <= last; q++) {
            if (q_[q].s != s) continue;
            const Queue& x = q_[q];
            const uint32_t n = x.live.back().n;
            const uint64_t p = (head(q) + x.held - n) % (2 * uint64_t{entries_});  // behind entries the head has not passed
            ops_.span(s, i++, q, p, n);
            ops_.wait(q, cq_mark_at(p + n - 1, entries_), q == last);
        }
        ops_.done(s);
        return true;
    }
    // R1: a queue whose wave done(s) shows written may take another wave, and free_ids(q, n) frees that wave's n ids
    // there, the oldest. R2: for each wave whose consumer has ended, consumed(s) (the host has its count of failed
    // entries), and whose ids are free, release(q, s, n) moves the CQ head past its n entries, reading none. Returns the
    // queues and waves retired.
    template <class Done, class Consumed, class FreeIds, class Release>
    unsigned retire(Done&& done, Consumed&& consumed, FreeIds&& free_ids, Release&& release)
    {
        unsigned n = 0;
        for (unsigned q = 0; q < q_.size(); q++) {
            Queue& x = q_[q];
            if (x.s && done(x.s)) free_ids(q, x.live.back().n), x.s = 0, n++;
            for (; !x.live.empty() && x.live.front().s != x.s && consumed(x.live.front().s); x.live.pop_front(), n++) {
                release(q, x.live.front().s, x.live.front().n);  // in wave order
                x.held -= x.live.front().n;
            }
        }
        return n;
    }
    unsigned queues() const { return unsigned(q_.size()); }
    uint32_t entries() const { return entries_; }

private:
    struct Live {
        uint64_t s;  // a wave whose consumer may still read its entries
        uint32_t n;  // its commands on the queue
    };
    struct Queue {
        uint64_t s = 0;     // the wave it carries, 0: none
        uint32_t held = 0;  // its commands whose entries the CQ head has not passed
        std::deque<Live> live;
    };
    Ops& ops_;
    std::vector<Queue> q_;
    uint32_t entries_;
    bool started_ = false;
};

}  // namespace xmem::arbiter
