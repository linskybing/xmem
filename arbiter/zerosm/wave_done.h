// Per-wave done word of the zero-SM read path, host side, for waves whose size the GPU decides. The deciding kernel's
// s-th launch (s from 1, 64-bit, so it never wraps) is wave s in slot w = s % W: it writes its k <= batch requests,
// then k, then s. The host takes the waves in order, keys every command by the (queue id, command id) it was issued
// on, counts each wave's completions only after a flush of peer writes that began once they were taken, and the
// event that completes a wave writes err[w], then done[w] = s, in wave order. The consumer of wave s waits for
// done[w] >= s (a stream wait-value fixed when it is enqueued), then writes used[w] = s; launch s + W is stream-ordered
// after it, so no GPU thread waits. A command that timed out counts as failed, but its slot is not given to a later
// wave until its own completion arrives or its queue is reset (the caller's deadline): its DMA may still land.
// err[w] != 0 fails the whole wave; the application re-issues it.
#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace xmem::arbiter {

// Releases every stream wait-value GEQ on a value below 2^63: GEQ is cyclic, (int64_t)(*addr - value) >= 0 (cuda.h).
constexpr uint64_t WAIT_RELEASE_ALL = uint64_t(INT64_MAX);

// One wave slot's words in mapped host memory; the GPU's and the host's on separate lines.
struct WaveSlot {
    struct alignas(64) Gpu {
        std::atomic<uint64_t> s{0};     // the deciding kernel: k first, then s
        uint32_t k = 0;
        std::atomic<uint64_t> used{0};  // the consumer of wave s, once it no longer reads the slot
        std::atomic<uint32_t> cq_bad{0};  // relay arm: that consumer's count of failed CQ entries, before used; 0 at open
    } gpu;
    struct alignas(64) Host {
        std::atomic<uint64_t> done{0};  // s, once every request of wave s is in and its data are visible
        std::atomic<uint32_t> err{0};   // requests of that wave that failed or timed out (k of a refused header)
    } host;
};

// A completion as taken from its queue, before the flush that makes its data visible.
struct Taken {
    uint64_t s = 0;
    enum Kind : uint8_t { ok, failed, late } kind = ok;  // late: the original completion of a timed-out command
};

class WaveDone {
public:
    // n_slots wave slots shared with the GPU; batch: the most requests a wave may hold; queues x depth command ids.
    WaveDone(WaveSlot* slots, unsigned n_slots, uint32_t batch, unsigned queues, unsigned depth)
        : sl_(slots), w_(n_slots), batch_(batch), depth_(depth), rec_(size_t{queues} * depth), slot_(n_slots)
    {
        if (!slots || !n_slots || !batch || !queues || !depth) throw std::invalid_argument("wave: empty slots, batch or queues");
    }

    // One thread takes the waves, in order. Returns the next wave's request count, or -1 while its header is not
    // written or its slot is still held (the previous wave's consumer, or a timed-out command that may still write).
    int64_t open()
    {
        const uint64_t s = opened_ + 1;
        WaveSlot& g = sl_[s % w_];
        Slot& h = slot_[s % w_];
        if (g.gpu.s.load(std::memory_order_acquire) != s) return -1;
        if (g.gpu.used.load(std::memory_order_acquire) + w_ < s) return -1;
        if (published() + w_ < s) return -1;  // relay arm: the slot's last wave is counted, its err final (R2)
        if (h.held.load(std::memory_order_acquire)) return -1;
        // relay arm: a consumer reports only a non-zero count, and one that returns early none
        if (g.gpu.cq_bad.load(std::memory_order_relaxed)) g.gpu.cq_bad.store(0, std::memory_order_relaxed);
        const uint32_t k = g.gpu.k;
        const bool refused = k > batch_;  // a header the GPU wrote: its wave is published at once, all failed
        h.err.store(refused ? k : 0, std::memory_order_relaxed);
        h.left.store(refused ? 0 : k, std::memory_order_relaxed);
        h.s.store(s, std::memory_order_release);
        opened_ = s;
        if (refused || !k) {
            h.ready.store(s, std::memory_order_release);
            publish();  // nothing else will: no completion of this wave comes
        }
        return refused ? 0 : k;
    }
    // Before its doorbell: command id cid on queue qid carries a request of wave s (opened, not yet complete).
    void issued(unsigned qid, unsigned cid, uint64_t s)
    {
        Rec& r = rec(qid, cid);
        if (r.state != Rec::idle) throw std::logic_error("wave: a command id issued while in flight");
        r = Rec{s, Rec::busy};
    }
    // The completion of (qid, cid) as it is taken from the queue: the wave its record names, never the wave now in
    // that slot. The id may be reused once this returns. The caller filters out the Abort command's own completion.
    Taken take(unsigned qid, unsigned cid, uint16_t status)
    {
        Rec& r = rec(qid, cid);
        const Rec was = r;
        r = Rec{};
        if (was.state == Rec::idle) throw std::runtime_error("wave: a completion for no command in flight; the controller is not trusted");
        if (was.state == Rec::timed_out) late_.fetch_add(1, std::memory_order_relaxed);
        return {was.s, was.state == Rec::timed_out ? Taken::late : status ? Taken::failed : Taken::ok};
    }
    // (qid, cid) is in flight and has not timed out: the deadline scan's filter, on the queue's reaper thread.
    bool busy(unsigned qid, unsigned cid) { return rec(qid, cid).state == Rec::busy; }
    // On the queue's reaper thread: the host gave up on (qid, cid); its wave counts it failed (no data to flush); the
    // id stays in flight until take() or reset_queue().
    void time_out(unsigned qid, unsigned cid)
    {
        Rec& r = rec(qid, cid);
        if (r.state != Rec::busy) throw std::logic_error("wave: a timeout for a command not in flight");
        r.state = Rec::timed_out;
        slot_[r.s % w_].held.fetch_add(1, std::memory_order_relaxed);  // before the count: it may publish the wave
        if (count_one({r.s, Taken::failed})) publish();
    }
    // Queue qid deleted or reset: its commands will neither complete nor write. Returns them for count().
    std::vector<Taken> reset_queue(unsigned qid)
    {
        std::vector<Taken> out;
        for (unsigned cid = 0; cid < depth_; cid++) {
            Rec& r = rec(qid, cid);
            if (r.state != Rec::idle) out.push_back({r.s, r.state == Rec::timed_out ? Taken::late : Taken::failed});
            r = Rec{};
        }
        return out;
    }
    // Completions taken since the last call: flush() makes their data visible to the GPU (cuFlushGPUDirectRDMAWrites
    // where the GPU does not order peer writes, else nothing); then each counts for its wave, or ends a timed-out
    // command's hold, and the waves they complete are published.
    template <class Flush> void count(const std::vector<Taken>& batch, Flush&& flush)
    {
        if (batch.empty()) return;
        flush();  // begins after every completion of the batch was taken
        bool complete = false;
        for (const Taken& t : batch) complete |= count_one(t);
        if (complete) publish();
    }

    // Relay arm (wave_relay.h), whose stream writes done[w] before the host counts the wave's completions: done[w] has
    // reached s; and, before that stream write is enqueued, err[w] = the failures counted so far (requests refused at
    // issue). The consumer counts the failed completions; post() adds them before the slot takes another wave.
    bool released(uint64_t s) const { return sl_[s % w_].host.done.load(std::memory_order_acquire) >= s; }
    bool consumed(uint64_t s) const { return sl_[s % w_].gpu.used.load(std::memory_order_acquire) >= s; }  // its consumer ended
    void post_err(uint64_t s) { sl_[s % w_].host.err.store(slot_[s % w_].err.load(std::memory_order_relaxed), std::memory_order_release); }
    // Once consumed(s): its consumer's count of failed CQ entries joins the wave's err before its completions are
    // counted (0 for a wave the host published); returns it.
    uint32_t consumer_failed(uint64_t s)
    {
        const uint32_t n = sl_[s % w_].gpu.cq_bad.load(std::memory_order_relaxed);  // consumed(s) acquired it
        slot_[s % w_].err.fetch_add(n, std::memory_order_relaxed);
        return n;
    }

    // Relay arm, a wave past its deadline: every wave's consumer, waiting now or enqueued later, runs and finds its wave
    // failed, as after ~WaveChannel. No id is given back: the drive may still complete its commands.
    void fail_all()
    {
        std::lock_guard<std::mutex> lk(pub_);
        for (uint64_t w = 0; w < w_; w++) {
            sl_[w].host.err.store(UINT32_MAX, std::memory_order_relaxed);
            sl_[w].host.done.store(WAIT_RELEASE_ALL, std::memory_order_release);
        }
    }

    uint64_t published() const { return published_.load(std::memory_order_acquire); }
    uint64_t opened() const { return opened_; }
    uint64_t wave_in(unsigned w) const { return slot_[w].s.load(std::memory_order_acquire); }
    unsigned long long late() const { return late_.load(std::memory_order_relaxed); }    // original completions after a timeout
    unsigned long long stale() const { return stale_.load(std::memory_order_relaxed); }  // completions of an older wave

private:
    struct Rec {
        uint64_t s = 0;
        enum : uint8_t { idle, busy, timed_out } state = idle;
    };
    struct alignas(64) Slot {
        std::atomic<uint64_t> s{0}, ready{0};       // the wave held; equal to s once all its requests are in
        std::atomic<uint32_t> left{0}, err{0}, held{0};  // requests not in; failed; timed-out commands that may still write
    };
    Rec& rec(unsigned qid, unsigned cid)
    {
        const size_t i = size_t{qid} * depth_ + cid;
        if (cid >= depth_ || i >= rec_.size()) throw std::runtime_error("wave: a command id out of range; the controller is not trusted");
        return rec_[i];
    }
    bool ready(uint64_t s) const { return slot_[s % w_].ready.load(std::memory_order_acquire) == s; }
    // true: t completed its wave
    bool count_one(const Taken& t)
    {
        Slot& h = slot_[t.s % w_];
        if (t.kind == Taken::late) {
            h.held.fetch_sub(1, std::memory_order_release);
            return false;
        }
        if (h.s.load(std::memory_order_acquire) != t.s) {  // an older wave of this slot: dropped, counted
            stale_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (t.kind == Taken::failed) h.err.fetch_add(1, std::memory_order_relaxed);
        const uint32_t was = h.left.fetch_sub(1, std::memory_order_acq_rel);
        if (!was) throw std::logic_error("wave: more completions than requests");
        if (was != 1) return false;
        h.ready.store(t.s, std::memory_order_release);
        return true;
    }
    // Writes err, then done, of every complete wave in wave order. Whoever completes a wave calls it; the lock blocks,
    // so a wave completed while another thread publishes is published by its own caller, never left behind.
    void publish()
    {
        std::lock_guard<std::mutex> lk(pub_);
        uint64_t s = published_.load(std::memory_order_relaxed) + 1;
        for (; ready(s); s++) post(s);
        published_.store(s - 1, std::memory_order_release);
    }
    void post(uint64_t s)
    {
        WaveSlot& g = sl_[s % w_];
        g.host.err.store(slot_[s % w_].err.load(std::memory_order_relaxed), std::memory_order_relaxed);
        g.host.done.store(s, std::memory_order_release);
    }

    WaveSlot* sl_;
    uint64_t w_;
    uint32_t batch_;
    unsigned depth_;
    uint64_t opened_ = 0;
    std::vector<Rec> rec_;  // per (queue, command id): the issuing thread before the doorbell, then the queue's one reaper
                            // after the CQE (that path, or the issuer's lock, orders them)
    std::vector<Slot> slot_;
    std::mutex pub_;
    std::atomic<uint64_t> published_{0};
    std::atomic<unsigned long long> late_{0}, stale_{0};
};

}  // namespace xmem::arbiter
