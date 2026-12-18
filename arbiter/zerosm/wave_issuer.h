// Host half of the zero-SM read path for waves the GPU sizes (wave_done.h; WaveChannel in zerosm_channel.h): one thread
// opens the waves in order, checks each request against the registered extents, issues it keyed by (queue, command id),
// takes the completions, counts them behind the GPU write flush and publishes done[w]. A command past its deadline
// counts as failed and keeps its wave slot until its own completion arrives (nothing else lifts that hold: queue resets
// are not wired in). Reads only: any other op is refused unissued. The flush is the thread's only CUDA call.
// Dev: MultiDriveCpuP2P, or a test double with submit(c, now, at), kick(), take_each(max, now, f), overdue(t, f),
// flushed(n).
// Relay arm (Relay = CqRelay, wave_relay.h): the thread reads no CQ entry. A stream parks each wave's CQ waits and done
// write; once done is written the thread frees the wave's ids, and once its consumer ended it takes its count of failed
// entries and releases the wave's entries. A wave whose done is not written by its deadline stops the arm (watch).
// Dev: MultiDriveCpuP2P with its CQs in VRAM (cq_device()), or a test double with submit(c, now, at, usable),
// kick(), cq_head(q), free_ids(q, n, f) (f(CmdId) for each of the n oldest commands on q whose ids are not free, then
// frees them), release(q, n) (the CQ head moves past q's next n entries), queues(), depth(), reach() (the queues one
// command may go to), cq_entries().
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "sched/extent.h"
#include "sched/issuer.h"
#include "sched/ring.h"
#include "zerosm/wave_done.h"
#include "zerosm/wave_relay.h"

namespace xmem::arbiter {

struct NoRelay {};  // the default arm: the issuing thread takes the completions and publishes done

template <class Dev, class Relay = NoRelay> class WaveIssuer {
    static constexpr bool RELAY = !std::is_same_v<Relay, NoRelay>;

public:
    // req: wave slot 0's batch requests, the other slots' after it; tenant: their owner in ex; timeout_ns: a command's
    // deadline from its submission, in the relay arm a wave's from when its waits are parked; relay: the relay arm's
    // CqRelay, started (R4) before the first wave.
    WaveIssuer(WaveDone& wd, const Req* req, uint32_t batch, uint32_t slots, const Extents& ex, uint32_t tenant, Dev& dev,
               double timeout_ns, Relay* relay = nullptr)
        : wd_(wd), req_(req), batch_(batch), slots_(slots), ex_(ex), tenant_(tenant), dev_(dev), timeout_ns_(timeout_ns),
          relay_(relay)
    {
        if (!req || !batch || !slots || !(timeout_ns > 0))
            throw std::invalid_argument("wave issuer: no requests, batch, slots or deadline");
        if constexpr (RELAY) {
            if (!relay || relay->queues() != dev.queues() || relay->entries() != dev.cq_entries())
                throw std::invalid_argument("wave relay: none, or not of the device's queues and CQ entries");
            if (!relay->holds(batch, dev.reach(), dev.depth()))
                throw std::invalid_argument("wave relay: a wave one command's queues cannot hold (reach x min(depth, CQ entries - 1))");
            due_.resize(slots);
        }
        taken_.reserve(TAKE + batch);
    }

    // One poll: open and issue waves, take and count completions, and every quarter deadline the deadline scan.
    // Returns the commands issued plus the completions taken (relay arm: the queues retired; 0: an idle poll). Relay arm:
    // throws once a wave is past its deadline, then at every call.
    unsigned poll(double now_ns)
    {
        if constexpr (RELAY)
            if (lost_) stop();
        const unsigned sent = issue(now_ns);
        if constexpr (RELAY) {
            const unsigned retired = retire();
            if (now_ns >= next_scan_) watch(now_ns);
            return sent + retired;
        } else {
            const unsigned took = reap(now_ns);
            if (now_ns >= next_scan_) scan(now_ns);
            return sent + took;
        }
    }

    unsigned long long issued() const { return issued_; }
    uint64_t sent() const { return next_ == k_ ? s_ : s_ - 1; }  // the last wave whose every command was issued
    unsigned long long taken() const { return taken_n_; }  // completions taken
    unsigned long long refused() const { return refused_; }  // requests that failed the extent check, never issued
    unsigned long long timeouts() const { return timeouts_; }  // commands past their deadline; relay arm: waves

private:
    static constexpr unsigned TAKE = 256;  // completions taken per poll at most
    static constexpr uint8_t READ = xmem::NVME_READ;  // Req::op (ring.h)

    unsigned issue(double now_ns)
    {
        unsigned n = 0;
        while (next_ < k_ || open(now_ns)) {
            if (next_ == k_) continue;  // an empty or refused wave: open() published it
            const Req r = req_[(s_ % slots_) * batch_ + next_];  // read once; the GPU wrote it before s
            Cmd c;
            if (r.op != READ || !ex_.command(tenant_, r, c)) {  // a GPU-written request never becomes a drive write
                refused_++, next_++;
                taken_.push_back({s_, Taken::failed});  // counted with this poll's completions
                continue;
            }
            CmdId at;
            if (!submit(c, now_ns, at)) break;  // queues full: the rest of the wave goes at a later poll
            wd_.issued(at.queue, at.cid, s_);   // before the doorbell
            next_++, n++;
        }
        if (n) dev_.kick();
        issued_ += n;
        return n;
    }
    bool submit(const Cmd& c, double now_ns, CmdId& at)
    {
        if constexpr (RELAY) {
            if (!dev_.submit(c, now_ns, at, [&](unsigned q) { return relay_->usable(q, s_); })) return false;
            relay_->issued(at.queue, s_);
            return true;
        } else {
            return dev_.submit(c, now_ns, at);
        }
    }
    bool open(double now_ns)
    {
        if constexpr (RELAY) relay_wave(now_ns);
        const int64_t k = wd_.open();
        if (k < 0) return false;
        s_ = wd_.opened(), k_ = uint32_t(k), next_ = 0;
        return true;
    }
    // Relay arm, the wave just issued: its doorbell, then err[w] for its refused requests, then its waits and done write;
    // its deadline starts here.
    void relay_wave(double now_ns)
    {
        if (relayed_ == s_) return;
        relayed_ = s_;
        dev_.kick();
        wd_.count(taken_, [] {});  // refused requests: no data to flush
        taken_.clear();
        wd_.post_err(s_);
        if (relay_->close(s_, [&](unsigned q) { return dev_.cq_head(q); })) due_[s_ % slots_] = {s_, now_ns + timeout_ns_};
    }
    unsigned reap(double now_ns)
    {
        const unsigned n = dev_.take_each(TAKE, now_ns, [&](CmdId at, const Done& d) { take(at, d); });
        taken_n_ += n;
        if (taken_.empty()) return n;
        wd_.count(taken_, [&] { dev_.flushed(n); });  // begins after every completion of the batch was taken
        taken_.clear();
        return n;
    }
    // Relay arm: a wave's ids are free once its done is written. In wave order, once its consumer ended, its count of
    // failed entries joins err[w] (R2); then its completions count and its entries are released.
    unsigned retire()
    {
        for (; wd_.consumed(ended_ + 1); ended_++)
            if (wd_.consumer_failed(ended_ + 1) >= CQ_STALE)
                throw std::runtime_error("wave relay: a CQ entry not posted or overwritten; the controller is not trusted");
        const auto released = [&](uint64_t s) { return wd_.released(s); };
        const auto ended = [&](uint64_t s) { return s <= ended_; };
        const auto free_ids = [&](unsigned q, uint32_t n) {
            dev_.free_ids(q, n, [&](CmdId at) { wd_.take(at.queue, at.cid, 0); });
        };
        const unsigned retired = relay_->retire(released, ended, free_ids, [&](unsigned q, uint64_t s, uint32_t n) {
            taken_.insert(taken_.end(), n, Taken{s, Taken::ok});  // as take() gave them: no command times out here
            dev_.release(q, n);
            taken_n_ += n;
        });
        wd_.count(taken_, [] {});  // the stream's last wait flushed the peer writes before done
        taken_.clear();
        return retired;
    }
    // Relay arm, every quarter deadline, in the poll that already runs (no thread, no CQ read): a wave whose done is not
    // written by its deadline. Later waves' waits are behind its waits on the one stream, so the arm stops: every consumer
    // runs and finds its wave failed. Its ids and CQ entries are never given back: the drive may still complete it.
    // Limit: the arm does not recover in place; the issuer must be torn down (closing /dev/xmem deletes the queues).
    void watch(double now_ns)
    {
        next_scan_ = now_ns + timeout_ns_ / 4;
        for (const Due& d : due_)
            if (d.s && now_ns >= d.at && !wd_.released(d.s) && (!lost_ || d.s < lost_)) lost_ = d.s;
        if (!lost_) return;
        timeouts_++;
        wd_.fail_all();
        stop();
    }
    [[noreturn]] void stop() const
    {
        throw std::runtime_error("wave relay: wave " + std::to_string(lost_) + " not completed by its deadline; the arm is "
                                 "stopped, its ids and CQ entries stay with the drive");
    }
    void take(CmdId at, const Done& d) { taken_.push_back(wd_.take(at.queue, at.cid, d.status)); }
    void scan(double now_ns)
    {
        next_scan_ = now_ns + timeout_ns_ / 4;
        dev_.overdue(now_ns - timeout_ns_, [&](CmdId at) {
            if (!wd_.busy(at.queue, at.cid)) return;  // reported before: it holds its slot until its completion
            wd_.time_out(at.queue, at.cid);
            timeouts_++;
        });
    }

    WaveDone& wd_;
    const Req* req_;
    uint32_t batch_, slots_;
    const Extents& ex_;
    uint32_t tenant_;
    Dev& dev_;
    double timeout_ns_, next_scan_ = 0;
    Relay* relay_;
    uint64_t s_ = 0, relayed_ = 0, ended_ = 0;  // the wave being issued; the last one relayed; the last consumer counted
    struct Due { uint64_t s = 0; double at = 0; };  // relay arm: a wave with parked waits and its deadline
    std::vector<Due> due_;  // per slot
    uint64_t lost_ = 0;  // the first wave past its deadline, 0: none
    uint32_t k_ = 0, next_ = 0;  // its request count and the next request to issue
    std::vector<Taken> taken_;
    unsigned long long issued_ = 0, taken_n_ = 0, refused_ = 0, timeouts_ = 0;
};

}  // namespace xmem::arbiter
