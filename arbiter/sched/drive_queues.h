// One fair queue per drive (wfq.h's unit) behind one arbiter thread that serves several drives: a command waits for room
// on its own drive only, so a slow or momentarily busy drive does not hold the in-flight slots of the others. The same
// interface as Wfq for the serve loop (issuer.h); the drive of a command is the issuer's stripe map (extent.h).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "sched/extent.h"
#include "sched/wfq.h"

namespace xmem::arbiter {

class DriveQueues {
public:
    // c.depth: commands in flight per drive (one drive's queues for this thread)
    DriveQueues(const Config& c, const std::vector<double>& weights, size_t drives, uint64_t stripe_lbas)
        : stripe_lbas_(stripe_lbas)
    {
        if (drives == 0 || drives > 256 || stripe_lbas == 0) throw std::invalid_argument("drive_queues: 1-256 drives and a stripe");
        q_.reserve(drives);
        for (size_t d = 0; d < drives; ++d) q_.emplace_back(c, weights);
    }

    bool enqueue(const Cmd& x)
    {
        Cmd c = x;
        c.drive = static_cast<uint8_t>(stripe_global_to_local(x.lba, stripe_lbas_, q_.size()).drive);
        return q_[c.drive].enqueue(c);
    }
    // Drives in turn from the one after the last that sent, so none waits behind the others' backlog.
    bool pick(double now_ns, Cmd& out)
    {
        const size_t n = q_.size();
        for (size_t k = 0; k < n; ++k, next_ = next_ + 1 == n ? 0 : next_ + 1)
            if (q_[next_].pick(now_ns, out)) {
                next_ = next_ + 1 == n ? 0 : next_ + 1;
                return true;
            }
        return false;
    }
    // x.drive, not x.lba: a multi-drive issuer returns the command with its drive-local LBA
    void done(uint32_t tenant, const Cmd& x, double observed_ns) { q_[x.drive].done(tenant, x, observed_ns); }
    size_t queued(uint32_t tenant) const
    {
        size_t s = 0;
        for (const Wfq& q : q_) s += q.queued(tenant);
        return s;
    }
    unsigned inflight(uint32_t tenant) const
    {
        unsigned s = 0;
        for (const Wfq& q : q_) s += q.inflight(tenant);
        return s;
    }

private:
    std::vector<Wfq> q_;
    uint64_t stripe_lbas_;
    size_t next_ = 0;
};

}  // namespace xmem::arbiter
