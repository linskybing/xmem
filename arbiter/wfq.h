// Node-level P2P issue point: weighted fair queuing of tenants' NVMe commands in device time.
// One Wfq per drive. Tenants enqueue commands; the issuer asks pick() for the next command whenever the drive has fewer
// than `depth` commands in flight, and reports each completion with done(). Data never passes through here: a command
// names VRAM (extent, offset) the SSD DMAs into by P2P.
// Cost of a command = c0 + slope x bytes for its class (op and size bucket; parameters are configuration, fitted from
// measured latency), so a tenant's share is of device time, not of bytes or commands. Start-time fair queuing (SFQ): a backlogged tenant's next command gets start
// tag max(V, its last finish tag); finish = start + cost / weight; the command with the smallest start tag goes next; V is
// the start tag of the command last dispatched. Work-conserving by construction: an idle tenant's share goes to the others.
// Under a budget the next command in tag order waits for room rather than letting smaller commands of others take it
// (they would refill every freed bit, and a large command's start tag would stop mattering).
// Ablation switches (Config): bytes instead of device time; no lending (a tenant may not use more than its weight's share
// of a window even when the others are idle); a static queue partition (tenant t only on its own slice of the depth).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <vector>

namespace xmem::arbiter {

struct Cmd {
    uint32_t tenant = 0;
    uint8_t op = 0;        // NVMe opcode: 0x02 read, 0x01 write
    uint64_t lba = 0;
    uint32_t bytes = 0;
    uint32_t extent = 0;   // the tenant's registered VRAM extent (extent.h) and the byte offset in it: the issuer
    uint64_t offset = 0;   //   builds the PRPs (VRAM bus addresses, P2P) from them; the arbiter never touches data
    uint64_t tag = 0;      // caller's id, returned on completion
    double charged = 0;    // set by the arbiter at dispatch: the cost it counts against the in-flight budget
    uint64_t seq = 0;      // optional per-tenant submission sequence for in-order completion commit
};

// One cost class: commands with this op and bytes <= max_bytes cost c0_ns + ns_per_byte x bytes. The first match wins.
struct Class { uint8_t op; uint32_t max_bytes; double c0_ns, ns_per_byte; };

struct Config {
    unsigned depth = 378;          // commands in flight on the drive (the depth matched on a Gen4 drive)
    double inflight_budget_ns = 0; // > 0: the sum of the per-class cost of commands in flight stays <= this (a command
                                   //   whose cost does not fit waits; one always goes when nothing is in flight)
    std::vector<Class> classes;    // at least one per op the tenants use; see config.h for the file format
    bool bytes_only = false;       // ablation: account bytes, not device time
    bool lending = true;           // ablation off: cap each tenant at its share of every window
    double window_ns = 1e6;        //   the window for that cap
    double device_rate = 1;        //   device time the drive serves per ns of wall time (its parallelism), calibrated
    bool static_partition = false; // ablation: tenant t gets depth x w_t / sum(w) in-flight slots, never more, and with a
                                   //   budget B, B x w_t / sum(w) of in-flight cost (one command always goes when it has none)
    bool reserve = false;          // with a budget B: tenant t owns a slice R_t = B x w_t / sum(w) of in-flight cost and may
                                   //   fill it while its start tag is not past the virtual time (even past B: the owner
                                   //   reclaims at dispatch; one that ran ahead waits its turn as without reserve); it may borrow beyond
                                   //   R_t only while every other tenant with commands queued keeps its unused slice free
                                   //   (reservation + share, as mClock, in work units)
    bool reserve_inflight = false; //   variant: a tenant with commands in flight (not only queued) also keeps its slice
    bool calibrate = false;        // online: scale each class's cost by an EWMA of observed / predicted time
    double ewma_alpha = 0.02;      //   its weight per completion
    bool fifo = false;             // baseline: commands go in arrival order across tenants (no fairness, no caps)
    bool charge_to_cause = false;  // with calibrate: a read's extra time while writes are in flight is charged to the
                                   //   writers (per-write interference cost), not to the reader
};

class Wfq {
public:
    Wfq(Config c, const std::vector<double>& weights) : c_(c), t_(weights.size())
    {
        if (weights.empty() || c.depth == 0)
            throw std::invalid_argument("arbiter: no tenants or depth 0");
        for (const Class& k : c.classes)  // a command that costs nothing never advances its tenant's tag
            if (!(k.c0_ns >= 0 && k.ns_per_byte >= 0 && k.c0_ns + k.ns_per_byte > 0) || !std::isfinite(k.c0_ns + k.ns_per_byte))
                throw std::invalid_argument("arbiter: a class must cost more than 0 and a finite amount");
        double sum = 0;
        for (double w : weights) {
            if (!(w > 0) || !std::isfinite(w))
                throw std::invalid_argument("arbiter: weights must be finite and > 0");
            sum += w;
        }
        ratio_.assign(c.classes.size(), 1.0);
        for (size_t i = 0; i < t_.size(); i++) {
            t_[i].w = weights[i];
            t_[i].share = weights[i] / sum;
            t_[i].slots = std::max(1u, unsigned(c.depth * t_[i].share));
        }
    }

    // A tenant's command, validated at this boundary (the tenant is not trusted): false, and nothing queued, for an unknown
    // tenant, no bytes, an op other than read or write, or no cost class.
    bool enqueue(const Cmd& x)
    {
        if (x.tenant >= t_.size() || x.bytes == 0 || (x.op != 0x01 && x.op != 0x02) || !find(x))
            return false;
        T& t = t_[x.tenant];
        // shortcut: std::deque allocates a block every few hundred commands; a fixed ring per tenant once the issuer exists
        if (t.q.empty())
            t.start = std::max(v_, t.finish);  // a tenant that was idle starts at the current virtual time
        t.q.push_back(x);
        if (c_.fifo) order_.push_back(x.tenant);
        return true;
    }
    size_t queued(uint32_t tenant) const { return t_.at(tenant).q.size(); }
    unsigned inflight(uint32_t tenant) const { return t_.at(tenant).inflight; }

    // The next command to send, or false when none may go now (drive full, all empty, or every backlogged tenant capped).
    bool pick(double now_ns, Cmd& out)
    {
        if (!c_.lending && now_ns - win0_ >= c_.window_ns) {
            win0_ = now_ns;
            for (T& t : t_)
                t.used = 0;
        }
        if (inflight_ >= c_.depth)
            return false;
        T* best = nullptr;
        if (c_.fifo) {  // arrival order: the oldest command goes or nothing does
            if (order_.empty() || !fits(t_[order_.front()].q.front())) return false;
            best = &t_[order_.front()];
            order_.pop_front();
        }
        const bool reserve = c_.reserve && c_.inflight_budget_ns > 0;
        for (T& t : t_)  // the next in tag order among the tenants their own caps let go
            if (!c_.fifo && !t.q.empty() && !capped(t) && (!best || t.start < best->start))
                best = &t;
        if (best && !c_.fifo && !(reserve ? may_go(*best) : fits(best->q.front())))
            best = reserve ? within_own_slice() : nullptr;  // it waits for room
        if (!best)
            return false;
        out = best->q.front();
        best->q.pop_front();
        out.charged = service(out);
        inflight_cost_ += out.charged;
        best->cost_in += out.charged;
        const double cost = this->cost(out);
        v_ = best->start;
        best->finish = best->start + cost / best->w;
        best->start = best->finish;  // the next command of a still-backlogged tenant
        best->used += cost;
        best->inflight++, inflight_++;
        if (out.op == 0x01) {
            writes_++;
            if (c_.calibrate && c_.charge_to_cause) {  // this write's share of the reads' extra time since the last write
                interf_ += c_.ewma_alpha * (pending_ - interf_);
                pending_ = 0;
            }
        }
        best->served += cost;
        return true;
    }

    // A tenant that went away: its queued commands are dropped (those in flight complete as usual). Returns how many.
    size_t drop(uint32_t tenant)
    {
        if (tenant >= t_.size()) return 0;
        const size_t n = t_[tenant].q.size();
        t_[tenant].q.clear();
        if (c_.fifo) order_.erase(std::remove(order_.begin(), order_.end(), tenant), order_.end());
        return n;
    }
    void done(uint32_t tenant, uint8_t op)
    {
        if (tenant >= t_.size() || !t_[tenant].inflight || (op == 0x01 && !writes_))
            throw std::logic_error("arbiter: completion without a command in flight");
        t_[tenant].inflight--, inflight_--;
        writes_ -= op == 0x01;
    }
    // A completion with the command and its observed dispatch -> completion time. The observation is the command's
    // device time only while the drive does not queue behind its channels (depth <= the drive's parallelism): the
    // calibration assumes that, so it is meant for the capped depth.
    void done(uint32_t tenant, const Cmd& x, double observed_ns)
    {
        const bool behind_write = writes_ > (x.op == 0x01 ? 1u : 0u);  // another write in flight at completion
        done(tenant, x.op);
        inflight_cost_ = std::max(0.0, inflight_cost_ - x.charged);
        t_[tenant].cost_in = std::max(0.0, t_[tenant].cost_in - x.charged);
        const Class* k = find(x);
        if (!c_.calibrate || !k || c_.bytes_only || !(observed_ns > 0))
            return;
        double& r = ratio_[k - c_.classes.data()];
        const double model = k->c0_ns + k->ns_per_byte * x.bytes;
        if (!(model > 0))
            return;
        if (c_.charge_to_cause && x.op == 0x02 && behind_write) {  // extra over the read's calibrated base goes to writers
            pending_ += std::max(0.0, observed_ns - model * r);
            return;
        }
        r += c_.ewma_alpha * (observed_ns / model - r);  // the class's own (base) cost
    }

    double cost(const Cmd& x) const
    {
        if (c_.bytes_only)
            return x.bytes;
        const Class* k = find(x);
        const double base = (k->c0_ns + k->ns_per_byte * x.bytes) * ratio_[k - c_.classes.data()];
        return x.op == 0x01 && c_.calibrate && c_.charge_to_cause ? base + interf_ : base;
    }
    double interference() const { return interf_; }
    double inflight_cost() const { return inflight_cost_; }
    // the class model's predicted service time (calibrated if calibration is on), whatever the accounting mode
    double service(const Cmd& x) const
    {
        const Class* k = find(x);
        return (k->c0_ns + k->ns_per_byte * x.bytes) * ratio_[k - c_.classes.data()];
    }
    bool fits(const Cmd& x) const
    {
        return c_.inflight_budget_ns <= 0 || inflight_ == 0 || inflight_cost_ + service(x) <= c_.inflight_budget_ns;
    }  // per-write charge for reads' extra time (charge_to_cause)
    double ratio(size_t cls) const { return ratio_.at(cls); }  // the calibration's current correction per class
    const Class* find(const Cmd& x) const
    {
        for (const Class& k : c_.classes)
            if (k.op == x.op && x.bytes <= k.max_bytes)
                return &k;
        return nullptr;
    }
    double served(uint32_t tenant) const { return t_.at(tenant).served; }  // accounted cost dispatched so far
    unsigned inflight() const { return inflight_; }

private:
    struct T {
        double w = 1, share = 1, start = 0, finish = 0, used = 0, served = 0, cost_in = 0;  // cost_in: charged cost in flight
        unsigned slots = 1, inflight = 0;
        std::deque<Cmd> q;
    };
    // With reserve, while the next in tag order waits for room: the next of the tenants whose start tag is not past the
    // virtual time (they have not run ahead of the others) and whose head fits their own slice.
    T* within_own_slice()
    {
        T* best = nullptr;
        for (T& t : t_)
            if (!t.q.empty() && !capped(t) && t.start <= v_ && own_slice(t) && (!best || t.start < best->start))
                best = &t;
        return best;
    }
    // the tenant's own caps: its static partition (slots, and its share of a budget) or, without lending, its window
    bool capped(const T& t) const
    {
        return (c_.static_partition && (t.inflight >= t.slots || (c_.inflight_budget_ns > 0 && t.inflight &&
                                                                  t.cost_in + service(t.q.front()) > c_.inflight_budget_ns * t.share))) ||
               (!c_.lending && t.used >= t.share * c_.window_ns * c_.device_rate);
    }
    bool own_slice(const T& t) const { return !t.inflight || t.cost_in + service(t.q.front()) <= c_.inflight_budget_ns * t.share; }
    // reserve: within its own slice, or borrowing while every other queued (or, variant, in-flight) tenant's unused slice stays free
    bool may_go(const T& t) const
    {
        const double c = service(t.q.front()), b = c_.inflight_budget_ns;
        if (own_slice(t))
            return true;
        double held = 0;  // the unused slices of the other tenants that have commands queued
        for (const T& u : t_)
            if (&u != &t && (!u.q.empty() || (c_.reserve_inflight && u.inflight)))
                held += std::max(0.0, b * u.share - u.cost_in);
        return inflight_cost_ + c + held <= b;
    }
    Config c_;
    std::vector<T> t_;
    std::vector<double> ratio_;  // per class: observed / predicted, EWMA (1 without calibration)
    double interf_ = 0, pending_ = 0;  // charge_to_cause: per-write charge (EWMA), reads' extra time since the last write
    unsigned writes_ = 0;              // writes in flight
    std::deque<uint32_t> order_;       // fifo: tenants in command arrival order
    double inflight_cost_ = 0;         // sum of `charged` over commands in flight
    double v_ = 0, win0_ = 0;
    unsigned inflight_ = 0;
};

}  // namespace xmem::arbiter
