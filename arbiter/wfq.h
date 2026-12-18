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
#include <limits>
#include <stdexcept>
#include <vector>
#include "arch.h"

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
    int16_t cls = -1;      // cached cost-class index set by enqueue(), -1 if uncached
    uint8_t drive = 0;     // set by DriveQueues::enqueue: the issuer may rewrite lba to the drive's own
};
static_assert(sizeof(Cmd) <= 64, "Cmd stays within one cache line");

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
    double max_ratio = 0;          //   > 0 caps ratio_ so external unmediated noise cannot starve budgeted concurrency
    bool fifo = false;             // baseline: commands go in arrival order across tenants (no fairness, no caps)
    bool charge_to_cause = false;  // with calibrate: a read's extra time while writes are in flight is charged to the
                                   //   writers (per-write interference cost), not to the reader
};

class Wfq {
public:
    Wfq(Config c, const std::vector<double>& weights)
        : c_(c), t_(weights.size()), starts_(weights.size(), INF_TAG), num_tenants_(static_cast<uint32_t>(weights.size())),
          num_classes_(static_cast<uint32_t>(c_.classes.size())), has_caps_(c_.static_partition || !c_.lending),
          use_tree_(!has_caps_ && !c_.fifo && weights.size() > 32),
          fast_pick_(!has_caps_ && !c_.fifo && !use_tree_ && c_.inflight_budget_ns <= 0 && !c_.charge_to_cause && !c_.bytes_only),
          track_inflight_mask_(c_.reserve && c_.reserve_inflight && c_.inflight_budget_ns > 0 && weights.size() <= 64),
          tree_p_(arch::next_pow2(weights.size())), tree_(use_tree_ ? 2 * tree_p_ : 0, TreeNode{INF_TAG, 0, 0})
    {
        if (weights.empty() || c.depth == 0)
            throw std::invalid_argument("arbiter: no tenants or depth 0");
        if (!(c.ewma_alpha > 0 && c.ewma_alpha <= 1) || !std::isfinite(c.ewma_alpha))
            throw std::invalid_argument("arbiter: ewma_alpha must be finite and in (0, 1]");
        if (!(c.max_ratio == 0 || (c.max_ratio >= 1.0 && std::isfinite(c.max_ratio))))
            throw std::invalid_argument("arbiter: max_ratio must be 0 or a finite value >= 1");
        for (const Class& k : c.classes)  // a command that costs nothing never advances its tenant's tag
            if (!(k.c0_ns >= 0 && k.ns_per_byte >= 0 && k.c0_ns + k.ns_per_byte > 0) || !std::isfinite(k.c0_ns + k.ns_per_byte))
                throw std::invalid_argument("arbiter: a class must cost more than 0 and a finite amount");
        double sum = 0;
        for (double w : weights) {
            if (!(w > 0) || !std::isfinite(w) || !std::isfinite(1.0 / w))
                throw std::invalid_argument("arbiter: weights must be finite and > 0");
            sum += w;
        }
        if (!std::isfinite(sum))
            throw std::invalid_argument("arbiter: weight sum must be finite");
        ratio_.assign(c.classes.size(), 1.0);
        for (size_t i = 0; i < t_.size(); i++) {
            t_[i].w = weights[i];
            t_[i].inv_w = 1.0 / weights[i];
            t_[i].share = weights[i] / sum;
            t_[i].slots = std::max(1u, unsigned(c.depth * t_[i].share));
        }
        if (use_tree_) {
            for (size_t i = 0; i < tree_p_; i++)
                tree_[tree_p_ + i].idx = static_cast<uint32_t>(i);
            for (size_t p = tree_p_; --p >= 1;) {
                const size_t ch = p << 1;
                const TreeNode& l = tree_[ch];
                const TreeNode& r = tree_[ch | 1u];
                const bool take_l = l.key <= r.key;
                tree_[p].key = take_l ? l.key : r.key;
                tree_[p].idx = take_l ? l.idx : r.idx;
            }
        }
        bool pow2_ok = c_.classes.size() >= 3 && c_.classes.size() <= 127;
        for (const Class& k : c_.classes)
            if (k.max_bytes == 0 || (k.max_bytes & (k.max_bytes - 1u)) != 0u) pow2_ok = false;
        if (pow2_ok) {
            use_lut_ = true;
            for (unsigned op_idx = 0; op_idx < 2; ++op_idx) {
                const uint8_t op = op_idx == 0 ? 0x02 : 0x01;
                for (unsigned lg = 0; lg < 32; ++lg)
                    cls_lut_[op_idx][lg] = static_cast<int8_t>(find_idx_linear(op, 1u << lg));
                cls_lut_[op_idx][32] = -1;
            }
        }
    }

    // A tenant's command, validated at this boundary (the tenant is not trusted): false, and nothing queued, for an unknown
    // tenant, no bytes, an op other than read or write, or no cost class.
    bool enqueue(const Cmd& x)
    {
        if (__builtin_expect(x.tenant >= num_tenants_ || x.bytes == 0 || ((x.op - 1u) & ~1u) != 0u, 0))
            return false;
        const int16_t k = find_idx(x);
        if (__builtin_expect(k < 0, 0))
            return false;
        T& t = t_[x.tenant];
        if (t.q.empty()) {
            t.start = std::max(v_, t.finish);  // a tenant that was idle starts at the current virtual time
            starts_[x.tenant] = t.start;
            backlogged_++;
            if (x.tenant < 64) active_mask_ |= (1ull << x.tenant);
            if (__builtin_expect(use_tree_, 0)) tree_update(x.tenant, t.start);
        }
        t.q.push_back(x, k);
        if (__builtin_expect(c_.fifo, 0)) push_fifo(x.tenant);
        return true;
    }
    size_t queued(uint32_t tenant) const { return t_.at(tenant).q.size(); }
    unsigned inflight(uint32_t tenant) const { return t_.at(tenant).inflight; }

    // The next command to send, or false when none may go now (drive full, all empty, or every backlogged tenant capped).
    bool pick(double now_ns, Cmd& out)
    {
        if (__builtin_expect(!fast_pick_, 0))
            return pick_slow(now_ns, out);
        if (inflight_ >= c_.depth || !backlogged_)
            return false;
        size_t best_idx = 0;
        if (num_tenants_ > 1) {
            const double* __restrict sp = starts_.data();
            const size_t n = num_tenants_;
            double best_s = sp[0];
            size_t idx = 0;
            for (size_t i = 1; i < n; ++i) {
                const double s = sp[i];
                const bool lt = s < best_s;
                best_s = lt ? s : best_s;
                idx = lt ? i : idx;
            }
            best_idx = idx;
        }
        T& best = t_[best_idx];
        out = best.q.front();
        best.q.pop_front();
        const double svc = (__builtin_expect(out.cls >= 0 && static_cast<uint32_t>(out.cls) < num_classes_, 1))
                               ? (c_.classes[out.cls].c0_ns + c_.classes[out.cls].ns_per_byte * out.bytes) * ratio_[out.cls]
                               : service_fallback(out);
        out.charged = svc;
        inflight_cost_ += svc;
        best.cost_in += svc;
        v_ = best.start;
        best.finish = best.start + svc * best.inv_w;
        best.start = best.finish;
        if (best.q.empty()) {
            backlogged_--;
            if (best_idx < 64) active_mask_ &= ~(1ull << best_idx);
            if (num_tenants_ > 1) starts_[best_idx] = INF_TAG;
        } else if (num_tenants_ > 1) {
            starts_[best_idx] = best.start;
        }
        best.used += svc;
        best.inflight++, inflight_++;
        writes_ += (out.op == 0x01);
        best.served += svc;
        return true;
    }

    // A tenant that went away: its queued commands are dropped (those in flight complete as usual). Returns how many.
    size_t drop(uint32_t tenant)
    {
        if (tenant >= num_tenants_) return 0;
        const size_t n = t_[tenant].q.size();
        if (n) {
            t_[tenant].q.clear();
            backlogged_--;
            if (tenant < 64) active_mask_ &= ~(1ull << tenant);
            starts_[tenant] = INF_TAG;
            if (use_tree_) tree_update(tenant, INF_TAG);
        }
        if (c_.fifo) order_.erase(std::remove(order_.begin(), order_.end(), tenant), order_.end());
        return n;
    }
    void done(uint32_t tenant, uint8_t op)
    {
        if (__builtin_expect(tenant >= num_tenants_ || !t_[tenant].inflight || (op == 0x01 && !writes_), 0))
            throw_no_inflight();
        T& t = t_[tenant];
        if (--t.inflight == 0 && __builtin_expect(track_inflight_mask_, 0)) inflight_mask_ &= ~(1ull << tenant);
        inflight_--;
        writes_ -= op == 0x01;
    }
    // A completion with the command and its observed dispatch -> completion time. The observation is the command's
    // device time only while the drive does not queue behind its channels (depth <= the drive's parallelism): the
    // calibration assumes that, so it is meant for the capped depth.
    void done(uint32_t tenant, const Cmd& x, double observed_ns)
    {
        const bool is_wr = (x.op == 0x01);
        const bool cal = c_.calibrate;
        const bool behind_write = cal && writes_ > (is_wr ? 1u : 0u);  // another write in flight at completion
        if (__builtin_expect(tenant >= num_tenants_ || !t_[tenant].inflight || (is_wr && !writes_), 0))
            throw_no_inflight();
        T& t = t_[tenant];
        if (--t.inflight == 0 && __builtin_expect(track_inflight_mask_, 0)) inflight_mask_ &= ~(1ull << tenant);
        inflight_--;
        writes_ -= is_wr;
        inflight_cost_ = std::max(0.0, inflight_cost_ - x.charged);
        t.cost_in = std::max(0.0, t.cost_in - x.charged);
        if (__builtin_expect(cal, 0))
            calibrate_done(x, observed_ns, behind_write);
    }

    double cost(const Cmd& x) const
    {
        if (c_.bytes_only)
            return x.bytes;
        size_t idx = 0;
        const Class* k = resolve_class(x, idx);
        const double base = (k->c0_ns + k->ns_per_byte * x.bytes) * ratio_[idx];
        return x.op == 0x01 && c_.calibrate && c_.charge_to_cause ? base + interf_ : base;
    }
    double interference() const { return interf_; }
    double inflight_cost() const { return inflight_cost_; }
    // the class model's predicted service time (calibrated if calibration is on), whatever the accounting mode
    double service(const Cmd& x) const
    {
        size_t idx = 0;
        const Class* k = resolve_class(x, idx);
        return (k->c0_ns + k->ns_per_byte * x.bytes) * ratio_[idx];
    }
    bool fits(const Cmd& x) const
    {
        return c_.inflight_budget_ns <= 0 || inflight_ == 0 || inflight_cost_ + service(x) <= c_.inflight_budget_ns;
    }  // per-write charge for reads' extra time (charge_to_cause)
    double ratio(size_t cls) const { return ratio_.at(cls); }  // the calibration's current correction per class
    int16_t find_idx(const Cmd& x) const
    {
        if (use_lut_ && x.bytes > 0 && ((x.op - 1u) & ~1u) == 0u) {
            const unsigned lg = x.bytes <= 1u ? 0u : (32u - arch::clz32(x.bytes - 1u));
            return cls_lut_[x.op & 1u][lg];
        }
        return find_idx_linear(x.op, x.bytes);
    }
    const Class* find(const Cmd& x) const
    {
        const int16_t idx = find_idx(x);
        return idx >= 0 ? &c_.classes[idx] : nullptr;
    }
    double served(uint32_t tenant) const { return t_.at(tenant).served; }  // accounted cost dispatched so far
    unsigned inflight() const { return inflight_; }

private:
    static constexpr double INF_TAG = std::numeric_limits<double>::infinity();
    struct alignas(16) TreeNode { double key; uint32_t idx; uint32_t pad; };
    int16_t find_idx_linear(uint8_t op, uint32_t bytes) const
    {
        for (size_t i = 0; i < c_.classes.size(); i++)
            if (c_.classes[i].op == op && bytes <= c_.classes[i].max_bytes)
                return int16_t(i);
        return -1;
    }
    __attribute__((noinline)) void tree_update(uint32_t tenant, double key) noexcept
    {
        size_t pos = tree_p_ + tenant;
        tree_[pos].key = key;
        for (pos >>= 1; pos; pos >>= 1) {
            const size_t ch = pos << 1;
            const TreeNode& l = tree_[ch];
            const TreeNode& r = tree_[ch | 1u];
            const bool take_l = l.key <= r.key;
            tree_[pos].key = take_l ? l.key : r.key;
            tree_[pos].idx = take_l ? l.idx : r.idx;
        }
    }
    __attribute__((noinline)) double service_fallback(const Cmd& x) const
    {
        size_t idx = 0;
        const Class* k = resolve_class(x, idx);
        return (k->c0_ns + k->ns_per_byte * x.bytes) * ratio_[idx];
    }
    __attribute__((noinline)) void calibrate_done(const Cmd& x, double observed_ns, bool behind_write)
    {
        if (c_.bytes_only || !(observed_ns > 0) || !std::isfinite(observed_ns))
            return;
        size_t idx = 0;
        const Class* k = resolve_class(x, idx);
        if (!k)
            return;
        double& r = ratio_[idx];
        const double model = k->c0_ns + k->ns_per_byte * x.bytes;
        if (!(model > 0))
            return;
        if (c_.charge_to_cause && x.op == 0x02 && behind_write) {  // extra over the read's calibrated base goes to writers
            const double capped_obs = (c_.max_ratio > 0 && observed_ns > model * c_.max_ratio) ? model * c_.max_ratio : observed_ns;
            pending_ += std::max(0.0, capped_obs - model * r);
            return;
        }
        double obs_r = observed_ns / model;
        if (c_.max_ratio > 0 && obs_r > c_.max_ratio) obs_r = c_.max_ratio;
        r += c_.ewma_alpha * (obs_r - r);  // the class's own (base) cost
        if (c_.max_ratio > 0 && r > c_.max_ratio) r = c_.max_ratio;
    }
    class CmdQueue {  // L1-contiguous power-of-two ring replacing std::deque per-command allocations
    public:
        explicit CmdQueue(size_t init_cap = 64) : buf_(init_cap), mask_(init_cap - 1) {}
        bool empty() const { return size_ == 0; }
        size_t size() const { return size_; }
        const Cmd& front() const { return buf_[head_]; }
        void push_back(const Cmd& c)
        {
            if (size_ == buf_.size()) grow();
            buf_[(head_ + size_) & mask_] = c;
            ++size_;
        }
        void push_back(const Cmd& c, int16_t cls)
        {
            if (size_ == buf_.size()) grow();
            Cmd& dst = buf_[(head_ + size_) & mask_];
            dst = c;
            dst.cls = cls;
            ++size_;
        }
        void pop_front() { head_ = (head_ + 1) & mask_; --size_; }
        void clear() { head_ = 0; size_ = 0; }

    private:
        __attribute__((noinline)) void grow()
        {
            const size_t ncap = buf_.size() * 2;
            std::vector<Cmd> next(ncap);
            for (size_t i = 0; i < size_; ++i) next[i] = buf_[(head_ + i) & mask_];
            buf_.swap(next);
            head_ = 0;
            mask_ = ncap - 1;
        }
        std::vector<Cmd> buf_;
        size_t head_ = 0, size_ = 0, mask_ = 0;
    };
    __attribute__((noinline)) static void throw_no_inflight()
    {
        throw std::logic_error("arbiter: completion without a command in flight");
    }
    __attribute__((noinline)) void push_fifo(uint32_t tenant) { order_.push_back(tenant); }
    __attribute__((noinline)) bool pick_slow(double now_ns, Cmd& out)
    {
        if (!c_.lending && now_ns - win0_ >= c_.window_ns) {
            win0_ = now_ns;
            for (T& t : t_)
                t.used = 0;
        }
        if (inflight_ >= c_.depth || !backlogged_)
            return false;
        T* best = nullptr;
        size_t best_idx = 0;
        double pre_svc = 0.0;
        bool have_svc = false;
        const bool reserve = c_.reserve && c_.inflight_budget_ns > 0;
        if (c_.fifo) {  // arrival order: the oldest command goes or nothing does
            if (order_.empty()) return false;
            best_idx = order_.front();
            if (c_.inflight_budget_ns > 0) {
                pre_svc = service(t_[best_idx].q.front());
                have_svc = true;
                if (inflight_ != 0 && inflight_cost_ + pre_svc > c_.inflight_budget_ns) return false;
            }
            best = &t_[best_idx];
            order_.pop_front();
        } else {
            if (!has_caps_) {
                if (!use_tree_) {
                    const double* __restrict sp = starts_.data();
                    const size_t n = num_tenants_;
                    double best_s = sp[0];
                    size_t idx = 0;
                    for (size_t i = 1; i < n; ++i) {
                        const double s = sp[i];
                        const bool lt = s < best_s;
                        best_s = lt ? s : best_s;
                        idx = lt ? i : idx;
                    }
                    best_idx = idx;
                } else {
                    best_idx = tree_[1].idx;
                }
                best = &t_[best_idx];
            } else if (t_.size() <= 64) {
                for (uint64_t m = active_mask_; m; m = arch::blsr64(m)) {
                    const size_t i = arch::ctz64(m);
                    T& t = t_[i];
                    if (!capped(t) && (!best || t.start < best->start)) best = &t, best_idx = i;
                }
            } else {
                for (size_t i = 0; i < t_.size(); i++) {
                    T& t = t_[i];
                    if (!t.q.empty() && !capped(t) && (!best || t.start < best->start)) best = &t, best_idx = i;
                }
            }
            if (!best)
                return false;
            if (c_.inflight_budget_ns > 0) {
                pre_svc = service(best->q.front());
                have_svc = true;
                if (reserve) {
                    if (!may_go(*best, best_idx, pre_svc)) {
                        best = within_own_slice(best_idx);  // it waits for room
                        if (!best) return false;
                        have_svc = false;
                    }
                } else if (inflight_ != 0 && inflight_cost_ + pre_svc > c_.inflight_budget_ns) {
                    return false;
                }
            }
        }
        out = best->q.front();
        best->q.pop_front();
        const double svc = have_svc ? pre_svc : service(out);
        out.charged = svc;
        inflight_cost_ += svc;
        best->cost_in += svc;
        const double cost = c_.bytes_only ? static_cast<double>(out.bytes)
                                          : (out.op == 0x01 && c_.calibrate && c_.charge_to_cause ? svc + interf_ : svc);
        v_ = best->start;
        best->finish = best->start + cost * best->inv_w;
        best->start = best->finish;  // the next command of a still-backlogged tenant
        if (best->q.empty()) {
            backlogged_--;
            if (best_idx < 64) active_mask_ &= ~(1ull << best_idx);
            starts_[best_idx] = INF_TAG;
            if (use_tree_) tree_update(static_cast<uint32_t>(best_idx), INF_TAG);
        } else {
            starts_[best_idx] = best->start;
            if (use_tree_) tree_update(static_cast<uint32_t>(best_idx), best->start);
        }
        best->used += cost;
        if (best->inflight == 0 && best_idx < 64) inflight_mask_ |= (1ull << best_idx);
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
    const Class* resolve_class(const Cmd& x, size_t& idx) const
    {
        if (__builtin_expect(x.cls >= 0 && static_cast<uint32_t>(x.cls) < num_classes_, 1)) {
            idx = static_cast<size_t>(x.cls);
            return &c_.classes[idx];
        }
        const Class* k = find(x);
        if (k) idx = static_cast<size_t>(k - c_.classes.data());
        return k;
    }
    struct T {
        double w = 1, inv_w = 1, share = 1, start = 0, finish = 0, used = 0, served = 0, cost_in = 0;  // cost_in: charged cost in flight
        unsigned slots = 1, inflight = 0;
        CmdQueue q;
    };
    // With reserve, while the next in tag order waits for room: the next of the tenants whose start tag is not past the
    // virtual time (they have not run ahead of the others) and whose head fits their own slice.
    T* within_own_slice(size_t& best_idx)
    {
        T* best = nullptr;
        if (t_.size() <= 64) {
            for (uint64_t m = active_mask_; m; m = arch::blsr64(m)) {
                const size_t i = arch::ctz64(m);
                T& t = t_[i];
                if (!capped(t) && t.start <= v_ && own_slice(t, service(t.q.front())) && (!best || t.start < best->start))
                    best = &t, best_idx = i;
            }
        } else {
            for (size_t i = 0; i < t_.size(); i++) {
                T& t = t_[i];
                if (!t.q.empty() && !capped(t) && t.start <= v_ && own_slice(t, service(t.q.front())) && (!best || t.start < best->start))
                    best = &t, best_idx = i;
            }
        }
        return best;
    }
    // the tenant's own caps: its static partition (slots, and its share of a budget) or, without lending, its window
    bool capped(const T& t) const
    {
        return (c_.static_partition && (t.inflight >= t.slots || (c_.inflight_budget_ns > 0 && t.inflight &&
                                                                  t.cost_in + service(t.q.front()) > c_.inflight_budget_ns * t.share))) ||
               (!c_.lending && t.used >= t.share * c_.window_ns * c_.device_rate);
    }
    bool own_slice(const T& t, double svc) const { return !t.inflight || t.cost_in + svc <= c_.inflight_budget_ns * t.share; }
    // reserve: within its own slice, or borrowing while every other queued (or, variant, in-flight) tenant's unused slice stays free
    bool may_go(const T& t, size_t tid, double c) const
    {
        const double b = c_.inflight_budget_ns;
        if (own_slice(t, c))
            return true;
        double held = 0;  // the unused slices of the other tenants that have commands queued
        if (t_.size() <= 64) {
            const uint64_t mask = (c_.reserve_inflight ? (active_mask_ | inflight_mask_) : active_mask_) & ~(1ull << tid);
            for (uint64_t m = mask; m; m = arch::blsr64(m)) {
                const T& u = t_[arch::ctz64(m)];
                held += std::max(0.0, b * u.share - u.cost_in);
            }
        } else {
            for (const T& u : t_)
                if (&u != &t && (!u.q.empty() || (c_.reserve_inflight && u.inflight)))
                    held += std::max(0.0, b * u.share - u.cost_in);
        }
        return inflight_cost_ + c + held <= b;
    }
    Config c_;
    std::vector<T> t_;
    std::vector<double> starts_;
    std::vector<double> ratio_;  // per class: observed / predicted, EWMA (1 without calibration)
    double interf_ = 0, pending_ = 0;  // charge_to_cause: per-write charge (EWMA), reads' extra time since the last write
    unsigned writes_ = 0;              // writes in flight
    std::deque<uint32_t> order_;       // fifo: tenants in command arrival order
    double inflight_cost_ = 0;         // sum of `charged` over commands in flight
    double v_ = 0, win0_ = 0;
    unsigned inflight_ = 0, backlogged_ = 0;
    uint32_t num_tenants_ = 0;
    uint32_t num_classes_ = 0;
    uint64_t active_mask_ = 0;         // bit i set when t_[i].q is non-empty (t_.size() <= 64)
    uint64_t inflight_mask_ = 0;       // bit i set when t_[i].inflight > 0 (t_.size() <= 64)
    bool has_caps_ = false;
    bool use_tree_ = false;
    bool fast_pick_ = false;
    bool track_inflight_mask_ = false;
    bool use_lut_ = false;
    size_t tree_p_ = 1;
    std::vector<TreeNode> tree_;       // complete binary winner tree over active tenants' start tags
    int8_t cls_lut_[2][33]{};          // O(1) class lookup indexed by (op & 1, ceil_log2(bytes))
};

}  // namespace xmem::arbiter
