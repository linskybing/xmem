// Neighbour load estimation for xmem::split from xmem::counters() deltas (L1 hits, L2 in-place accesses, SSD
// reads and writes). Periodically converts counter deltas over elapsed time into per-resource bytes/s and feeds them to
// split::plan_policy::set_load or split::model::load.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xmem/paths/path.h"
#include "xmem/split/model.h"

namespace xmem::split {

// Resource weights per byte of each cache traffic source (L2 in-place accesses, SSD reads, SSD writes).
struct cache_resources {
    std::vector<use> l2_uses;
    std::vector<use> ssd_read_uses;
    std::vector<use> ssd_write_uses;
};

class cache_load_tracker {
public:
    static constexpr double DEFAULT_ALPHA = 0.3;
    // Coalesced in-place PCIe/cacheline access width for L2 hits; SSD transfers move full page_bytes.
    static constexpr size_t DEFAULT_L2_HIT_BYTES = 128;

    cache_load_tracker(size_t page_bytes, cache_resources res, double alpha = DEFAULT_ALPHA,
                       size_t l2_hit_bytes = DEFAULT_L2_HIT_BYTES)
        : page_bytes_(page_bytes), l2_hit_bytes_(l2_hit_bytes), alpha_(alpha), res_(std::move(res))
    {
        if (!page_bytes_ || !l2_hit_bytes_)
            throw std::invalid_argument("xmem: cache_load: page_bytes and l2_hit_bytes must be > 0");
        if (!std::isfinite(alpha_) || alpha_ <= 0.0 || alpha_ > 1.0)
            throw std::invalid_argument("xmem: cache_load: alpha must lie in (0, 1]");
        for (const auto* list : {&res_.l2_uses, &res_.ssd_read_uses, &res_.ssd_write_uses}) {
            for (const use& u : *list) {
                if (u.resource.empty() || !std::isfinite(u.per_byte) || u.per_byte < 0.0)
                    throw std::invalid_argument("xmem: cache_load: resource name non-empty and per_byte finite >= 0 required");
                load_.emplace(u.resource, 0.0);
            }
        }
    }

    // Updates EWMA neighbour loads from raw xmem::counters() array [L1_HITS, L2_HITS, SSD_READS, SSD_WRITES] at now_s.
    void sample(const unsigned long long counters[4], double now_s)
    {
        if (!counters)
            throw std::invalid_argument("xmem: cache_load: null counters pointer");
        if (!std::isfinite(now_s))
            throw std::invalid_argument("xmem: cache_load: timestamp must be finite");
        if (!has_baseline_) {
            record_baseline(counters, now_s);
            return;
        }
        const double dt = now_s - prev_t_;
        if (!std::isfinite(dt) || dt < 0.0) {
            record_baseline(counters, now_s);
            return;
        }
        for (size_t i = 0; i < 4; i++) {
            if (counters[i] < prev_[i]) {
                record_baseline(counters, now_s);
                return;
            }
        }
        if (dt == 0.0)
            return;
        const double l2_bps = static_cast<double>(counters[1] - prev_[1]) * static_cast<double>(l2_hit_bytes_) / dt;
        const double r_bps = static_cast<double>(counters[2] - prev_[2]) * static_cast<double>(page_bytes_) / dt;
        const double w_bps = static_cast<double>(counters[3] - prev_[3]) * static_cast<double>(page_bytes_) / dt;
        if (!std::isfinite(l2_bps) || !std::isfinite(r_bps) || !std::isfinite(w_bps)) {
            record_baseline(counters, now_s);
            return;
        }
        std::map<std::string, double> inst;
        for (const auto& [r, _] : load_)
            inst.emplace(r, 0.0);
        for (const use& u : res_.l2_uses)
            inst[u.resource] += l2_bps * u.per_byte;
        for (const use& u : res_.ssd_read_uses)
            inst[u.resource] += r_bps * u.per_byte;
        for (const use& u : res_.ssd_write_uses)
            inst[u.resource] += w_bps * u.per_byte;
        for (const auto& [r, cur] : inst) {
            if (!std::isfinite(cur)) {
                record_baseline(counters, now_s);
                return;
            }
        }
        for (auto& [r, val] : load_) {
            const double cur = inst[r];
            val = has_ewma_ ? (1.0 - alpha_) * val + alpha_ * cur : cur;
        }
        has_ewma_ = true;
        record_baseline(counters, now_s);
    }

    template <class Store> void sample_store(const Store& st, double now_s = steady_seconds())
    {
        unsigned long long c[4]{};
        st.counters(c);
        sample(c, now_s);
    }

    void apply(plan_policy& policy) const
    {
        for (const auto& [r, bps] : load_)
            policy.set_load(r, bps);
    }

    void apply(model& m) const
    {
        for (const auto& [r, bps] : load_)
            m.load[r] = bps;
    }

    void reset() noexcept
    {
        has_baseline_ = false;
        has_ewma_ = false;
        prev_.fill(0);
        for (auto& [_, v] : load_)
            v = 0.0;
    }

    const std::map<std::string, double>& loads() const { return load_; }

private:
    void record_baseline(const unsigned long long counters[4], double now_s) noexcept
    {
        prev_t_ = now_s;
        for (size_t i = 0; i < 4; i++)
            prev_[i] = counters[i];
        has_baseline_ = true;
    }

    size_t page_bytes_, l2_hit_bytes_;
    double alpha_;
    cache_resources res_;
    bool has_baseline_ = false;
    bool has_ewma_ = false;
    double prev_t_ = 0.0;
    std::array<unsigned long long, 4> prev_{};
    std::map<std::string, double> load_;
};

}  // namespace xmem::split
