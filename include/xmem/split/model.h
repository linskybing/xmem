// xmem::split resource model: (reader, GPU) pairs with the resources a unit of their work uses and alone rates, resource
// capacities, the neighbours' load; make_plan divides a GPU's demand among its pairs for the least step time
// (docs/design.md, "Split"; capacities and rates from XMEM_PATHS `resources` entries).
// shortcut: one GPU per plan; a plan over several GPUs' shared pairs waits for multi-GPU work.
// shortcut: no `xsocket` use, and link_uses does not check the node against the GPU's; add it with the cross-socket measurement.
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/paths/registry.h"
#include "xmem/split/split.h"
#include "xmem/split/lp.h"
#include "xmem/paths/topology.h"

namespace xmem::split {

struct pair {
    std::string reader;
    int gpu = 0;                // the GPU whose work the pair takes (a CPU reader has one pair per GPU it serves)
    std::vector<use> uses;      // per unit: the per-byte uses of link_uses / cpu_uses / caps::uses x bytes per unit
    long lo = 0, hi = LONG_MAX; // units the source holds
    long grain = 1;             // units move in multiples of it
    double rate = 0;            // alone units per second
};

struct model {
    std::vector<pair> pairs;
    std::map<std::string, double> capacity;  // per second
    std::map<std::string, double> load;      // per second, used by others (e.g. the cache's own traffic)
};

struct plan {
    std::vector<long> units;             // per model pair, 0 for pairs of other GPUs
    double seconds = 0;                  // least step time of the readers, before rounding to grains
    std::vector<std::string> binds;      // resources at capacity at the optimum
};

// A GPU reading host memory of NUMA node `node` in place: the node's DIMM and the links down to the GPU.
inline std::vector<use> link_uses(const std::filesystem::path& sysfs, int node, const std::string& gpu)
{
    std::vector<use> u = {{"dimm:" + std::to_string(node), 1}};
    for (const use& l : topology::route(sysfs, "", gpu))
        u.push_back(l);
    return u;
}

// CPU threads of `node` reading its memory in place; the capacity of `cores:<node>` is their measured rate.
inline std::vector<use> cpu_uses(int node)
{
    return {{"dimm:" + std::to_string(node), 1}, {"cores:" + std::to_string(node), 1}};
}

inline void apply_resources(model& m, const std::string& spec)
{
    for (auto& [name, c] : parse_paths(spec)) {
        if (name != "resources")
            continue;
        if (c.count("id")) {
            const std::string id = take_str(c, "id", "");
            const double rate = take_f64(c, "rate", 0);
            if (!c.empty() || !(rate > 0) || !std::isfinite(rate))
                throw std::invalid_argument("xmem: resources: row id=" + id + " takes only rate=<number > 0>");
            bool found = false;
            for (pair& p : m.pairs)
                if (p.reader == id) {
                    if (p.rate > 0)
                        throw std::invalid_argument("xmem: resources: two rows for reader \"" + id + "\"");
                    p.rate = rate, found = true;
                }
            if (!found)
                throw std::invalid_argument("xmem: resources: no reader \"" + id + "\"");
            continue;
        }
        while (!c.empty()) {
            const std::string resource = c.begin()->first;
            const double cap = take_f64(c, resource, 0);
            if (!(cap > 0) || !std::isfinite(cap) || !m.capacity.emplace(resource, cap).second)
                throw std::invalid_argument("xmem: resources: " + resource + " is repeated or not > 0");
        }
    }
}

constexpr double MIN_LEFT = 1e-3;  // a resource the neighbours fill is planned with this share of its capacity left
constexpr double TIE = 1e-9;       // splits within this share of the least step time are equally good
constexpr double BIND = 1e-6;      // a resource binds when its load is within this share of the step time

namespace detail {

inline double per_unit(const pair& p, const std::string& resource)
{
    double s = 0;
    for (const use& u : p.uses)
        if (u.resource == resource)
            s += u.per_byte;
    return s;
}

inline long sat_add(long a, long b) { return a > LONG_MAX - b ? LONG_MAX : a + b; }

// The pairs of `gpu`, in model order.
inline std::vector<size_t> pairs_of(const model& m, int gpu)
{
    std::vector<size_t> at;
    for (size_t i = 0; i < m.pairs.size(); i++)
        if (m.pairs[i].gpu == gpu)
            at.push_back(i);
    if (at.empty())
        throw std::invalid_argument("xmem: plan: GPU " + std::to_string(gpu) + " has 0 pairs");
    return at;
}

inline void check(const std::vector<const pair*>& ps, long demand, int gpu)
{
    bool one = false;
    long lo = 0, hi = 0;
    for (const pair* p : ps) {
        if (p->grain < 1 || p->lo > p->hi || p->lo < 0)
            throw std::invalid_argument("xmem: plan: grains >= 1 and 0 <= lo <= hi are required");
        if (!(p->rate > 0) || !std::isfinite(p->rate))
            throw std::invalid_argument("xmem: plan: a pair has no alone rate (resources:id=" + p->reader + ",rate=)");
        for (const use& u : p->uses)
            if (!std::isfinite(u.per_byte) || u.per_byte < 0)
                throw std::invalid_argument("xmem: plan: resource use must be finite and >= 0");
        one |= p->grain == 1, lo = sat_add(lo, p->lo), hi = sat_add(hi, p->hi);
    }
    if (demand < 0 || !one)
        throw std::invalid_argument("xmem: plan: demand >= 0 and a grain of 1 on at least one pair are required");
    if (lo > demand || hi < demand)
        throw std::invalid_argument("xmem: plan: the sources of GPU " + std::to_string(gpu) + " cannot hold " + std::to_string(demand) + " units");
}

// The step time as a linear program over x_i = units / demand and t = T * fastest / demand (columns x.., t); caps
// gets each used resource's capacity left by the neighbours.
struct program {
    std::vector<lp::row> rows;
    std::vector<std::pair<std::string, double>> caps;
    double fastest = 0;
};

inline void add_row(program& g, std::vector<double> a, lp::rel r, double b)
{
    double big = 0;
    for (double v : a) {
        if (!std::isfinite(v))
            throw std::invalid_argument("xmem: plan: LP coefficients must be finite");
        big = std::max(big, std::abs(v));
    }
    if (!(big > 0) || !std::isfinite(big) || !std::isfinite(b))
        throw std::invalid_argument("xmem: plan: invalid LP row");
    for (double& v : a)
        v /= big;
    g.rows.push_back({std::move(a), r, b / big});
}

inline program step_program(const model& m, const std::vector<const pair*>& ps, long demand)
{
    program g;
    const size_t n = ps.size();
    const double d = static_cast<double>(demand);
    for (const pair* p : ps)
        g.fastest = std::max(g.fastest, p->rate);
    for (size_t i = 0; i < n; i++) {
        std::vector<double> a(n + 1, 0);
        a[i] = 1, a[n] = -ps[i]->rate / g.fastest;
        add_row(g, a, lp::rel::le, 0);
        a[n] = 0;
        if (ps[i]->hi < demand)
            add_row(g, a, lp::rel::le, static_cast<double>(ps[i]->hi) / d);
        if (ps[i]->lo > 0)
            add_row(g, a, lp::rel::ge, static_cast<double>(ps[i]->lo) / d);
    }
    std::set<std::string> used;
    for (const pair* p : ps)
        for (const use& u : p->uses)
            used.insert(u.resource);
    for (const std::string& r : used) {
        const auto cap = m.capacity.find(r);
        if (cap == m.capacity.end())
            throw std::invalid_argument("xmem: plan: no capacity for " + r + " (resources:" + r + "=)");
        if (!std::isfinite(cap->second) || !(cap->second > 0))
            throw std::invalid_argument("xmem: plan: capacity for " + r + " must be finite and > 0");
        const auto busy = m.load.find(r);
        const double busy_load = busy == m.load.end() ? 0.0 : busy->second;
        if (!std::isfinite(busy_load) || busy_load < 0)
            throw std::invalid_argument("xmem: plan: neighbour load for " + r + " must be finite and >= 0");
        const double left = std::max(cap->second * MIN_LEFT, cap->second - busy_load);
        g.caps.emplace_back(r, left);
        std::vector<double> a(n + 1, 0);
        for (size_t i = 0; i < n; i++)
            a[i] = per_unit(*ps[i], r);
        a[n] = -left / g.fastest;
        add_row(g, a, lp::rel::le, 0);
    }
    std::vector<double> sum(n + 1, 1);
    sum[n] = 0;
    add_row(g, sum, lp::rel::eq, 1);
    return g;
}

// The mean of every x_i's least and greatest value over the optimal face (t <= t * (1 + TIE)): feasible, as a mean of
// feasible points, and away from every limit the optimum does not need.
inline std::vector<double> middle(size_t n, program g, double t)
{
    std::vector<double> top(n + 1, 0);
    top[n] = 1;
    g.rows.push_back({top, lp::rel::le, t * (1 + TIE) + TIE});
    std::vector<double> mid(n, 0);
    for (size_t i = 0; i < n; i++)
        for (const double sign : {1.0, -1.0}) {
            std::vector<double> c(n + 1, 0);
            c[i] = sign;
            const auto x = lp::minimise(c, g.rows);
            if (!x)
                throw std::logic_error("xmem: plan: the optimal face lost its optimum");
            for (size_t j = 0; j < n; j++)
                mid[j] += (*x)[j] / static_cast<double>(2 * n);
        }
    return mid;
}

// Whole-grain units near x (sum demand). Pairs take their units in order, grained ones first, each inside its bounds
// and those the pairs still to come leave it (the demand less their most / least); the last grain-1 pair takes the rest.
inline std::vector<long> rounded(const std::vector<const pair*>& ps, const std::vector<double>& x, long demand)
{
    const size_t n = ps.size();
    std::vector<size_t> order;
    for (size_t pass = 0; pass < 2; pass++)
        for (size_t i = 0; i < n; i++)
            if ((ps[i]->grain > 1) == (pass == 0))
                order.push_back(i);
    std::vector<long> y(n, 0);
    long left = demand;
    for (size_t k = 0; k < n; k++) {
        const size_t i = order[k];
        long rest_lo = 0, rest_hi = 0;
        for (size_t j = k + 1; j < n; j++)
            rest_lo = sat_add(rest_lo, ps[order[j]]->lo), rest_hi = sat_add(rest_hi, ps[order[j]]->hi);
        const long lo = std::max(ps[i]->lo, rest_hi == LONG_MAX ? 0 : left - rest_hi), hi = std::min(ps[i]->hi, left - rest_lo);
        if (lo > hi)
            throw std::invalid_argument("xmem: plan: the pairs' bounds cannot add up to " + std::to_string(demand) + " units");
        const long g = ps[i]->grain, b = hi / g * g;
        const double want = k + 1 == n ? static_cast<double>(left) : x[i];
        if (lo <= b) {
            const long qa = lo > 0 ? (lo - 1) / g + 1 : 0, qb = hi / g;
            const long a = qa * g;  // <= qb * g == b <= LONG_MAX, no overflow
            const double q = want / static_cast<double>(g);
            if (q <= static_cast<double>(qa))
                y[i] = a;
            else if (q >= static_cast<double>(qb))
                y[i] = b;
            else
                y[i] = std::clamp(std::lround(q) * g, a, b);
        } else {  // no whole grain inside: the nearer bound
            y[i] = want - static_cast<double>(lo) <= static_cast<double>(hi) - want ? lo : hi;
        }
        left -= y[i];
    }
    if (left != 0)
        throw std::invalid_argument("xmem: plan: the pairs' grains and bounds cannot add up to " + std::to_string(demand) + " units");
    return y;
}

inline std::vector<std::string> binds(const program& g, const std::vector<const pair*>& ps, const std::vector<double>& units, double seconds)
{
    std::vector<std::string> out;
    for (const auto& [r, left] : g.caps) {
        double load = 0;
        for (size_t i = 0; i < ps.size(); i++)
            load += per_unit(*ps[i], r) * units[i];
        if (seconds > 0 && load / left >= seconds * (1 - BIND))
            out.push_back(r);
    }
    return out;
}

}  // namespace detail

// Divides `demand` units of `gpu` among its pairs (any number) so that the step time T is least: T bounds every pair's
// units / rate and every resource's load / capacity left by the neighbours (a linear program, xmem/split/lp.h); among
// equally good splits, the middle (detail::middle).
inline plan make_plan(const model& m, int gpu, long demand)
{
    const std::vector<size_t> at = detail::pairs_of(m, gpu);
    std::vector<const pair*> ps;
    for (size_t i : at)
        ps.push_back(&m.pairs[i]);
    detail::check(ps, demand, gpu);
    plan out;
    out.units.assign(m.pairs.size(), 0);
    if (demand == 0)
        return out;
    const size_t n = ps.size();
    const double d = static_cast<double>(demand);
    const detail::program g = detail::step_program(m, ps, demand);
    std::vector<double> cost(n + 1, 0);
    cost[n] = 1;
    const auto best = lp::minimise(cost, g.rows);
    if (!best)
        throw std::invalid_argument("xmem: plan: no split of GPU " + std::to_string(gpu) + "'s units is feasible");
    out.seconds = (*best)[n] * d / g.fastest;
    std::vector<double> units = detail::middle(n, g, (*best)[n]);
    for (double& u : units)
        u *= d;
    const std::vector<long> y = detail::rounded(ps, units, demand);
    for (size_t i = 0; i < n; i++)
        out.units[at[i]] = y[i];
    out.binds = detail::binds(g, ps, units, out.seconds);
    return out;
}

// A policy for the pairs of one GPU, in reader order: each step's units from make_plan. With `learn`, each pair's
// rate follows its measured units per second at a sync point (a moving average), so contention the model has no term
// for enters through measurement; a pair given no units drifts back to its model rate, so it is tried again.
// set_load() takes the neighbours' use of a resource per second.
// shortcut: a learned rate already includes contention the resource rows charge again (plans err toward the slower
// split); keep alone rates and measured contention apart once the counters measure both.
class plan_policy : public policy {
public:
    plan_policy(model m, int gpu, bool learn = true) : m_(std::move(m)), gpu_(gpu), learn_(learn), at_(detail::pairs_of(m_, gpu))
    {
        for (size_t i : at_)
            prior_.push_back(m_.pairs[i].rate);
    }

    std::vector<long> choose(int, long total) override
    {
        const plan p = make_plan(m_, gpu_, total);
        std::vector<long> c(at_.size());
        for (size_t k = 0; k < at_.size(); k++)
            c[k] = p.units[at_[k]];
        return c;
    }

    void observe(const step& s) override
    {
        if (!learn_)
            return;
        if (s.counts.size() != at_.size() || s.done.size() != at_.size())
            throw std::invalid_argument("xmem: plan_policy: a step of " + std::to_string(s.counts.size()) + " readers, " +
                                        std::to_string(at_.size()) + " pairs");
        for (size_t k = 0; k < at_.size(); k++) {
            double& r = m_.pairs[at_[k]].rate;
            double sample = prior_[k];
            if (s.counts[k] > 0 && s.done[k] > 0) {  // NaN compares false
                const double obs = static_cast<double>(s.counts[k]) / s.done[k];
                if (std::isfinite(obs) && obs > 0)
                    sample = obs;
            }
            r = KEEP * r + (1 - KEEP) * sample;
        }
    }
    bool timed() const override { return learn_; }

    void set_load(const std::string& resource, double per_second)
    {
        if (!std::isfinite(per_second) || per_second < 0)
            throw std::invalid_argument("xmem: plan_policy: neighbour load must be finite and >= 0");
        m_.load[resource] = per_second;
    }
    const model& current() const { return m_; }

private:
    model m_;
    int gpu_;
    bool learn_;
    std::vector<size_t> at_;
    std::vector<double> prior_;  // the model's rates
};

}  // namespace xmem::split
