// xmem::split resource model: each (reader, GPU) pair declares the shared resources one unit of its work uses and an
// alone rate; each resource has a measured capacity. make_plan() divides one GPU's demand between its two pairs so
// that the step time T is least, and names the resources that bind (those at capacity at the optimum). No path types:
// path readers copy `caps::uses` x bytes per unit into a pair, in-place readers call link_uses / cpu_uses.
// Capacities and alone rates come as `resources` entries of the XMEM_PATHS string the entry point passes (apply_resources):
//   resources:dimm:0=34.3e9,pcie/down:0000:86:00.0=57e9       capacity per second, in the unit of the uses
//   resources:id=<reader>,rate=23.7e9                          alone units per second of every pair of that reader
// shortcut: two pairs per GPU, closed form; the LP over all pairs and GPUs waits for multi-GPU work.
// A switch's inner hop is a link too (`pcie/down:<port>`) and needs a capacity.
// shortcut: no `xsocket` use, and link_uses does not check the node against the GPU's; add it with the cross-socket measurement.
#pragma once

#include <algorithm>
#include <climits>
#include <limits>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/registry.h"
#include "xmem/topology.h"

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
            if (!c.empty() || !(rate > 0))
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
            if (!(cap > 0) || !m.capacity.emplace(resource, cap).second)
                throw std::invalid_argument("xmem: resources: " + resource + " is repeated or not > 0");
        }
    }
}

namespace detail {

inline double per_unit(const pair& p, const std::string& resource)
{
    double s = 0;
    for (const use& u : p.uses)
        if (u.resource == resource)
            s += u.per_byte;
    return s;
}

// Time as a function of x, the units of the first pair: a * x + b, caused by `resource` (empty: a pair's own rate).
struct line {
    std::string resource;
    double a = 0, b = 0;
};

inline std::vector<line> lines(const model& m, const pair& p, const pair& q, double demand)
{
    if (!(p.rate > 0 && q.rate > 0))
        throw std::invalid_argument("xmem: plan: a pair has no alone rate (resources:id=" + (p.rate > 0 ? q : p).reader + ",rate=)");
    std::set<std::string> used;
    for (const pair* r : {&p, &q})
        for (const use& u : r->uses)
            used.insert(u.resource);
    std::vector<line> out = {{"", 1 / p.rate, 0}, {"", -1 / q.rate, demand / q.rate}};
    for (const std::string& r : used) {
        const auto cap = m.capacity.find(r);
        if (cap == m.capacity.end())
            throw std::invalid_argument("xmem: plan: no capacity for " + r + " (resources:" + r + "=)");
        out.push_back({r, (per_unit(p, r) - per_unit(q, r)) / cap->second, per_unit(q, r) * demand / cap->second});
    }
    return out;
}

inline double time_at(const std::vector<line>& ls, double x)
{
    double t = 0;
    for (const line& l : ls)
        t = std::max(t, l.a * x + l.b);
    return t;
}

}  // namespace detail

// Divides `demand` units of `gpu` between its two pairs (the pairs with that `gpu`). T(x) is the longest of
// the resources' load / capacity and the pairs' x / rate: convex and piecewise linear, so its least value is at a
// crossing of two lines or at a bound. Among equally good splits the middle one is taken, away from every other limit.
inline plan make_plan(const model& m, int gpu, long demand)
{
    std::vector<size_t> at;
    for (size_t i = 0; i < m.pairs.size(); i++)
        if (m.pairs[i].gpu == gpu)
            at.push_back(i);
    if (at.size() != 2)
        throw std::invalid_argument("xmem: plan: GPU " + std::to_string(gpu) + " has " + std::to_string(at.size()) + " pairs (need 2)");
    const pair &p = m.pairs[at[0]], &q = m.pairs[at[1]];
    if (demand < 0 || p.grain < 1 || q.grain < 1 || (p.grain > 1 && q.grain > 1) || p.lo > p.hi || q.lo > q.hi)
        throw std::invalid_argument("xmem: plan: demand >= 0, lo <= hi and a grain of 1 on at least one pair are required");
    const double d = static_cast<double>(demand);
    const double from = std::max({double(p.lo), d - double(q.hi), 0.0}), to = std::min({double(p.hi), d - double(q.lo), d});
    if (from > to)
        throw std::invalid_argument("xmem: plan: the sources of GPU " + std::to_string(gpu) + " cannot hold " + std::to_string(demand) + " units");
    const auto ls = detail::lines(m, p, q, d);
    std::vector<double> xs = {from, to};
    for (const auto& l : ls)
        for (const auto& k : ls)
            if (l.a != k.a)
                xs.push_back(std::clamp((k.b - l.b) / (l.a - k.a), from, to));
    double best = std::numeric_limits<double>::infinity();
    for (double x : xs)
        best = std::min(best, detail::time_at(ls, x));
    double first = std::numeric_limits<double>::infinity(), last = -first;
    for (double x : xs)
        if (detail::time_at(ls, x) <= best * (1 + 1e-9))
            first = std::min(first, x), last = std::max(last, x);
    const double mid = (first + last) / 2;

    plan out;
    out.units.assign(m.pairs.size(), 0);
    out.seconds = best;
    // the pair with a grain takes whole grains inside [from, to]; the other takes the rest
    const bool first_gets_grain = p.grain > 1;
    const long g = std::max(p.grain, q.grain), lo = static_cast<long>(first_gets_grain ? from : d - to), hi = static_cast<long>(first_gets_grain ? to : d - from);
    const double want = first_gets_grain ? mid : d - mid;
    const long a = (lo + g - 1) / g * g, b = hi / g * g;  // the whole grains inside [lo, hi], if a <= b
    const long y = a <= b ? std::clamp(std::lround(want / static_cast<double>(g)) * g, a, b)
                                                     : want - static_cast<double>(lo) <= static_cast<double>(hi) - want ? lo : hi;  // else the nearer bound
    out.units[at[first_gets_grain ? 0 : 1]] = y, out.units[at[first_gets_grain ? 1 : 0]] = demand - y;
    for (const auto& l : ls)
        if (!l.resource.empty() && best > 0 && l.a * mid + l.b >= best * (1 - 1e-6))
            out.binds.push_back(l.resource);
    return out;
}

}  // namespace xmem::split
