// The resource model (xmem/split/model.h) on synthetic hosts built from measured rates; no device. Each case must name
// the resource the research measured as binding. Rates and capacities in bytes per second, one unit = one byte.
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <string>

#include "check.h"
#include "fake_sysfs.h"
#include "xmem/split/model.h"
#include "xmem/main.h"

using namespace xmem;
using ids = std::vector<std::string>;

template <class F> static bool throws(F&& f, const char* text)
{
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(text) != std::string::npos;
    }
    return false;
}

static split::pair reader(const char* name, int gpu, std::vector<use> uses) { return {name, gpu, std::move(uses)}; }

static std::vector<use> joined(std::vector<use> a, const std::vector<use>& b)
{
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

constexpr long B = 1'000'000'000;

static void single_dimm()  // one DIMM, CPU in place + GPU link: the DIMM binds (28.5 + 23.7 alone, 34.3 together)
{
    fake_sysfs s;
    s.device("pci0000:16/0000:16:01.0/0000:17:00.0");
    split::model m;
    m.pairs = {reader("link", 0, split::link_uses(s.root(), 0, "0000:17:00.0")), reader("cpu", 0, split::cpu_uses(0))};
    split::apply_resources(m, "emu:page=1;resources:dimm:0=34.3e9,cores:0=23.7e9,pcie/down:0000:17:00.0=57e9;"
                              "resources:id=link,rate=28.5e9;resources:id=cpu,rate=23.7e9");
    const split::plan p = split::make_plan(m, 0, B);
    CK(p.binds == ids{"dimm:0"} && p.units[0] + p.units[1] == B);
    CK(std::abs(p.seconds - B / 34.3e9) < 1e-12);
    CK(p.units[0] <= 28.5e9 * p.seconds && p.units[1] <= 23.7e9 * p.seconds);
    // optimal splits run from link = B - 23.7e9 T to 28.5e9 T; the middle is taken
    CK(std::abs(p.units[0] - (B - 23.7e9 * p.seconds + 28.5e9 * p.seconds) / 2) <= 1);
}

static void shared_gpu_link()  // narrow GPU link: the SSD's bytes enter through the GPU's link too, so it adds nothing to the link reader
{
    fake_sysfs s;
    s.device("pci0000:00/0000:00:01.1/0000:01:00.0");  // GPU
    s.device("pci0000:00/0000:00:01.4/0000:02:00.0");  // SSD
    split::model m;
    m.pairs = {reader("link", 0, split::link_uses(s.root(), 0, "0000:01:00.0")),
               reader("ssd", 0, joined({{"ssd:0000:02:00.0", 1}}, topology::route(s.root(), "0000:02:00.0", "0000:01:00.0")))};
    split::apply_resources(m, "resources:dimm:0=50.8e9,pcie/down:0000:01:00.0=13.4e9,pcie/up:0000:02:00.0=7e9,"
                              "ssd:0000:02:00.0=6.64e9;resources:id=link,rate=13.4e9;resources:id=ssd,rate=6.64e9");
    const split::plan p = split::make_plan(m, 0, B);
    CK(p.binds == ids{"pcie/down:0000:01:00.0"});
    CK(std::abs(p.seconds - B / 13.4e9) < 1e-12);  // no gain over the link reader alone
}

static void nic_and_link_reader_on_one_gpu()  // a NIC writing into GPU 2 beside a link reader on GPU2: GPU2's link binds
{
    fake_sysfs s;
    s.device("pci0000:80/0000:80:01.0/0000:86:00.0");  // GPU2
    s.device("pci0000:80/0000:80:03.0/0000:87:00.0");  // GPU3
    s.device("pci0000:80/0000:80:05.0/0000:88:00.0");  // NIC
    split::model m;
    m.pairs = {reader("link2", 2, split::link_uses(s.root(), 1, "0000:86:00.0")),
               reader("rdma2", 2, joined({{"dimm@peer:0", 1}, {"nic:0000:88:00.0", 1}}, topology::route(s.root(), "0000:88:00.0", "0000:86:00.0"))),
               reader("link3", 3, split::link_uses(s.root(), 1, "0000:87:00.0")),
               reader("rdma3", 3, joined({{"dimm@peer:0", 1}, {"nic:0000:88:00.0", 1}}, topology::route(s.root(), "0000:88:00.0", "0000:87:00.0")))};
    split::apply_resources(m, "resources:dimm:1=59e9,dimm@peer:0=59e9,nic:0000:88:00.0=10.3e9,pcie/up:0000:88:00.0=12.5e9,"
                              "pcie/down:0000:86:00.0=12.2e9,pcie/down:0000:87:00.0=12.2e9;"
                              "resources:id=link2,rate=12.2e9;resources:id=rdma2,rate=10.29e9;"
                              "resources:id=link3,rate=12.2e9;resources:id=rdma3,rate=10.29e9");
    const split::plan p = split::make_plan(m, 2, B);
    CK(p.binds == ids{"pcie/down:0000:86:00.0"} && p.units[2] == 0 && p.units[3] == 0);  // GPU3's pairs are untouched
    CK(std::abs(p.seconds - B / 12.2e9) < 1e-12);
    CK(split::make_plan(m, 3, B).binds == ids{"pcie/down:0000:87:00.0"});  // the same pairs, asked per GPU
}

static void limits_and_errors()
{
    split::model m;
    m.pairs = {reader("a", 0, {{"x:0", 1}}), reader("b", 0, {{"y:0", 1}})};
    m.pairs[0].rate = 10, m.pairs[1].rate = 5;
    m.capacity = {{"x:0", 10}, {"y:0", 5}};
    split::plan p = split::make_plan(m, 0, 150);  // independent resources: both full, rates add
    CK(p.units == (std::vector<long>{100, 50}) && p.binds.size() == 2 && std::abs(p.seconds - 10) < 1e-9);
    m.pairs[0].hi = 60;  // a holds 60 units: b takes the rest, the step is longer
    p = split::make_plan(m, 0, 150);
    CK(p.units == (std::vector<long>{60, 90}) && std::abs(p.seconds - 18) < 1e-9 && p.binds == ids{"y:0"});
    m.pairs[0].hi = LONG_MAX, m.pairs[0].grain = 8;
    CK(split::make_plan(m, 0, 150).units[0] % 8 == 0);
    std::swap(m.pairs[0], m.pairs[1]);  // the grain follows the pair, not its place
    CK(split::make_plan(m, 0, 150).units[1] % 8 == 0);
    std::swap(m.pairs[0], m.pairs[1]);
    m.pairs[0].lo = 3, m.pairs[0].hi = 6;  // no whole grain in [3, 6]: the bound nearer the optimum
    CK(split::make_plan(m, 0, 150).units == (std::vector<long>{6, 144}));
    m.pairs[0].lo = 0, m.pairs[0].hi = LONG_MAX;
    m.capacity = {{"x:0", 1e9}, {"y:0", 1e9}};  // only the alone rates limit: nothing binds
    CK(split::make_plan(m, 0, 150).binds.empty());
    m.capacity = {{"x:0", 10}, {"y:0", 5}};
    m.pairs[1].grain = 8;
    CK(throws([&] { split::make_plan(m, 0, 150); }, "grain of 1"));
    m.pairs[1].grain = 1;
    CK(split::make_plan(m, 0, 0).units == (std::vector<long>{0, 0}));

    CK(throws([&] { split::make_plan(m, 1, 10); }, "has 0 pairs"));
    m.pairs[0].hi = 10, m.pairs[1].hi = 10;
    CK(throws([&] { split::make_plan(m, 0, 30); }, "cannot hold"));
    m.pairs[1].hi = LONG_MAX;
    m.capacity.erase("y:0");
    CK(throws([&] { split::make_plan(m, 0, 30); }, "no capacity for y:0"));
    m.capacity["y:0"] = 5, m.pairs[1].rate = 0;
    CK(throws([&] { split::make_plan(m, 0, 30); }, "no alone rate"));
    CK(throws([&] { split::apply_resources(m, "resources:id=zz,rate=1"); }, "no reader"));
    CK(throws([&] { split::apply_resources(m, "resources:id=a,rate=-1"); }, "rate="));
    CK(throws([&] { split::apply_resources(m, "resources:id=a,rate=1,x=2"); }, "rate="));
    CK(throws([&] { split::apply_resources(m, "resources:x:0=5"); }, "repeated"));
    CK(throws([&] { split::apply_resources(m, "resources:z:0=fast"); }, "not a number"));
}

// T at a split, as the plan defines it: the longest of every pair's units / rate and every resource's load / capacity.
static double time_at(const split::model& m, const std::vector<long>& x)
{
    double t = 0;
    std::map<std::string, double> load;
    for (size_t i = 0; i < x.size(); i++) {
        t = std::max(t, double(x[i]) / m.pairs[i].rate);
        for (const use& u : m.pairs[i].uses)
            load[u.resource] += u.per_byte * double(x[i]);
    }
    for (const auto& [r, l] : load)
        t = std::max(t, l / (m.capacity.at(r) - (m.load.count(r) ? m.load.at(r) : 0)));
    return t;
}

static void three_readers_against_a_grid()  // N = 3 with shared resources: the plan's T equals the least T on a fine grid
{
    std::mt19937 rng(7);  // NOLINT(cert-msc32-c,cert-msc51-cpp): a fixed seed keeps the cases reproducible
    std::uniform_real_distribution<double> rate(1, 10), cap(2, 20);
    for (int trial = 0; trial < 40; trial++) {
        split::model m;
        m.pairs = {reader("a", 0, {{"x:0", 1}, {"z:0", 1}}), reader("b", 0, {{"y:0", 1}, {"z:0", 0.5}}), reader("c", 0, {{"y:0", 2}})};
        for (auto& p : m.pairs)
            p.rate = rate(rng);
        m.capacity = {{"x:0", cap(rng)}, {"y:0", cap(rng)}, {"z:0", cap(rng)}};
        if (trial % 2)
            m.load = {{"y:0", m.capacity["y:0"] / 3}};  // a neighbour takes a third of y
        const long D = 600;
        const split::plan p = split::make_plan(m, 0, D);
        double grid = 1e300;
        for (long a = 0; a <= D; a++)
            for (long b = 0; a + b <= D; b++)
                grid = std::min(grid, time_at(m, {a, b, D - a - b}));
        CK(p.units[0] + p.units[1] + p.units[2] == D);
        CK(p.seconds <= grid * (1 + 1e-9) && p.seconds >= grid * (1 - 0.01));  // the grid is coarser than the LP
        CK(time_at(m, p.units) <= p.seconds * (1 + 3.0 / D) + 1e-12);         // rounding to whole units costs at most a few units
    }
}

static void one_pair_and_neighbour_load()
{
    split::model m;
    m.pairs = {reader("a", 0, {{"x:0", 1}})};
    m.pairs[0].rate = 10;
    m.capacity = {{"x:0", 8}};
    split::plan p = split::make_plan(m, 0, 80);  // one pair takes everything; the resource binds before the rate
    CK(p.units == std::vector<long>{80} && std::abs(p.seconds - 10) < 1e-9 && p.binds == ids{"x:0"});
    m.load = {{"x:0", 4}};  // half the capacity used by a neighbour: twice the time
    p = split::make_plan(m, 0, 80);
    CK(std::abs(p.seconds - 20) < 1e-9);
    m.pairs.push_back(reader("b", 0, {{"y:0", 1}}));
    m.pairs[1].rate = 4, m.capacity["y:0"] = 100;
    p = split::make_plan(m, 0, 80);  // the second reader takes what the loaded resource cannot: 4 T + 4 T = 80
    CK(std::abs(p.seconds - 10) < 1e-9 && p.units == (std::vector<long>{40, 40}));
}

static void plan_policy_learns_rates()  // the model says a = b, the readers run 3 : 1; measured rates move the split there
{
    split::model m;
    m.pairs = {reader("a", 0, {{"x:0", 1}}), reader("b", 0, {{"y:0", 1}}), reader("c", 0, {{"y:0", 1}})};
    for (auto& p : m.pairs)
        p.rate = 10;
    m.capacity = {{"x:0", 100}, {"y:0", 1e9}};
    const double truth[3] = {30, 10, 10};
    split::plan_policy learned(m, 0), fixed(m, 0, false);
    std::vector<long> c;
    for (int i = 0; i < 60; i++) {
        c = learned.choose(0, 5000);
        split::step s{0, c, 0, 0, {}};
        for (int k = 0; k < 3; k++)
            s.done.push_back(c[k] ? double(c[k]) / truth[k] : std::nan(""));
        learned.observe(s);
    }
    CK(std::abs(c[0] - 3000) <= 30 && std::abs(c[1] - 1000) <= 30 && c[0] + c[1] + c[2] == 5000);
    CK((fixed.choose(0, 3000) == std::vector<long>{1000, 1000, 1000}));
    learned.set_load("x:0", 90);  // a neighbour takes 90 of x: 10 per second left for a, as fast as b and c
    c = learned.choose(0, 5000);
    CK(std::abs(c[0] - 1667) <= 30);
    learned.set_load("x:0", 150);  // more than x holds: planned with MIN_LEFT of it, a gets almost nothing
    c = learned.choose(0, 5000);
    CK(c[0] >= 0 && c[0] < 50 && c[0] + c[1] + c[2] == 5000);
    CK(throws([&] { auto pol = split::plan_policy(m, 3); (void) pol; }, "has 0 pairs"));
}

// The two-pair closed form make_plan had before the linear program, kept as the reference the LP must reproduce.
namespace closed_form {
// Time as a function of x, the units of the first pair: a * x + b, caused by `resource` (empty: a pair's own rate).
struct line {
    std::string resource;
    double a = 0, b = 0;
};

inline std::vector<line> lines(const split::model& m, const split::pair& p, const split::pair& q, double demand)
{
    if (!(p.rate > 0 && q.rate > 0))
        throw std::invalid_argument("xmem: plan: a pair has no alone rate (resources:id=" + (p.rate > 0 ? q : p).reader + ",rate=)");
    std::set<std::string> used;
    for (const split::pair* r : {&p, &q})
        for (const use& u : r->uses)
            used.insert(u.resource);
    std::vector<line> out = {{"", 1 / p.rate, 0}, {"", -1 / q.rate, demand / q.rate}};
    for (const std::string& r : used) {
        const auto cap = m.capacity.find(r);
        if (cap == m.capacity.end())
            throw std::invalid_argument("xmem: plan: no capacity for " + r + " (resources:" + r + "=)");
        out.push_back({r, (split::detail::per_unit(p, r) - split::detail::per_unit(q, r)) / cap->second, split::detail::per_unit(q, r) * demand / cap->second});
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


inline split::plan make_plan(const split::model& m, int gpu, long demand)
{
    std::vector<size_t> at;
    for (size_t i = 0; i < m.pairs.size(); i++)
        if (m.pairs[i].gpu == gpu)
            at.push_back(i);
    if (at.size() != 2)
        throw std::invalid_argument("xmem: plan: GPU " + std::to_string(gpu) + " has " + std::to_string(at.size()) + " pairs (need 2)");
    const split::pair &p = m.pairs[at[0]], &q = m.pairs[at[1]];
    if (demand < 0 || p.grain < 1 || q.grain < 1 || (p.grain > 1 && q.grain > 1) || p.lo > p.hi || q.lo > q.hi)
        throw std::invalid_argument("xmem: plan: demand >= 0, lo <= hi and a grain of 1 on at least one pair are required");
    const double d = static_cast<double>(demand);
    const double from = std::max({double(p.lo), d - double(q.hi), 0.0}), to = std::min({double(p.hi), d - double(q.lo), d});
    if (from > to)
        throw std::invalid_argument("xmem: plan: the sources of GPU " + std::to_string(gpu) + " cannot hold " + std::to_string(demand) + " units");
    const auto ls = lines(m, p, q, d);
    std::vector<double> xs = {from, to};
    for (const auto& l : ls)
        for (const auto& k : ls)
            if (l.a != k.a)
                xs.push_back(std::clamp((k.b - l.b) / (l.a - k.a), from, to));
    double best = std::numeric_limits<double>::infinity();
    for (double x : xs)
        best = std::min(best, time_at(ls, x));
    double first = std::numeric_limits<double>::infinity(), last = -first;
    for (double x : xs)
        if (time_at(ls, x) <= best * (1 + 1e-9))
            first = std::min(first, x), last = std::max(last, x);
    const double mid = (first + last) / 2;

    split::plan out;
    out.units.assign(m.pairs.size(), 0);
    out.seconds = best;
    // the pair with a grain takes whole grains inside [from, to]; the other takes the rest
    const bool first_gets_grain = p.grain > 1;
    const long g = std::max(p.grain, q.grain), lo = static_cast<long>(first_gets_grain ? from : d - to), hi = static_cast<long>(first_gets_grain ? to : d - from);
    const double want = first_gets_grain ? mid : d - mid;
    const long a = (lo + g - 1) / g * g, b = hi / g * g;  // the whole grains inside [lo, hi], if a <= b
    const double gd = static_cast<double>(g), lod = static_cast<double>(lo), hid = static_cast<double>(hi);
    const long y = a <= b ? std::clamp(std::lround(want / gd) * g, a, b) : want - lod <= hid - want ? lo : hi;  // else the nearer bound
    out.units[at[first_gets_grain ? 0 : 1]] = y, out.units[at[first_gets_grain ? 1 : 0]] = demand - y;
    for (const auto& l : ls)
        if (!l.resource.empty() && best > 0 && l.a * mid + l.b >= best * (1 - 1e-6))
            out.binds.push_back(l.resource);
    return out;
}

}  // namespace closed_form

static void two_pairs_as_the_closed_form()  // random two-pair models, grains and bounds: the same units and step time
{
    std::mt19937 rng(11);  // NOLINT(cert-msc32-c,cert-msc51-cpp): a fixed seed keeps the cases reproducible
    std::uniform_real_distribution<double> rate(1, 100), cap(1, 200);
    std::uniform_int_distribution<long> demand(0, 2000), bound(0, 3000);
    int compared = 0;
    for (int trial = 0; trial < 2000; trial++) {
        split::model m;
        m.pairs = {reader("a", 0, {{"x:0", 1}, {"z:0", 1}}), reader("b", 0, {{"y:0", 1}, {"z:0", 1}})};
        m.pairs[0].rate = rate(rng), m.pairs[1].rate = rate(rng);
        m.capacity = {{"x:0", cap(rng)}, {"y:0", cap(rng)}, {"z:0", cap(rng)}};
        m.pairs[trial % 2].grain = trial % 3 ? 64 : 1;
        if (trial % 5 == 0)
            m.pairs[0].hi = bound(rng);
        if (trial % 7 == 0)
            m.pairs[1].lo = bound(rng) / 4;
        const long d = demand(rng);
        std::vector<long> want;
        double t = 0;
        try {
            const split::plan o = closed_form::make_plan(m, 0, d);
            want = o.units, t = o.seconds;
        } catch (const std::invalid_argument&) {
            CK(throws([&] { split::make_plan(m, 0, d); }, ""));  // the old form refused: so does the new
            continue;
        }
        const split::plan p = split::make_plan(m, 0, d);
        CK(std::abs(p.seconds - t) <= 1e-9 * std::max(1.0, t));
        const long g = std::max(m.pairs[0].grain, m.pairs[1].grain);
        CK(std::abs(p.units[0] - want[0]) <= g && p.units[0] + p.units[1] == d);  // the same middle, rounded alike
        compared++;
    }
    CK(compared > 1500);
    split::model m;  // grain 64 beside grain 1, 55 units: no whole grain fits, the grained pair takes 0
    m.pairs = {reader("a", 0, {{"x:0", 1}}), reader("b", 0, {{"y:0", 1}})};
    m.pairs[0].rate = m.pairs[1].rate = 10, m.pairs[0].grain = 64;
    m.capacity = {{"x:0", 100}, {"y:0", 100}};
    CK((split::make_plan(m, 0, 55).units == std::vector<long>{0, 55}));
}

static void entry_skips_resources()
{
    const auto e = paths_of("emu:page=8192;resources:dimm:0=1e9;emu");
    CK(e.size() == 2 && e[0].first == "emu" && e[1].first == "emu");
}

static void wide_ratios_and_validation()
{
    // Wide-ratio feasible LP: saturated resource gives left / fastest = 1e-10 (< 1e-9).
    split::model w;
    w.pairs = {reader("fast", 0, {{"x:0", 1}}), reader("slow", 0, {{"y:0", 1}})};
    w.pairs[0].rate = 1e10, w.pairs[1].rate = 1e8;
    w.capacity = {{"x:0", 1000}, {"y:0", 1e10}};
    w.load = {{"x:0", 1000}};  // left = 1000 * MIN_LEFT = 1.0, left / fastest = 1e-10
    const split::plan wp = split::make_plan(w, 0, 1000);
    CK(wp.units[0] + wp.units[1] == 1000 && std::isfinite(wp.seconds) && wp.seconds > 0);

    // Degenerate equality + near-zero ratio ties.
    std::vector<split::lp::row> deg = {
        {{1, 1, 0}, split::lp::rel::eq, 10},
        {{1, 0, 0}, split::lp::rel::le, 10},
        {{0, 1, 0}, split::lp::rel::le, 10},
        {{1, 1, 0}, split::lp::rel::le, 10},
        {{0, 0, 1}, split::lp::rel::ge, 0},
    };
    const auto sol = split::lp::minimise({1, 2, 1}, deg);
    CK(sol.has_value() && std::abs((*sol)[0] - 10.0) < 1e-6 && std::abs((*sol)[1]) < 1e-6 && std::abs((*sol)[2]) < 1e-6);

    // Verify degenerate small-pivot ratio tie case returns exact optimal vertex (0, 0, 1).
    std::vector<split::lp::row> tiny_ratio = {
        {{1, 0, 0}, split::lp::rel::le, 5e-13},
        {{1, 1e-11, 0}, split::lp::rel::le, 0},
        {{0, -1, 1}, split::lp::rel::eq, 1},
    };
    const auto exact = split::lp::minimise({-1, -2e-12, 0}, tiny_ratio);
    CK(exact.has_value() && std::abs((*exact)[0]) < 1e-12 && std::abs((*exact)[1]) < 1e-12 && std::abs((*exact)[2] - 1.0) < 1e-9);

    // Grain boundary with huge hi (= LONG_MAX) and subnormal / infinite done safety in plan_policy.
    split::model b = w;
    b.load.clear();
    b.pairs[0].hi = LONG_MAX, b.pairs[0].grain = 1;
    b.pairs[1].lo = 0, b.pairs[1].hi = LONG_MAX, b.pairs[1].grain = 1;
    const split::plan bp = split::make_plan(b, 0, 1000);
    CK(bp.units[0] + bp.units[1] == 1000);

    split::plan_policy pol(b, 0);
    pol.choose(0, 1000);
    split::step tiny{0, {500, 500}, 0, 1.0, {1e-320, std::numeric_limits<double>::infinity()}};
    pol.observe(tiny);
    CK(std::isfinite(pol.current().pairs[0].rate) && pol.current().pairs[1].rate == b.pairs[1].rate);

    // NaN / Inf / negative inputs rejected.
    CK(throws([&] { pol.set_load("x:0", std::nan("")); }, "finite"));
    CK(throws([&] { pol.set_load("x:0", -1.0); }, "finite"));
    b.capacity["x:0"] = std::numeric_limits<double>::infinity();
    CK(throws([&] { split::make_plan(b, 0, 10); }, "capacity"));
    b.capacity["x:0"] = 1000;
    b.pairs[0].uses[0].per_byte = std::nan("");
    CK(throws([&] { split::make_plan(b, 0, 10); }, "resource use"));
}

static int run()
{
    single_dimm();
    shared_gpu_link();
    nic_and_link_reader_on_one_gpu();
    limits_and_errors();
    three_readers_against_a_grid();
    one_pair_and_neighbour_load();
    plan_policy_learns_rates();
    two_pairs_as_the_closed_form();
    entry_skips_resources();
    wide_ratios_and_validation();
    std::puts("model ok");
    return 0;
}

int main() { return xmem::guarded("model", run); }
