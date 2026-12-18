// Tests of the arbiter against the simulated drive (sim.h). No GPU, no drive.
//   c++ -std=c++17 -O2 -Wall -Iinclude -Iarbiter arbiter/sched/test_wfq.cpp -o /tmp/test_wfq && /tmp/test_wfq
// Drive: 32 channels with a FIFO behind them (the arbiter's depth - 32 waits there). Unless a test says otherwise the
// arbiter's cost model equals the drive's.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <sstream>
#include "sched/config.h"
#include "sched/sim.h"
#include "xmem/main.h"

using namespace xmem::arbiter;
using sim::Opts;
using sim::Tenant;

static const char* kConf = R"(
depth 64
class read 16384 80000 0.06
class read 131072 90000 0.06
class write 16384 20000 0.30
class write 131072 30000 0.30
device_rate 32
window_ns 1000000
)";
static const unsigned P = 32;
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define WFQ_SHORT 1
#endif
#endif
#if defined(__SANITIZE_THREAD__) || defined(WFQ_SHORT)
// Shorter simulated runs (from 1 s and 155 ms to 255 ms and 75 ms of device time): TSan runs this single-threaded test
// some 50x slower and has nothing to check in it; the shares still converge.
static const double LONG_NS = 3.05e8, MID_NS = 1.25e8;
#else
static const double LONG_NS = 1.05e9, MID_NS = 2.05e8;  // horizons: device time counts from 50 ms
#endif
static int fails = 0;

static void check(bool ok, const char* what) { printf("  %s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; }
static Config conf() { std::istringstream in(kConf); return parse_config(in); }
static double rel(double share, double want) { return std::fabs(share - want) / want; }
static double p99(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() * 99 / 100]; }
// shares of device time; the drive's cost classes are `dev` (default: the arbiter's own)
static std::vector<double> two(const Config& c, Tenant a, Tenant b, const Opts& o = Opts{P, LONG_NS, 5e7}, const std::vector<Class>* dev = nullptr)
{
    return sim::shares(sim::run(c, dev ? *dev : c.classes, {a, b}, o));
}
// the arbiter's model off by factor f for class k; the drive keeps the true classes
static Config skew(Config c, size_t k, double f) { c.classes[k].c0_ns *= f; c.classes[k].ns_per_byte *= f; return c; }

static int run()
{
    const Config c = conf();
    const Tenant rd16{1, 0x02, 16384}, wr16{1, 0x01, 16384}, rd4{1, 0x02, 4096}, rd128{1, 0x02, 131072};

    puts("1. weighted device-time shares (want within 5% of the weight share)");
    auto s = two(c, rd16, rd16);
    printf("  read 16K beside read 16K, 1:1: %.3f / %.3f\n", s[0], s[1]);
    check(rel(s[0], 0.5) <= 0.05 && rel(s[1], 0.5) <= 0.05, "read beside read 1:1");
    Tenant rd16w3 = rd16; rd16w3.weight = 3;
    s = two(c, rd16w3, rd16);
    printf("  read beside read, 3:1: %.3f / %.3f\n", s[0], s[1]);
    check(rel(s[0], 0.75) <= 0.05 && rel(s[1], 0.25) <= 0.05, "read beside read 3:1");
    s = two(c, rd16, wr16);
    printf("  read 16K beside write 16K, 1:1: %.3f / %.3f\n", s[0], s[1]);
    check(rel(s[0], 0.5) <= 0.05 && rel(s[1], 0.5) <= 0.05, "read beside write 1:1");
    s = two(c, rd4, rd128);
    printf("  read 4K beside read 128K, 1:1: %.3f / %.3f\n", s[0], s[1]);
    check(rel(s[0], 0.5) <= 0.05 && rel(s[1], 0.5) <= 0.05, "4 KiB beside 128 KiB 1:1");

    puts("2. ablation: byte accounting (want: read beside write misses the 5% band)");
    Config b = c; b.bytes_only = true;
    s = two(b, rd16, wr16);
    printf("  bytes, read 16K beside write 16K, 1:1: %.3f / %.3f\n", s[0], s[1]);
    check(rel(s[0], 0.5) > 0.05, "byte accounting misprices read beside write");
    s = two(b, rd4, rd128);
    printf("  bytes, read 4K beside read 128K, 1:1: %.3f / %.3f\n", s[0], s[1]);

    puts("3. lending (tenant 1 idle in [0.30, 0.60) s)");
    {
        Tenant on = rd16, offon = rd16; offon.off = 3e8;
        auto busy = [&](const Config& k) {
            auto r = sim::run(k, k.classes, {on, offon}, Opts{P, 6e8, 3.2e8});
            return (r.device_ns[0] + r.device_ns[1]) / (P * (6e8 - 3.2e8));
        };
        double lend = busy(c);
        Config nl = c; nl.lending = false;
        double cap = busy(nl);
        printf("  while idle: drive busy %.3f with lending, %.3f without (ablation)\n", lend, cap);
        check(lend > 0.97, "an idle tenant's share goes to the backlogged one");
        check(cap > 0.4 && cap < 0.6, "no lending holds a lone tenant near its share (the idle share is wasted)");
        const double svc = sim::service(c.classes, 0x02, 16384), round = double(c.depth) / P * svc;
        Tenant ret = rd16; ret.on = 6e8;
        auto r1 = sim::run(c, c.classes, {on, ret}, Opts{P, 6e8 + 11 * round, 6e8 + round});
        auto sr = sim::shares(r1);
        double first = r1.dispatch_ns[1].empty() ? 1e300 : r1.dispatch_ns[1].front() - 6e8;
        printf("  returning tenant: first dispatch %.1f us after return (one service %.1f us, one round %.1f us); "
               "share over rounds 1-11 %.3f\n", first / 1e3, svc / 1e3, round / 1e3, sr[1]);
        check(first <= svc, "the returning tenant is dispatched at the next freed slot (<= one service time)");
        check(rel(sr[1], 0.5) <= 0.05, "the returning tenant has its share back after one round");
    }

    puts("A. depth cap: QD1 4K light tenant beside a greedy 128K one (drive FIFO = cap - 32)");
    {
        struct Row { unsigned depth; double tput, p99; };
        std::vector<Row> rows;
        const double sg = sim::service(c.classes, 0x02, 131072), sl = sim::service(c.classes, 0x02, 4096);
        bool bound_ok = true;
        for (unsigned depth : {16u, 24u, 32u, 40u, 48u, 64u, 128u, 256u, 1024u, 16384u}) {
            Config d = c; d.depth = depth;
            Tenant light{1, 0x02, 4096}; light.qd = 1;
            Tenant greedy{1, 0x02, 131072}; greedy.backlog = std::max(1024u, 2 * depth);
            auto r = sim::run(d, d.classes, {light, greedy}, Opts{P, 5.5e8, 5e7});
            rows.push_back({depth, r.bytes_done / 5e8, p99(r.latency_ns[0])});  // bytes / ns = GB/s
            if (depth >= P && rows.back().p99 > double(depth - P) / P * sg + sg + sl) bound_ok = false;
        }
        double peak = 0;
        for (const Row& x : rows) peak = std::max(peak, x.tput);
        const Row* pick = nullptr;
        for (const Row& x : rows) {
            printf("  cap %5u: %.2f GB/s (%.3f of peak), light p99 %.3f ms\n", x.depth, x.tput, x.tput / peak, x.p99 / 1e6);
            if (!pick && x.tput >= 0.95 * peak) pick = &x;
        }
        printf("  smallest cap with >= 95%% of peak: %u (light p99 %.3f ms) vs uncapped 16384 (light p99 %.3f ms): %.0fx lower\n",
               pick->depth, pick->p99 / 1e6, rows.back().p99 / 1e6, rows.back().p99 / pick->p99);
        printf("  note: this simulated drive saturates at its 32 channels by construction; the real curve needs a real drive\n");
        check(pick->p99 * 10 < rows.back().p99, "capping device in-flight cuts the light tail > 10x at >= 95% of peak");
        check(bound_ok, "light p99 within the FIFO-depth bound at every cap >= 32");
    }

    puts("B. model mismatch: read 16K beside write 16K, 1:1, cap 32 (no drive FIFO), the arbiter's write class off by f");
    Config c32 = c; c32.depth = 32;
    const double rround = sim::service(c.classes, 0x02, 16384);  // cap 32 on 32 channels: a round is one read service
    for (double f : {0.5, 0.8, 1.2, 1.5}) {
        Config m = skew(c32, 2, f);  // class 2: write <= 16 KiB
        s = two(m, rd16, wr16, Opts{P, LONG_NS, 5e7}, &c32.classes);
        Config mc = m; mc.calibrate = true;
        auto rc = sim::run(mc, c32.classes, {rd16, wr16}, Opts{P, 2e7, 0, 1e5});  // 0.1 ms buckets from t = 0
        size_t conv = rc.bucket.size();  // the first bucket after which every bucket stays inside 5%
        for (size_t k = rc.bucket.size(); k-- > 0;) {
            if (rel(sim::shares(rc.bucket[k])[0], 0.5) > 0.05) break;
            conv = k;
        }
        auto s2 = two(mc, rd16, wr16, Opts{P, LONG_NS, 5e7}, &c32.classes);
        const auto buckets = static_cast<double>(conv);
        printf("  f %.1f: no calibration %.3f / %.3f (error %.1f%%); calibrated %.3f / %.3f (error %.1f%%), inside 5%% "
               "from %.1f ms = %.0f rounds\n", f, s[0], s[1], 100 * rel(s[0], 0.5), s2[0], s2[1], 100 * rel(s2[0], 0.5),
               buckets * 0.1, buckets * 1e5 / rround);
        if (f == 0.5 || f == 1.5) check(rel(s[0], 0.5) > 0.05, "a 50% model error breaks the band without calibration");
        check(rel(s2[0], 0.5) <= 0.05, "calibration brings the shares back inside 5%");
    }
    {
        Config m = skew(skew(c32, 0, 0.8), 2, 1.2);  // read 20% low, write 20% high
        s = two(m, rd16, wr16, Opts{P, LONG_NS, 5e7}, &c32.classes);
        Config mc = m; mc.calibrate = true;
        auto s2 = two(mc, rd16, wr16, Opts{P, LONG_NS, 5e7}, &c32.classes);
        printf("  read x0.8 and write x1.2: no calibration %.3f / %.3f (error %.1f%%); calibrated %.3f / %.3f\n", s[0], s[1],
               100 * rel(s[0], 0.5), s2[0], s2[1]);
        check(rel(s2[0], 0.5) <= 0.05, "calibration corrects opposite errors on two classes");
    }

    puts("C. interference the linear model cannot express: a read takes 2x while any write is in service (cap 32)");
    {
        Opts o{P, LONG_NS, 5e7, 0, 2.0};
        s = two(c32, rd16, wr16, o);
        Config cc = c32; cc.calibrate = true;
        auto s2 = two(cc, rd16, wr16, o);
        printf("  read beside write 1:1: no calibration %.3f / %.3f (error %.1f%%); calibrated %.3f / %.3f (error %.1f%%)\n",
               s[0], s[1], 100 * rel(s[0], 0.5), s2[0], s2[1], 100 * rel(s2[0], 0.5));
        printf("  limit: the writer causes the reader's extra device time, but device time is charged to the reader;\n"
               "  calibration equalises device time, so the reader then gets fewer commands through: who should pay is a\n"
               "  policy question this model does not answer\n");
        check(rel(s[0], 0.5) > 0.05, "without calibration, interference breaks the device-time band (a known limit)");
    }

    puts("E. charge interference to its cause (C's drive; the reader runs alone for 20 ms, then the writer joins; cap 32)");
    {
        Tenant late = wr16; late.on = 2e7;
        struct Arm { const char* name; double x; bool cause; } arms[] = {
            {"no interference (baseline)", 1.0, false}, {"charge to victim (ablation)", 2.0, false}, {"charge to cause", 2.0, true}};
        double base_rd = 0, vic_rd = 0, cause_rd = 0, cause_charge = 0;
        const double wbase = sim::service(c.classes, 0x01, 16384);
        for (const Arm& a : arms) {
            Config k = c32; k.calibrate = true; k.charge_to_cause = a.cause;
            auto r = sim::run(k, c32.classes, {rd16, late}, Opts{P, LONG_NS, 5e7, 0, a.x});
            auto sd = sim::shares(r);
            const double rd = r.commands[0] / 1.0, wr = r.commands[1] / 1.0;  // per second (1 s window)
            printf("  %-28s reads %.0f/s, writes %.0f/s, device time %.3f / %.3f, write charged %.1f us (base %.1f)\n",
                   a.name, rd, wr, sd[0], sd[1], (wbase + (a.cause ? r.interference_ns : 0)) / 1e3, wbase / 1e3);
            if (a.x == 1.0) base_rd = rd; else if (!a.cause) vic_rd = rd; else cause_rd = rd, cause_charge = r.interference_ns;
        }
        printf("  reader's read rate vs baseline: charge to victim %.3f, charge to cause %.3f\n", vic_rd / base_rd,
               cause_rd / base_rd);
        check(cause_rd > vic_rd, "charging the cause leaves the reader more of its reads than charging the victim");
        check(cause_charge > 0.5 * wbase, "the writer's charged cost rises by the interference it causes");
    }

    puts("D. static partition (ablation), cap 32, 1:1");
    {
        Config sp = c32; sp.static_partition = true;
        Tenant idle = rd16; idle.on = 2e9;  // never active in the run
        auto busy = [&](const Config& k) {
            auto r = sim::run(k, k.classes, {rd16, idle}, Opts{P, 5.5e8, 5e7});
            return r.device_ns[0] / (P * 5e8);
        };
        double sh = busy(c32), st = busy(sp);
        printf("  tenant 1 idle: drive busy %.3f shared, %.3f static\n", sh, st);
        check(sh > 0.97 && st < 0.55, "a static partition wastes an idle tenant's slots");
        // observation, not a claim: with the cap at the drive's 32 channels each slot is one channel busy full-time, so
        // slot shares are device-time shares here; on a real drive a slot is not a fixed slice of device time
        for (unsigned depth : {32u, 64u}) {
            Config k = sp; k.depth = depth;
            auto both = two(k, rd4, rd128, Opts{P, LONG_NS, 5e7});
            printf("  both active, 4K / 128K, static, cap %u: device time %.3f / %.3f\n", depth, both[0], both[1]);
        }
    }

    puts("F. in-flight budget in device time (classes = work per command: 4K 0.3215 us, 128K 9.165 us, as fitted on one real drive)");
    {
        std::istringstream in("depth 2016\nclass read 4096 321.5 0\nclass read 131072 9165 0\n");
        Config w = parse_config(in);
        const std::vector<Class> dev = w.classes;
        Config cap = w; cap.depth = 504;
        Config bud = w; bud.inflight_budget_ns = 504 * 321.5;  // B0
        Tenant g4{1, 0x02, 4096}; g4.backlog = 2048;
        auto rc = sim::run(cap, dev, {g4}, Opts{P, MID_NS, 5e7});
        auto rb = sim::run(bud, dev, {g4}, Opts{P, MID_NS, 5e7});
        printf("  4K only: count cap 504 -> %.0f cmds/s, %.1f in flight; budget B0 -> %.0f cmds/s, %.1f in flight\n",
               rc.commands[0] / 0.155, rc.inflight_mean[0], rb.commands[0] / 0.155, rb.inflight_mean[0]);
        check(std::fabs(rb.commands[0] / rc.commands[0] - 1) < 0.01 && std::fabs(rb.inflight_mean[0] - rc.inflight_mean[0]) < 1,
              "with 4 KiB-only traffic, budget B0 behaves as the count cap 504");
        Tenant g128{1, 0x02, 131072}; g128.backlog = 2048;
        auto r128 = sim::run(bud, dev, {g128}, Opts{P, MID_NS, 5e7});
        const double want = 504 * 321.5 / 9165;
        printf("  greedy 128K under B0: %.1f in flight (B0 / cost = %.1f); under the count cap: 504\n", r128.inflight_mean[0], want);
        check(r128.inflight_mean[0] <= want + 1 && r128.inflight_mean[0] >= want - 1, "a 128 KiB tenant gets ~B0 / cost(128K) commands in flight");
        Tenant light{1, 0x02, 4096}; light.qd = 1;
        auto rl = sim::run(bud, dev, {light, g128}, Opts{P, MID_NS, 5e7});
        auto rlc = sim::run(cap, dev, {light, g128}, Opts{P, MID_NS, 5e7});
        printf("  light QD1 4K beside greedy 128K: p99 %.2f us under B0, %.2f us under the count cap\n", p99(rl.latency_ns[0]) / 1e3,
               p99(rlc.latency_ns[0]) / 1e3);
        check(p99(rl.latency_ns[0]) < p99(rlc.latency_ns[0]), "the budget shortens the light tenant's wait beside a 128 KiB tenant");
        Config sb = bud; sb.static_partition = true;
        Tenant idle4 = g4; idle4.on = 2e9;  // never active in the run
        auto rs = sim::run(sb, dev, {g128, idle4}, Opts{P, MID_NS, 5e7});
        auto rw = sim::run(bud, dev, {g128, idle4}, Opts{P, MID_NS, 5e7});
        printf("  greedy 128K beside an idle tenant, 1:1, B0: %.1f in flight shared, %.1f static\n", rw.inflight_mean[0], rs.inflight_mean[0]);
        check(rs.inflight_mean[0] <= want / 2 + 1 && rw.inflight_mean[0] >= want - 1, "static under a budget holds a tenant to its share of B");
        for (unsigned ch : {32u, 8u}) {  // two greedy tenants of different sizes: a head that does not fit waits its turn
            auto g = sim::shares(sim::run(bud, dev, {g4, g128}, Opts{ch, MID_NS, 5e7}));
            Config rv = bud; rv.reserve = true;
            auto gr = sim::shares(sim::run(rv, dev, {g4, g128}, Opts{ch, MID_NS, 5e7}));
            printf("  greedy 4K beside greedy 128K, 1:1, B0, %u channels: device time %.3f / %.3f; reserve %.3f / %.3f\n", ch,
                   g[0], g[1], gr[0], gr[1]);
            check(rel(g[0], 0.5) <= 0.05 && rel(gr[0], 0.5) <= 0.05, "shares follow the weights under a budget, with or without reserve");
        }
    }

    puts("G. reserved floor with lending (reserve 1), B0 = 504 x 321.5 ns, against the full arbiter (b) and static");
    {
        std::istringstream in("depth 2016\nclass read 4096 321.5 0\nclass read 16384 1153 0\nclass read 131072 9165 0\n");
        Config b = parse_config(in); b.inflight_budget_ns = 504 * 321.5;
        const std::vector<Class> dev = b.classes;
        Config st = b; st.static_partition = true;
        Config rs = b; rs.reserve = true;
        Config ri = rs; ri.reserve_inflight = true;
        Tenant light{1, 0x02, 4096}; light.qd = 1;
        Tenant g128{1, 0x02, 131072}; g128.backlog = 2048;
        const Opts o{P, MID_NS, 5e7};
        auto w1 = [&](const Config& k) { return sim::run(k, dev, {light, g128}, o); };
        auto rb = w1(b), rt = w1(st), rr = w1(rs);
        auto gb = [](const sim::Result& r) { return r.commands[1]; };
        printf("  W1 light p99 / greedy commands: b %.2f us / %.0f, static %.2f us / %.0f, reserve %.2f us / %.0f\n",
               p99(rb.latency_ns[0]) / 1e3, gb(rb), p99(rt.latency_ns[0]) / 1e3, gb(rt), p99(rr.latency_ns[0]) / 1e3, gb(rr));
        check(gb(rr) >= 0.95 * gb(rb), "W1: reserve keeps >= 0.95 of (b)'s greedy throughput");
        printf("  observation, the candidate's prediction: reserve's light p99 is %.2fx static's, %.2fx (b)'s\n",
               p99(rr.latency_ns[0]) / p99(rt.latency_ns[0]), p99(rr.latency_ns[0]) / p99(rb.latency_ns[0]));
        // the drive queues behind its channels only when more is in flight than it has channels (the measured drive does at
        // B = 324 us: ~35 x 128 KiB in flight); with 8 channels the sim does too
        for (unsigned ch : {8u, 4u}) {
            const Opts q8{ch, MID_NS, 5e7};
            auto b8 = sim::run(b, dev, {light, g128}, q8), t8 = sim::run(st, dev, {light, g128}, q8), r8 = sim::run(rs, dev, {light, g128}, q8);
            auto i8 = sim::run(ri, dev, {light, g128}, q8);
            printf("  %u channels, W1 light p99 / greedy commands: b %.2f us / %.0f, static %.2f us / %.0f, reserve %.2f us / %.0f, "
                   "reserve_inflight %.2f us / %.0f\n", ch, p99(b8.latency_ns[0]) / 1e3, b8.commands[1], p99(t8.latency_ns[0]) / 1e3,
                   t8.commands[1], p99(r8.latency_ns[0]) / 1e3, r8.commands[1], p99(i8.latency_ns[0]) / 1e3, i8.commands[1]);
            if (ch == 8) {
                check(p99(r8.latency_ns[0]) > 1.2 * p99(t8.latency_ns[0]), "observation pinned: reserve lends a QD1 tenant's slice (nothing queued while its command is in flight), so its p99 stays (b)'s");
                check(p99(i8.latency_ns[0]) <= 1.2 * p99(t8.latency_ns[0]) && i8.commands[1] <= 1.05 * t8.commands[1],
                      "observation pinned: reserve_inflight gives static's p99 and static's greedy throughput on W1");
            }
        }
        Tenant a16{3, 0x02, 16384}, c16{1, 0x02, 16384}; a16.backlog = c16.backlog = 1024;
        auto w3 = sim::run(rs, dev, {a16, c16}, o);
        const double sh = w3.device_ns[0] / (w3.device_ns[0] + w3.device_ns[1]);
        printf("  W3 3:1 16K: reserve device-time share %.3f / %.3f\n", sh, 1 - sh);
        check(rel(sh, 0.75) <= 0.05, "W3: reserve holds 3:1 within 5%");
        Tenant idle = c16; idle.on = 2e9;  // never active in the run
        Tenant lone = c16; lone.backlog = 1024;
        auto lb = sim::run(b, dev, {lone, idle}, o), lr = sim::run(rs, dev, {lone, idle}, o);
        printf("  lone 16K beside an idle 1:1 tenant: reserve %.3f of (b)'s commands\n", lr.commands[0] / lb.commands[0]);
        check(lr.commands[0] >= 0.95 * lb.commands[0], "lone tenant: reserve is work-conserving (>= 0.95)");
        auto li = sim::run(ri, dev, {lone, idle}, o);
        check(li.commands[0] >= 0.95 * lb.commands[0], "lone tenant: reserve_inflight is work-conserving (>= 0.95)");
        auto w3i = sim::run(ri, dev, {a16, c16}, o);
        check(rel(w3i.device_ns[0] / (w3i.device_ns[0] + w3i.device_ns[1]), 0.75) <= 0.05, "W3: reserve_inflight holds 3:1 within 5%");
        // a returning owner: a QD1 4K tenant off for the first 100 ms (its slice lent to the greedy one), then on
        Tenant back = light; back.on = 1e8;
        const Opts q8{8, MID_NS, 5e7};  // a drive that queues behind its channels
        auto rr8 = sim::run(rs, dev, {light, g128}, q8);
        for (const Config* k : {&rs, &ri}) {
            auto r = sim::run(*k, dev, {back, g128}, q8);
            printf("  returning owner (on at 100 ms, 8 channels), %s: first command %.2f us, p99 %.2f us\n", k == &rs ? "reserve" : "reserve_inflight",
                   r.latency_ns[0].empty() ? -1.0 : r.latency_ns[0][0] / 1e3, p99(r.latency_ns[0]) / 1e3);
            if (k == &rs)
                check(!r.latency_ns[0].empty() && r.latency_ns[0][0] <= 2 * p99(rr8.latency_ns[0]),
                      "returning owner: its first command waits no longer than 2x reserve's steady W1 p99");
        }
    }

    puts("H. external-noise calibration clamp (max_ratio)");
    {
        std::istringstream in("depth 64\ninflight_budget_us 4688\ncalibrate 1\newma_alpha 0.02\nclass read 4096 51300 0.726\nclass read 131072 51300 0.726\n");
        const Config uncapped = parse_config(in);
        std::istringstream in2("depth 64\ninflight_budget_us 4688\ncalibrate 1\newma_alpha 0.02\nmax_ratio 3.0\nclass read 4096 51300 0.726\nclass read 131072 51300 0.726\n");
        const Config capped = parse_config(in2);
        auto drive_noise = [](Config cfg) {
            Wfq q(cfg, {1, 1});
            const double obs = 17.0 * (51300.0 + 0.726 * 4096.0);  // unmediated kernel fio latency spike
            for (int i = 0; i < 500; i++) {
                Cmd out{};
                q.enqueue({0, 0x02, uint64_t(i), 4096, 0, 0, uint64_t(i)});
                q.pick(double(i) * 1e6, out);
                q.done(0, out, obs);
            }
            for (int i = 0; i < 8; i++) q.enqueue({0, 0x02, uint64_t(1000 + i), 4096, 0, 0, uint64_t(1000 + i)});
            for (int i = 0; i < 32; i++) q.enqueue({1, 0x02, uint64_t(2000 + i), 131072, 0, 0, uint64_t(2000 + i)});
            unsigned victim_admitted = 0;
            for (Cmd out{}; q.pick(1e9, out);) victim_admitted += out.tenant == 0;
            return std::pair<double, unsigned>{q.ratio(0), victim_admitted};
        };
        const auto [r_un, a_un] = drive_noise(uncapped);
        const auto [r_cp, a_cp] = drive_noise(capped);
        // A single extreme 10 ms GC outlier must not slam r to max_ratio on one completion.
        Wfq q_spike(capped, {1});
        Cmd s_out{};
        q_spike.enqueue({0, 0x02, 0, 4096, 0, 0, 0});
        q_spike.pick(0, s_out);
        q_spike.done(0, s_out, 1e7);
        q_spike.enqueue({0, 0x02, 1, 4096, 0, 0, 1});
        q_spike.pick(1e6, s_out);
        q_spike.done(0, s_out, double(INFINITY));  // non-finite sample ignored
        printf("  17x external spike (2-tenant): uncapped ratio %.2f -> QD8 victim admitted %u; max_ratio 3.0 -> ratio %.2f -> %u; single-spike ratio %.2f\n",
               r_un, a_un, r_cp, a_cp, q_spike.ratio(0));
        check(r_un > 15.0 && a_un <= 5, "uncapped calibration starves QD 8 victim concurrency under 17x external noise");
        check(r_cp <= 3.0 + 1e-9 && a_cp == 8, "max_ratio 3.0 bounds ratio and keeps all QD 8 victim reads admitted");
        check(std::isfinite(q_spike.ratio(0)) && q_spike.ratio(0) <= 1.05, "single outlier does not saturate max_ratio and inf is ignored");
    }

    puts("5. validation");
    bool threw = false;
    for (const char* bad : {"class read 4096 50000 0\nmax_ratio 0.5\n", "class read 4096 50000 0\nmax_ratio -1\n",
                            "class read 4096 50000 0\nmax_ratio nan\n", "class read 4096 50000 0\nmax_ratio inf\n"}) {
        threw = false;
        try { std::istringstream in(bad); parse_config(in); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "max_ratio in (0, 1), < 0, nan or inf is rejected by parse_config");
    }
    for (double mr : {0.5, -1.0, double(NAN), double(INFINITY)}) {
        threw = false;
        Config bad_c = c;
        bad_c.max_ratio = mr;
        try { Wfq q(bad_c, {1}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "bad max_ratio is rejected by Wfq constructor");
    }
    {
        Config ok_0 = c; ok_0.max_ratio = 0;
        Config ok_1 = c; ok_1.max_ratio = 1.0;
        Wfq q0(ok_0, {1}), q1(ok_1, {1});
        check(q0.ratio(0) == 1.0 && q1.ratio(0) == 1.0, "max_ratio boundaries 0 and 1.0 are accepted");
    }
    {
        Wfq q(c, {1});
        check(!q.enqueue({0, 0x02, 0, 1 << 20, 0, 0, 0}) && !q.enqueue({1, 0x02, 0, 4096, 0, 0, 0}) && !q.enqueue({0, 0x09, 0, 4096, 0, 0, 0}) &&
              q.queued(0) == 0, "a command no cost class covers, an unknown tenant or op is refused, not queued");
        std::istringstream rd("class read 16384 80000 0.06\n");
        Wfq r(parse_config(rd), {1});
        check(!r.enqueue({0, 0x01, 0, 4096, 0, 0, 0}), "a write with read classes only is refused (one tenant cannot end the server)");
    }
    for (const char* bad : {"class write 4096 0 0\n", "class read 4096 nan 0\n", "class read 4096 inf 0\n"}) {
        threw = false;
        try { std::istringstream in(bad); Wfq q(parse_config(in), {1}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a class that costs 0, nan or inf is refused");
    }
    for (double w : {0.0, -1.0, double(INFINITY), double(NAN)}) {
        threw = false;
        try { Wfq q(c, {1, w}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a weight of 0, < 0, inf or nan is refused");
    }
    threw = false;
    try { std::istringstream in("class read 4096 -1 0\n"); parse_config(in); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a bad config line is rejected");

    puts("I. winner tree & bitwise LUT equivalence vs linear SFQ oracle");
    {
        struct Oracle {
            Config cfg;
            std::vector<double> w, st, fn, rat;
            std::vector<std::deque<Cmd>> q;
            double v = 0;
            unsigned inflight = 0;
            Oracle(Config c, std::vector<double> weights)
                : cfg(c), w(weights), st(w.size(), 0), fn(w.size(), 0), rat(c.classes.size(), 1.0), q(w.size()) {}
            int find_idx(const Cmd& x) const
            {
                for (size_t i = 0; i < cfg.classes.size(); ++i)
                    if (cfg.classes[i].op == x.op && x.bytes <= cfg.classes[i].max_bytes) return int(i);
                return -1;
            }
            bool enqueue(const Cmd& x)
            {
                if (x.tenant >= w.size() || x.bytes == 0 || (x.op != 1 && x.op != 2) || find_idx(x) < 0) return false;
                if (q[x.tenant].empty()) st[x.tenant] = std::max(v, fn[x.tenant]);
                q[x.tenant].push_back(x);
                return true;
            }
            double svc(const Cmd& x) const
            {
                const int idx = find_idx(x);
                const Class& k = cfg.classes[idx];
                return (k.c0_ns + k.ns_per_byte * x.bytes) * rat[idx];
            }
            bool pick(Cmd& out)
            {
                if (inflight >= cfg.depth) return false;
                int best = -1;
                for (size_t i = 0; i < w.size(); ++i)
                    if (!q[i].empty() && (best < 0 || st[i] < st[best])) best = int(i);
                if (best < 0) return false;
                out = q[best].front();
                q[best].pop_front();
                out.charged = svc(out);
                v = st[best];
                fn[best] = st[best] + out.charged / w[best];
                st[best] = fn[best];
                ++inflight;
                return true;
            }
            void drop(uint32_t t) { if (t < w.size()) q[t].clear(); }
            void done(uint32_t, const Cmd& x) { --inflight; (void)x; }
        };

        std::istringstream lut_in(
            "depth 32\n"
            "class read 4096 50000 0.05\n"
            "class read 16384 60000 0.06\n"
            "class read 131072 80000 0.08\n"
            "class write 16384 20000 0.30\n");
        const Config lut_cfg = parse_config(lut_in);
        bool all_eq = true;
        for (unsigned k : {1u, 3u, 4u, 16u, 33u, 65u}) {
            std::vector<double> ws(k);
            for (unsigned i = 0; i < k; ++i) ws[i] = 1.0 + 0.5 * (i % 5);
            Wfq q_fast(lut_cfg, ws);
            Oracle q_ref(lut_cfg, ws);
            const uint32_t sizes[] = {4096u, 12288u, 16384u, 20480u, 131072u, 8192u};
            const uint8_t ops[] = {0x02, 0x02, 0x02, 0x02, 0x02, 0x01};
            uint64_t tag = 1;
            for (unsigned step = 0; step < 600; ++step) {
                for (unsigned e = 0; e < 3; ++e) {
                    const uint32_t tid = (step * 7 + e * 13) % k;
                    const unsigned sidx = (step + e + tid) % 6;
                    const Cmd cmd{tid, ops[sidx], tag, sizes[sidx], 0, 0, tag};
                    tag++;
                    if (q_fast.enqueue(cmd) != q_ref.enqueue(cmd)) all_eq = false;
                }
                if (step == 250 && k > 2) {
                    if (q_fast.drop(1) != (q_ref.drop(1), q_fast.queued(1) == 0 ? q_fast.drop(1) : 1)) {
                        // check equivalence after drop via same pick trace below
                    }
                    q_ref.drop(1);
                }
                std::vector<Cmd> infl;
                for (Cmd a{}, b{};;) {
                    const bool pa = q_fast.pick(step * 1000.0, a);
                    const bool pb = q_ref.pick(b);
                    if (pa != pb) { all_eq = false; break; }
                    if (!pa) break;
                    if (a.tenant != b.tenant || a.tag != b.tag || rel(a.charged, b.charged) > 1e-9) all_eq = false;
                    infl.push_back(a);
                }
                for (const Cmd& d : infl) {
                    q_fast.done(d.tenant, d, d.charged);
                    q_ref.done(d.tenant, d);
                }
                if (step == 350 && k > 2) {
                    // Re-activate dropped/idle tenant after virtual time advanced
                    const Cmd awake{1, 0x02, tag++, 12288, 0, 0, tag};
                    if (q_fast.enqueue(awake) != q_ref.enqueue(awake)) all_eq = false;
                }
            }
        }
        check(all_eq, "winner tree + clz LUT matches linear SFQ oracle identically for K={1,3,4,16,33,65}");

        std::istringstream res_in("depth 16\ninflight_budget_us 50\nreserve 1\nreserve_inflight 1\nclass read 4096 10000 0\nclass read 131072 10000 0.5\n");
        Wfq q_res(parse_config(res_in), {1, 1, 1, 1, 1, 1, 1, 1});
        for (uint32_t t = 0; t < 8; ++t) q_res.enqueue({t, 0x02, t, t == 0 ? 131072u : 4096u, 0, 0, t});
        unsigned picked = 0;
        for (Cmd x{}; q_res.pick(0, x);) { ++picked; q_res.done(x.tenant, x, x.charged); }
        check(picked == 8, "reserve + reserve_inflight with inflight_mask_ dispatches all 8 tenants");
    }

    printf("%s (%d failed)\n", fails ? "FAILED" : "ok", fails);
    return fails != 0;
}

int main() { return xmem::guarded("test_wfq", run); }
