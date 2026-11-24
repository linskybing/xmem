// Tests of the arbiter against the simulated drive (sim.h). No GPU, no drive.
//   c++ -std=c++17 -O2 -Wall arbiter/test_wfq.cpp -o /tmp/test_wfq && /tmp/test_wfq
// The drive and the arbiter use the same cost classes here (the arbiter's model is exact); 32 channels; the arbiter
// hands out at most `depth` commands, so the drive's FIFO holds depth - 32.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <sstream>
#include "config.h"
#include "sim.h"

using namespace xmem::arbiter;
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

static Config conf()
{
    std::istringstream in(kConf);
    return parse_config(in);
}

static double rel(double share, double want) { return std::fabs(share - want) / want; }

static double p99(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() * 99 / 100];
}

// weighted device-time shares of two greedy tenants, measured after a 50 ms warm-up over 1 s
static std::vector<double> two(Config c, Tenant a, Tenant b)
{
    return sim::shares(sim::run(c, c.classes, P, {a, b}, 1.05e9, 5e7));
}

int main()
{
    const Config c = conf();
    Tenant rd16{1, 0x02, 16384}, wr16{1, 0x01, 16384}, rd4{1, 0x02, 4096}, rd128{1, 0x02, 131072};
    int fails = 0;
    auto check = [&](bool ok, const char* what) { printf("  %s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; };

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
    Tenant on = rd16, offon = rd16; offon.on = 0; offon.off = 3e8;
    Tenant back = rd16; back.on = 6e8;  // the same tenant returning: modelled as tenant 1 off then tenant 2 on
    {
        // device time per tenant while tenant 1 is idle, and right after it returns
        auto r_idle = sim::run(c, c.classes, P, {on, offon}, 6e8, 3.2e8);
        double busy = (r_idle.device_ns[0] + r_idle.device_ns[1]) / (P * (6e8 - 3.2e8));
        printf("  lending on, while idle: drive busy %.3f (tenant 0 alone)\n", busy);
        check(busy > 0.97, "an idle tenant's share goes to the backlogged one");
        Config nl = c; nl.lending = false;
        auto r_cap = sim::run(nl, nl.classes, P, {on, offon}, 6e8, 3.2e8);
        double busy_cap = (r_cap.device_ns[0] + r_cap.device_ns[1]) / (P * (6e8 - 3.2e8));
        printf("  lending off (ablation), while idle: drive busy %.3f\n", busy_cap);
        check(busy_cap > 0.4 && busy_cap < 0.6, "no lending holds a lone tenant near its share (the idle share is wasted)");
        // return: tenant 1 comes back at 0.60 s. One round = the time the drive takes to turn over the arbiter's depth:
        // (depth / P) x service. Its first dispatch must come within one service time (the next freed slot), and its
        // share over [1, 11) rounds after the return must be within 5% of its weight.
        const double svc = sim::service(c.classes, 0x02, 16384), round = double(c.depth) / P * svc;
        Tenant ret = rd16; ret.on = 6e8;
        auto r1 = sim::run(c, c.classes, P, {on, ret}, 6e8 + 11 * round, 6e8 + round);
        auto sr = sim::shares(r1);
        double first = r1.dispatch_ns[1].empty() ? 1e300 : r1.dispatch_ns[1].front() - 6e8;
        printf("  returning tenant: first dispatch %.1f us after return (one service %.1f us, one round %.1f us); "
               "share over rounds 1-11 %.3f\n", first / 1e3, svc / 1e3, round / 1e3, sr[1]);
        check(first <= svc, "the returning tenant is dispatched at the next freed slot (<= one service time)");
        check(rel(sr[1], 0.5) <= 0.05, "the returning tenant has its share back after one round");
    }

    puts("4. QD1 light tenant beside a greedy one (assumption: the drive's FIFO holds depth - 32 commands)");
    for (unsigned depth : {32u, 64u, 256u}) {
        Config d = c; d.depth = depth;
        Tenant light{1, 0x02, 4096}; light.qd = 1;
        Tenant greedy{1, 0x02, 131072}; greedy.backlog = 1024;
        auto r = sim::run(d, d.classes, P, {light, greedy}, 1.05e9, 5e7);
        const double sg = sim::service(d.classes, 0x02, 131072), sl = sim::service(d.classes, 0x02, 4096);
        // bound: the light command waits for the drive's FIFO ahead of it to drain through P channels, then one
        // in-service command to end, then its own service
        const double bound = double(depth - P) / P * sg + sg + sl;
        const double l99 = p99(r.latency_ns[0]);
        printf("  depth %3u: light p99 %.2f ms (bound %.2f ms; solo %.2f ms), greedy commands %zu\n", depth, l99 / 1e6,
               bound / 1e6, sl / 1e6, r.latency_ns[1].size());
        check(l99 <= bound, "light p99 within the FIFO-depth bound");
    }

    puts("5. validation");
    bool threw = false;
    try { Wfq q(c, {1}); q.enqueue({0, 0x02, 0, 1 << 20, 0, 0, 0}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a command no cost class covers is rejected");
    threw = false;
    try { std::istringstream in("class read 4096 -1 0\n"); parse_config(in); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a bad config line is rejected");

    printf("%s (%d failed)\n", fails ? "FAILED" : "ok", fails);
    return fails != 0;
}
