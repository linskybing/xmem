// Self-check of wfq.h against a simulated drive: P channels, each command holds one for its device time c0 + slope x
// bytes. Shares are measured in the drive's device time. Build: c++ -std=c++17 -O2 arbiter/test_wfq.cpp && ./a.out
#include <cassert>
#include <cstdio>
#include <queue>
#include <vector>
#include "wfq.h"

using namespace xmem::arbiter;

struct Sim {
    struct Run { double end; uint32_t tenant; };
    struct Later { bool operator()(const Run& a, const Run& b) const { return a.end > b.end; } };
    // tenants: bytes per command (0 = idle); returns each tenant's share of device time over `horizon` ns
    static std::vector<double> run(Config c, std::vector<double> w, std::vector<uint32_t> bytes, unsigned channels,
                                   double horizon)
    {
        Wfq q(c, w);
        const Class dev{80e3, 0.06};  // the drive's own cost: ~80 us + 16 KiB at ~16 GB/s per channel
        std::priority_queue<Run, std::vector<Run>, Later> busy;
        std::vector<double> used(w.size(), 0);
        std::vector<unsigned> queued(w.size(), 0);
        double now = 0;
        while (now < horizon) {
            for (uint32_t t = 0; t < w.size(); t++)  // greedy tenants keep 64 commands queued
                for (; bytes[t] && queued[t] < 64; queued[t]++)
                    q.enqueue({t, 0x02, 0, bytes[t], 0, 0, 0});
            for (Cmd x; busy.size() < channels && q.pick(now, x);) {
                const double d = dev.c0_ns + dev.ns_per_byte * x.bytes;
                busy.push({now + d, x.tenant});
                used[x.tenant] += d;
                queued[x.tenant]--;
            }
            if (busy.empty())
                break;
            now = busy.top().end;
            for (; !busy.empty() && busy.top().end <= now; busy.pop())
                q.done(busy.top().tenant);
        }
        double sum = 0;
        for (double u : used) sum += u;
        for (double& u : used) u /= sum;
        return used;
    }
};

int main()
{
    Config c;
    c.read = {80e3, 0.06};  // the arbiter's model equals the drive here; on the box it comes from calibration
    c.depth = 32;
    const unsigned P = 32;
    // 1. device time, 1:1, 4 KiB beside 128 KiB reads: equal device time
    auto s = Sim::run(c, {1, 1}, {4096, 131072}, P, 2e9);
    printf("device time 1:1, 4K vs 128K: %.3f / %.3f\n", s[0], s[1]);
    assert(s[0] > 0.45 && s[0] < 0.55);
    // 2. ablation, bytes: the small-command tenant gets far more device time (its fixed cost is not charged)
    Config b = c; b.bytes_only = true;
    s = Sim::run(b, {1, 1}, {4096, 131072}, P, 2e9);
    printf("bytes 1:1, 4K vs 128K: %.3f / %.3f\n", s[0], s[1]);
    assert(s[0] > 0.6);
    // 3. weights 3:1
    s = Sim::run(c, {3, 1}, {16384, 16384}, P, 2e9);
    printf("device time 3:1: %.3f / %.3f\n", s[0], s[1]);
    assert(s[0] > 0.70 && s[0] < 0.80);
    // 4. lending: tenant 1 idle. With lending tenant 0 uses the whole drive; without, it is held near its share.
    Config nl = c; nl.lending = false; nl.window_ns = 1e6; nl.device_rate = P;
    double busy_lend, busy_cap;
    {  // device time used over the horizon, relative to P channels x horizon
        auto run1 = [&](Config k) {
            Wfq q(k, {1, 1});
            std::priority_queue<Sim::Run, std::vector<Sim::Run>, Sim::Later> busy;
            double now = 0, used = 0; unsigned queued = 0;
            while (now < 1e9) {
                for (; queued < 64; queued++) q.enqueue({0, 0x02, 0, 16384, 0, 0, 0});
                for (Cmd x; busy.size() < P && q.pick(now, x); queued--) {
                    double d = 80e3 + 0.06 * x.bytes; busy.push({now + d, 0}); used += d; }
                now = busy.empty() ? now + 1e4 : busy.top().end;  // capped: advance to the next window edge
                for (; !busy.empty() && busy.top().end <= now; busy.pop()) q.done(0);
            }
            return used / (P * now);
        };
        busy_lend = run1(c);
        busy_cap = run1(nl);
    }
    printf("lending on / off, other tenant idle: drive busy %.3f / %.3f\n", busy_lend, busy_cap);
    assert(busy_lend > 0.95 && busy_cap > 0.4 && busy_cap < 0.6);
    // 5. static partition: each tenant at most depth / 2 in flight
    Config sp = c; sp.static_partition = true;
    s = Sim::run(sp, {1, 1}, {4096, 131072}, P, 2e9);
    printf("static partition 1:1, 4K vs 128K: %.3f / %.3f\n", s[0], s[1]);
    // 6. trust boundary
    Wfq q(c, {1});
    bool threw = false;
    try { q.enqueue({5, 0x02, 0, 4096, 0, 0, 0}); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    puts("ok");
}
