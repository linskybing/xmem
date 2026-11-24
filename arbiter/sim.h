// Trace-driven simulated drive for the arbiter's tests. The drive holds up to `depth` commands handed to it by the
// arbiter: `channels` in service, the rest waiting in its FIFO. A command's service time comes from the drive's own cost
// classes (they may differ from the arbiter's model). Tenants: greedy (keeps `backlog` commands queued at the arbiter),
// closed-loop QD-n (n outstanding from enqueue to completion), each active only inside [on, off).
#pragma once
#include <cmath>
#include <cstdio>
#include <deque>
#include <queue>
#include <vector>
#include "wfq.h"

namespace xmem::arbiter::sim {

struct Tenant {
    double weight = 1;
    uint8_t op = 0x02;
    uint32_t bytes = 16384;
    unsigned backlog = 64;   // greedy: commands kept queued at the arbiter
    unsigned qd = 0;         // > 0: closed loop with qd outstanding instead of greedy
    double on = 0, off = 1e300;
};

struct Result {
    std::vector<double> device_ns;                // device time used per tenant over [from, to)
    std::vector<std::vector<double>> latency_ns;  // per completed command, enqueue -> completion
    std::vector<std::vector<double>> dispatch_ns; // when each command left the arbiter
};

inline double service(const std::vector<Class>& dev, uint8_t op, uint32_t bytes)
{
    for (const Class& k : dev)
        if (k.op == op && bytes <= k.max_bytes)
            return k.c0_ns + k.ns_per_byte * bytes;
    throw std::invalid_argument("sim: no device class for the command");
}

// Runs until `horizon`; device time is counted for service that starts in [from, horizon).
inline Result run(const Config& arb, const std::vector<Class>& dev, unsigned channels, const std::vector<Tenant>& ts,
                  double horizon, double from = 0)
{
    std::vector<double> w;
    for (const Tenant& t : ts) w.push_back(t.weight);
    Wfq q(arb, w);
    struct Job { uint32_t tenant; double enq, svc; };
    struct Run { double end; uint32_t tenant; double enq; };
    struct Later { bool operator()(const Run& a, const Run& b) const { return a.end > b.end; } };
    std::priority_queue<Run, std::vector<Run>, Later> busy;  // in service
    std::deque<Job> fifo;                                    // handed to the drive, waiting for a channel
    std::vector<std::deque<double>> enq(ts.size());          // enqueue times of commands still at the arbiter
    std::vector<unsigned> queued(ts.size(), 0), out(ts.size(), 0);
    Result r{std::vector<double>(ts.size(), 0), std::vector<std::vector<double>>(ts.size()),
             std::vector<std::vector<double>>(ts.size())};
    double now = 0;
    auto start = [&](const Job& j) {
        busy.push({now + j.svc, j.tenant, j.enq});
        if (now >= from) r.device_ns[j.tenant] += j.svc;
    };
    while (now < horizon) {
        for (uint32_t i = 0; i < ts.size(); i++) {  // tenants top up
            const Tenant& t = ts[i];
            if (now < t.on || now >= t.off) continue;
            const unsigned want = t.qd ? t.qd : t.backlog;
            for (unsigned have = t.qd ? out[i] : queued[i]; have < want; have++) {
                q.enqueue({i, t.op, 0, t.bytes, 0, 0, 0});
                enq[i].push_back(now); queued[i]++; out[i]++;
            }
        }
        for (Cmd c; q.pick(now, c);) {  // the arbiter hands commands to the drive
            r.dispatch_ns[c.tenant].push_back(now);
            Job j{c.tenant, enq[c.tenant].front(), service(dev, c.op, c.bytes)};
            enq[c.tenant].pop_front(); queued[c.tenant]--;
            if (busy.size() < channels) start(j); else fifo.push_back(j);
        }
        double next = horizon;  // next event: a completion, a tenant switching on / off, or the cap's window edge
        if (!busy.empty()) next = std::min(next, busy.top().end);
        if (!arb.lending) next = std::min(next, (std::floor(now / arb.window_ns) + 1) * arb.window_ns);
        for (const Tenant& t : ts) {
            if (t.on > now) next = std::min(next, t.on);
            if (t.off > now) next = std::min(next, t.off);
        }
        now = next;
        for (; !busy.empty() && busy.top().end <= now; busy.pop()) {
            const Run x = busy.top();
            q.done(x.tenant); out[x.tenant]--;
            r.latency_ns[x.tenant].push_back(now - x.enq);
            if (!fifo.empty()) { Job j = fifo.front(); fifo.pop_front(); start(j); }
        }
    }
    return r;
}

inline std::vector<double> shares(const Result& r)
{
    double sum = 0;
    for (double d : r.device_ns) sum += d;
    std::vector<double> s;
    for (double d : r.device_ns) s.push_back(sum > 0 ? d / sum : 0);
    return s;
}

}  // namespace xmem::arbiter::sim
