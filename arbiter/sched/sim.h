// Trace-driven simulated drive for the arbiter's tests. The drive holds up to `depth` commands handed to it by the
// arbiter: `channels` in service, the rest waiting in its FIFO. A command's service time comes from the drive's own cost
// classes (they may differ from the arbiter's model), fixed when its service starts; `read_x_with_write` multiplies a
// read's service time while any write is in service (device-side interference no linear model expresses). The arbiter
// sees each command's dispatch -> completion time. Tenants: greedy (keeps `backlog` commands queued at the arbiter),
// closed-loop QD-n (n outstanding from enqueue to completion), each active only inside [on, off).
#pragma once
#include <cmath>
#include <cstdio>
#include <deque>
#include <queue>
#include <vector>
#include "sched/wfq.h"

namespace xmem::arbiter::sim {

struct Tenant {
    double weight = 1;
    uint8_t op = xmem::NVME_READ;
    uint32_t bytes = 16384;
    unsigned backlog = 64;   // greedy: commands kept queued at the arbiter
    unsigned qd = 0;         // > 0: closed loop with qd outstanding instead of greedy
    double on = 0, off = 1e300;
    bool kill_drop = false;  // true: drop queued commands at `off` (abrupt tenant kill); in-flight drain
};

struct Opts {
    unsigned channels = 32;
    double horizon = 1.05e9, from = 5e7;  // device time counts for service starting in [from, horizon)
    double bucket_ns = 0;                 // > 0: also device time per tenant per bucket of this length (from 0)
    double read_x_with_write = 1;
    double ext_on = 1e300, ext_off = 1e300, ext_scale = 1.0;  // unmediated external noise multiplier in [ext_on, ext_off)
};

struct Result {
    std::vector<double> device_ns;                // device time used per tenant over [from, horizon)
    std::vector<std::vector<double>> latency_ns;  // per completed command, enqueue -> completion
    std::vector<std::vector<double>> complete_ns; // completion timestamp matching latency_ns
    std::vector<std::vector<double>> dispatch_ns; // when each command left the arbiter
    std::vector<std::vector<double>> bucket;      // [bucket][tenant] device time
    double bytes_done = 0;                        // completed bytes in [from, horizon)
    double interference_ns = 0;                   // the arbiter's per-write interference charge at the end
    std::vector<double> commands;                 // commands completed per tenant in [from, horizon)
    std::vector<double> inflight_mean;            // per tenant: mean commands on the drive (time average from `from`)
    std::vector<double> dropped;                  // queued commands dropped on abrupt kill_drop
    std::vector<double> max_ratio;                // peak observed calibration ratio per class
};

inline double service(const std::vector<Class>& dev, uint8_t op, uint32_t bytes)
{
    for (const Class& k : dev)
        if (k.op == op && bytes <= k.max_bytes)
            return k.c0_ns + k.ns_per_byte * bytes;
    throw std::invalid_argument("sim: no device class for the command");
}

inline Result run(const Config& arb, const std::vector<Class>& dev, const std::vector<Tenant>& ts, const Opts& o = {})
{
    std::vector<double> w;
    for (const Tenant& t : ts) w.push_back(t.weight);
    Wfq q(arb, w);
    struct Job { Cmd c; double enq = 0, sent = 0; };
    struct Run { double end = 0; Job j; };
    struct Later { bool operator()(const Run& a, const Run& b) const { return a.end > b.end; } };
    std::priority_queue<Run, std::vector<Run>, Later> busy;
    std::deque<Job> fifo;
    std::vector<std::deque<double>> enq(ts.size());
    std::vector<unsigned> queued(ts.size(), 0), out(ts.size(), 0);
    Result r;
    r.device_ns.assign(ts.size(), 0);
    r.latency_ns.resize(ts.size());
    r.complete_ns.resize(ts.size());
    r.dispatch_ns.resize(ts.size());
    r.commands.assign(ts.size(), 0);
    r.inflight_mean.assign(ts.size(), 0);
    r.dropped.assign(ts.size(), 0);
    r.max_ratio.assign(arb.classes.size(), 1.0);
    std::vector<unsigned> on_drive(ts.size(), 0);
    std::vector<bool> killed(ts.size(), false);
    double last = 0;
    unsigned writes = 0;  // writes in service
    double now = 0;
    auto start = [&](const Job& j) {
        double svc = service(dev, j.c.op, j.c.bytes);
        if (j.c.op == xmem::NVME_READ && writes) svc *= o.read_x_with_write;
        if (now >= o.ext_on && now < o.ext_off) svc *= o.ext_scale;
        if (j.c.op == xmem::NVME_WRITE) writes++;
        busy.push({now + svc, j});
        if (now >= o.from) r.device_ns[j.c.tenant] += svc;
        if (o.bucket_ns > 0) {
            const size_t b = size_t(now / o.bucket_ns);
            if (r.bucket.size() <= b) r.bucket.resize(b + 1, std::vector<double>(ts.size(), 0));
            r.bucket[b][j.c.tenant] += svc;
        }
    };
    while (now < o.horizon) {
        for (uint32_t i = 0; i < ts.size(); i++) {
            const Tenant& t = ts[i];
            if (now >= t.off) {
                if (t.kill_drop && !killed[i]) {
                    const size_t n = q.drop(i);
                    enq[i].clear();
                    queued[i] -= unsigned(n);
                    out[i] -= unsigned(n);
                    r.dropped[i] += double(n);
                    killed[i] = true;
                }
                continue;
            }
            if (now < t.on) continue;
            const unsigned want = t.qd ? t.qd : t.backlog;
            for (unsigned have = t.qd ? out[i] : queued[i]; have < want; have++) {
                q.enqueue({i, t.op, 0, t.bytes, 0, 0, 0});
                enq[i].push_back(now); queued[i]++; out[i]++;
            }
        }
        for (Cmd c; q.pick(now, c);) {
            r.dispatch_ns[c.tenant].push_back(now);
            Job j{c, enq[c.tenant].front(), now};
            enq[c.tenant].pop_front(); queued[c.tenant]--;
            on_drive[c.tenant]++;
            if (busy.size() < o.channels) start(j); else fifo.push_back(j);
        }
        double next = o.horizon;
        if (!busy.empty()) next = std::min(next, busy.top().end);
        if (!arb.lending) next = std::min(next, (std::floor(now / arb.window_ns) + 1) * arb.window_ns);
        if (o.ext_on > now) next = std::min(next, o.ext_on);
        if (o.ext_off > now) next = std::min(next, o.ext_off);
        for (const Tenant& t : ts) {
            if (t.on > now) next = std::min(next, t.on);
            if (t.off > now) next = std::min(next, t.off);
        }
        if (now >= o.from) for (size_t i = 0; i < ts.size(); i++) r.inflight_mean[i] += on_drive[i] * (next - std::max(now, last));
        last = now = next;
        for (; !busy.empty() && busy.top().end <= now; busy.pop()) {
            const Job j = busy.top().j;
            if (j.c.op == xmem::NVME_WRITE) writes--;
            q.done(j.c.tenant, j.c, now - j.sent);
            for (size_t k = 0; k < arb.classes.size(); k++) r.max_ratio[k] = std::max(r.max_ratio[k], q.ratio(k));
            on_drive[j.c.tenant]--;
            out[j.c.tenant]--;
            r.latency_ns[j.c.tenant].push_back(now - j.enq);
            r.complete_ns[j.c.tenant].push_back(now);
            if (now >= o.from) r.bytes_done += j.c.bytes, r.commands[j.c.tenant]++;
            if (!fifo.empty()) { Job k = fifo.front(); fifo.pop_front(); start(k); }
        }
    }
    r.interference_ns = q.interference();
    for (double& m : r.inflight_mean) m /= (o.horizon - o.from);
    return r;
}

inline std::vector<double> shares(const std::vector<double>& d)
{
    double sum = 0;
    for (double x : d) sum += x;
    std::vector<double> s;
    for (double x : d) s.push_back(sum > 0 ? x / sum : 0);
    return s;
}
inline std::vector<double> shares(const Result& r) { return shares(r.device_ns); }

}  // namespace xmem::arbiter::sim
