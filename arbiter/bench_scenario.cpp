// Simulated shared-node production workload scenario (no SSD or GPU required):
//   Tenant 0: latency-sensitive online RAG vector search (4 KiB random reads, QD 8, [0, 0.50 s))
//   Tenant 1: batch KV/checkpoint restore aggressor (128 KiB reads, backlog 128, [0.05, 0.35 s), SIGKILL at 0.35 s)
//   External Linux noise: unmediated ext4/fio storm multiplying device latency 12x during [0.15, 0.30 s)
#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "config.h"
#include "sim.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

struct PhaseStats {
    size_t count = 0;
    double p50_us = 0, p99_us = 0, p999_us = 0, iops = 0;
};

static PhaseStats stats_in(const std::vector<double>& lats, const std::vector<double>& done_t, double t0, double t1)
{
    std::vector<double> sub;
    for (size_t i = 0; i < lats.size(); i++)
        if (done_t[i] >= t0 && done_t[i] < t1) sub.push_back(lats[i]);
    if (sub.empty()) return {};
    std::sort(sub.begin(), sub.end());
    const size_t n = sub.size();
    return {n, sub[n / 2] / 1e3, sub[n * 99 / 100] / 1e3, sub[n * 999 / 1000] / 1e3, double(n) / ((t1 - t0) / 1e9)};
}

static int run()
{
    // Drive calibrated to linear service class across 16 internal channels (P = 16, budget B = 4688 us).
    const char* kConf =
        "depth 1024\n"
        "inflight_budget_us 4688\n"
        "class read 4096 51300 0.726\n"
        "class read 131072 51300 0.726\n";
    std::istringstream in(kConf);
    const Config base = parse_config(in);
    const std::vector<Class> dev = base.classes;

    const sim::Opts opts{16, 5e8, 0.0, 0.0, 1.0, 1.5e8, 3.0e8, 12.0};
    sim::Tenant v0{1.0, 0x02, 4096, 0, 8, 0.0, 5e8, false};
    sim::Tenant a1{1.0, 0x02, 131072, 128, 0, 5e7, 3.5e8, true};

    struct Arm { const char* name; Config cfg; std::vector<sim::Tenant> ts; };
    std::vector<Arm> arms;

    arms.push_back({"solo", base, {v0}});

    Config fifo = base;
    fifo.fifo = true;
    fifo.inflight_budget_ns = 0;  // unbudgeted FIFO baseline
    arms.push_back({"FIFO", fifo, {v0, a1}});

    arms.push_back({"wfq (B)", base, {v0, a1}});

    Config wfqc = base;
    wfqc.calibrate = true;
    wfqc.max_ratio = 0;
    arms.push_back({"wfqc (uncapped)", wfqc, {v0, a1}});

    Config wfqc_cap = base;
    wfqc_cap.calibrate = true;
    wfqc_cap.max_ratio = 3.0;
    arms.push_back({"wfqc + max_ratio 3.0", wfqc_cap, {v0, a1}});

    puts("policy,phase,victim_cmds,victim_iops,p50_us,p99_us,p999_us,agg_gbps,dropped,max_ratio_4k");
    for (const Arm& arm : arms) {
        const sim::Result r = sim::run(arm.cfg, dev, arm.ts, opts);
        const double max_r = *std::max_element(r.max_ratio.begin(), r.max_ratio.end());
        const double drop = arm.ts.size() > 1 ? r.dropped[1] : 0.0;
        struct Win { const char* label; double t0, t1; } wins[] = {
            {"normal [0.05..0.15s]", 5e7, 1.5e8},
            {"linux_storm [0.15..0.30s]", 1.5e8, 3.0e8},
            {"post_kill [0.35..0.45s]", 3.5e8, 4.5e8},
        };
        for (const Win& w : wins) {
            const PhaseStats vs = stats_in(r.latency_ns[0], r.complete_ns[0], w.t0, w.t1);
            const PhaseStats as = arm.ts.size() > 1 ? stats_in(r.latency_ns[1], r.complete_ns[1], w.t0, w.t1) : PhaseStats{};
            const double agg_gbps = as.iops * 131072.0 / 1e9;
            printf("%s,%s,%zu,%.0f,%.1f,%.1f,%.1f,%.2f,%.0f,%.2f\n", arm.name, w.label, vs.count, vs.iops, vs.p50_us,
                   vs.p99_us, vs.p999_us, agg_gbps, drop, max_r);
        }
    }
    return 0;
}

int main() { return xmem::guarded("bench_scenario", run); }
