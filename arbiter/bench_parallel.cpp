// Microbenchmark for FastClock overhead, O(log K) Winner Tree vs O(K) scan scaling, class LUT, and multi-shard parallelism.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <thread>
#include <vector>

#include "arch.h"
#include "cli.h"
#include "issuer.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

namespace {

struct LinearOracle {
    Config c;
    std::vector<double> w, inv_w, start, finish, ratio;
    std::vector<std::vector<Cmd>> q;
    std::vector<size_t> qh, qt;
    std::vector<uint8_t> cls_lut;
    double v = 0;
    unsigned inflight = 0, backlogged = 0;

    LinearOracle(Config cfg, const std::vector<double>& weights)
        : c(std::move(cfg)), w(weights), inv_w(weights.size()), start(weights.size(), 0), finish(weights.size(), 0),
          ratio(c.classes.size(), 1.0), q(weights.size(), std::vector<Cmd>(64)), qh(weights.size(), 0), qt(weights.size(), 0)
    {
        for (size_t i = 0; i < w.size(); ++i) inv_w[i] = 1.0 / w[i];
    }
    int16_t find_idx(const Cmd& x) const
    {
        for (size_t i = 0; i < c.classes.size(); ++i)
            if (c.classes[i].op == x.op && x.bytes <= c.classes[i].max_bytes) return int16_t(i);
        return -1;
    }
    bool enqueue(const Cmd& x)
    {
        const int16_t k = find_idx(x);
        if (k < 0) return false;
        const uint32_t t = x.tenant;
        if (qh[t] == qt[t]) {
            start[t] = std::max(v, finish[t]);
            ++backlogged;
        }
        Cmd& dst = q[t][qt[t] & 63u];
        dst = x;
        dst.cls = k;
        ++qt[t];
        return true;
    }
    bool pick(Cmd& out)
    {
        if (inflight >= c.depth || !backlogged) return false;
        size_t best = 0;
        bool found = false;
        for (size_t i = 0; i < w.size(); ++i) {
            if (qh[i] != qt[i] && (!found || start[i] < start[best])) {
                best = i;
                found = true;
            }
        }
        if (!found) return false;
        out = q[best][qh[best] & 63u];
        ++qh[best];
        const Class& cl = c.classes[static_cast<size_t>(out.cls)];
        const double cost = (cl.c0_ns + cl.ns_per_byte * out.bytes) * ratio[static_cast<size_t>(out.cls)];
        out.charged = cost;
        v = start[best];
        finish[best] = start[best] + cost * inv_w[best];
        start[best] = finish[best];
        if (qh[best] == qt[best]) --backlogged;
        ++inflight;
        return true;
    }
    void done() { --inflight; }
};

struct alignas(64) Shard {
    static constexpr unsigned K = 4;
    static constexpr unsigned OUT_PER_T = 32;
    std::vector<std::unique_ptr<TenantRings<4096>>> own;
    std::vector<TenantRings<4096>*> rings;
    Extents ex{4096, 131072};
    std::unique_ptr<Wfq> q;
    NullIssuer is;
    std::vector<TenantStats> st;

    Shard() : st(K)
    {
        for (uint32_t i = 0; i < K; ++i) {
            own.emplace_back(std::make_unique<TenantRings<4096>>());
            rings.push_back(own.back().get());
            ex.add({i, 16 * GPU_PAGE, std::vector<uint64_t>(16, (i + 1ull) << 32)});
            ex.drive(i, {i * 1000000ull, 1000000ull});
        }
        Config cfg;
        cfg.depth = 1u << 16;
        cfg.classes = {{0x02, 131072, 100.0, 0.01}};
        q = std::make_unique<Wfq>(cfg, std::vector<double>(K, 1.0));
    }
};

double steady_ns_now()
{
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void bench_clock()
{
    const auto& clk = arch::FastClock::instance();
    static constexpr unsigned N = 5000000;
    uint64_t sink_u = 0;
    const double a0 = steady_ns_now();
    for (unsigned i = 0; i < N; ++i) sink_u += clk.ticks();
    const double a1 = steady_ns_now();

    double sink_d = 0;
    const double b0 = steady_ns_now();
    for (unsigned i = 0; i < N; ++i) sink_d += cli::now_ns();
    const double b1 = steady_ns_now();

    volatile double d_sink = sink_d;
    sink_u += (d_sink != 0.0) ? 1u : 0u;
    asm volatile("" : "+r"(sink_u));
    const double fast_ns = (a1 - a0) / N;
    const double std_ns = (b1 - b0) / N;
    printf("clock,hw=%d,fast_ticks_ns=%.2f,steady_ns=%.2f,speedup=%.2fx,init_fast_ns=%.2f,init_steady_ns=%.2f\n",
           clk.hw() ? 1 : 0, fast_ns, std_ns, std_ns / std::max(fast_ns, 0.01), clk.hw_call_ns(), clk.steady_call_ns());
}

void bench_cscale(double secs)
{
    const unsigned iters = static_cast<unsigned>(std::max(200000.0, secs * 10000000.0));
    const uint32_t sizes[4] = {4096u, 16384u, 65536u, 131072u};
    for (unsigned nc : {1u, 2u, 6u, 12u}) {
        Config cfg;
        cfg.depth = 64;
        for (unsigned c = 0; c < nc; ++c) {
            const uint32_t mb = (c == nc - 1) ? 131072u : std::min<uint32_t>(131072u, 1u << (12 + (c & 7u)));
            cfg.classes.push_back({uint8_t(c < nc / 2 || nc == 1 ? 0x02 : 0x01), mb, 50000.0, 0.05});
        }
        cfg.classes.back().op = 0x02;
        cfg.classes.back().max_bytes = 131072u;
        cfg.classes[0].op = 0x02;
        Wfq wfq(cfg, {1.0});
        auto lin_find = [&](const Cmd& x) -> int16_t {
            for (size_t i = 0; i < cfg.classes.size(); ++i)
                if (cfg.classes[i].op == x.op && x.bytes <= cfg.classes[i].max_bytes) return int16_t(i);
            return -1;
        };
        int64_t acc_f = 0, acc_l = 0;
        const double t0 = steady_ns_now();
        for (unsigned i = 0; i < iters; ++i) {
            const Cmd cmd{0, 0x02, i, sizes[i & 3u], 0, 0, i};
            acc_f += wfq.find_idx(cmd);
        }
        const double t1 = steady_ns_now();
        for (unsigned i = 0; i < iters; ++i) {
            const Cmd cmd{0, 0x02, i, sizes[i & 3u], 0, 0, i};
            acc_l += lin_find(cmd);
        }
        const double t2 = steady_ns_now();
        asm volatile("" : "+r"(acc_f), "+r"(acc_l));
        const double w_ns = (t1 - t0) / iters, l_ns = (t2 - t1) / iters;
        printf("cscale,%u,%.2f,%.2f,%.2fx\n", nc, w_ns, l_ns, l_ns / std::max(w_ns, 0.01));
    }
}

void bench_kscale(double secs)
{
    Config cfg;
    cfg.depth = 1024;
    cfg.classes = {{0x02, 4096, 50000.0, 0.05},
                   {0x02, 16384, 60000.0, 0.06},
                   {0x02, 65536, 75000.0, 0.07},
                   {0x02, 131072, 90000.0, 0.08},
                   {0x01, 16384, 20000.0, 0.30},
                   {0x01, 131072, 30000.0, 0.30}};
    const unsigned iters = static_cast<unsigned>(std::max(100000.0, secs * 2500000.0));
    const uint32_t sizes[4] = {4096u, 16384u, 65536u, 131072u};

    for (unsigned k : {1u, 4u, 16u, 64u, 256u}) {
        std::vector<double> ws(k);
        for (unsigned i = 0; i < k; ++i) ws[i] = 1.0 + 0.1 * (i % 7);

        Wfq wfq(cfg, ws);
        LinearOracle lin(cfg, ws);
        for (uint32_t i = 0; i < k; ++i) {
            const Cmd seed{i, 0x02, i, sizes[i & 3u], 0, 0, i};
            wfq.enqueue(seed);
            lin.enqueue(seed);
        }

        uint64_t sink = 0;
        for (unsigned i = 0; i < 20000; ++i) {
            Cmd c{};
            if (wfq.pick(0.0, c)) {
                sink += c.tag;
                wfq.done(c.tenant, c, c.charged);
                c.bytes = sizes[(c.tag + 1) & 3u];
                ++c.tag;
                wfq.enqueue(c);
            }
        }
        const double t0 = steady_ns_now();
        for (unsigned i = 0; i < iters; ++i) {
            Cmd c{};
            if (wfq.pick(0.0, c)) {
                sink += c.tag;
                wfq.done(c.tenant, c, c.charged);
                c.bytes = sizes[(c.tag + 1) & 3u];
                ++c.tag;
                wfq.enqueue(c);
            }
        }
        const double t1 = steady_ns_now();

        for (unsigned i = 0; i < 20000; ++i) {
            Cmd c{};
            if (lin.pick(c)) {
                sink += c.tag;
                lin.done();
                c.bytes = sizes[(c.tag + 1) & 3u];
                ++c.tag;
                lin.enqueue(c);
            }
        }
        const double l0 = steady_ns_now();
        for (unsigned i = 0; i < iters; ++i) {
            Cmd c{};
            if (lin.pick(c)) {
                sink += c.tag;
                lin.done();
                c.bytes = sizes[(c.tag + 1) & 3u];
                ++c.tag;
                lin.enqueue(c);
            }
        }
        const double l1 = steady_ns_now();
        asm volatile("" : "+r"(sink));

        const double w_ns = (t1 - t0) / iters;
        const double l_ns = (l1 - l0) / iters;
        printf("kscale,%u,%.2f,%.2f,%.2fx,%.2f\n", k, w_ns, l_ns, l_ns / std::max(w_ns, 0.01), 1000.0 / w_ns);
    }
}

void bench_shards(double secs)
{
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    double base_mrps = 0.0;
    for (unsigned s : {1u, 2u, 4u, 8u}) {
        std::vector<std::unique_ptr<Shard>> shards(s);
        for (unsigned i = 0; i < s; ++i) shards[i] = std::make_unique<Shard>();
        std::atomic<bool> start{false}, measure{false}, stop{false};
        std::vector<unsigned long long> counts(s, 0);
        std::vector<std::thread> arbs, clis;

        for (unsigned i = 0; i < s; ++i) {
            Shard* sh = shards[i].get();
            arbs.emplace_back([&, sh] {
                while (!start.load(std::memory_order_acquire)) {}
                const auto& clk = arch::FastClock::instance();
                while (!stop.load(std::memory_order_relaxed))
                    serve(sh->rings, sh->ex, *sh->q, sh->is, clk.now_ns(), sh->st);
            });
            clis.emplace_back([&, i, sh] {
                uint64_t tag[Shard::K]{}, got[Shard::K]{};
                Req batch[Shard::OUT_PER_T];
                Cpl cpls[Shard::OUT_PER_T];
                for (unsigned k = 0; k < Shard::OUT_PER_T; ++k) batch[k] = Req{0, 0, 0, 0, 4096, 0x02};
                while (!start.load(std::memory_order_acquire)) {}
                unsigned long long local_done = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    const bool m = measure.load(std::memory_order_relaxed);
                    for (uint32_t t = 0; t < Shard::K; ++t) {
                        auto& r = *sh->own[t];
                        const unsigned reaped = r.cpl.pop_batch(cpls, Shard::OUT_PER_T);
                        if (reaped) {
                            got[t] += reaped;
                            if (m) local_done += reaped;
                        }
                        const uint64_t infl = tag[t] - got[t];
                        if (infl < Shard::OUT_PER_T) {
                            const unsigned want = static_cast<unsigned>(Shard::OUT_PER_T - infl);
                            for (unsigned j = 0; j < want; ++j)
                                batch[j] = Req{tag[t] + j, (tag[t] + j) & 1023u, ((tag[t] + j) & 15u) * 4096u, t, 4096, 0x02};
                            tag[t] += r.req.push_batch(batch, want);
                        }
                    }
                }
                counts[i] = local_done;
            });
        }
        start.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::duration<double>(std::min(0.15, secs * 0.5)));
        const double t0 = steady_ns_now();
        measure.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::duration<double>(secs));
        stop.store(true, std::memory_order_release);
        const double t1 = steady_ns_now();
        for (auto& th : clis) th.join();
        for (auto& th : arbs) th.join();

        unsigned long long tot = 0;
        for (auto c : counts) tot += c;
        const double agg_mrps = static_cast<double>(tot) / (t1 - t0) * 1e3;
        const double per_shard_ns = (agg_mrps > 0.0) ? (1000.0 * s / agg_mrps) : 0.0;
        if (s == 1) base_mrps = agg_mrps;
        printf("parallel,%u,%u,%.2f,%.2f,%.2fx\n", s, hw, agg_mrps, per_shard_ns,
               base_mrps > 0.0 ? agg_mrps / base_mrps : 1.0);
    }
}

int run(int argc, char** argv)
{
    const double secs = argc > 1 ? xmem::f64_in(argv[1], "SECONDS", 0.05) : 0.4;
    bench_clock();
    puts("cscale,classes,find_idx_ns,linear_ns,speedup");
    bench_cscale(secs);
    puts("kscale,K,wfq_tree_ns,linear_scan_ns,speedup,wfq_mrps");
    bench_kscale(secs);
    puts("parallel,shards,hw_threads,agg_mrps,ns_per_req_per_shard,speedup_vs_1");
    bench_shards(secs);
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("bench_parallel", run, argc, argv); }
