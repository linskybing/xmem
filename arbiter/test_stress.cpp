// Comprehensive correctness, adversarial fuzzing, fault-isolation, wraparound, and host ceiling suite
// for xmem::arbiter (Wfq, Ring, CommitRing, CplStager, FlushHold, serve, serve_ordered, serve_live, ArbClient, ArbPath).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "arch.h"
#include "cli.h"
#include "client.h"
#include "config.h"
#include "extent.h"
#include "issuer.h"
#include "ring.h"
#include "wfq.h"
#include "xproc.h"
#include "xmem/main.h"

namespace {

using namespace xmem::arbiter;

static std::atomic<int> g_fails{0};
static uint64_t g_seed = 0;  // --seed: XORed into every fixed seed so soak runs explore new schedules

void check_cond(bool ok, const char* msg)
{
    if (!ok) {
        std::fprintf(stderr, "  FAIL %s\n", msg);
        g_fails.fetch_add(1, std::memory_order_relaxed);
    }
}

uint8_t pattern_byte(uint64_t off, uint64_t seed)
{
    return static_cast<uint8_t>(((off * 1315423911ULL) ^ (off >> 7) ^ (seed * 2654435761ULL)) & 0xffu);
}

// Naive reference WFQ / SFQ oracle (no LUT, no Winner Tree, no bitmasks, no fast_pick).
struct OracleWfq {
    struct TenantState {
        double w = 1.0, inv_w = 1.0, share = 1.0;
        double start = 0.0, finish = 0.0, used = 0.0, served = 0.0, cost_in = 0.0;
        unsigned slots = 1, inflight = 0;
        std::deque<Cmd> q;
    };
    Config c;
    std::vector<TenantState> t;
    std::vector<double> ratio;
    std::deque<uint32_t> order;
    double interf = 0.0, pending = 0.0, inflight_cost = 0.0, v = 0.0, win0 = 0.0;
    unsigned inflight = 0, writes = 0;

    OracleWfq(Config cfg, const std::vector<double>& weights)
        : c(cfg), t(weights.size()), ratio(cfg.classes.size(), 1.0)
    {
        double sum = 0.0;
        for (double w : weights) sum += w;
        for (size_t i = 0; i < weights.size(); ++i) {
            t[i].w = weights[i];
            t[i].inv_w = 1.0 / weights[i];
            t[i].share = weights[i] / sum;
            t[i].slots = std::max(1u, unsigned(c.depth * t[i].share));
        }
    }

    int find_idx(const Cmd& x) const
    {
        if (x.op != 0x01 && x.op != 0x02) return -1;
        for (size_t i = 0; i < c.classes.size(); ++i)
            if (c.classes[i].op == x.op && x.bytes <= c.classes[i].max_bytes) return int(i);
        return -1;
    }

    double service(const Cmd& x) const
    {
        const int idx = find_idx(x);
        const Class& k = c.classes[static_cast<size_t>(idx)];
        return (k.c0_ns + k.ns_per_byte * x.bytes) * ratio[static_cast<size_t>(idx)];
    }

    bool enqueue(const Cmd& x)
    {
        if (x.tenant >= t.size() || x.bytes == 0 || (x.op != 0x01 && x.op != 0x02) || find_idx(x) < 0)
            return false;
        TenantState& ts = t[x.tenant];
        if (ts.q.empty()) ts.start = std::max(v, ts.finish);
        ts.q.push_back(x);
        if (c.fifo) order.push_back(x.tenant);
        return true;
    }

    bool capped(const TenantState& ts) const
    {
        return (c.static_partition &&
                (ts.inflight >= ts.slots ||
                 (c.inflight_budget_ns > 0 && ts.inflight &&
                  ts.cost_in + service(ts.q.front()) > c.inflight_budget_ns * ts.share))) ||
               (!c.lending && ts.used >= ts.share * c.window_ns * c.device_rate);
    }

    bool own_slice(const TenantState& ts, double svc) const
    {
        return !ts.inflight || ts.cost_in + svc <= c.inflight_budget_ns * ts.share;
    }

    bool may_go(size_t tid, double svc) const
    {
        const TenantState& ts = t[tid];
        if (own_slice(ts, svc)) return true;
        double held = 0.0;
        for (size_t i = 0; i < t.size(); ++i) {
            if (i == tid) continue;
            if (!t[i].q.empty() || (c.reserve_inflight && t[i].inflight > 0))
                held += std::max(0.0, c.inflight_budget_ns * t[i].share - t[i].cost_in);
        }
        return inflight_cost + svc + held <= c.inflight_budget_ns;
    }

    bool pick(double now_ns, Cmd& out)
    {
        if (!c.lending && now_ns - win0 >= c.window_ns) {
            win0 = now_ns;
            for (auto& ts : t) ts.used = 0.0;
        }
        if (inflight >= c.depth) return false;

        size_t best_idx = t.size();
        if (c.fifo) {
            if (order.empty()) return false;
            best_idx = order.front();
            if (c.inflight_budget_ns > 0 && inflight != 0 &&
                inflight_cost + service(t[best_idx].q.front()) > c.inflight_budget_ns)
                return false;
            order.pop_front();
        } else {
            for (size_t i = 0; i < t.size(); ++i) {
                if (!t[i].q.empty() && !capped(t[i]) &&
                    (best_idx == t.size() || t[i].start < t[best_idx].start))
                    best_idx = i;
            }
            if (best_idx == t.size()) return false;
            if (c.inflight_budget_ns > 0) {
                const double svc0 = service(t[best_idx].q.front());
                if (c.reserve) {
                    if (!may_go(best_idx, svc0)) {
                        size_t ow = t.size();
                        for (size_t i = 0; i < t.size(); ++i) {
                            if (!t[i].q.empty() && !capped(t[i]) && t[i].start <= v &&
                                own_slice(t[i], service(t[i].q.front())) &&
                                (ow == t.size() || t[i].start < t[ow].start))
                                ow = i;
                        }
                        if (ow == t.size()) return false;
                        best_idx = ow;
                    }
                } else if (inflight != 0 && inflight_cost + svc0 > c.inflight_budget_ns) {
                    return false;
                }
            }
        }

        TenantState& best = t[best_idx];
        out = best.q.front();
        best.q.pop_front();
        const double svc = service(out);
        out.charged = svc;
        inflight_cost += svc;
        best.cost_in += svc;
        const double cost = c.bytes_only ? static_cast<double>(out.bytes)
                                         : (out.op == 0x01 && c.calibrate && c.charge_to_cause ? svc + interf : svc);
        v = best.start;
        best.finish = best.start + cost * best.inv_w;
        best.start = best.finish;
        best.used += cost;
        best.inflight++;
        inflight++;
        if (out.op == 0x01) {
            writes++;
            if (c.calibrate && c.charge_to_cause) {
                interf += c.ewma_alpha * (pending - interf);
                pending = 0.0;
            }
        }
        best.served += cost;
        return true;
    }

    size_t drop(uint32_t tid)
    {
        if (tid >= t.size()) return 0;
        const size_t n = t[tid].q.size();
        t[tid].q.clear();
        if (c.fifo) order.erase(std::remove(order.begin(), order.end(), tid), order.end());
        return n;
    }

    void done(uint32_t tid, const Cmd& x, double observed_ns)
    {
        const bool is_wr = (x.op == 0x01);
        const bool behind_write = c.calibrate && writes > (is_wr ? 1u : 0u);
        t[tid].inflight--;
        inflight--;
        writes -= is_wr;
        inflight_cost = std::max(0.0, inflight_cost - x.charged);
        t[tid].cost_in = std::max(0.0, t[tid].cost_in - x.charged);
        if (!c.calibrate || c.bytes_only || !(observed_ns > 0) || !std::isfinite(observed_ns)) return;
        const int idx = find_idx(x);
        if (idx < 0) return;
        const Class& k = c.classes[static_cast<size_t>(idx)];
        const double model = k.c0_ns + k.ns_per_byte * x.bytes;
        if (!(model > 0)) return;
        double& r = ratio[static_cast<size_t>(idx)];
        if (c.charge_to_cause && x.op == 0x02 && behind_write) {
            const double capped_obs =
                (c.max_ratio > 0 && observed_ns > model * c.max_ratio) ? model * c.max_ratio : observed_ns;
            pending += std::max(0.0, capped_obs - model * r);
            return;
        }
        double obs_r = observed_ns / model;
        if (c.max_ratio > 0 && obs_r > c.max_ratio) obs_r = c.max_ratio;
        r += c.ewma_alpha * (obs_r - r);
        if (c.max_ratio > 0 && r > c.max_ratio) r = c.max_ratio;
    }
};

void verify_wfq_scenario(Config cfg, const std::vector<double>& weights, uint64_t seed, unsigned rounds)
{
    Wfq q(cfg, weights);
    OracleWfq ref(cfg, weights);
    const size_t K = weights.size();
    std::mt19937_64 rng(seed);
    std::vector<Cmd> inflight;
    uint64_t tag = 1;
    double now_ns = 1000.0;
    const uint32_t sizes[] = {512u, 4096u, 8192u, 12288u, 16384u, 49152u, 65536u, 131072u, 262144u};

    for (unsigned step = 0; step < rounds; ++step) {
        now_ns += double(rng() % 50000ULL + 100ULL);
        // Burst into tenant 0 on step 0 to test CmdQueue::grow() past init_cap 64
        const unsigned enq_cnt = (step == 0) ? 160u : unsigned(rng() % 12u + 1u);
        for (unsigned e = 0; e < enq_cnt; ++e) {
            const uint32_t tid = (step == 0) ? 0u : uint32_t(rng() % (K + 1));  // occasionally invalid tid == K
            const uint8_t op = (rng() % 17 == 0) ? 0x09 : ((rng() % 4 == 0) ? 0x01 : 0x02);
            const uint32_t sz = (rng() % 23 == 0) ? 0u : sizes[rng() % (sizeof(sizes) / sizeof(sizes[0]))];
            const Cmd cmd{tid, op, tag, sz, 0, 0, tag};
            ++tag;
            const bool a = q.enqueue(cmd);
            const bool b = ref.enqueue(cmd);
            if (a != b) {
                std::fprintf(stderr, "  FAIL Wfq::enqueue mismatch step=%u tid=%u op=%u sz=%u got=%d exp=%d\n",
                             step, tid, op, sz, int(a), int(b));
                ++g_fails;
                return;
            }
        }

        // Periodic drop() both on queued and in-flight tenants
        if (K >= 2 && (rng() % 47 == 0)) {
            const uint32_t dt = uint32_t(rng() % (K + 1));
            const size_t da = q.drop(dt);
            const size_t db = ref.drop(dt);
            if (da != db) {
                std::fprintf(stderr, "  FAIL Wfq::drop mismatch dt=%u got=%zu exp=%zu\n", dt, da, db);
                ++g_fails;
                return;
            }
        }

        // Complete a random subset of in-flight commands out of order with wild/pathological durations
        unsigned comp_cnt = inflight.empty() ? 0u : unsigned(rng() % (inflight.size() + 1));
        for (unsigned c_i = 0; c_i < comp_cnt; ++c_i) {
            const size_t pos = rng() % inflight.size();
            const Cmd done_cmd = inflight[pos];
            inflight[pos] = inflight.back();
            inflight.pop_back();
            double obs = done_cmd.charged;
            const uint64_t kind = rng() % 12;
            if (kind == 0) obs = 0.0;
            else if (kind == 1) obs = -10.0;
            else if (kind == 2) obs = std::numeric_limits<double>::quiet_NaN();
            else if (kind == 3) obs = std::numeric_limits<double>::infinity();
            else if (kind == 4) obs = -std::numeric_limits<double>::infinity();
            else if (kind == 5) obs = 1e12;
            else obs = done_cmd.charged * (0.2 + double(rng() % 300) / 100.0);
            q.done(done_cmd.tenant, done_cmd, obs);
            ref.done(done_cmd.tenant, done_cmd, obs);
        }

        // Dispatch as many as allowed
        for (;;) {
            Cmd a{}, b{};
            const bool pa = q.pick(now_ns, a);
            const bool pb = ref.pick(now_ns, b);
            if (pa != pb) {
                std::fprintf(stderr, "  FAIL Wfq::pick bool mismatch step=%u K=%zu got=%d exp=%d\n",
                             step, K, int(pa), int(pb));
                ++g_fails;
                return;
            }
            if (!pa) break;
            if (a.tenant != b.tenant || a.tag != b.tag || a.op != b.op || a.bytes != b.bytes ||
                std::fabs(a.charged - b.charged) > 1e-7 * std::max(1.0, std::fabs(b.charged))) {
                std::fprintf(stderr, "  FAIL Wfq::pick cmd mismatch step=%u K=%zu tid=%u/%u tag=%llu/%llu\n",
                             step, K, a.tenant, b.tenant,
                             (unsigned long long)a.tag, (unsigned long long)b.tag);
                ++g_fails;
                return;
            }
            inflight.push_back(a);
        }

        // Structural invariants
        unsigned sum_inf = 0;
        for (size_t i = 0; i < K; ++i) sum_inf += q.inflight(uint32_t(i));
        if (sum_inf != q.inflight() || q.inflight() != ref.inflight || q.inflight() > cfg.depth) {
            std::fprintf(stderr, "  FAIL Wfq inflight invariant broken at step=%u\n", step);
            ++g_fails;
            return;
        }
        if (q.inflight_cost() < -1e-9 || !std::isfinite(q.inflight_cost())) {
            std::fprintf(stderr, "  FAIL Wfq inflight_cost negative or non-finite\n");
            ++g_fails;
            return;
        }
        if (cfg.inflight_budget_ns > 0 && !cfg.reserve && !cfg.static_partition && q.inflight() > 1 &&
            q.inflight_cost() > cfg.inflight_budget_ns * (1.0 + 1e-6)) {
            std::fprintf(stderr, "  FAIL Wfq inflight_cost exceeded budget (got %.3f > %.3f)\n",
                         q.inflight_cost(), cfg.inflight_budget_ns);
            ++g_fails;
            return;
        }
        for (size_t r_i = 0; r_i < cfg.classes.size(); ++r_i) {
            const double rat = q.ratio(r_i);
            if (!std::isfinite(rat) || rat <= 0.0 || (cfg.max_ratio > 0 && rat > cfg.max_ratio + 1e-9)) {
                std::fprintf(stderr, "  FAIL Wfq ratio out of bounds at step=%u: %.6f\n", step, rat);
                ++g_fails;
                return;
            }
        }
    }

    // Drain everything cleanly
    while (!inflight.empty() || q.inflight() > 0) {
        for (const Cmd& d : inflight) {
            q.done(d.tenant, d, d.charged);
            ref.done(d.tenant, d, d.charged);
        }
        inflight.clear();
        for (;;) {
            Cmd a{}, b{};
            const bool pa = q.pick(now_ns + 1e9, a);
            const bool pb = ref.pick(now_ns + 1e9, b);
            check_cond(pa == pb, "Wfq drain pick bool matches oracle");
            if (!pa) break;
            check_cond(a.tenant == b.tenant && a.tag == b.tag, "Wfq drain command matches oracle");
            inflight.push_back(a);
        }
    }
    check_cond(q.inflight() == 0 && std::fabs(q.inflight_cost()) < 1e-5, "Wfq clean drain to 0 inflight and ~0 cost");
}

void test_wfq_differential_fuzz(bool torture)
{
    std::puts("1. Wfq differential fuzzing & edge weights");

    // Constructor boundary rejections (subnormal reciprocal overflow + finite sum overflow)
    Config base;
    base.depth = 32;
    base.classes = {{0x02, 4096, 50000.0, 0.05}, {0x02, 16384, 60000.0, 0.06}, {0x02, 131072, 80000.0, 0.08},
                    {0x01, 16384, 20000.0, 0.30}, {0x01, 131072, 30000.0, 0.30}};
    bool caught_subnormal = false;
    try { Wfq bad(base, {1.0, 1e-320}); } catch (const std::invalid_argument&) { caught_subnormal = true; }
    check_cond(caught_subnormal, "subnormal weight producing inf reciprocal is rejected");

    bool caught_sum_inf = false;
    try { Wfq bad(base, {1e308, 1e308}); } catch (const std::invalid_argument&) { caught_sum_inf = true; }
    check_cond(caught_sum_inf, "overflowing finite weight sum is rejected");

    // Non-pow2 class limits (exercises linear lookup fallback instead of clz LUT)
    Config non_pow2 = base;
    non_pow2.classes = {{0x02, 12288, 55000.0, 0.05}, {0x02, 49152, 70000.0, 0.07},
                        {0x02, 98304, 85000.0, 0.09}, {0x01, 49152, 25000.0, 0.25}};

    const unsigned rounds = torture ? 800u : 220u;
    const std::vector<size_t> k_vals = {1u, 2u, 7u, 32u, 33u, 64u, 65u, 128u, 256u};
    uint64_t seed = 0x123456789abcdef0ULL ^ g_seed;

    for (size_t K : k_vals) {
        std::vector<double> ws(K);
        for (size_t i = 0; i < K; ++i) {
            if (i % 7 == 0) ws[i] = 1e-3;
            else if (i % 7 == 1) ws[i] = 1e3;
            else ws[i] = 0.5 + double(i % 9);
        }

        // a) fast_pick (pow2 LUT + SoA / Winner Tree)
        {
            Config c = (K % 2 == 0) ? base : non_pow2;
            c.depth = 64;
            verify_wfq_scenario(c, ws, seed++, rounds);
        }
        // b) inflight_budget + reserve + reserve_inflight + calibrate + max_ratio + charge_to_cause
        if (K <= 128) {
            Config c = base;
            c.depth = 128;
            c.inflight_budget_ns = 600000.0;
            c.reserve = true;
            c.reserve_inflight = (K % 3 == 0);
            c.calibrate = true;
            c.ewma_alpha = 0.05;
            c.max_ratio = 3.0;
            c.charge_to_cause = (K % 2 == 1);
            verify_wfq_scenario(c, ws, seed++, rounds / 2);
        }
        // c) static_partition + !lending + bytes_only + fifo combinations on representative sizes
        if (K == 7 || K == 33 || K == 65) {
            Config cs = base;
            cs.depth = 96;
            cs.static_partition = true;
            cs.lending = false;
            cs.device_rate = 16.0;
            cs.window_ns = 100000.0;
            cs.inflight_budget_ns = 800000.0;
            verify_wfq_scenario(cs, ws, seed++, rounds / 2);

            Config cf = base;
            cf.depth = 32;
            cf.fifo = true;
            cf.inflight_budget_ns = 400000.0;
            cf.bytes_only = true;
            verify_wfq_scenario(cf, ws, seed++, rounds / 2);
        }
    }

    // 1024-tenant Winner Tree stress + drain
    {
        std::vector<double> ws1024(1024);
        for (size_t i = 0; i < 1024; ++i) ws1024[i] = 1.0 + double(i % 16);
        Wfq q1024(base, ws1024);
        for (uint32_t i = 0; i < 1024; ++i)
            check_cond(q1024.enqueue({i, 0x02, i, 4096, 0, 0, i}), "1024-tenant enqueue");
        unsigned cnt = 0;
        for (Cmd c{}; q1024.pick(0.0, c); ++cnt) q1024.done(c.tenant, c, c.charged);
        check_cond(cnt == 1024 && q1024.inflight() == 0, "1024-tenant Winner Tree dispatches all 1024 tenants");
    }

    std::printf("  PASS Wfq differential fuzzing\n");
}

void test_wraparound_and_corrupt_rings()
{
    std::puts("2. UINT64 wraparound & corrupted ring indices");

    // Ring near UINT64_MAX -> 0 wraparound
    {
        auto r = std::make_unique<Ring<Req, 16>>();
        const uint64_t start = UINT64_MAX - 10ULL;
        r->head.store(start, std::memory_order_relaxed);
        r->tail.store(start, std::memory_order_relaxed);

        uint64_t next_in = 1, next_out = 1;
        for (unsigned iter = 0; iter < 100; ++iter) {
            Req in_b[11]{};
            const unsigned want = 1u + (iter % 11u);
            for (unsigned j = 0; j < want; ++j) in_b[j].tag = next_in++;
            const unsigned pushed = r->push_batch(in_b, want);
            check_cond(pushed <= want, "push_batch bounded across uint64 wrap");
            next_in -= (want - pushed);

            Req extra{};
            extra.tag = next_in;
            if (r->push(extra)) ++next_in;

            Req out_b[7]{};
            const unsigned popped = r->pop_batch(out_b, 7);
            for (unsigned j = 0; j < popped; ++j) check_cond(out_b[j].tag == next_out++, "pop_batch FIFO across uint64 wrap");
            Req one{};
            if (r->pop(one)) check_cond(one.tag == next_out++, "pop FIFO across uint64 wrap");
        }
        for (Req one{}; r->pop(one);) check_cond(one.tag == next_out++, "drain across uint64 wrap");
        check_cond(next_in == next_out, "wraparound push/pop count matches");
    }

    // Corrupt head guard on Ring::push() (head > tail, or tail - head > N)
    {
        auto r = std::make_unique<Ring<Req, 16>>();
        Req x{42, 0, 0, 0, 4096, 0x02};
        r->tail.store(5, std::memory_order_relaxed);
        r->head.store(6, std::memory_order_relaxed);  // wrapped unsigned difference 2^64 - 1 >= N
        check_cond(!r->push(x) && r->tail.load() == 5, "Ring::push rejects head > tail corruption");
        r->head.store(1, std::memory_order_relaxed);
        r->tail.store(20, std::memory_order_relaxed);  // difference 19 > 16
        check_cond(!r->push(x) && r->tail.load() == 20, "Ring::push rejects (tail - head) > N corruption");
    }

    // CommitRing + Ring<Cpl> OOO commit across UINT64_MAX -> 0
    {
        constexpr unsigned N = 32;
        CommitRing<N> cr;
        auto cpl = std::make_unique<Ring<Cpl, N>>();
        cr.head = UINT64_MAX - 10ULL;
        cr.next_seq = UINT64_MAX - 10ULL;
        cpl->head.store(UINT64_MAX - 7ULL, std::memory_order_relaxed);
        cpl->tail.store(UINT64_MAX - 7ULL, std::memory_order_relaxed);

        std::mt19937_64 rng(0xbeefULL ^ g_seed);
        uint64_t next_tag = 1000, expect_tag = 1000;
        for (unsigned wave = 0; wave < 80; ++wave) {
            std::vector<uint64_t> seqs, tags;
            for (unsigned i = 0; i < N; ++i) {
                seqs.push_back(cr.assign());
                tags.push_back(next_tag++);
            }
            std::vector<size_t> order(N);
            std::iota(order.begin(), order.end(), size_t{0});
            std::shuffle(order.begin(), order.end(), rng);
            unsigned lost = 0;
            for (size_t idx : order) lost += cr.commit(seqs[idx], Cpl{tags[idx], 0}, *cpl);
            check_cond(lost == 0, "CommitRing zero lost across uint64 wrap");
            for (Cpl out{}; cpl->pop(out);) check_cond(out.tag == expect_tag++, "CommitRing strict FIFO across uint64 wrap");
        }
        check_cond(expect_tag == next_tag, "CommitRing drained exact count across uint64 wrap");
    }

    std::printf("  PASS wraparound & corrupt ring checks\n");
}

class AdversarialOooIssuer : public Issuer {
public:
    explicit AdversarialOooIssuer(uint64_t seed) : rng_(seed) {}

    void hold_tag(uint64_t tag, unsigned ticks) { hold_[tag] = ticks; }

    bool submit(const Cmd& c, double) override
    {
        const uint16_t st = ((c.tag % 17ULL) == 0ULL && c.tag > 0) ? 0x0004 : 0;
        pending_.push_back(Item{c, st, hold_.count(c.tag) ? hold_[c.tag] : 0u});
        hold_.erase(c.tag);
        return true;
    }

    unsigned reap(Done* out, unsigned max, double) override
    {
        if (pending_.empty() || !max) return 0;
        for (auto& it : pending_)
            if (it.delay > 0) --it.delay;
        std::shuffle(pending_.begin(), pending_.end(), rng_);
        unsigned n = 0;
        for (size_t i = pending_.size(); i > 0 && n < max; --i) {
            if (pending_[i - 1].delay > 0) continue;
            out[n++] = Done{pending_[i - 1].c, 150.0, pending_[i - 1].st};
            pending_[i - 1] = pending_.back();
            pending_.pop_back();
        }
        return n;
    }

    unsigned errors() const override { return 0; }
    size_t pending_count() const { return pending_.size(); }

private:
    struct Item { Cmd c; uint16_t st; unsigned delay; };
    std::mt19937_64 rng_;
    std::vector<Item> pending_;
    struct HoldMap {
        std::vector<std::pair<uint64_t, unsigned>> items;
        unsigned& operator[](uint64_t k)
        {
            for (auto& p : items) if (p.first == k) return p.second;
            items.emplace_back(k, 0u);
            return items.back().second;
        }
        size_t count(uint64_t k) const
        {
            for (const auto& p : items) if (p.first == k) return 1;
            return 0;
        }
        void erase(uint64_t k)
        {
            for (size_t i = 0; i < items.size(); ++i) {
                if (items[i].first == k) { items[i] = items.back(); items.pop_back(); return; }
            }
        }
    } hold_;
};

void run_stager_mode(unsigned K, unsigned per_tenant, bool ordered)
{
    constexpr unsigned RING_N = 64;
    std::vector<std::unique_ptr<TenantRings<RING_N>>> own(K);
    std::vector<TenantRings<RING_N>*> rp(K, nullptr);
    Extents ex(4096, 131072);
    for (unsigned i = 0; i < K; ++i) {
        own[i] = std::make_unique<TenantRings<RING_N>>();
        rp[i] = own[i].get();
        ex.add(Extent{i, 4 * GPU_PAGE, {uint64_t(i + 1) << 24, uint64_t(i + 1) << 25,
                                        uint64_t(i + 1) << 26, uint64_t(i + 1) << 27}});
        ex.drive(i, DriveExtent{uint64_t(i) * 10000ULL, 10000ULL});
    }
    Config cfg;
    cfg.depth = 256;
    cfg.classes = {{0x02, 131072, 100.0, 0.01}, {0x01, 131072, 200.0, 0.02}};
    Wfq q(cfg, std::vector<double>(K, 1.0));
    AdversarialOooIssuer is((0x98765ULL + K * 17ULL + (ordered ? 1ULL : 0ULL)) ^ g_seed);
    for (unsigned i = 0; i < per_tenant; i += 29) is.hold_tag(i, 12);

    std::vector<TenantStats> st(K);
    std::vector<CommitRing<RING_N>> cr(ordered ? K : 0);
    std::vector<unsigned> sent(K, 0), got(K, 0);
    std::vector<uint64_t> exp_fail(K, 0);
    std::vector<std::vector<uint8_t>> seen(K, std::vector<uint8_t>(per_tenant, 0));

    unsigned ticks = 0;
    for (;;) {
        bool all_done = true;
        for (unsigned i = 0; i < K; ++i) {
            while (sent[i] < per_tenant) {
                const uint8_t op = (sent[i] % 5 == 0) ? 0x01 : 0x02;
                if (!rp[i]->req.push(Req{sent[i], sent[i] % 1000, 0, i, 4096, op})) break;
                if ((sent[i] % 17u) == 0u && sent[i] > 0) ++exp_fail[i];
                ++sent[i];
            }
            for (Cpl c{}; rp[i]->cpl.pop(c);) {
                if (c.tag >= per_tenant || seen[i][c.tag]) {
                    std::fprintf(stderr, "  FAIL Cpl duplicate/invalid K=%u ordered=%d tid=%u tag=%llu\n",
                                 K, int(ordered), i, (unsigned long long)c.tag);
                    ++g_fails;
                    return;
                }
                if (ordered && c.tag != got[i]) {
                    std::fprintf(stderr, "  FAIL serve_ordered out of order K=%u tid=%u got=%llu exp=%u\n",
                                 K, i, (unsigned long long)c.tag, got[i]);
                    ++g_fails;
                    return;
                }
                const uint16_t want_st = ((c.tag % 17ULL) == 0ULL && c.tag > 0) ? 0x0004 : 0;
                check_cond(c.status == want_st, "completion NVMe status preserved");
                seen[i][c.tag] = 1;
                ++got[i];
            }
            if (got[i] < per_tenant) all_done = false;
        }
        if (all_done) break;
        if (ordered) serve_ordered(rp, ex, q, is, double(ticks++), st, cr);
        else serve(rp, ex, q, is, double(ticks++), st);
    }

    for (unsigned i = 0; i < K; ++i) {
        check_cond(st[i].rejected == 0 && st[i].lost == 0, "zero rejected/lost in stager torture");
        check_cond(rp[i]->failed.load() == exp_fail[i], "exact per-tenant failed atomic count");
    }
}

void test_stager_and_commit_ooo_torture(bool torture)
{
    std::puts("3. CplStager & CommitRing OOO torture (K={1,64,128}, fast & overflow_tid)");
    const unsigned ops = torture ? 400u : 120u;
    for (unsigned K : {1u, 64u, 128u}) {
        run_stager_mode(K, ops, false);
        run_stager_mode(K, ops, true);
    }
    std::printf("  PASS CplStager & CommitRing OOO torture\n");
}

class VerifiedMemIssuer : public Issuer {
public:
    VerifiedMemIssuer(std::vector<uint8_t>& ssd, std::vector<uint8_t>& vram, const Extents& ex, bool ooo = false)
        : ssd_(ssd), vram_(vram), ex_(ex), ooo_(ooo), rng_(0x7777ULL ^ g_seed) {}

    bool submit(const Cmd& c, double) override
    {
        uint64_t addrs[32]{};
        const unsigned n = ex_.pieces(c, addrs, 32);
        const uint64_t lba_byte0 = c.lba * 4096ULL;
        for (unsigned i = 0; i < n; ++i) {
            const uint64_t v_off = addrs[i];
            const uint64_t s_off = lba_byte0 + uint64_t(i) * 4096ULL;
            if (v_off + 4096ULL > vram_.size() || s_off + 4096ULL > ssd_.size()) {
                done_.push_back(Done{c, 100.0, 0x0002});
                return true;
            }
            if (c.op == 0x02) std::memcpy(vram_.data() + v_off, ssd_.data() + s_off, 4096ULL);
            else std::memcpy(ssd_.data() + s_off, vram_.data() + v_off, 4096ULL);
        }
        done_.push_back(Done{c, 100.0, 0});
        return true;
    }

    unsigned reap(Done* out, unsigned max, double) override
    {
        if (ooo_ && done_.size() > 1) std::shuffle(done_.begin(), done_.end(), rng_);
        unsigned n = 0;
        while (n < max && !done_.empty()) {
            out[n++] = done_.back();
            done_.pop_back();
        }
        return n;
    }

    unsigned errors() const override { return 0; }

private:
    std::vector<uint8_t>& ssd_;
    std::vector<uint8_t>& vram_;
    const Extents& ex_;
    bool ooo_ = false;
    std::mt19937_64 rng_;
    std::vector<Done> done_;
};

void run_byzantine_mode(bool ordered, unsigned rounds_per_honest)
{
    constexpr unsigned HONEST = 8;
    constexpr unsigned TOTAL_T = 12;  // 0..7 honest; 8 flooder+bad reqs; 9 corrupt cpl.head; 10 non-reaper; 11 crasher
    constexpr unsigned RING_N = 32;
    constexpr size_t TENANT_BYTES = 128 << 10;  // 128 KiB per tenant

    std::vector<std::unique_ptr<TenantRings<RING_N>>> own(TOTAL_T);
    std::vector<TenantRings<RING_N>*> rp(TOTAL_T, nullptr);
    std::vector<uint8_t> ssd(TOTAL_T * TENANT_BYTES, 0);
    std::vector<uint8_t> vram(TOTAL_T * TENANT_BYTES * 2, 0);  // lower half write src, upper half read dst
    Extents ex(4096, 65536, Memory::host);
    for (unsigned i = 0; i < TOTAL_T; ++i) {
        own[i] = std::make_unique<TenantRings<RING_N>>();
        rp[i] = own[i].get();
        const size_t base_v = i * TENANT_BYTES * 2;
        std::vector<uint64_t> bus((TENANT_BYTES * 2) / NVME_PAGE);
        for (size_t p = 0; p < bus.size(); ++p) bus[p] = base_v + p * NVME_PAGE;
        ex.add(Extent{i, TENANT_BYTES * 2, std::move(bus)});
        ex.drive(i, DriveExtent{uint64_t(i) * (TENANT_BYTES / 4096ULL), TENANT_BYTES / 4096ULL});
    }

    Config cfg;
    cfg.depth = 64;
    cfg.classes = {{0x02, 65536, 100.0, 0.01}, {0x01, 65536, 200.0, 0.02}};
    Wfq q(cfg, std::vector<double>(TOTAL_T, 1.0));
    VerifiedMemIssuer is(ssd, vram, ex, ordered);
    std::vector<TenantStats> st(TOTAL_T);
    std::vector<CommitRing<RING_N>> cr(ordered ? TOTAL_T : 0);

    // Seed tenant 11 crasher before crashing it mid-flight
    for (unsigned i = 0; i < 16; ++i) rp[11]->req.push(Req{9000u + i, i % 16, 0, 11, 4096, 0x02});
    // Non-reaper tenant 10 keeps pushing valid no-op reads without popping cpl
    for (unsigned i = 0; i < 32; ++i) rp[10]->req.push(Req{8000u + i, i % 16, 0, 10, 4096, 0x02});

    enum class Phase { NEED_WR, WAIT_WR, WAIT_RD, DONE };
    std::vector<Phase> phase(HONEST, Phase::NEED_WR);
    std::vector<unsigned> iter(HONEST, 0);
    std::vector<uint64_t> expect_tag(HONEST, 1), next_tag(HONEST, 1);
    bool dropped_11 = false;

    for (unsigned step = 0;; ++step) {
        // Adversarial actions on 8..11
        if (step % 3 == 0) {
            rp[8]->req.head.store(0, std::memory_order_relaxed);
            rp[8]->req.tail.store(1ULL << 58, std::memory_order_relaxed);
        }
        for (Cpl trash{}; rp[8]->cpl.pop(trash);) {}
        if (step % 5 == 1) {
            rp[8]->req.head.store(0, std::memory_order_relaxed);
            rp[8]->req.tail.store(0, std::memory_order_relaxed);
            // Cross-tenant extent forge, offset wrap, lba wrap, bad op, 0 bytes, misaligned bytes
            rp[8]->req.push(Req{1, 0, 0, 0, 4096, 0x02});  // extent 0 belongs to honest tenant 0!
            rp[8]->req.push(Req{2, 0, UINT64_MAX - 4095ULL, 8, 8192, 0x02});
            rp[8]->req.push(Req{3, UINT64_MAX, 0, 8, 4096, 0x02});
            rp[8]->req.push(Req{4, 0, 0, 8, 4096, 0x09});
            rp[8]->req.push(Req{5, 0, 0, 8, 0, 0x02});
            rp[8]->req.push(Req{6, 0, 100, 8, 4096, 0x02});
            rp[8]->req.push(Req{7, 0, 0, 8, 131072, 0x02});
        }
        rp[9]->cpl.head.store(rp[9]->cpl.tail.load() + ((step & 1) ? 1ULL : uint64_t(-50)), std::memory_order_relaxed);
        rp[9]->req.push(Req{step, 0, 0, 9, 4096, 0x02});
        if (!dropped_11 && q.queued(11) + q.inflight(11) > 0) {
            rp[11] = nullptr;
            q.drop(11);
            dropped_11 = true;
        }

        // Honest tenants 0..7
        bool all_done = true;
        for (unsigned h = 0; h < HONEST; ++h) {
            if (phase[h] == Phase::DONE) continue;
            all_done = false;
            const size_t base_v = h * TENANT_BYTES * 2;
            const uint64_t pages = 4;  // 16 KiB per test op
            const uint64_t lba_off = (iter[h] * pages) % (TENANT_BYTES / 4096ULL - pages + 1);
            const uint64_t wr_off = lba_off * 4096ULL;
            const uint64_t rd_off = TENANT_BYTES + wr_off;
            if (phase[h] == Phase::NEED_WR) {
                for (size_t b_i = 0; b_i < pages * 4096ULL; ++b_i)
                    vram[base_v + wr_off + b_i] = pattern_byte(h * 100000ULL + iter[h] * 4096ULL + b_i, 77);
                const uint64_t tg = next_tag[h]++;
                if (rp[h]->req.push(Req{tg, lba_off, wr_off, h, uint32_t(pages * 4096ULL), 0x01}))
                    phase[h] = Phase::WAIT_WR;
                else
                    next_tag[h]--;
            }
            for (Cpl c{}; rp[h]->cpl.pop(c);) {
                check_cond(c.status == 0, "honest tenant completion status == 0");
                check_cond(c.tag == expect_tag[h]++, "honest tenant completion matches tag");
                if (phase[h] == Phase::WAIT_WR) {
                    const uint64_t tg = next_tag[h]++;
                    check_cond(rp[h]->req.push(Req{tg, lba_off, rd_off, h, uint32_t(pages * 4096ULL), 0x02}),
                               "push readback after write");
                    phase[h] = Phase::WAIT_RD;
                } else if (phase[h] == Phase::WAIT_RD) {
                    for (size_t b_i = 0; b_i < pages * 4096ULL; ++b_i) {
                        if (vram[base_v + rd_off + b_i] != vram[base_v + wr_off + b_i]) {
                            std::fprintf(stderr, "  FAIL byzantine data mismatch honest=%u iter=%u\n", h, iter[h]);
                            ++g_fails;
                            return;
                        }
                    }
                    if (++iter[h] >= rounds_per_honest) phase[h] = Phase::DONE;
                    else phase[h] = Phase::NEED_WR;
                }
            }
        }
        if (all_done) break;
        if (ordered) serve_ordered(rp, ex, q, is, double(step), st, cr);
        else serve(rp, ex, q, is, double(step), st);
    }

    for (unsigned h = 0; h < HONEST; ++h) {
        check_cond(st[h].rejected == 0 && st[h].lost == 0, "honest tenant had 0 rejected/lost under Byzantine flood");
    }
    check_cond(st[8].rejected > 0, "malicious flooder requests were rejected");
    check_cond(st[10].lost == 0, "non-reaper lost 0 completions");
    check_cond(q.queued(11) == 0, "crashed tenant queued dropped");
}

void test_byzantine_multitenant_isolation(bool torture)
{
    std::puts("4. Byzantine multi-tenant isolation");
    const unsigned rounds = torture ? 80u : 25u;
    run_byzantine_mode(false, rounds);
    run_byzantine_mode(true, rounds);
    std::printf("  PASS Byzantine isolation (serve & serve_ordered)\n");
}

void test_flush_hold_invariants(bool torture)
{
    std::puts("5. FlushHold GPU P2P visibility invariant fuzzing");
    FlushHold hold;
    struct Pending { uint64_t tag; uint64_t take_gen; };
    std::deque<Pending> dev_q;
    std::vector<uint8_t> seen;
    uint64_t total_sent = 0, total_reaped = 0, next_gen = 1, flushed_gen = 0, flushes = 0;
    unsigned in_flight = 0;
    double now_ns = 0.0;
    std::mt19937_64 rng(0x5151ULL ^ g_seed);

    const unsigned steps = torture ? 200000u : 25000u;
    for (unsigned step = 0; step < steps; ++step) {
        now_ns += double(rng() % 3000ULL + 100ULL);
        // Periodic burst or trickle
        const unsigned arr = (step < steps - 100 && (rng() % 5 == 0)) ? unsigned(rng() % 18u + 1u) : 0u;
        for (unsigned i = 0; i < arr; ++i) {
            dev_q.push_back(Pending{total_sent++, 0});
            seen.push_back(0);
            ++in_flight;
        }
        const unsigned max_out = unsigned(rng() % 64u + 1u);
        const double hold_ns = double(rng() % 5000ULL + 500ULL);
        Done out[64];
        const unsigned got = hold.reap(
            out, max_out, now_ns, hold_ns, in_flight,
            [&](Done* dst, unsigned cap) -> unsigned {
                const unsigned avail = std::min<unsigned>(cap, unsigned(dev_q.size()));
                unsigned taken = 0;
                const unsigned burst = avail ? unsigned(rng() % avail + 1u) : 0u;
                for (unsigned i = 0; i < burst; ++i) {
                    const uint64_t gen = next_gen++;
                    in_flight--;
                    Cmd c{};
                    c.tag = dev_q.front().tag;
                    dst[taken++] = Done{c, double(gen), 0};  // encode take_gen inside observed_ns
                    dev_q.pop_front();
                }
                return taken;
            },
            [&](unsigned) {
                flushed_gen = next_gen - 1;
                ++flushes;
            });
        for (unsigned i = 0; i < got; ++i) {
            const uint64_t t = out[i].c.tag;
            const uint64_t take_gen = static_cast<uint64_t>(out[i].observed_ns);
            if (take_gen > flushed_gen || t >= seen.size() || seen[t]) {
                std::fprintf(stderr, "  FAIL FlushHold visibility or duplicate violation take_gen=%llu flushed_gen=%llu tag=%llu\n",
                             (unsigned long long)take_gen, (unsigned long long)flushed_gen, (unsigned long long)t);
                ++g_fails;
                return;
            }
            seen[t] = 1;
            ++total_reaped;
        }
    }
    // Drain tail
    for (unsigned drain_i = 0; drain_i < 100 && total_reaped < total_sent; ++drain_i) {
        now_ns += 1e6;
        Done out[64];
        const unsigned got = hold.reap(
            out, 64, now_ns, 1000.0, in_flight,
            [&](Done* dst, unsigned cap) -> unsigned {
                const unsigned n = std::min<unsigned>(cap, unsigned(dev_q.size()));
                for (unsigned i = 0; i < n; ++i) {
                    const uint64_t gen = next_gen++;
                    in_flight--;
                    Cmd c{};
                    c.tag = dev_q.front().tag;
                    dst[i] = Done{c, double(gen), 0};
                    dev_q.pop_front();
                }
                return n;
            },
            [&](unsigned) {
                flushed_gen = next_gen - 1;
                ++flushes;
            });
        for (unsigned i = 0; i < got; ++i) {
            const uint64_t t = out[i].c.tag;
            const uint64_t take_gen = static_cast<uint64_t>(out[i].observed_ns);
            check_cond(take_gen <= flushed_gen && !seen[t], "FlushHold drain visibility & uniqueness");
            seen[t] = 1;
            ++total_reaped;
        }
    }
    check_cond(total_reaped == total_sent && flushes < total_reaped, "FlushHold zero lost and amortized flushes");
    std::printf("  PASS FlushHold invariants (reaped=%llu, flushes=%llu)\n",
                (unsigned long long)total_reaped, (unsigned long long)flushes);
}

class ThreadSafeMemIssuer : public Issuer {
public:
    ThreadSafeMemIssuer(std::vector<uint8_t>& ssd, std::vector<uint8_t>& vram, const Extents& ex)
        : ssd_(ssd), vram_(vram), ex_(ex) {}

    bool submit(const Cmd& c, double) override
    {
        uint64_t addrs[32]{};
        const unsigned n = ex_.pieces(c, addrs, 32);
        const uint64_t lba_byte0 = c.lba * 4096ULL;
        std::lock_guard<std::mutex> lk(mu_);
        for (unsigned i = 0; i < n; ++i) {
            const uint64_t v_off = addrs[i];
            const uint64_t s_off = lba_byte0 + uint64_t(i) * 4096ULL;
            if (v_off + 4096ULL > vram_.size() || s_off + 4096ULL > ssd_.size()) {
                done_.push_back(Done{c, 100.0, 0x0002});
                return true;
            }
            if (c.op == 0x02) std::memcpy(vram_.data() + v_off, ssd_.data() + s_off, 4096ULL);
            else std::memcpy(ssd_.data() + s_off, vram_.data() + v_off, 4096ULL);
        }
        done_.push_back(Done{c, 100.0, 0});
        return true;
    }

    unsigned reap(Done* out, unsigned max, double) override
    {
        std::lock_guard<std::mutex> lk(mu_);
        unsigned n = 0;
        while (n < max && head_ < done_.size()) out[n++] = done_[head_++];
        if (head_ == done_.size()) {
            done_.clear();
            head_ = 0;
        }
        return n;
    }

    unsigned errors() const override { return 0; }

private:
    std::mutex mu_;
    std::vector<uint8_t>& ssd_;
    std::vector<uint8_t>& vram_;
    const Extents& ex_;
    std::vector<Done> done_;
    size_t head_ = 0;
};

void test_multithread_live_wake_and_client_stress(bool torture)
{
    std::puts("6. Multi-thread serve_live (doze/wake) + ArbClient/ArbPath concurrent stress");
    constexpr unsigned DRIVES = 4;
    constexpr unsigned CLIENTS = 10;  // 8 active clients (0..7) + 2 crash victims (8..9)
    constexpr size_t PER_DRIVE_SLICE = 4 << 20;  // 4 MiB per client per drive

    struct DriveSrv {
        std::vector<uint8_t> ssd;
        std::vector<uint8_t> vram;
        Extents ex{4096, 65536, Memory::host};
        std::vector<std::unique_ptr<XRings>> rings_own;
        std::vector<XRings*> rings;
        std::vector<int> srv_socks, cli_socks;
        std::vector<uint32_t> ext_ids;
        std::unique_ptr<Wfq> wfq;
        std::unique_ptr<ThreadSafeMemIssuer> issuer;
        std::atomic<bool> stop{false};
        std::thread th;
    };

    std::vector<std::unique_ptr<DriveSrv>> srvs(DRIVES);
    for (unsigned d = 0; d < DRIVES; ++d) {
        auto ds = std::make_unique<DriveSrv>();
        ds->ssd.assign(CLIENTS * PER_DRIVE_SLICE, 0);
        ds->vram.assign(CLIENTS * PER_DRIVE_SLICE, 0);
        for (unsigned c = 0; c < CLIENTS; ++c) {
            ds->rings_own.push_back(std::make_unique<XRings>());
            ds->rings.push_back(ds->rings_own.back().get());
            int sv[2]{-1, -1};
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) throw std::runtime_error("socketpair failed");
            ds->srv_socks.push_back(sv[0]);
            ds->cli_socks.push_back(sv[1]);
            const size_t base_v = c * PER_DRIVE_SLICE;
            std::vector<uint64_t> bus(PER_DRIVE_SLICE / NVME_PAGE);
            for (size_t p = 0; p < bus.size(); ++p) bus[p] = base_v + p * NVME_PAGE;
            ds->ext_ids.push_back(ds->ex.add(Extent{c, PER_DRIVE_SLICE, std::move(bus)}));
            ds->ex.drive(c, DriveExtent{uint64_t(c) * (PER_DRIVE_SLICE / 4096ULL), PER_DRIVE_SLICE / 4096ULL});
        }
        Config cfg;
        cfg.depth = 64;
        cfg.classes = {{0x02, 65536, 100.0, 0.01}, {0x01, 65536, 200.0, 0.02}};
        ds->wfq = std::make_unique<Wfq>(cfg, std::vector<double>(CLIENTS, 1.0));
        ds->issuer = std::make_unique<ThreadSafeMemIssuer>(ds->ssd, ds->vram, ds->ex);
        DriveSrv* raw = ds.get();
        ds->th = std::thread([raw]() {
            std::vector<TenantStats> st(CLIENTS);
            serve_live(raw->rings, raw->srv_socks, raw->ex, *raw->wfq, *raw->issuer, st, 10e6, 1000.0,
                       [raw](double) { return !raw->stop.load(std::memory_order_acquire); });
            for (unsigned c = 0; c < CLIENTS - 2; ++c) {
                if (st[c].rejected || st[c].lost) g_fails.fetch_add(1, std::memory_order_relaxed);
            }
        });
        srvs[d] = std::move(ds);
    }

    // 2 crash victims push work then abruptly close peer sockets across all drives
    for (unsigned v = 8; v < CLIENTS; ++v) {
        for (unsigned d = 0; d < DRIVES; ++d) {
            for (unsigned i = 0; i < 4; ++i)
                srvs[d]->rings_own[v].get()->req.push(Req{i, i, 0, srvs[d]->ext_ids[v], 4096, 0x02});
            wake(*srvs[d]->rings_own[v].get(), srvs[d]->cli_socks[v]);
            close(srvs[d]->cli_socks[v]);
            srvs[d]->cli_socks[v] = -1;
        }
    }

    const unsigned rounds = torture ? 30u : 10u;
    std::atomic<unsigned> client_errs{0};
    std::vector<std::thread> clients;

    // 6 ArbClient worker threads: mixing nd=1, nd=3 (non-pow2), nd=4 (pow2), blocking >max_transfer, io_batch
    for (unsigned c = 0; c < 6; ++c) {
        clients.emplace_back([&, c]() {
            try {
                const unsigned nd = (c < 2) ? 1u : ((c < 4) ? 3u : 4u);
                std::vector<DriveBinding> bs;
                for (unsigned d = 0; d < nd; ++d) {
                    bs.push_back(DriveBinding{srvs[d]->rings_own[c].get(), srvs[d]->cli_socks[c],
                                              srvs[d]->ext_ids[c], 0, 4096, 65536, 4096});
                }
                ArbClient cli(std::move(bs));
                for (unsigned r_i = 0; r_i < rounds; ++r_i) {
                    // Blocking multi-chunk write + read exceeding max_transfer
                    const uint64_t wr_off = c * PER_DRIVE_SLICE;
                    const uint64_t rd_off = c * PER_DRIVE_SLICE + (1 << 20);
                    const uint64_t sz = (nd == 1) ? (192ULL << 10) : (nd * 32ULL << 10);
                    for (uint64_t k = 0; k < sz; ++k) {
                        const uint8_t b = pattern_byte(c * 1000000ULL + r_i * 8192ULL + k, 33);
                        srvs[cli.route(k)]->vram[wr_off + k] = b;
                    }
                    // Wait on DriveSrv::vram safety: ArbClient only copies into drive d when routed to drive d
                    cli.write(0, 0, sz);
                    cli.read(1 << 20, 0, sz);
                    for (uint64_t k = 0; k < sz; ++k) {
                        const size_t d = size_t(cli.route(k));
                        if (srvs[d]->vram[rd_off + k] != srvs[d]->vram[wr_off + k]) {
                            client_errs.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    if ((r_i % 5) == 0) std::this_thread::sleep_for(std::chrono::microseconds(200));  // force doze() -> wake()
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  FAIL ArbClient thread %u: %s\n", c, e.what());
                client_errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    // 2 ArbPath worker threads (clients 6 and 7)
    for (unsigned c = 6; c < 8; ++c) {
        clients.emplace_back([&, c]() {
            try {
                xmem::caps cap;
                cap.page_bytes = 16384;
                cap.pages = 128;
                cap.slots = 128;
                cap.batch = 32;
                cap.uses.push_back({"ssd:seq", 1.0});
                std::vector<DriveBinding> single{DriveBinding{srvs[0]->rings_own[c].get(), srvs[0]->cli_socks[c],
                                                            srvs[0]->ext_ids[c], 0, 4096, 65536, 4096}};
                const size_t base_v = c * PER_DRIVE_SLICE;
                ArbPath path(std::move(single), srvs[0]->vram.data() + base_v, cap);
                uint64_t ids[16];
                uint32_t put_slots[16], take_slots[16];
                xmem::move wr_mv[16], rd_mv[16];
                for (unsigned r_i = 0; r_i < rounds; ++r_i) {
                    for (unsigned j = 0; j < 16; ++j) {
                        ids[j] = (r_i * 16 + j) % 64;
                        put_slots[j] = j;
                        take_slots[j] = 32u + j;
                        wr_mv[j] = xmem::move{ids[j], put_slots[j]};
                        rd_mv[j] = xmem::move{ids[j], take_slots[j]};
                        uint8_t* ptr = srvs[0]->vram.data() + base_v + put_slots[j] * cap.page_bytes;
                        for (size_t b = 0; b < cap.page_bytes; ++b)
                            ptr[b] = pattern_byte(ids[j] * cap.page_bytes + b + c * 999ULL, 55);
                    }
                    path.write(wr_mv, 16);
                    check_cond(path.wait() == 0, "ArbPath concurrent write wait == 0");
                    path.read(rd_mv, 16);
                    check_cond(path.wait() == 0, "ArbPath concurrent read wait == 0");
                    for (unsigned j = 0; j < 16; ++j) {
                        const uint8_t* p0 = srvs[0]->vram.data() + base_v + put_slots[j] * cap.page_bytes;
                        const uint8_t* p1 = srvs[0]->vram.data() + base_v + take_slots[j] * cap.page_bytes;
                        if (std::memcmp(p0, p1, cap.page_bytes) != 0) {
                            client_errs.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  FAIL ArbPath thread %u: %s\n", c, e.what());
                client_errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (auto& th : clients) th.join();

    // Wait briefly so serve_live's 10ms live_ns timer reaps crash victims
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    for (unsigned d = 0; d < DRIVES; ++d) {
        srvs[d]->stop.store(true, std::memory_order_release);
        for (unsigned c = 0; c < CLIENTS - 2; ++c) {
            if (srvs[d]->cli_socks[c] >= 0) wake(*srvs[d]->rings_own[c].get(), srvs[d]->cli_socks[c]);
        }
        srvs[d]->th.join();
        check_cond(srvs[d]->rings[8] == nullptr && srvs[d]->rings[9] == nullptr,
                   "serve_live cleaned up dead sockets under live concurrent load");
        for (unsigned c = 0; c < CLIENTS - 2; ++c) {
            if (srvs[d]->cli_socks[c] >= 0) close(srvs[d]->cli_socks[c]);
            if (srvs[d]->srv_socks[c] >= 0) close(srvs[d]->srv_socks[c]);
        }
    }
    check_cond(client_errs.load() == 0, "multi-thread serve_live + ArbClient/ArbPath zero errors");
    std::printf("  PASS multi-thread serve_live + ArbClient/ArbPath\n");
}

void run_ceiling_sweeps()
{
    std::puts("=== HOST CEILING SWEEPS ===");
    const auto& clk = arch::FastClock::instance();

    // Sweep 1: Wfq core op (enqueue + pick + done) across K = 1..1024 and Config modes
    std::puts("Sweep 1: Wfq (enqueue + pick + done) ns/op & Mops/s across K=1..1024");
    struct WfqMode { const char* name; Config cfg; };
    Config c_fast;
    c_fast.depth = 128;
    c_fast.classes = {{0x02, 4096, 50000.0, 0.05}, {0x02, 16384, 60000.0, 0.06}, {0x02, 131072, 80000.0, 0.08},
                      {0x01, 16384, 20000.0, 0.30}};
    Config c_bud = c_fast;
    c_bud.inflight_budget_ns = 4000000.0;
    Config c_res = c_bud;
    c_res.reserve = true;
    Config c_ri = c_res;
    c_ri.reserve_inflight = true;
    Config c_cal = c_bud;
    c_cal.calibrate = true;
    c_cal.max_ratio = 3.0;
    c_cal.charge_to_cause = true;
    const WfqMode modes[] = {
        {"fast_pick", c_fast},
        {"budget", c_bud},
        {"reserve", c_res},
        {"res_inflight", c_ri},
        {"cal_cause", c_cal},
    };
    for (const WfqMode& m : modes) {
        std::printf("  [%s]\n", m.name);
        for (unsigned K : {1u, 4u, 16u, 32u, 33u, 64u, 128u, 256u, 512u, 1024u}) {
            std::vector<double> ws(K, 1.0);
            for (unsigned i = 0; i < K; ++i) ws[i] = 1.0 + 0.1 * double(i % 7);
            Wfq q(m.cfg, ws);
            for (unsigned i = 0; i < K; ++i) q.enqueue({i, 0x02, i, 4096, 0, 0, i});
            const unsigned NOPS = (K <= 128) ? 400000u : 150000u;
            Cmd out{};
            const uint64_t t0 = clk.ticks();
            for (unsigned i = 0; i < NOPS; ++i) {
                q.pick(double(i) * 100.0, out);
                q.done(out.tenant, out, out.charged);
                out.tag = i + K;
                q.enqueue(out);
            }
            const double ns = clk.ticks_to_ns_delta(clk.ticks() - t0);
            const double ns_op = ns / double(NOPS);
            std::printf("    K=%4u  ns/op=%7.2f  Mops/s=%6.2f\n", K, ns_op, 1000.0 / ns_op);
        }
    }

    // Sweep 2: Full serve() vs serve_ordered() (NullIssuer, Ring<4096>) across K and out
    std::puts("Sweep 2: serve() vs serve_ordered() (NullIssuer, Ring<4096>) Mreq/s");
    for (unsigned K : {1u, 4u, 16u, 32u, 64u, 128u, 256u}) {
        std::vector<std::unique_ptr<XRings>> own(K);
        std::vector<XRings*> rp(K);
        Extents ex(4096, 131072);
        for (unsigned i = 0; i < K; ++i) {
            own[i] = std::make_unique<XRings>();
            rp[i] = own[i].get();
            ex.add(Extent{i, GPU_PAGE, {uint64_t(i + 1) << 24}});
            ex.drive(i, DriveExtent{uint64_t(i) * 100000ULL, 100000ULL});
        }
        Config cfg = c_fast;
        cfg.depth = 1024;
        for (unsigned out : {1u, 32u, 256u, 1024u}) {
            if (out * 1u >= XRING) continue;
            // Preload steady pipeline via single-tenant/multi-tenant batching
            Wfq q_un(cfg, std::vector<double>(K, 1.0));
            NullIssuer ni_un;
            std::vector<TenantStats> st_un(K);
            const unsigned rounds = (K <= 32) ? 2000u : 500u;
            uint64_t tag = 0;
            auto push_round = [&](unsigned r) {
                if (out >= K) {
                    const unsigned per = out / K;
                    for (unsigned i = 0; i < K; ++i)
                        for (unsigned b = 0; b < per; ++b) rp[i]->req.push(Req{tag++, 0, 0, i, 4096, 0x02});
                } else {
                    for (unsigned j = 0; j < out; ++j) {
                        const unsigned i = (r * out + j) % K;
                        rp[i]->req.push(Req{tag++, 0, 0, i, 4096, 0x02});
                    }
                }
            };
            // Warmup
            for (unsigned w = 0; w < 20; ++w) {
                push_round(w);
                serve(rp, ex, q_un, ni_un, 0.0, st_un);
                Cpl cb[64];
                for (unsigned i = 0; i < K; ++i) while (rp[i]->cpl.pop_batch(cb, 64)) {}
            }
            uint64_t moved_un = 0;
            const uint64_t t0 = clk.ticks();
            for (unsigned r = 0; r < rounds; ++r) {
                push_round(r);
                serve(rp, ex, q_un, ni_un, double(r) * 100.0, st_un);
                Cpl cb[64];
                for (unsigned i = 0; i < K; ++i) {
                    for (unsigned g; (g = rp[i]->cpl.pop_batch(cb, 64)) > 0;) moved_un += g;
                }
            }
            // Drain remaining
            for (int d = 0; d < 16 && q_un.inflight(); ++d) serve(rp, ex, q_un, ni_un, 1e9, st_un);
            Cpl cb[64];
            for (unsigned i = 0; i < K; ++i) {
                for (unsigned g; (g = rp[i]->cpl.pop_batch(cb, 64)) > 0;) moved_un += g;
            }
            const double sec_un = clk.ticks_to_ns_delta(clk.ticks() - t0) / 1e9;

            // Ordered path
            Wfq q_or(cfg, std::vector<double>(K, 1.0));
            NullIssuer ni_or;
            std::vector<TenantStats> st_or(K);
            std::vector<CommitRing<XRING>> cr(K);
            uint64_t moved_or = 0;
            const uint64_t t1 = clk.ticks();
            for (unsigned r = 0; r < rounds; ++r) {
                push_round(r);
                serve_ordered(rp, ex, q_or, ni_or, double(r) * 100.0, st_or, cr);
                for (unsigned i = 0; i < K; ++i) {
                    for (unsigned g; (g = rp[i]->cpl.pop_batch(cb, 64)) > 0;) moved_or += g;
                }
            }
            for (int d = 0; d < 16 && q_or.inflight(); ++d) serve_ordered(rp, ex, q_or, ni_or, 1e9, st_or, cr);
            for (unsigned i = 0; i < K; ++i) {
                for (unsigned g; (g = rp[i]->cpl.pop_batch(cb, 64)) > 0;) moved_or += g;
            }
            const double sec_or = clk.ticks_to_ns_delta(clk.ticks() - t1) / 1e9;
            std::printf("  K=%3u  out=%4u  serve=%6.2f Mreq/s  serve_ordered=%6.2f Mreq/s\n",
                        K, out, (moved_un / sec_un) / 1e6, (moved_or / sec_or) / 1e6);
        }
    }

    // Sweep 3: Multi-core shard scaling (separate TenantRings + Wfq + NullIssuer per shard)
    std::puts("Sweep 3: Multi-core serve() shard scaling");
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned max_shards = std::min(16u, hw * 2u);
    std::vector<unsigned> shard_counts;
    for (unsigned s_cnt = 1; s_cnt <= max_shards; s_cnt *= 2) shard_counts.push_back(s_cnt);
    if (shard_counts.back() != hw && hw <= 16) {
        shard_counts.push_back(hw);
        std::sort(shard_counts.begin(), shard_counts.end());
    }
    for (unsigned S : shard_counts) {
        std::atomic<unsigned> ready{0};
        std::atomic<bool> go{false};
        std::atomic<uint64_t> total_reqs{0};
        std::vector<std::thread> ths;
        for (unsigned sh = 0; sh < S; ++sh) {
            ths.emplace_back([&]() {
                constexpr unsigned KS = 4;
                std::vector<std::unique_ptr<XRings>> own(KS);
                std::vector<XRings*> rp(KS);
                Extents ex(4096, 131072);
                for (unsigned i = 0; i < KS; ++i) {
                    own[i] = std::make_unique<XRings>();
                    rp[i] = own[i].get();
                    ex.add(Extent{i, GPU_PAGE, {uint64_t(i + 1) << 24}});
                    ex.drive(i, DriveExtent{uint64_t(i) * 10000ULL, 10000ULL});
                }
                Wfq q(c_fast, std::vector<double>(KS, 1.0));
                NullIssuer ni;
                std::vector<TenantStats> st(KS);
                Req in_b[32]{};
                Cpl out_b[64]{};
                for (unsigned i = 0; i < 32; ++i) in_b[i] = Req{i, 0, 0, 0, 4096, 0x02};
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                uint64_t local_done = 0;
                for (unsigned r = 0; r < 6000u; ++r) {
                    for (unsigned i = 0; i < KS; ++i) {
                        for (unsigned b = 0; b < 8; ++b) in_b[b].extent = i;
                        rp[i]->req.push_batch(in_b, 8);
                    }
                    serve(rp, ex, q, ni, double(r) * 100.0, st);
                    for (unsigned i = 0; i < KS; ++i) local_done += rp[i]->cpl.pop_batch(out_b, 64);
                }
                for (int d = 0; d < 8; ++d) {
                    serve(rp, ex, q, ni, 1e9, st);
                    for (unsigned i = 0; i < KS; ++i) local_done += rp[i]->cpl.pop_batch(out_b, 64);
                }
                total_reqs.fetch_add(local_done, std::memory_order_relaxed);
            });
        }
        while (ready.load(std::memory_order_acquire) < S) std::this_thread::yield();
        const uint64_t t0 = clk.ticks();
        go.store(true, std::memory_order_release);
        for (auto& th : ths) th.join();
        const double sec = clk.ticks_to_ns_delta(clk.ticks() - t0) / 1e9;
        const double mops = (double(total_reqs.load()) / sec) / 1e6;
        std::printf("  shards=%2u  hw_threads=%2u  total_reqs=%llu  agg_Mreq/s=%7.2f\n",
                    S, hw, (unsigned long long)total_reqs.load(), mops);
    }
}

int entry(int argc, char** argv)
{
    bool torture = false;
    bool ceiling = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--torture") torture = true;
        else if (a == "--ceiling") ceiling = true;
        else if (a == "--seed" && i + 1 < argc) g_seed = std::stoull(argv[++i], nullptr, 0);
        else throw std::invalid_argument("unknown arg: " + a);
    }

    if (ceiling) {
        run_ceiling_sweeps();
        return 0;
    }

    test_wfq_differential_fuzz(torture);
    test_wraparound_and_corrupt_rings();
    test_stager_and_commit_ooo_torture(torture);
    test_byzantine_multitenant_isolation(torture);
    test_flush_hold_invariants(torture);
    test_multithread_live_wake_and_client_stress(torture);

    std::printf("%s (%d failed)\n", g_fails.load() ? "FAILED" : "ok", g_fails.load());
    return g_fails.load() != 0;
}

}  // namespace

int main(int argc, char** argv)
{
    return xmem::guarded("test_stress", entry, argc, argv);
}
