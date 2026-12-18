// Multi-reader host concurrency and WFQ fairness test for cache-line isolated Ring + Extents + serve().
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "core/threads.h"
#include "sched/extent.h"
#include "sched/issuer.h"
#include "sched/ring.h"
#include "sched/wfq.h"
#include "serve/xproc.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

#define CK(x)                                                               \
    do {                                                                    \
        if (!(x)) throw std::runtime_error("test_serve check: " #x); \
    } while (0)

struct TimedMockIssuer : Issuer {
    struct Pending { double ready_ns = 0.0; Done d{}; };
    std::vector<Pending> inflight;
    double service_ns = 0.0;
    explicit TimedMockIssuer(double svc = 0.0) : service_ns(svc) {}
    bool submit(const Cmd& c, double now_ns) override
    {
        inflight.push_back(Pending{now_ns + service_ns, Done{c, service_ns > 0.0 ? service_ns : 100.0, 0}});
        return true;
    }
    unsigned reap(Done* out, unsigned max, double now_ns) override
    {
        unsigned n = 0;
        for (size_t i = 0; i < inflight.size() && n < max;) {
            if (inflight[i].ready_ns <= now_ns) {
                out[n++] = inflight[i].d;
                inflight.erase(inflight.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
        return n;
    }
    unsigned errors() const override { return 0; }
};

// W arbiter threads, as bench_multireader runs them: each serves readers r = w, w + W, ... with its own fair queue and
// issuer; the Extents, the tenant stats and (ordered) the commit rings are shared, each entry touched by one thread only.
static void check_multireader_concurrency(unsigned W, bool ordered)
{
    using R1024 = Ring<Req, 1024>;
    static_assert(offsetof(R1024, tail) - offsetof(R1024, head) >= 64,
                  "Ring head and tail must reside on separate 64B cache lines");
    static_assert(offsetof(R1024, slot) - offsetof(R1024, tail) >= 64,
                  "Ring tail and slot array must reside on separate 64B cache lines");

    constexpr unsigned K = 8;
    constexpr unsigned PER_READER = 20000;
    constexpr unsigned RING_N = 1024;
    std::vector<std::unique_ptr<TenantRings<RING_N>>> rings(K);
    std::vector<TenantRings<RING_N>*> rp(K, nullptr);
    for (unsigned i = 0; i < K; ++i) {
        rings[i] = std::make_unique<TenantRings<RING_N>>();
        rp[i] = rings[i].get();
    }

    Extents ex(4096, 131072);
    for (unsigned i = 0; i < K; ++i) {
        std::vector<uint64_t> bus(16, (i + 1ULL) << 24);
        ex.add({i, 16 * GPU_PAGE, bus});
        ex.drive(i, {i * 100000ULL, 100000ULL});
    }

    Config cfg;
    cfg.depth = 128;
    cfg.classes = {{0x02, 131072, 100.0, 0.01}};
    std::vector<double> w(K, 1.0);
    std::vector<std::unique_ptr<Wfq>> qs;
    std::vector<std::unique_ptr<TimedMockIssuer>> iss;
    for (unsigned a = 0; a < W; ++a) {
        qs.push_back(std::make_unique<Wfq>(cfg, w));
        iss.push_back(std::make_unique<TimedMockIssuer>());
    }
    std::vector<TenantStats> st(K);
    std::vector<CommitRing<RING_N>> cr(ordered ? K : 0);

    std::atomic<bool> stop{false};
    std::vector<std::atomic<unsigned>> done(K);
    std::vector<std::atomic<unsigned>> bad_cpl(K);
    std::vector<std::vector<uint8_t>> seen(K, std::vector<uint8_t>(PER_READER, 0));
    for (unsigned i = 0; i < K; ++i) {
        done[i].store(0, std::memory_order_relaxed);
        bad_cpl[i].store(0, std::memory_order_relaxed);
    }

    std::vector<std::thread> arbs;
    for (unsigned a = 0; a < W; ++a)
        arbs.emplace_back([&, a]() {
            std::vector<TenantRings<RING_N>*> mine(K, nullptr);
            for (unsigned i = a; i < K; i += W) mine[i] = rp[i];
            double t = 0.0;
            while (!stop.load(std::memory_order_acquire)) {
                t += 100.0;
                if (ordered) serve_ordered(mine, ex, *qs[a], *iss[a], t, st, cr);
                else serve(mine, ex, *qs[a], *iss[a], t, st);
            }
        });

    std::vector<std::thread> readers;
    for (unsigned i = 0; i < K; ++i) {
        readers.emplace_back([&, i]() {
            uint64_t sent = 0, got = 0;
            unsigned errs = 0;
            while (got < PER_READER) {
                while (sent < PER_READER && sent - got < 64) {
                    Req r{sent, sent % 1024, (sent % 16) * 4096, i, 4096, 0x02};
                    if (!rp[i]->req.push(r)) break;
                    ++sent;
                }
                for (Cpl c; rp[i]->cpl.pop(c);) {
                    if (c.status != 0 || c.tag >= PER_READER || seen[i][c.tag] != 0 || (ordered && c.tag != got))
                        ++errs;
                    else
                        seen[i][c.tag] = 1;
                    ++got;
                }
            }
            bad_cpl[i].store(errs, std::memory_order_release);
            done[i].store(got, std::memory_order_release);
        });
    }
    for (auto& th : readers) th.join();
    stop.store(true, std::memory_order_release);
    for (auto& th : arbs) th.join();

    for (unsigned i = 0; i < K; ++i) {
        CK(bad_cpl[i].load(std::memory_order_acquire) == 0);
        CK(done[i].load(std::memory_order_acquire) == PER_READER);
        CK(st[i].rejected == 0 && st[i].lost == 0);
        for (unsigned t = 0; t < PER_READER; ++t) CK(seen[i][t] == 1);
    }
}

static void check_wfq_fairness()
{
    constexpr unsigned K = 2;
    constexpr unsigned RING_N = 1024;
    constexpr unsigned BATCH = 64;
    std::vector<std::unique_ptr<TenantRings<RING_N>>> rings(K);
    std::vector<TenantRings<RING_N>*> rp(K, nullptr);
    for (unsigned i = 0; i < K; ++i) {
        rings[i] = std::make_unique<TenantRings<RING_N>>();
        rp[i] = rings[i].get();
    }

    Extents ex(4096, 131072);
    for (unsigned i = 0; i < K; ++i) {
        std::vector<uint64_t> bus(16, (i + 1ULL) << 24);
        ex.add({i, 16 * GPU_PAGE, bus});
        ex.drive(i, {i * 100000ULL, 100000ULL});
    }

    Config cfg;
    cfg.depth = 4;
    cfg.classes = {{0x02, 131072, 100.0, 0.01}};
    std::vector<double> w{3.0, 1.0};
    Wfq q(cfg, w);
    TimedMockIssuer is(1000.0);
    std::vector<TenantStats> st(K);

    std::vector<uint64_t> sent(K, 0), got(K, 0);
    for (unsigned step = 0; step < 2000; ++step) {
        for (unsigned i = 0; i < K; ++i) {
            while (sent[i] - got[i] < BATCH) {
                Req r{sent[i], sent[i] % 1024, 0, i, 4096, 0x02};
                if (!rp[i]->req.push(r)) break;
                ++sent[i];
            }
        }
        serve(rp, ex, q, is, static_cast<double>(step) * 250.0, st);
        for (unsigned i = 0; i < K; ++i) {
            for (Cpl c; rp[i]->cpl.pop(c);) {
                CK(c.status == 0 && c.tag < sent[i]);
                ++got[i];
            }
        }
    }
    CK(st[0].rejected == 0 && st[1].rejected == 0);
    CK(st[0].lost == 0 && st[1].lost == 0);
    CK(q.served(0) > 2 * q.served(1) && q.served(0) < 4 * q.served(1));
    CK(got[0] > 2 * got[1] && got[0] < 4 * got[1]);
}

static void check_striping_bijection()
{
    for (size_t nd : {size_t{1}, size_t{2}, size_t{5}}) {
        for (uint32_t lba_bytes : {512U, 4096U}) {
            const uint32_t sec_per_4k = NVME_PAGE / lba_bytes;
            const uint64_t stripe_lbas = STRIPE_4K * sec_per_4k;
            for (uint32_t req_bytes : {4096U, 131072U}) {
                const uint32_t req_secs = req_bytes / lba_bytes;
                const uint32_t req_4ks = req_bytes / NVME_PAGE;
                for (uint64_t tag = 0; tag < 256; ++tag) {
                    const uint64_t g_lba = tag * req_secs;
                    CK((g_lba % stripe_lbas) + req_secs <= stripe_lbas);
                    const StripeAddr sa = stripe_global_to_local(g_lba, stripe_lbas, nd);
                    CK(sa.drive < nd);
                    for (uint32_t blk = 0; blk < req_4ks; ++blk) {
                        const uint64_t local_4k = (sa.lba / sec_per_4k) + blk;
                        const uint64_t g_4k = (g_lba / sec_per_4k) + blk;
                        CK(stripe_local_to_global_4k(local_4k, sa.drive, nd) == g_4k);
                    }
                }
            }
        }
    }
}

// Ensures serve_ordered holds cpl.tail across real reaps until blocked heads arrive, handles partial prefix
// flushes, backpressure (commit window and full completion ring), ring wrap-around, rejected commands, and invalid seq
// checks.
static void check_ordered_commit()
{
    struct HoldTwoIssuer : Issuer {
        std::vector<Cmd> q;
        bool hold0 = true;
        bool hold10 = true;
        unsigned reaped = 0;
        bool submit(const Cmd& c, double) override { q.push_back(c); return true; }
        unsigned reap(Done* out, unsigned max, double) override
        {
            unsigned n = 0;
            for (size_t k = q.size(); k > 0 && n < max; --k) {
                const Cmd c = q[k - 1];
                if ((c.tag == 0 && hold0) || (c.tag == 10 && hold10)) continue;
                q.erase(q.begin() + static_cast<ptrdiff_t>(k - 1));
                out[n++] = Done{c, 100.0, 0};
            }
            reaped += n;
            return n;
        }
        unsigned errors() const override { return 0; }
    };

    // 1. Multi-gap OOO holdback (tags 0 and 10 held), Extent reject (5), and Wfq::enqueue reject (12).
    {
        constexpr unsigned RING_N = 1024;
        TenantRings<RING_N> rings;
        std::vector<TenantRings<RING_N>*> rp{&rings};
        Extents ex(4096, 131072);
        std::vector<uint64_t> bus(16, 1ULL << 24);
        ex.add({0, 16 * GPU_PAGE, bus});
        ex.drive(0, {0, 100000ULL});

        Config cfg;
        cfg.depth = 128;
        cfg.classes = {{0x02, 131072, 100.0, 0.01}};
        Wfq q(cfg, {1.0});
        std::vector<TenantStats> st(1);
        std::vector<CommitRing<RING_N>> cr(1);

        for (uint64_t i = 0; i < 64; ++i) {
            const uint64_t lba = (i == 5) ? 200000ULL : (i % 1024);
            const uint8_t op = (i == 12) ? 0x01 : 0x02;
            CK(rings.req.push(Req{i, lba, 0, 0, 4096, op}));
        }

        HoldTwoIssuer ooo;
        // Call 1 submits all 62 valid requests while reap() still sees an empty queue.
        serve_ordered(rp, ex, q, ooo, 0.0, st, cr);
        CK(st[0].rejected == 2);
        CK(st[0].lost == 0);
        CK(ooo.reaped == 0);
        CK(ooo.q.size() == 62);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 0);

        // Call 2 reaps all 60 non-held items (63..13, skip 12, 11, 9..6, skip 5, 4..1) while 0 & 10 stay held.
        serve_ordered(rp, ex, q, ooo, 1.0, st, cr);
        CK(ooo.reaped == 60);
        CK(ooo.q.size() == 2);
        CK(st[0].lost == 0);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 0);

        // Releasing seq 0 alone must flush only prefix [0..9] (including REJECTED at 5) and stop before 10.
        ooo.hold0 = false;
        serve_ordered(rp, ex, q, ooo, 2.0, st, cr);
        CK(ooo.reaped == 61);
        CK(ooo.q.size() == 1);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 10);

        // Releasing seq 10 flushes [10..63] (including Wfq-rejected 12).
        ooo.hold10 = false;
        serve_ordered(rp, ex, q, ooo, 3.0, st, cr);
        CK(ooo.reaped == 62);
        CK(ooo.q.empty());
        CK(st[0].lost == 0);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 64);

        for (uint64_t i = 0; i < 64; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c));
            CK(c.tag == i);
            CK(c.status == ((i == 5 || i == 12) ? REJECTED : 0));
        }
        Cpl extra{};
        CK(!rings.cpl.pop(extra));
    }

    // 2. Small ring (N=16): backpressure when head is stalled or the completion ring is full, nullptr tenant slot,
    //    wrap-around past N.
    {
        constexpr unsigned SMALL_N = 16;
        TenantRings<SMALL_N> rings;
        std::vector<TenantRings<SMALL_N>*> rp{&rings, nullptr};
        Extents ex(4096, 131072);
        std::vector<uint64_t> bus(16, 1ULL << 24);
        ex.add({0, 16 * GPU_PAGE, bus});
        ex.drive(0, {0, 100000ULL});

        Config cfg;
        cfg.depth = 64;
        cfg.classes = {{0x02, 131072, 100.0, 0.01}};
        Wfq q(cfg, {1.0, 1.0});
        std::vector<TenantStats> st(2);
        std::vector<CommitRing<SMALL_N>> cr(2);

        for (uint64_t i = 0; i < 16; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        HoldTwoIssuer ooo;
        ooo.hold10 = false;
        serve_ordered(rp, ex, q, ooo, 0.0, st, cr);
        CK(!cr[0].has_room());
        CK(ooo.q.size() == 16);

        // Push 4 more (16..19): CommitRing is full while 0 is held, so 16..19 must stay in req even after 1..15 reap.
        for (uint64_t i = 16; i < 20; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve_ordered(rp, ex, q, ooo, 1.0, st, cr);
        CK(ooo.reaped == 15);
        CK(!cr[0].has_room());
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 0);
        CK(rings.req.head.load(std::memory_order_acquire) == 16);

        // Release seq 0 -> commits 0..15 and picks up 16..19 (seq wrapping past SMALL_N=16).
        ooo.hold0 = false;
        serve_ordered(rp, ex, q, ooo, 2.0, st, cr);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 16);
        for (uint64_t i = 0; i < 16; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c));
            CK(c.tag == i && c.status == 0);
        }
        // Call 4 submits 16..19 (seq wrapping past SMALL_N=16); Call 5 reaps and commits them.
        serve_ordered(rp, ex, q, ooo, 3.0, st, cr);
        CK(rings.req.head.load(std::memory_order_acquire) == 20);
        serve_ordered(rp, ex, q, ooo, 3.5, st, cr);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 20);
        for (uint64_t i = 16; i < 20; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c));
            CK(c.tag == i && c.status == 0);
        }
        CK(st[0].lost == 0);

        // Full completion ring: 18 requests while the tenant does not reap -> 16 complete, 2 wait in its request ring,
        // nothing lost; once it reaps, the 2 complete.
        for (uint64_t i = 20; i < 36; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve_ordered(rp, ex, q, ooo, 4.0, st, cr);
        serve_ordered(rp, ex, q, ooo, 5.0, st, cr);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 36);
        for (uint64_t i = 36; i < 38; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve_ordered(rp, ex, q, ooo, 6.0, st, cr);
        serve_ordered(rp, ex, q, ooo, 7.0, st, cr);
        CK(st[0].lost == 0);
        CK(rings.req.head.load(std::memory_order_acquire) == 36);
        for (uint64_t i = 20; i < 36; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c));
            CK(c.tag == i);
        }
        serve_ordered(rp, ex, q, ooo, 8.0, st, cr);
        serve_ordered(rp, ex, q, ooo, 9.0, st, cr);
        for (uint64_t i = 36; i < 38; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c));
            CK(c.tag == i && c.status == 0);
        }
        Cpl empty_cpl{};
        CK(!rings.cpl.pop(empty_cpl));
        CK(st[0].lost == 0);

        // 3. Invalid / duplicate sequence checks on CommitRing.
        CommitRing<SMALL_N> err_cr;
        bool threw = false;
        try {
            err_cr.commit(0, Cpl{0, 0}, rings.cpl);
        } catch (const std::logic_error&) {
            threw = true;
        }
        CK(threw);

        const uint64_t s0 = err_cr.assign();
        const uint64_t s1 = err_cr.assign();
        CK(err_cr.commit(s1, Cpl{1, 0}, rings.cpl) == 0);
        threw = false;
        try {
            err_cr.commit(s1, Cpl{1, 0}, rings.cpl);  // duplicate OOO commit
        } catch (const std::logic_error&) {
            threw = true;
        }
        CK(threw);
        threw = false;
        try {
            err_cr.commit(s1 + 1, Cpl{2, 0}, rings.cpl);  // unassigned seq >= next_seq
        } catch (const std::logic_error&) {
            threw = true;
        }
        CK(threw);
        CK(err_cr.commit(s0, Cpl{0, 0}, rings.cpl) == 0);
        threw = false;
        try {
            err_cr.commit(s0, Cpl{0, 0}, rings.cpl);  // stale seq < head
        } catch (const std::logic_error&) {
            threw = true;
        }
        CK(threw);
        Cpl d0{}, d1{};
        CK(rings.cpl.pop(d0) && rings.cpl.pop(d1));
        CK(d0.tag == 0 && d1.tag == 1);
    }
}

// One kick per poll that sent commands, after its whole batch; a completion reaches its tenant's ring only after the
// reap that returned it, where an issuer flushes the GPU's peer writes (CpuP2P): serve_ordered and serve.
static void check_kick_and_flush_order()
{
    constexpr unsigned SMALL_N = 16;
    struct FlushSpyIssuer : Issuer {
        const std::atomic<uint64_t>& tail;  // the tenant's completion ring
        std::vector<Cmd> inflight;
        unsigned allow = 0, submits = 0, kicks = 0, unsent = 0, worst = 0;
        uint64_t returned = 0;  // completions reap returned, each after its flush
        bool early = false;     // the ring held a completion before the reap that returns it
        explicit FlushSpyIssuer(const std::atomic<uint64_t>& t) : tail(t) {}
        bool submit(const Cmd& c, double) override
        {
            ++submits, ++unsent;
            inflight.push_back(c);
            return true;
        }
        void kick() override { ++kicks, worst = std::max(worst, unsent), unsent = 0; }
        unsigned reap(Done* out, unsigned max, double) override
        {
            unsigned n = 0;
            for (; n < max && allow > 0 && !inflight.empty(); --allow) {
                out[n++] = Done{inflight.front(), 100.0, 0};
                inflight.erase(inflight.begin());
            }
            early = early || tail.load(std::memory_order_acquire) > returned;
            returned += n;
            return n;
        }
        unsigned errors() const override { return 0; }
    };
    auto setup = [](Extents& ex, Config& cfg) {
        ex.add({0, 16 * GPU_PAGE, std::vector<uint64_t>(16, 1ULL << 24)});
        ex.drive(0, {0, 100000ULL});
        cfg.depth = 16;
        cfg.classes = {{0x02, 131072, 100.0, 0.01}};
    };

    // Ordered: 6 sent with one kick; completions released 3, 1, 2 appear in order as each poll reaps them.
    {
        TenantRings<SMALL_N> rings;
        std::vector<TenantRings<SMALL_N>*> rp{&rings};
        Extents ex(4096, 131072);
        Config cfg;
        setup(ex, cfg);
        Wfq q(cfg, {1.0});
        std::vector<TenantStats> st(1);
        std::vector<CommitRing<SMALL_N>> cr(1);
        FlushSpyIssuer spy(rings.cpl.tail);
        for (uint64_t i = 0; i < 6; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve_ordered(rp, ex, q, spy, 0.0, st, cr);
        CK(spy.submits == 6 && spy.kicks == 1 && spy.worst == 6 && spy.unsent == 0);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 0);
        const unsigned release[] = {3, 1, 2};
        uint64_t want = 0;
        for (unsigned k = 0; k < 3; ++k) {
            spy.allow = release[k];
            serve_ordered(rp, ex, q, spy, 1.0 + k, st, cr);
            want += release[k];
            CK(rings.cpl.tail.load(std::memory_order_acquire) == want && spy.kicks == 1);
        }
        for (uint64_t i = 0; i < 6; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c) && c.tag == i && c.status == 0);
        }
        CK(!spy.early && st[0].lost == 0);
    }

    // Unordered: 5 sent with one kick, then all 5 completed in one poll.
    {
        TenantRings<SMALL_N> rings;
        std::vector<TenantRings<SMALL_N>*> rp{&rings};
        Extents ex(4096, 131072);
        Config cfg;
        setup(ex, cfg);
        Wfq q(cfg, {1.0});
        std::vector<TenantStats> st(1);
        FlushSpyIssuer spy(rings.cpl.tail);
        for (uint64_t i = 0; i < 5; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve(rp, ex, q, spy, 0.0, st);
        CK(spy.submits == 5 && spy.kicks == 1 && spy.worst == 5);
        spy.allow = 5;
        serve(rp, ex, q, spy, 1.0, st);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 5 && spy.kicks == 1);
        for (uint64_t i = 0; i < 5; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c) && c.tag == i && c.status == 0);
        }
        CK(!spy.early && st[0].lost == 0);
    }
}

// FlushHold: no completion comes back before a flush that began after it was taken; the hold ends at hold_ns, when
// full, or when nothing else is in flight; a short max returns the rest without a second flush and takes nothing new.
static void check_flush_hold()
{
    FlushHold h;
    std::vector<Done> posted;  // completions the drive wrote, not taken yet
    unsigned other = 0, in_flight = 0, flushes = 0;
    uint64_t next_tag = 0, taken = 0, covered = 0, want = 0;  // covered: completions taken before the last flush began
    const auto post = [&](unsigned k) {
        for (unsigned i = 0; i < k; i++) posted.push_back(Done{Cmd{}, 0, 0}), posted.back().c.tag = next_tag++;
        in_flight = other + unsigned(posted.size());
    };
    const auto reap = [&](unsigned max, double now) {
        Done out[FlushHold::CAP];
        const unsigned n = h.reap(out, max, now, 100.0, in_flight,
            [&](Done* d, unsigned m) {
                const unsigned k = std::min<unsigned>(m, unsigned(posted.size()));
                std::copy_n(posted.begin(), k, d);
                posted.erase(posted.begin(), posted.begin() + k);
                in_flight -= k, taken += k;
                return k;
            },
            [&](unsigned) { flushes++, covered = taken; });
        for (unsigned i = 0; i < n; i++) CK(out[i].c.tag == want++ && out[i].c.tag < covered);
        return n;
    };
    other = 10;
    post(2);
    CK(reap(64, 0) == 0 && reap(64, 50) == 0);  // held while others are in flight and the oldest is younger than 100
    post(1);
    CK(reap(64, 99) == 0 && flushes == 0);
    CK(reap(64, 100) == 3 && flushes == 1);  // the oldest waited 100: one flush for all three
    other = 0;
    post(1);
    CK(reap(64, 200) == 1 && flushes == 2);  // nothing else in flight: no wait
    other = 10;
    post(70);
    CK(reap(64, 300) == FlushHold::CAP && flushes == 3);  // full: flushed at once
    CK(reap(64, 301) == 0);                                // the other 6 are held
    CK(reap(4, 400) == 0 && reap(4, 401) == 4 && flushes == 4);
    post(5);
    CK(reap(4, 402) == 2 && flushes == 4);  // the rest of that flush; the 5 new ones stay untaken
    CK(posted.size() == 5 && reap(64, 403) == 0 && posted.empty());
    other = in_flight = 0;
    CK(reap(64, 404) == 5 && flushes == 5 && want == next_tag);
}

// K tenant rings and sockets served by serve_live() on its own thread, the null issuer behind it. Tenants use own[i];
// rings (the server's, nulled when a tenant dies) is read here only after finish().
struct LiveServer {
    std::vector<std::unique_ptr<XRings>> own;
    std::vector<XRings*> rings;
    std::vector<int> socks, peers;
    Extents ex{4096, 131072};
    Config cfg;
    std::unique_ptr<Wfq> q;
    NullIssuer nul;
    std::vector<TenantStats> st;
    std::atomic<bool> stop{false};
    std::atomic<double> gone_at{0};  // when the server first found tenant 0 gone
    std::thread th;
    LiveServer(uint32_t k, double live_ns, double spin_ns) : st(k)
    {
        for (uint32_t i = 0; i < k; ++i) {
            own.emplace_back(new XRings());
            rings.push_back(own.back().get());
            int sv[2];
            CK(!socketpair(AF_UNIX, SOCK_STREAM, 0, sv));
            socks.push_back(sv[0]), peers.push_back(sv[1]);
            ex.add({i, 16 * GPU_PAGE, std::vector<uint64_t>(16, (i + 1ULL) << 24)});
            ex.drive(i, {i * 100000ULL, 100000ULL});
        }
        cfg.depth = 128;
        cfg.classes = {{0x02, 131072, 100.0, 0.01}};
        q = std::make_unique<Wfq>(cfg, std::vector<double>(k, 1.0));
        th = std::thread([this, live_ns, spin_ns] {
            serve_live(rings, socks, ex, *q, nul, st, live_ns, spin_ns, [this](double now) {
                if (!rings[0] && !gone_at.load()) gone_at = now;
                return !stop.load();
            });
        });
    }
    void finish()
    {
        if (!th.joinable()) return;
        stop = true;
        for (int p : peers) if (p >= 0) send(p, "", 1, MSG_DONTWAIT | MSG_NOSIGNAL);  // ends a sleep at once
        th.join();
        for (int& p : peers) if (p >= 0) close(p), p = -1;
        for (uint32_t i = 0; i < rings.size(); ++i) if (rings[i]) close(socks[i]);
    }
    ~LiveServer() { finish(); }
    // the server has slept (its flag set) for `ns` without a break, within 2 s
    bool asleep_for(uint32_t i, double ns) const
    {
        const double t0 = cli::now_ns();
        for (double since = 0; cli::now_ns() - t0 < 2e9;) {
            const double now = cli::now_ns();
            if (!own[i]->sleeping.load()) since = 0;
            else if (!since) since = now;
            else if (now - since >= ns) return true;
        }
        return false;
    }
};

// The idle path under races: the server sleeps 1 us after its last work; two tenants, each on its own thread, push one
// request at a time at a random moment around that sleep (half within 3 us, as it sets the flags). A lost wakeup would
// leave a request waiting for the 10 s poll timeout.
static void check_no_lost_wakeup()
{
    constexpr unsigned K = 2, ITER = 10000;
    LiveServer srv(K, 10e9, 1e3);
    std::atomic<unsigned> asleep{0}, done{0};
    std::atomic<double> worst{0};
    std::vector<std::thread> tenants;
    for (uint32_t i = 0; i < K; ++i)
        tenants.emplace_back([&, i] {
            std::mt19937 rng(i + 1);
            XRings& r = *srv.own[i];
            for (unsigned j = 0; j < ITER && worst.load() < 2e9; ++j) {
                for (const double until = cli::now_ns() + rng() % (j % 2 ? 3000 : 30000); cli::now_ns() < until;) {}  // ns
                asleep += r.sleeping.load(std::memory_order_relaxed);
                const double t0 = cli::now_ns();
                if (!r.req.push(Req{j, j % 1000, 0, i, 4096, 0x02})) break;
                wake(r, srv.peers[i]);
                Cpl c{};
                while (!r.cpl.pop(c) && cli::now_ns() - t0 < 2e9) {}
                const double w = cli::now_ns() - t0;
                for (double cur = worst.load(); w > cur && !worst.compare_exchange_weak(cur, w);) {}
                if (w < 2e9) ++done;
            }
        });
    for (auto& t : tenants) t.join();
    printf("  idle path: %u requests from %u tenants at once, %u pushed while the server announced sleep, slowest %.0f us\n",
           done.load(), K, asleep.load(), worst.load() / 1e3);
    CK(done == K * ITER && worst < 2e9 && asleep > 0);
}

// A tenant that stops reaping while requests wait in its ring (its completion ring full) does not keep the server
// awake; once it reaps and calls wake(), they are served, none lost.
static void check_sleep_beside_full_ring()
{
    LiveServer srv(1, 10e9, 1e3);
    XRings& r = *srv.own[0];
    uint64_t sent = 0, got = 0;
    for (const double t0 = cli::now_ns(); r.cpl.tail.load() - r.cpl.head.load() < XRING && cli::now_ns() - t0 < 2e9;)
        if (r.req.push(Req{sent, sent % 1000, 0, 0, 4096, 0x02})) ++sent, wake(r, srv.peers[0]);
    if (r.req.push(Req{sent, sent % 1000, 0, 0, 4096, 0x02})) ++sent, wake(r, srv.peers[0]);
    CK(srv.asleep_for(0, 20e6));
    CK(r.req.tail.load() != r.req.head.load() && r.cpl.tail.load() - r.cpl.head.load() == XRING);  // asleep with requests waiting
    bool order = true;
    for (const double t0 = cli::now_ns(); got < sent && cli::now_ns() - t0 < 2e9;) {
        bool any = false;
        for (Cpl c; r.cpl.pop(c); ++got) order = order && c.tag == got && c.status == 0, any = true;
        if (any) wake(r, srv.peers[0]);
    }
    printf("  idle path: slept beside a full completion ring, then %llu of %llu requests completed in order\n",
           (unsigned long long) got, (unsigned long long) sent);
    CK(got == sent && order);
}

// With the idle path on, a tenant that dies while the server sleeps is found at once, not after the 10 s poll timeout.
static void check_death_while_asleep()
{
    LiveServer srv(2, 10e9, 1e3);
    CK(srv.asleep_for(0, 10e6));
    const double closed = cli::now_ns();
    close(srv.peers[0]);
    srv.peers[0] = -1;
    while (!srv.gone_at.load() && cli::now_ns() - closed < 2e9) {}
    const double found = srv.gone_at.load();
    srv.finish();
    printf("  idle path: a tenant that died while the server slept was found after %.0f us\n", (found - closed) / 1e3);
    CK(found && found - closed < 1e9 && !srv.rings[0] && srv.rings[1]);
}

// bench_multireader's ARB_RATE_GBPS: reader r's wave k waits until t0 + k x gap; gap 0 never waits.
static void check_pacing()
{
    const double gap = 1000.0, t0 = 5000.0;
    CK(!cli::not_yet(t0, t0, 0, gap) && cli::not_yet(t0 + 999, t0, 1, gap) && !cli::not_yet(t0 + 1000, t0, 1, gap));
    CK(!cli::not_yet(t0, t0, 1000000, 0));
    uint64_t allowed = 0;  // by time T, items 0 .. floor(T / gap) may go: 1000 within 1 ms at 1 us apart, never more
    for (uint64_t k = 0; k < 2000; k++) allowed += !cli::not_yet(t0 + 999999, t0, k, gap);
    CK(allowed == 1000);
}

// bench_multireader's ARB_IDLE_US: no nap while working or within the spin, then at most the nap, never past the deadline.
static void check_idle_wait()
{
    const auto never = [] { return 1e300; };
    cli::IdleWait off(0, 0);
    CK(off.nap(false, 1e18, never) == 0);
    cli::IdleWait w(20e3, 5e3);
    const double t = 1e6;  // small times keep the differences exact
    CK(w.nap(true, t, never) == 0);
    CK(w.nap(false, t + 4e3, never) == 0);                            // still spinning
    CK(w.nap(false, t + 6e3, never) == 20e3);                         // spin over: one full nap
    CK(w.nap(false, t + 6e3, [&] { return t + 16e3; }) == 10e3);     // cut at the deadline
    CK(w.nap(false, t + 6e3, [&] { return t + 1e3; }) == 0);          // deadline passed: no nap
    CK(w.nap(true, t + 7e3, never) == 0 && w.nap(false, t + 8e3, never) == 0);  // work restarts the spin
    int calls = 0;
    CK(w.nap(false, t + 9e3, [&] { return double(++calls); }) == 0 && calls == 0);  // deadline unread while spinning
}

static int run_test(int, char**)
{
    check_multireader_concurrency(1, false);
    check_multireader_concurrency(3, true);
    check_wfq_fairness();
    check_striping_bijection();
    check_ordered_commit();
    check_kick_and_flush_order();
    check_flush_hold();
    check_no_lost_wakeup();
    check_sleep_beside_full_ring();
    check_death_while_asleep();
    check_pacing();
    check_idle_wait();
    printf("test_serve: PASS (8 readers x 20000 tagged requests, 1 and 3 arbiter threads + 3:1 WFQ fairness + striping bijection + ordered commit"
           " + one kick per batch, completions after their flush, flush hold"
           " + idle path: no lost wakeup, sleep beside a full ring, death while asleep + pacing + idle wait)\n");
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("test_serve", run_test, argc, argv); }
