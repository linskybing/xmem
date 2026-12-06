// Multi-reader host concurrency and WFQ fairness test for cache-line isolated Ring + Extents + serve().
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "extent.h"
#include "issuer.h"
#include "ring.h"
#include "wfq.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

#define CK(x)                                                               \
    do {                                                                    \
        if (!(x)) throw std::runtime_error("test_zerosm_ring check: " #x); \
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

static void check_multireader_concurrency()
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
    Wfq q(cfg, w);
    TimedMockIssuer is;
    std::vector<TenantStats> st(K);

    std::atomic<bool> stop{false};
    std::vector<std::atomic<unsigned>> done(K);
    std::vector<std::atomic<unsigned>> bad_cpl(K);
    std::vector<std::vector<uint8_t>> seen(K, std::vector<uint8_t>(PER_READER, 0));
    for (unsigned i = 0; i < K; ++i) {
        done[i].store(0, std::memory_order_relaxed);
        bad_cpl[i].store(0, std::memory_order_relaxed);
    }

    std::thread arb([&]() {
        double t = 0.0;
        while (!stop.load(std::memory_order_acquire)) {
            t += 100.0;
            serve(rp, ex, q, is, t, st);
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
                    if (c.status != 0 || c.tag >= PER_READER || seen[i][c.tag] != 0)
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
    arb.join();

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
// flushes, backpressure, ring wrap-around, rejected commands, full-cpl loss counting, and invalid seq checks.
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

    // 2. Small ring (N=16): backpressure when head is stalled, nullptr tenant slot, wrap-around past N, and lost accounting.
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

        // Full completion ring: push 18 requests without popping cpl -> 16 fit, 2 counted as lost without stalling.
        for (uint64_t i = 20; i < 36; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve_ordered(rp, ex, q, ooo, 4.0, st, cr);
        serve_ordered(rp, ex, q, ooo, 5.0, st, cr);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 36);
        for (uint64_t i = 36; i < 38; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve_ordered(rp, ex, q, ooo, 6.0, st, cr);
        serve_ordered(rp, ex, q, ooo, 7.0, st, cr);
        CK(st[0].lost == 2);
        for (uint64_t i = 20; i < 36; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c));
            CK(c.tag == i);
        }
        Cpl empty_cpl{};
        CK(!rings.cpl.pop(empty_cpl));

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

static void check_batched_commit_and_flush()
{
    constexpr unsigned SMALL_N = 16;

    struct FlushSpyIssuer : Issuer {
        const std::atomic<uint64_t>& observed_tail;
        std::vector<Cmd> inflight;
        unsigned allow_release = 0;
        unsigned submit_calls = 0;
        unsigned flush_submit_calls = 0;
        unsigned flush_cpl_calls = 0;
        std::vector<uint64_t> tail_before_flush;
        explicit FlushSpyIssuer(const std::atomic<uint64_t>& tail) : observed_tail(tail) {}

        bool submit(const Cmd& c, double) override
        {
            ++submit_calls;
            inflight.push_back(c);
            return true;
        }
        void flush_submit() override { ++flush_submit_calls; }
        unsigned reap(Done* out, unsigned max, double) override
        {
            unsigned n = 0;
            while (n < max && allow_release > 0 && !inflight.empty()) {
                out[n++] = Done{inflight.front(), 100.0, 0};
                inflight.erase(inflight.begin());
                --allow_release;
            }
            return n;
        }
        void flush_completions() override
        {
            ++flush_cpl_calls;
            tail_before_flush.push_back(observed_tail.load(std::memory_order_acquire));
        }
        unsigned errors() const override { return 0; }
    };

    // 1. Batched CommitRing publish: holds 1..3 while more in flight, flushes once strictly before advancing cpl.tail at 4,
    //    then drains the partial tail wave (2 < 4) when head == next_seq.
    {
        TenantRings<SMALL_N> rings;
        std::vector<TenantRings<SMALL_N>*> rp{&rings};
        Extents ex(4096, 131072);
        std::vector<uint64_t> bus(16, 1ULL << 24);
        ex.add({0, 16 * GPU_PAGE, bus});
        ex.drive(0, {0, 100000ULL});

        Config cfg;
        cfg.depth = 16;
        cfg.classes = {{0x02, 131072, 100.0, 0.01}};
        Wfq q(cfg, {1.0});
        std::vector<TenantStats> st(1);
        std::vector<CommitRing<SMALL_N>> cr(1);
        cr[0].publish_batch = 4;

        FlushSpyIssuer spy(rings.cpl.tail);
        for (uint64_t i = 0; i < 6; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));

        // Poll 1: submit all 6 commands with 1 batched flush_submit(), reap 0.
        serve_ordered(rp, ex, q, spy, 0.0, st, cr);
        CK(spy.submit_calls == 6 && spy.flush_submit_calls == 1 && spy.flush_cpl_calls == 0);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 0);

        // Poll 2: reap 3 of 6 -> pending=3 < publish_batch=4 and head != next_seq -> stays unpublished, no flush.
        spy.allow_release = 3;
        serve_ordered(rp, ex, q, spy, 1.0, st, cr);
        CK(spy.flush_submit_calls == 1 && spy.flush_cpl_calls == 0);
        CK(cr[0].pending() == 3);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 0);

        // Poll 3: reap 1 more -> pending=4 == publish_batch -> 1 flush strictly before cpl.tail advances to 4.
        spy.allow_release = 1;
        serve_ordered(rp, ex, q, spy, 2.0, st, cr);
        CK(spy.flush_cpl_calls == 1);
        CK(spy.tail_before_flush.size() == 1 && spy.tail_before_flush[0] == 0);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 4);
        CK(cr[0].pending() == 0);

        // Poll 4: reap remaining 2 -> head == next_seq partial-wave drain publishes immediately after flush.
        spy.allow_release = 2;
        serve_ordered(rp, ex, q, spy, 3.0, st, cr);
        CK(spy.flush_cpl_calls == 2);
        CK(spy.tail_before_flush.size() == 2 && spy.tail_before_flush[1] == 4);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 6);
        for (uint64_t i = 0; i < 6; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c) && c.tag == i && c.status == 0);
        }
        CK(st[0].lost == 0);
    }

    // 2. Half-ring threshold prevents starvation without premature flush when pending == 0,
    //    and has_room() stays false while head == N && published == 0 until publish() frees slots.
    {
        TenantRings<SMALL_N> rings;
        CommitRing<SMALL_N> cr;
        cr.publish_batch = SMALL_N;
        for (uint64_t i = 0; i < 8; ++i) CK(cr.assign() == i);
        CK(cr.pending() == 0 && !cr.should_publish());
        cr.stage(0, Cpl{0, 0});
        CK(cr.should_publish());
        CK(cr.publish(rings.cpl) == 0);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 1);

        TenantRings<SMALL_N> rings2;
        CommitRing<SMALL_N> cr2;
        cr2.publish_batch = SMALL_N * 2;
        for (uint64_t i = 0; i < SMALL_N; ++i) CK(cr2.assign() == i);
        for (uint64_t i = 0; i < SMALL_N; ++i) cr2.stage(i, Cpl{i + 100, 0});
        CK(!cr2.has_room());
        CK(cr2.pending() == SMALL_N);
        CK(cr2.publish(rings2.cpl) == 0);
        CK(cr2.has_room());
        for (uint64_t i = 0; i < SMALL_N; ++i) {
            Cpl c{};
            CK(rings2.cpl.pop(c) && c.tag == i + 100 && c.status == 0);
        }
    }

    // 3. Unordered serve() flushes submit once and flushes completions strictly before advancing cpl.tail.
    {
        TenantRings<SMALL_N> rings;
        std::vector<TenantRings<SMALL_N>*> rp{&rings};
        Extents ex(4096, 131072);
        std::vector<uint64_t> bus(16, 1ULL << 24);
        ex.add({0, 16 * GPU_PAGE, bus});
        ex.drive(0, {0, 100000ULL});

        Config cfg;
        cfg.depth = 16;
        cfg.classes = {{0x02, 131072, 100.0, 0.01}};
        Wfq q(cfg, {1.0});
        std::vector<TenantStats> st(1);
        FlushSpyIssuer spy(rings.cpl.tail);

        for (uint64_t i = 0; i < 5; ++i) CK(rings.req.push(Req{i, i, 0, 0, 4096, 0x02}));
        serve(rp, ex, q, spy, 0.0, st);
        CK(spy.submit_calls == 5 && spy.flush_submit_calls == 1 && spy.flush_cpl_calls == 0);

        spy.allow_release = 5;
        serve(rp, ex, q, spy, 1.0, st);
        CK(spy.flush_cpl_calls == 1);
        CK(spy.tail_before_flush.size() == 1 && spy.tail_before_flush[0] == 0);
        CK(rings.cpl.tail.load(std::memory_order_acquire) == 5);
        for (uint64_t i = 0; i < 5; ++i) {
            Cpl c{};
            CK(rings.cpl.pop(c) && c.tag == i && c.status == 0);
        }
        CK(st[0].lost == 0);
    }
}

static int run_test(int, char**)
{
    check_multireader_concurrency();
    check_wfq_fairness();
    check_striping_bijection();
    check_ordered_commit();
    check_batched_commit_and_flush();
    printf("test_zerosm_ring: PASS (8 readers x 20000 tagged requests + 3:1 WFQ fairness + striping bijection + ordered commit + batched flush)\n");
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("test_zerosm_ring", run_test, argc, argv); }
