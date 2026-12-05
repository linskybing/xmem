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

static int run_test(int, char**)
{
    check_multireader_concurrency();
    check_wfq_fairness();
    check_striping_bijection();
    printf("test_zerosm_ring: PASS (8 readers x 20000 tagged requests + 3:1 WFQ fairness + striping bijection)\n");
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("test_zerosm_ring", run_test, argc, argv); }
