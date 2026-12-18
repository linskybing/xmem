// Tests of the tenant rings, the extent checks, the arbiter <-> issuer loop (ring.h, extent.h, issuer.h, xproc.h) with
// the null issuer, and the CPU issuer's queue pair with fake doorbells (queue_pair.h). No GPU, no drive.   c++ -std=c++17 -O2 -Wall -Iinclude -Iarbiter arbiter/serve/test_extent.cpp -o /tmp/test_extent && /tmp/test_extent
#include <cstdio>
#include <cstring>
#include <sstream>
#include <memory>
#include "sched/config.h"
#include "sched/drive_queues.h"
#include "sched/extent.h"
#include "sched/issuer.h"
#include "xmem/nvme/queue_pair.h"
#include "serve/xproc.h"
#include "xmem/main.h"

using namespace xmem::arbiter;
static int fails = 0;
static void check(bool ok, const char* what) { printf("  %s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; }

struct Stuck : Issuer {  // never completes: the tenant's commands pile up at the arbiter
    bool submit(const Cmd&, double) override { return true; }
    unsigned reap(Done*, unsigned, double) override { return 0; }
    unsigned errors() const override { return 0; }
};

static int run()
{
    puts("rings");
    auto ring = std::make_unique<Ring<Req, 4>>();
    Req r{};
    unsigned pushed = 0;
    while (ring->push(r)) pushed++;
    check(pushed == 4, "a ring of 4 takes 4 and refuses the 5th");
    unsigned popped = 0;
    while (ring->pop(r)) popped++;
    check(popped == 4 && !ring->pop(r), "and gives back 4, then none");
    bool order = true;
    for (uint64_t i = 0; i < 4ull * 10; i++) {  // indices run past N many times; FIFO order holds
        Req x{};
        x.tag = i;
        order = order && ring->push(x) && ring->pop(x) && x.tag == i;
    }
    check(order, "indices past N several times keep the order");
    auto ring8 = std::make_unique<Ring<Req, 8>>();
    Req in_b[12]{}, out_b[12]{};
    for (unsigned i = 0; i < 12; i++) in_b[i].tag = 100 + i;
    check(ring8->push_batch(in_b, 5) == 5 && ring8->pop_batch(out_b, 3) == 3 &&
          out_b[0].tag == 100 && out_b[2].tag == 102, "push_batch and pop_batch transfer contiguous slice cleanly");
    check(ring8->push_batch(in_b + 5, 7) == 6 && ring8->push_batch(in_b, 1) == 0,
          "push_batch wraps around ring end and stops cleanly at full capacity");
    Req wrap_out[8]{};
    check(ring8->pop_batch(wrap_out, 8) == 8 && ring8->pop_batch(wrap_out, 1) == 0 &&
          wrap_out[0].tag == 103 && wrap_out[7].tag == 110, "pop_batch wraps around ring end and drains exact FIFO order");
    ring8->head = 1;
    ring8->tail = ring8->head + 10;  // bogus corrupt tail
    check(ring8->push_batch(in_b, 1) == 0, "push_batch refuses to overflow when ring indices appear beyond capacity");

    puts("extents");
    Extents ex(4096, 65536);
    const uint32_t a = ex.add({0, 2 * GPU_PAGE, {0x100000000ull, 0x200000000ull}});  // tenant 0: two GPU pages, apart
    const uint32_t b = ex.add({1, GPU_PAGE, {0x300000000ull}});                       // tenant 1
    ex.drive(0, {1000, 100});
    ex.drive(1, {5000, 100});
    Cmd c;
    check(ex.command(0, {7, 3, 4096, a, 16384, 0x02}, c) && c.lba == 1003 && c.tag == 7, "a valid read becomes a command (LBA offset by the tenant's extent)");
    uint64_t p[16];
    const unsigned n = ex.pieces(c, p, 16);
    check(n == 4 && p[0] == 0x100000000ull + 4096 && p[3] == 0x100000000ull + 16384, "its 4 KiB pieces are bus addresses in the extent");
    check(ex.command(0, {8, 0, GPU_PAGE - 8192, a, 16384, 0x02}, c) && ex.pieces(c, p, 16) == 4 && p[1] == 0x100000000ull + GPU_PAGE - 4096 &&
          p[2] == 0x200000000ull, "a command crossing a GPU page boundary follows the extent's second page");
    check(!ex.command(1, {9, 0, 0, a, 4096, 0x02}, c), "a tenant cannot use another tenant's extent");
    check(!ex.command(0, {9, 0, 2 * GPU_PAGE - 4096, a, 8192, 0x02}, c), "a range past the end of the extent is rejected");
    check(!ex.command(0, {9, 0, 100, a, 4096, 0x02}, c), "a misaligned offset is rejected");
    check(!ex.command(0, {9, 99, 0, a, 8192, 0x02}, c), "an LBA range past the tenant's drive extent is rejected");
    check(!ex.command(0, {9, 0, 0, a, 131072, 0x02}, c), "a command over the largest transfer is rejected");
    check(!ex.command(0, {9, 0, 0, 7, 4096, 0x02}, c), "an unknown extent is rejected");
    check(!ex.command(1, {9, 0, 0, b, 4096, 0x00}, c), "an unknown opcode is rejected");
    Extents hx(512, 65536, Memory::host);  // pinned host RAM: one bus address per 4 KiB page
    const uint32_t h = hx.add({0, 3 * NVME_PAGE, {0x1000ull, 0x9000ull, 0x5000ull}});
    hx.drive(0, {0, 64});
    check(!hx.vram() && ex.vram() && hx.command(0, {1, 8, NVME_PAGE, h, 8192, 0x02}, c) && hx.pieces(c, p, 16) == 2 &&
          p[0] == 0x9000ull && p[1] == 0x5000ull, "a host extent's pieces follow its 4 KiB pages");
    bool refused = false;
    try { hx.add({0, GPU_PAGE, {0x1000ull}}); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "a host extent with one address per 64 KiB is refused");

    puts("arbiter <-> issuer loop");
    std::istringstream in("depth 8\nclass read 65536 80000 0.06\ncalibrate 1\n");
    Config cf = parse_config(in);
    Wfq q(cf, {1, 1});
    struct Kicks : NullIssuer {
        unsigned kicks = 0, unsent = 0, worst = 0;  // commands submitted since the last kick, the most in one batch
        bool submit(const Cmd& c, double t) override { unsent++; return NullIssuer::submit(c, t); }
        void kick() override { kicks++, worst = std::max(worst, unsent), unsent = 0; }
    } is;
    for (int i = 0; i < 20; i++) { Cmd x; ex.command(i % 2, {uint64_t(i), 0, 0, i % 2 ? b : a, 4096, 0x02}, x); q.enqueue(x); }
    unsigned done = 0;
    for (int round = 0; round < 10; round++)
        step(q, is, round * 1e5, [&](const Done&) { done++; });
    check(done == 20 && q.inflight() == 0, "every command is sent and completed, the arbiter's in-flight count returns to 0");
    check(is.kicks == 3 && is.worst == 8 && is.unsent == 0, "one kick per step that sent commands, after its whole batch (8 = the depth)");
    check(!q.enqueue({0, 0x01, 0, 4096, a, 0, 0}), "a write with read classes only is refused by the arbiter (extent checks passed it)");

    puts("queue pair: one doorbell write per batch");
    {
        struct Bell { unsigned writes = 0; uint32_t value = 0; void operator=(uint32_t v) { writes++, value = v; } };
        constexpr unsigned D = 8;
        uint32_t sq[16 * D] = {}, cq[4 * D] = {};
        Bell sdb, cdb;
        xmem::queue_pair<D, Bell> qp;
        qp.sq = sq, qp.cq = cq, qp.sq_db = &sdb, qp.cq_db = &cdb;
        bool quiet = true, once = true, reaped = true;
        unsigned total = 0;
        for (unsigned batch = 0; batch < 100; batch++) {  // batches of 1 .. D - 1 commands: the SQ and CQ wrap many times
            const unsigned n = 1 + batch % (D - 1), w = sdb.writes;
            for (unsigned i = 0; i < n; i++) qp.entry()[0] = 0x02 | (total + i) % D << 16;
            quiet = quiet && sdb.writes == w;
            qp.kick();
            qp.kick();
            once = once && sdb.writes == w + 1 && sdb.value == (total + n) % D;
            const unsigned c = cdb.writes;
            for (unsigned i = 0; i < n; i++) {  // the controller's completions, phase 1 on even passes over the CQ
                const unsigned k = total + i;
                cq[k % D * 4 + 3] = k % D | (k / D % 2 ? 0u : 1u) << 16;
            }
            unsigned seen = 0;
            while (qp.reap(3, [&](unsigned id, uint16_t st) { reaped = reaped && id == (total + seen++) % D && !st; })) {}
            reaped = reaped && seen == n && cdb.writes == c + (n + 2) / 3 && cdb.value == (total + n) % D;
            total += n;
        }
        check(quiet, "adding entries writes no doorbell");
        check(once, "kick writes the tail once for the whole batch, and nothing when no entry was added");
        check(reaped, "completions come in order across wraps, one CQ head write per reap that took any");

        uint32_t e[16] = {};
        xmem::nvme_rw_entry(e, 0x02, 0x2b, 7, 0x1122334455667788ull, 0x99aabbccddeeff00ull, 0x123456789aull, 16);
        const uint32_t want[16] = {0x2b0002, 7, 0, 0, 0, 0, 0x55667788, 0x11223344, 0xddeeff00, 0x99aabbcc, 0x3456789a, 0x12, 15};
        check(memcmp(e, want, sizeof e) == 0, "a read entry: opcode and id in DW0, nsid, both PRPs, start LBA, block count - 1");
    }

    puts("serve: tenants are not trusted");
    {
        constexpr unsigned N = 8;
        std::vector<std::unique_ptr<TenantRings<N>>> own;
        std::vector<TenantRings<N>*> t;
        for (int i = 0; i < 2; i++) own.emplace_back(new TenantRings<N>()), t.push_back(own.back().get());
        std::vector<TenantStats> st(2);
        Wfq w(cf, {1, 1});
        NullIssuer fi;
        t[0]->req.tail = t[0]->req.head.load() + (1ull << 62);  // a bogus tail: the ring reads as full of garbage forever
        for (unsigned i = 0; i < N; i++) t[1]->req.push({i, 0, 0, b, 4096, 0x02});
        serve(t, ex, w, fi, 0, st);
        check(st[0].rejected == N && st[1].rejected == 0, "a bogus tail costs one poll N rejections, then the loop goes on to the others");
        check(st[0].lost == 0 && t[0]->cpl.tail - t[0]->cpl.head == N, "the rejections fill the flooder's own completion ring");
        check(t[0]->failed == N && t[1]->failed == 0, "each rejection is counted in the tenant's ring, completions are not");
        unsigned got = 0;
        for (Cpl x; t[1]->cpl.pop(x);) got += x.status == 0;
        serve(t, ex, w, fi, 1, st);
        for (Cpl x; t[1]->cpl.pop(x);) got += x.status == 0;
        check(got == N, "the other tenant's commands all complete meanwhile");
        check(st[0].rejected == N && st[0].lost == 0, "a tenant whose completion ring is full is not read: nothing taken, nothing lost");
        for (Cpl x; t[0]->cpl.pop(x);) {}
        serve(t, ex, w, fi, 2, st);
        check(st[0].rejected == 2 * N && st[0].lost == 0, "and it is read again once it reaps");
        for (Cpl x; t[0]->cpl.pop(x);) {}
        t[0]->cpl.head = t[0]->cpl.tail.load() + 1;  // a bogus head: the ring reads as holding 2^64 - 1 completions
        serve(t, ex, w, fi, 3, st);
        check(st[0].rejected == 2 * N && w.queued(0) == 0, "a bogus completion head: the tenant is not read, nothing grows");

        std::istringstream one_deep("depth 1\nclass read 65536 80000 0.06\n");
        Wfq w1(parse_config(one_deep), {1, 1});
        Stuck stuck;
        TenantRings<N> r0{};
        std::vector<TenantRings<N>*> gone{&r0, nullptr};  // tenant 1 is gone: never read, never answered
        for (int k = 0; k < 4; k++) {
            for (unsigned i = 0; i < N; i++) r0.req.push({i, 0, 0, a, 4096, 0x02});
            serve(gone, ex, w1, stuck, k, st);
        }
        check(w1.queued(0) + w1.inflight(0) == N, "at most N owed per tenant however fast it pushes (the rest waits in its ring)");
        check(w1.drop(0) == N - 1 && w1.queued(0) == 0, "drop() discards a gone tenant's queued commands");
        check(w1.drop(9) == 0, "drop() of an unknown tenant is a no-op");
    }

    puts("serve: a tenant that does not reap");
    {
        constexpr unsigned N = 8;
        TenantRings<N> slow{}, fast{};
        std::vector<TenantRings<N>*> t{&slow, &fast};
        std::vector<TenantStats> st(2);
        Wfq w(cf, {1, 1});
        NullIssuer ni;
        uint64_t sent = 0, fast_got = 0;
        for (int round = 0; round < 20; round++) {
            while (slow.req.push({sent, 0, 0, a, 4096, 0x02})) sent++;  // keeps its request ring full, never reaps
            for (uint64_t i = 0; i < N / 2; i++) fast.req.push({i, 0, 0, b, 4096, 0x02});
            serve(t, ex, w, ni, round, st);
            for (Cpl x; fast.cpl.pop(x);) fast_got += x.status == 0;
        }
        check(fast_got == 19 * N / 2, "the other tenant is served on every poll");
        check(st[0].lost == 0 && slow.cpl.tail - slow.cpl.head == N && slow.req.head == N,
              "the one that does not reap: N completions wait in its ring, nothing more is taken, nothing lost");
        bool order = true;
        uint64_t next = 0;
        for (int round = 0; round < 8; round++) {
            for (Cpl x; slow.cpl.pop(x); next++) order = order && x.tag == next && x.status == 0;
            serve(t, ex, w, ni, 20 + round, st);
        }
        check(order && next == sent && st[0].lost == 0, "once it reaps, every request it sent completes, in order");
    }

    puts("serve_live: a tenant that dies");
    {
        std::vector<std::unique_ptr<XRings>> own;
        std::vector<XRings*> rings;
        std::vector<int> socks, peers;
        for (int i = 0; i < 2; i++) {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) throw std::runtime_error("socketpair");
            own.emplace_back(new XRings()), rings.push_back(own.back().get()), socks.push_back(sv[0]), peers.push_back(sv[1]);
        }
        for (unsigned i = 0; i < 6; i++) rings[0]->req.push({i, 0, 0, a, 4096, 0x02});
        std::istringstream one_deep("depth 1\nclass read 65536 80000 0.06\n");
        Wfq w(parse_config(one_deep), {1, 1});
        std::vector<TenantStats> st(2);
        Stuck stuck;
        const double live_ns = 20e6;
        double closed = 0, found = 0;
        serve_live(rings, socks, ex, w, stuck, st, live_ns, 0, [&](double now) {
            if (!closed && w.queued(0)) close(peers[0]), closed = now;  // tenant 0 dies with commands queued
            if (closed && !rings[0]) found = now;
            return !found && (!closed || now - closed < 1e9);
        });
        check(found && found - closed <= live_ns + 50e6 && w.queued(0) == 0 && rings[1],
              "a dead tenant is found within the liveness interval, its queued commands dropped, the other kept");
        close(peers[1]), close(socks[1]);
    }

    puts("fast clock, wraparound & stager scatter");
    {
        using namespace xmem::arbiter::arch;
        const auto& clk = FastClock::instance();
        uint64_t prev = clk.ticks();
        bool mono = true;
        for (int i = 0; i < 10000; ++i) {
            const uint64_t cur = clk.ticks();
            if (cur < prev) mono = false;
            prev = cur;
        }
        const uint64_t t0 = clk.ticks();
        const auto s0 = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - s0).count() < 10) {}
        const double dt_ns = clk.ticks_to_ns_delta(clk.ticks() - t0);
        check(mono && dt_ns >= 5e6 && dt_ns <= 200e6, "FastClock ticks are monotonic and calibrated near 10 ms");

        Cmd wrap_cmd{};
        check(!ex.command(0, {1, 0, UINT64_MAX - 4095ull, a, 8192, 0x02}, wrap_cmd),
              "Extents::command rejects uint64 offset + bytes wraparound");
        check(!ex.command(0, {1, UINT64_MAX, 0, a, 4096, 0x02}, wrap_cmd),
              "Extents::command rejects uint64 lba + n wraparound");

        auto test_stager_k = [&](uint32_t K, const char* label) {
            constexpr unsigned N = 128;
            Extents mx(4096, 65536);
            std::vector<std::unique_ptr<TenantRings<N>>> own(K);
            std::vector<TenantRings<N>*> tv(K);
            std::vector<uint32_t> ext(K);
            for (uint32_t t = 0; t < K; ++t) {
                own[t] = std::make_unique<TenantRings<N>>();
                tv[t] = own[t].get();
                ext[t] = mx.add({t, GPU_PAGE, {0x100000ull * (t + 1)}});
                mx.drive(t, {t * 1024ull, 1024});
            }
            std::istringstream cfg_in("depth 128\nclass read 65536 50000 0.05\n");
            Wfq qw(parse_config(cfg_in), std::vector<double>(K, 1.0));
            NullIssuer ni;
            std::vector<TenantStats> st(K);
            const unsigned per_t = (K <= 16) ? 6 : 2;
            for (uint32_t rnd = 0; rnd < per_t; ++rnd)
                for (uint32_t t = 0; t < K; ++t)
                    tv[t]->req.push(Req{uint64_t(t) * 1000 + rnd, 0, 0, ext[t], 4096, 0x02});
            for (int poll = 0; poll < 8; ++poll) serve(tv, mx, qw, ni, double(poll) * 1e4, st);
            bool ok = true;
            for (uint32_t t = 0; t < K; ++t) {
                if (st[t].completed != per_t || st[t].lost != 0) ok = false;
                for (uint32_t rnd = 0; rnd < per_t; ++rnd) {
                    Cpl cp{};
                    if (!tv[t]->cpl.pop(cp) || cp.tag != uint64_t(t) * 1000 + rnd || cp.status != 0) ok = false;
                }
                Cpl extra{};
                if (tv[t]->cpl.pop(extra)) ok = false;
            }
            check(ok, label);
        };
        test_stager_k(1, "CplStager K=1 single-tenant fast path preserves all completions in order");
        test_stager_k(16, "CplStager K=16 O(n + popcnt) scatter preserves all completions in order");
        test_stager_k(70, "CplStager K=70 overflow_tid fallback preserves all completions in order");
    }
    puts("bind_to_drive");
    {
        bool ok = true;
        for (uint64_t stripe : {64ull, 512ull})
            for (size_t n : {size_t{2}, size_t{3}, size_t{5}})
                for (uint64_t base : {0ull, 1000000ull, 77ull * 64 + 13})  // aligned and not
                    for (uint64_t span : {uint64_t{2 * n * stripe + stripe + 5}, uint64_t{(1ull << 20) + 3}})
                        for (size_t d = 0; d < n; ++d)
                            for (uint64_t lba = 0; lba < span; lba += 1 + span / 997) {
                                const uint64_t b = bind_to_drive(lba, base, span, stripe, n, d);
                                const uint64_t g = base + b;
                                ok = ok && b < span && g / stripe * stripe >= base && (g / stripe + 1) * stripe <= base + span &&
                                     stripe_global_to_local(g, stripe, n).drive == d && g % stripe == (base + lba) % stripe;
                            }
        check(ok, "every block lands on its drive, in a whole stripe of the span, offset in the stripe kept");
        check(bind_to_drive(123, 0, 1 << 20, 64, 1, 0) == 123, "one drive: unchanged");
        bool threw = false;
        try {
            bind_to_drive(0, 0, 3 * 64, 64, 2, 0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "a span under 2 x drives stripes is refused");
    }
    puts("drive queues");
    {
        Config c;
        c.depth = 2;
        c.classes = {{0x02, 131072, 1000, 0}};
        DriveQueues dq(c, {1.0, 1.0}, 2, 64);
        const auto cmd = [](uint32_t t, uint64_t lba, uint64_t tag) { return Cmd{t, 0x02, lba, 4096, t, 0, tag}; };
        bool ok = true;
        for (uint64_t i = 0; i < 4; ++i) ok = ok && dq.enqueue(cmd(0, i, i));  // drive 0 (stripe 0)
        ok = ok && dq.enqueue(cmd(1, 64, 10)) && dq.enqueue(cmd(1, 65, 11));    // drive 1 (stripe 1)
        std::vector<Cmd> out;
        for (Cmd x; dq.pick(0, x);) out.push_back(x);
        unsigned d0 = 0, d1 = 0;
        for (const Cmd& x : out) (x.lba < 64 ? d0 : d1)++;
        check(ok && out.size() == 4 && d0 == 2 && d1 == 2, "each drive fills its own depth; drive 0's backlog leaves drive 1 its slots");
        check(dq.queued(0) == 2 && dq.inflight(0) == 2 && dq.inflight(1) == 2, "queued and in flight summed over drives");
        dq.done(0, out[0].lba < 64 ? out[0] : out[2], 0);
        Cmd x;
        check(dq.pick(0, x) && x.lba < 64 && !dq.pick(0, x), "a completion frees a slot on its own drive only");
    }
    puts("drive queues behind serve_ordered, drive-local LBAs, completions out of order");
    {
        // As MultiDriveCpuP2P: a command comes back with its drive-local LBA. Completions are returned last drive
        // first, newest first, so the commit ring must reorder across drives.
        struct LocalLba : Issuer {
            std::vector<Cmd> held[2];
            bool submit(const Cmd& c, double) override
            {
                const StripeAddr p = stripe_global_to_local(c.lba, 64, 2);
                Cmd d = c;
                d.lba = p.lba;
                held[p.drive].push_back(d);
                return true;
            }
            unsigned reap(Done* out, unsigned max, double) override
            {
                unsigned n = 0;
                for (int k = 1; k >= 0; --k)
                    for (; n < max && !held[k].empty(); held[k].pop_back()) out[n++] = Done{held[k].back(), 0, 0};
                return n;
            }
            unsigned errors() const override { return 0; }
        };
        constexpr unsigned N = 128;
        Extents mx(4096, 65536);
        auto ring = std::make_unique<TenantRings<N>>();
        std::vector<TenantRings<N>*> tv{ring.get()};
        const uint32_t e = mx.add({0, GPU_PAGE, {0x100000ull}});
        mx.drive(0, {0, 1 << 20});
        std::istringstream cfg_in("depth 2\nclass read 65536 50000 0.05\n");
        DriveQueues dq(parse_config(cfg_in), {1.0}, 2, 64);
        LocalLba is;
        std::vector<TenantStats> st(1);
        std::vector<CommitRing<N>> cr(1);
        bool order = true;
        uint64_t next = 0;
        for (int round = 0; round < 3; ++round) {  // later rounds reuse ring indices and queue slots
            for (uint64_t i = 0; i < 12; ++i, ++next)  // alternate drives: drive 0 then drive 1 (stripes 0 and 1)
                ring->req.push(Req{next, (next % 2) * 64 + next % 64, (i % 16) * 4096, e, 4096, 0x02});
            for (int poll = 0; poll < 40; ++poll) serve_ordered(tv, mx, dq, is, poll * 1e4, st, cr);
            for (uint64_t want = next - 12; want < next; ++want) {
                Cpl c{};
                order = order && ring->cpl.pop(c) && c.tag == want && c.status == 0;
            }
        }
        check(order && st[0].completed == 36 && st[0].lost == 0 && st[0].rejected == 0,
              "every completion committed in submission order across drives, three rounds");
        check(dq.inflight(0) == 0 && dq.queued(0) == 0, "each drive's slots released on its own queue");
    }
    printf("%s (%d failed)\n", fails ? "FAILED" : "ok", fails);
    return fails != 0;
}

int main() { return xmem::guarded("test_extent", run); }
