// Unit, conformance, multi-drive data-integrity, and overhead tests for ArbClient and ArbPath (host-only, no CUDA/SSD).
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cli.h"
#include "client.h"
#include "issuer.h"

namespace {

using namespace xmem::arbiter;

constexpr uint32_t TEST_LBA = 4096;
constexpr uint32_t TEST_MAX_XFER = 65536;

Config make_cfg(bool allow_write = true, uint32_t max_bytes = TEST_MAX_XFER)
{
    Config cfg;
    cfg.depth = 64;
    cfg.classes.push_back({0x02, max_bytes, 100.0, 0.01});
    if (allow_write) cfg.classes.push_back({0x01, max_bytes, 200.0, 0.02});
    return cfg;
}

class MemIssuer : public Issuer {
public:
    MemIssuer(std::vector<uint8_t>& ssd, std::vector<uint8_t>& vram, const Extents& ex)
        : ssd_(ssd), vram_(vram), ex_(ex)
    {}

    bool submit(const Cmd& c, double) override
    {
        uint64_t addrs[32]{};
        const unsigned n = ex_.pieces(c, addrs, 32);
        const uint64_t lba_byte0 = c.lba * TEST_LBA;
        for (unsigned i = 0; i < n; ++i) {
            const uint64_t v_off = addrs[i];
            const uint64_t s_off = lba_byte0 + uint64_t(i) * TEST_LBA;
            if (v_off + TEST_LBA > vram_.size() || s_off + TEST_LBA > ssd_.size()) {
                done_.push_back(Done{c, 100.0, 0x0002});
                return true;
            }
            if (c.op == 0x02) std::memcpy(vram_.data() + v_off, ssd_.data() + s_off, TEST_LBA);
            else std::memcpy(ssd_.data() + s_off, vram_.data() + v_off, TEST_LBA);
        }
        done_.push_back(Done{c, 100.0, 0});
        return true;
    }

    unsigned reap(Done* out, unsigned max, double) override
    {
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
    std::vector<uint8_t>& ssd_;
    std::vector<uint8_t>& vram_;
    const Extents& ex_;
    std::vector<Done> done_;
    size_t head_ = 0;
};

struct TestDriveEnv {
    std::unique_ptr<XRings> rings;
    Extents ex;
    std::vector<uint8_t> ssd;
    std::vector<uint8_t> vram;
    std::unique_ptr<MemIssuer> issuer;
    Wfq wfq;
    uint32_t extent_id = 0;
    uint64_t lba_base = 0;
    std::atomic<bool> stop{false};
    std::thread srv;

    TestDriveEnv(size_t ssd_bytes, size_t vram_bytes, uint64_t lba_base_in, uint64_t drive_lbas, bool allow_write = true)
        : rings(std::make_unique<XRings>()),
          ex(TEST_LBA, TEST_MAX_XFER, Memory::host),
          ssd(ssd_bytes, 0),
          vram(vram_bytes, 0),
          wfq(make_cfg(allow_write), std::vector<double>{1.0}),
          lba_base(lba_base_in)
    {
        std::vector<uint64_t> bus(vram_bytes / NVME_PAGE);
        for (size_t i = 0; i < bus.size(); ++i) bus[i] = uint64_t(i) * NVME_PAGE;
        extent_id = ex.add(Extent{0, vram_bytes, std::move(bus)});
        ex.drive(0, DriveExtent{0, drive_lbas});
        issuer = std::make_unique<MemIssuer>(ssd, vram, ex);
        srv = std::thread([this] {
            std::vector<XRings*> rs{rings.get()};
            std::vector<TenantStats> st(1);
            while (!stop.load(std::memory_order_acquire)) {
                if (!serve(rs, ex, wfq, *issuer, cli::now_ns(), st)) arch::cpu_relax();
            }
        });
    }

    DriveBinding binding(uint32_t stripe_bytes = 4096)
    {
        return DriveBinding{rings.get(), -1, extent_id, lba_base, TEST_LBA, TEST_MAX_XFER, stripe_bytes};
    }

    ~TestDriveEnv()
    {
        stop.store(true, std::memory_order_release);
        if (srv.joinable()) srv.join();
    }
};

uint8_t pattern_byte(uint64_t off, uint64_t seed)
{
    return uint8_t(((off * 1315423911ULL) ^ (off >> 7) ^ (seed * 2654435761ULL)) & 0xffu);
}

void test_blocking_read_write()
{
    TestDriveEnv env(4 << 20, 1 << 20, 32, 1024);
    ArbClient cli(env.binding());

    // 256 KiB exceeds 64 KiB max_transfer, forcing 4 split chunks per direction.
    const uint64_t sz = 256 << 10;
    const uint64_t file_off = 128 << 10;
    const uint64_t wr_dev = 64 << 10;
    const uint64_t rd_dev = 512 << 10;
    for (uint64_t i = 0; i < sz; ++i) env.vram[wr_dev + i] = pattern_byte(file_off + i, 1);

    cli.write(wr_dev, file_off, sz);
    cli.read(rd_dev, file_off, sz);
    for (uint64_t i = 0; i < sz; ++i) {
        if (env.vram[rd_dev + i] != env.vram[wr_dev + i]) {
            std::fprintf(stderr, "FAIL blocking write/read mismatch at byte %llu\n", (unsigned long long)i);
            std::abort();
        }
    }
    cli.read(0, 0, 0);  // zero-byte no-op
    std::printf("  PASS blocking ArbClient::read/write multi-chunk roundtrip (256 KiB over 64 KiB max_transfer)\n");
}

void test_batch_and_striped_4_drives()
{
    // Test 2a: single drive, n = 5000 > XRING (4096), async submit_batch + poll + wait_all + io_batch.
    {
        TestDriveEnv env(32 << 20, 32 << 20, 0, 8192);
        ArbClient cli(env.binding());
        constexpr uint32_t N = 5000;
        std::vector<IoOp> wops(N), rops(N);
        for (uint32_t i = 0; i < N; ++i) {
            const uint64_t foff = uint64_t(i) * TEST_LBA;
            const uint64_t doff = uint64_t(i) * TEST_LBA;
            for (uint32_t b = 0; b < TEST_LBA; ++b) env.vram[doff + b] = pattern_byte(foff + b, 7);
            wops[i] = IoOp::write(doff, foff, TEST_LBA);
            rops[i] = IoOp::read(doff, foff, TEST_LBA);
        }
        cli.io_batch(wops.data(), N);
        std::fill(env.vram.begin(), env.vram.begin() + size_t(N) * TEST_LBA, 0);

        uint32_t submitted = 0;
        uint32_t reaped = 0;
        Cpl cpls[64];
        while (submitted < N) {
            submitted += cli.submit_batch(rops.data() + submitted, N - submitted);
            const uint32_t g = cli.poll(cpls, 64);
            for (uint32_t k = 0; k < g; ++k) {
                if (cpls[k].status) std::abort();
                ++reaped;
            }
        }
        if (cli.wait_all() != 0) std::abort();
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t b = 0; b < TEST_LBA; ++b) {
                if (env.vram[uint64_t(i) * TEST_LBA + b] != pattern_byte(uint64_t(i) * TEST_LBA + b, 7)) {
                    std::fprintf(stderr, "FAIL single-drive io_batch/submit_batch mismatch at page %u\n", i);
                    std::abort();
                }
            }
        }
        (void)reaped;
    }

    // Test 2b: 4 striped drives (replicated logical offset indexing), n = 5000 > XRING.
    {
        constexpr size_t ND = 4;
        std::vector<uint8_t> shared_vram(32 << 20, 0);
        std::vector<std::unique_ptr<XRings>> rings(ND);
        std::vector<Extents> exs;
        std::vector<std::vector<uint8_t>> ssds(ND, std::vector<uint8_t>(32 << 20, 0));
        std::vector<std::unique_ptr<MemIssuer>> issuers(ND);
        std::vector<Wfq> wfqs;
        std::vector<std::thread> srvs(ND);
        std::atomic<bool> stop{false};

        exs.reserve(ND);
        wfqs.reserve(ND);
        std::vector<uint64_t> bus(shared_vram.size() / NVME_PAGE);
        for (size_t i = 0; i < bus.size(); ++i) bus[i] = uint64_t(i) * NVME_PAGE;

        std::vector<DriveBinding> bindings;
        for (size_t d = 0; d < ND; ++d) {
            rings[d] = std::make_unique<XRings>();
            exs.emplace_back(TEST_LBA, TEST_MAX_XFER, Memory::host);
            const uint32_t eid = exs[d].add(Extent{0, shared_vram.size(), bus});
            exs[d].drive(0, DriveExtent{0, 8192});
            issuers[d] = std::make_unique<MemIssuer>(ssds[d], shared_vram, exs[d]);
            wfqs.emplace_back(make_cfg(true), std::vector<double>{1.0});
            bindings.push_back(DriveBinding{rings[d].get(), -1, eid, 0, TEST_LBA, TEST_MAX_XFER, 4096});
            srvs[d] = std::thread([&, d] {
                std::vector<XRings*> rs{rings[d].get()};
                std::vector<TenantStats> st(1);
                while (!stop.load(std::memory_order_acquire)) {
                    if (!serve(rs, exs[d], wfqs[d], *issuers[d], cli::now_ns(), st)) arch::cpu_relax();
                }
            });
        }

        ArbClient cli(bindings);
        constexpr uint32_t N = 5000;
        std::vector<IoOp> wops(N), rops(N);
        for (uint32_t i = 0; i < N; ++i) {
            const uint64_t foff = uint64_t(i) * TEST_LBA;
            const uint64_t doff = uint64_t(i) * TEST_LBA;
            for (uint32_t b = 0; b < TEST_LBA; ++b) shared_vram[doff + b] = pattern_byte(foff + b, 19);
            wops[i] = IoOp::write(doff, foff, TEST_LBA);
            rops[i] = IoOp::read(doff, foff, TEST_LBA);
        }
        cli.io_batch(wops.data(), N);
        // Verify data actually landed on drive (page % ND) only, not on the other drives.
        for (uint32_t i = 0; i < 64; ++i) {
            const size_t owner = i % ND;
            for (size_t d = 0; d < ND; ++d) {
                const uint8_t b0 = ssds[d][uint64_t(i) * TEST_LBA];
                const uint8_t exp = pattern_byte(uint64_t(i) * TEST_LBA, 19);
                if (d == owner && b0 != exp) std::abort();
                if (d != owner && exp != 0 && b0 == exp) {
                    // Check second byte too to avoid 1/256 accidental zero coincidence
                    if (ssds[d][uint64_t(i) * TEST_LBA + 1] == pattern_byte(uint64_t(i) * TEST_LBA + 1, 19)) std::abort();
                }
            }
        }
        std::fill(shared_vram.begin(), shared_vram.begin() + size_t(N) * TEST_LBA, 0);
        cli.io_batch(rops.data(), N);
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t b = 0; b < TEST_LBA; ++b) {
                if (shared_vram[uint64_t(i) * TEST_LBA + b] != pattern_byte(uint64_t(i) * TEST_LBA + b, 19)) std::abort();
            }
        }
        stop.store(true, std::memory_order_release);
        for (auto& t : srvs) t.join();
    }
    std::printf("  PASS ArbClient submit_batch/poll/io_batch n=5000 (>XRING) on 1 and 4 striped drives\n");
}

void test_error_propagation()
{
    // Read-only WFQ rejects writes with REJECTED status while keeping inflight == 0 after wait_all.
    TestDriveEnv env(1 << 20, 1 << 20, 0, 128, /*allow_write=*/false);
    ArbClient cli(env.binding());

    // 1. Misaligned client op throws before pushing
    bool threw = false;
    try {
        const IoOp bad = IoOp::read(0, 128, TEST_LBA);
        cli.submit_batch(&bad, 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw || cli.inflight() != 0) std::abort();

    // 2. Write against read-only config gets REJECTED from server
    const IoOp wr = IoOp::write(0, 0, TEST_LBA);
    if (cli.submit_batch(&wr, 1) != 1) std::abort();
    if (cli.wait_all() != 1 || cli.inflight() != 0) std::abort();

    // 3. Out-of-range LBA throws in wait_all_or_throw and still keeps inflight == 0
    threw = false;
    try {
        cli.read(0, 200ULL * TEST_LBA, TEST_LBA);  // past drive_lbas=128
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw || cli.inflight() != 0) std::abort();
    std::printf("  PASS client validation & server rejection propagate cleanly without leaking inflight\n");
}

void test_arb_path_conformance()
{
    constexpr size_t ND = 4;
    std::vector<uint8_t> vram(8 << 20, 0);
    std::vector<std::unique_ptr<XRings>> rings(ND);
    std::vector<Extents> exs;
    std::vector<std::vector<uint8_t>> ssds(ND, std::vector<uint8_t>(8 << 20, 0));
    std::vector<std::unique_ptr<MemIssuer>> issuers(ND);
    std::vector<Wfq> wfqs;
    std::vector<std::thread> srvs(ND);
    std::atomic<bool> stop{false};

    exs.reserve(ND);
    wfqs.reserve(ND);
    std::vector<uint64_t> bus(vram.size() / NVME_PAGE);
    for (size_t i = 0; i < bus.size(); ++i) bus[i] = uint64_t(i) * NVME_PAGE;

    std::vector<DriveBinding> bindings;
    for (size_t d = 0; d < ND; ++d) {
        rings[d] = std::make_unique<XRings>();
        exs.emplace_back(TEST_LBA, TEST_MAX_XFER, Memory::host);
        const uint32_t eid = exs[d].add(Extent{0, vram.size(), bus});
        exs[d].drive(0, DriveExtent{0, 2048});
        issuers[d] = std::make_unique<MemIssuer>(ssds[d], vram, exs[d]);
        wfqs.emplace_back(make_cfg(true), std::vector<double>{1.0});
        bindings.push_back(DriveBinding{rings[d].get(), -1, eid, 0, TEST_LBA, TEST_MAX_XFER, 4096});
        srvs[d] = std::thread([&, d] {
            std::vector<XRings*> rs{rings[d].get()};
            std::vector<TenantStats> st(1);
            while (!stop.load(std::memory_order_acquire)) {
                if (!serve(rs, exs[d], wfqs[d], *issuers[d], cli::now_ns(), st)) arch::cpu_relax();
            }
        });
    }

    xmem::caps caps;
    caps.page_bytes = TEST_LBA;
    caps.pages = 1024;
    caps.slots = 1024;
    caps.batch = 512;
    caps.dest = xmem::dest::host;
    caps.uses = {{"ssd:emu0", 1.0}};

    {
        ArbPath p(bindings, vram.data(), caps);
        if (p.slots() != vram.data() || p.wait() != 0) std::abort();

        // Check Rule 2 validations before I/O
        std::vector<xmem::move> bad_n(caps.batch + 1, xmem::move{0, 0});
        bool threw = false;
        try { p.read(bad_n.data(), bad_n.size()); } catch (const std::out_of_range&) { threw = true; }
        if (!threw) std::abort();

        xmem::move dup_slot[2] = {{0, 3}, {1, 3}};
        threw = false;
        try { p.read(dup_slot, 2); } catch (const std::invalid_argument&) { threw = true; }
        if (!threw) std::abort();

        xmem::move dup_page[2] = {{5, 0}, {5, 1}};
        threw = false;
        try { p.write(dup_page, 2); } catch (const std::invalid_argument&) { threw = true; }
        if (!threw) std::abort();

        // Check Rule 4 empty round clock bounds
        const double e0 = xmem::steady_seconds();
        p.read(nullptr, 0);
        if (p.wait() != 0) std::abort();
        const double e1 = xmem::steady_seconds();
        if (p.done() < e0 - 1e-6 || p.done() > e1 + 1e-6) std::abort();

        // 512-page write -> double-round rejection -> 512-page read -> verify bytes + clock monotonicity
        std::vector<xmem::move> moves(512);
        for (uint32_t i = 0; i < 512; ++i) {
            moves[i] = xmem::move{uint64_t(i), i};
            for (uint32_t b = 0; b < TEST_LBA; ++b)
                vram[uint64_t(i) * TEST_LBA + b] = pattern_byte(uint64_t(i) * TEST_LBA + b, 31);
        }
        const double w0 = xmem::steady_seconds();
        p.write(moves.data(), moves.size());
        threw = false;
        try { p.read(moves.data(), 1); } catch (const std::logic_error&) { threw = true; }
        if (!threw) std::abort();
        if (p.wait() != 0) std::abort();
        const double w_done = p.done();
        if (w_done < w0 - 1e-6 || w_done > xmem::steady_seconds() + 1e-6) std::abort();

        std::fill(vram.begin(), vram.begin() + 512ULL * TEST_LBA, 0);
        p.read(moves.data(), moves.size());
        if (p.wait() != 0) std::abort();
        if (p.done() < w_done) std::abort();
        for (uint32_t i = 0; i < 512; ++i) {
            for (uint32_t b = 0; b < TEST_LBA; ++b) {
                if (vram[uint64_t(i) * TEST_LBA + b] != pattern_byte(uint64_t(i) * TEST_LBA + b, 31)) std::abort();
            }
        }

        // Rule 6 destructor joins active round safely
        p.read(moves.data(), 64);
    }

    stop.store(true, std::memory_order_release);
    for (auto& t : srvs) t.join();
    std::printf("  PASS ArbPath xmem::path + writable 8-rule conformance on 4 striped drives\n");
}

void bench_overhead()
{
    auto rings = std::make_unique<XRings>();
    Extents ex(TEST_LBA, TEST_MAX_XFER, Memory::host);
    std::vector<uint64_t> bus(64, 0);
    for (size_t i = 0; i < bus.size(); ++i) bus[i] = uint64_t(i) * NVME_PAGE;
    const uint32_t eid = ex.add(Extent{0, 64 * NVME_PAGE, std::move(bus)});
    ex.drive(0, DriveExtent{0, 1024});
    Wfq wfq(make_cfg(false), std::vector<double>{1.0});
    NullIssuer nul;
    std::atomic<bool> stop{false};
    std::thread srv([&] {
        std::vector<XRings*> rs{rings.get()};
        std::vector<TenantStats> st(1);
        while (!stop.load(std::memory_order_acquire)) {
            if (!serve(rs, ex, wfq, nul, cli::now_ns(), st)) arch::cpu_relax();
        }
    });

    constexpr uint32_t OPS = 200000;
    constexpr uint32_t BATCH = 32;

    auto bench_raw = [&] {
        Req reqs[BATCH]{};
        Cpl cpls[BATCH]{};
        for (uint32_t i = 0; i < BATCH; ++i) reqs[i] = Req{i + 1, 0, 0, eid, TEST_LBA, 0x02};
        // Warmup
        for (uint32_t done = 0; done < 4096;) {
            done += rings->req.push_batch(reqs, BATCH);
            rings->cpl.pop_batch(cpls, BATCH);
        }
        while (rings->req.tail.load(std::memory_order_relaxed) != rings->cpl.head.load(std::memory_order_relaxed))
            rings->cpl.pop_batch(cpls, BATCH);

        const double t0 = cli::now_ns();
        uint32_t sub = 0, got = 0;
        while (got < OPS) {
            if (sub < OPS && (sub - got) <= XRING - BATCH)
                sub += rings->req.push_batch(reqs, std::min(BATCH, OPS - sub));
            got += rings->cpl.pop_batch(cpls, BATCH);
        }
        return (cli::now_ns() - t0) / OPS;
    };

    const DriveBinding bind{rings.get(), -1, eid, 0, TEST_LBA, TEST_MAX_XFER, TEST_LBA};
    ArbClient acli(bind);
    auto bench_client = [&] {
        std::vector<IoOp> ops(BATCH);
        Cpl cpls[BATCH]{};
        for (uint32_t i = 0; i < BATCH; ++i) ops[i] = IoOp::read(0, 0, TEST_LBA);
        for (uint32_t i = 0; i < 4096 / BATCH; ++i) {
            acli.submit_batch(ops.data(), BATCH);
            while (acli.poll(cpls, BATCH) > 0) {}
        }
        if (acli.wait_all() != 0) std::abort();

        const double t0 = cli::now_ns();
        uint32_t sub = 0, got = 0;
        while (got < OPS) {
            if (sub < OPS && acli.inflight() <= XRING - BATCH)
                sub += acli.submit_batch(ops.data(), std::min(BATCH, OPS - sub));
            got += acli.poll(cpls, BATCH);
        }
        if (acli.wait_all() != 0) std::abort();
        return (cli::now_ns() - t0) / OPS;
    };

    uint8_t dummy_slot = 0;
    xmem::caps caps{TEST_LBA, 1024, 64, BATCH, xmem::dest::host, {{"ssd:null", 1.0}}};
    ArbPath apath({bind}, &dummy_slot, caps);
    auto bench_path = [&] {
        std::vector<xmem::move> ms(BATCH);
        for (uint32_t i = 0; i < BATCH; ++i) ms[i] = xmem::move{i, i};
        for (uint32_t i = 0; i < 64; ++i) { apath.read(ms.data(), BATCH); apath.wait(); }
        const double t0 = cli::now_ns();
        for (uint32_t done = 0; done < OPS; done += BATCH) {
            apath.read(ms.data(), BATCH);
            if (apath.wait() != 0) std::abort();
        }
        return (cli::now_ns() - t0) / OPS;
    };

    const double raw_ns = bench_raw();
    const double cli_ns = bench_client();
    const double path_ns = bench_path();
    stop.store(true, std::memory_order_release);
    srv.join();
    std::printf("  overhead (200k ops, batch 32, NullIssuer): raw_ring=%.2f ns/op, ArbClient=%.2f ns/op (%.2fx), ArbPath=%.2f ns/op (%.2fx)\n",
                raw_ns, cli_ns, cli_ns / raw_ns, path_ns, path_ns / raw_ns);
}

}  // namespace

int main()
{
    std::printf("test_client\n");
    test_blocking_read_write();
    test_batch_and_striped_4_drives();
    test_error_propagation();
    test_arb_path_conformance();
    bench_overhead();
    std::printf("test_client: PASS\n");
    return 0;
}
