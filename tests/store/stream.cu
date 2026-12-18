// xmem::stream<T> and its readers (copy_reader, path_reader over emu_path, and ssd_reader when XMEM_PART and
// XMEM_STREAM_QUEUES >= 1 are configured): home reservation before L2/L1, group-major views, move semantics,
// reader_runner integration with plan_policy / fastest_of, stream-only stores, and VRAM return after store destruction.
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <vector>

#include "../check.h"
#include "xmem/main.h"
#include "xmem/paths/emu.h"
#include "xmem/split/cache_load.h"
#include "xmem/split/model.h"
#include "xmem/store.h"
#include "xmem/stream.h"
#include "xmem/stream/copy_reader.h"
#include "xmem/stream/path_reader.h"
#include "xmem/stream/ssd_reader.h"

__host__ __device__ inline uint32_t stream_word(uint64_t g, uint64_t u, uint64_t e)
{
    return static_cast<uint32_t>((g * 1315423911ull) ^ (u * 2654435761ull) ^ (e + 17));
}

__global__ void sum_home_k(const uint32_t* base, uint64_t unit_elems, long lo, long hi, unsigned long long* out)
{
    unsigned long long s = 0;
    const uint64_t a = static_cast<uint64_t>(lo) * unit_elems;
    const uint64_t b = static_cast<uint64_t>(hi) * unit_elems;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i + a < b;
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        s += base[a + i];
    atomicAdd(out, s);
}

__global__ void sum_slice_k(const uint32_t* ptr, uint64_t n_elems, unsigned long long* out)
{
    unsigned long long s = 0;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < n_elems;
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        s += ptr[i];
    atomicAdd(out, s);
}

__global__ void verify_units_k(const uint32_t* ptr, uint64_t g, uint64_t u_lo, uint64_t n_units, uint64_t unit_elems,
                               unsigned long long* wrong)
{
    const uint64_t total = n_units * unit_elems;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t u = u_lo + i / unit_elems;
        const uint64_t e = i % unit_elems;
        if (ptr[i] != stream_word(g, u, e))
            atomicAdd(wrong, 1ull);
    }
}

__global__ void read_cached_k(xmem::array<const uint32_t> a, unsigned long long* out)
{
    unsigned long long s = 0;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < a.size();
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        s += a[i];
    atomicAdd(out, s);
}

template <class F> static bool throws_any(F&& f)
{
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static uint64_t cpu_sum_range(const uint32_t* base, uint64_t unit_elems, long lo, long hi)
{
    uint64_t s = 0;
    for (uint64_t i = static_cast<uint64_t>(lo) * unit_elems; i < static_cast<uint64_t>(hi) * unit_elems; i++)
        s += base[i];
    return s;
}

static int run()
{
    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    size_t free0 = 0, free1 = 0, total = 0;
    CK(cudaMemGetInfo(&free0, &total) == cudaSuccess);

    unsigned long long* sums = nullptr;
    unsigned long long* wrong = nullptr;
    CK(cudaMallocHost(&sums, 4 * sizeof(unsigned long long)) == cudaSuccess);
    CK(cudaMallocHost(&wrong, sizeof(unsigned long long)) == cudaSuccess);
    *wrong = 0;

    // 1. Views, invalid API checks, move semantics, copy_reader, path_reader, and multi-reader runner.
    {
        const xmem::options opts = xmem::options::from_env();
        xmem::options test_opts = opts;
        test_opts.drives.parts.clear();  // host+VRAM+emu tests run deterministically everywhere
        test_opts.emu = false;

        xmem::store st(test_opts);
        auto cbuf = st.allocate<uint32_t>(4096);
        constexpr uint64_t G = 4, V = 8, H = 24, S = 16, U = V + H + S, E = 256;
        auto pre_moved = st.allocate_stream<uint32_t>(1, 4, 32, {2, 2, 0});
        auto moved_dst = std::move(pre_moved);
        CK(!pre_moved.valid() && moved_dst.valid());
        CK(throws_any([&] { (void) pre_moved.groups(); }));
        CK(throws_any([&] { (void) moved_dst.vram(0); }));  // before open()
        CK(throws_any([&] { (void) st.allocate_stream<uint32_t>(0, 4, 32, {4, 0, 0}); }));
        CK(throws_any([&] { (void) st.allocate_stream<uint32_t>(1, 4, 32, {2, 2, 1}); }));  // sum != units

        auto s = st.allocate_stream<uint32_t>(G, U, E, {V, H, S});
        CK(!s.opened());
        st.open();
        CK(s.opened() && st.l1() > 0);
        CK(throws_any([&] { (void) st.allocate_stream<uint32_t>(1, 4, 32, {4, 0, 0}); }));  // after open()
        CK(throws_any([&] { (void) s.vram(G); }));                                           // group out of range

        // Fill VRAM, host, and emu path backing store.
        std::unique_ptr<xmem::path> emu = xmem::open_path("emu", {{"pages", "128"}, {"page", "4096"}, {"slots", "32"}, {"batch", "16"}, {"lat_ns", "20000"}});
        xmem::path_reader<uint32_t> pr(
            s, *emu, st.stream().get(), 16,
            [&](uint64_t, const uint32_t* ptr, uint64_t cnt, cudaStream_t cs) {
                sum_slice_k<<<1, 128, 0, cs>>>(ptr, cnt * E, &sums[2]);
            });
        for (uint64_t g = 0; g < G; g++) {
            std::vector<uint32_t> hv(V * E);
            for (uint64_t u = 0; u < V; u++)
                for (uint64_t e = 0; e < E; e++)
                    hv[u * E + e] = stream_word(g, u, e);
            CK(cudaMemcpy(s.vram(g).data(), hv.data(), hv.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);

            auto hs = s.host(g);
            for (uint64_t u = 0; u < H; u++)
                for (uint64_t e = 0; e < E; e++)
                    hs[u * E + e] = stream_word(g, V + u, e);

            std::vector<uint32_t> hssd(S * E);
            for (uint64_t u = 0; u < S; u++)
                for (uint64_t e = 0; e < E; e++)
                    hssd[u * E + e] = stream_word(g, V + H + u, e);
            pr.stage(g, hssd.data(), 0, S);
        }

        // Move after open preserves views.
        auto s2 = std::move(s);
        CK(!s.valid() && s2.opened() && s2.host(0).size() == H * E);

        // Verify copy_reader (cache-miss start, mismatched prefetch, and prefetch hit) for group 2.
        const uint64_t target_g = 2;
        uint64_t exp_host_sub = 0;
        for (uint64_t u = 0; u < H; u++)
            for (uint64_t e = 0; e < E; e++)
                exp_host_sub += stream_word(target_g, V + u, e);
        uint64_t exp_ssd = 0;
        for (uint64_t u = 0; u < S; u++)
            for (uint64_t e = 0; e < E; e++)
                exp_ssd += stream_word(target_g, V + H + u, e);

        xmem::copy_reader<uint32_t> cr(
            s2, st.stream().get(), 2, H,
            [&](uint64_t, const uint32_t* ptr, uint64_t cnt, cudaStream_t cs) {
                sum_slice_k<<<1, 128, 0, cs>>>(ptr, cnt * E, &sums[0]);
            });
        cr.set_groups(target_g, target_g + 1);
        sums[0] = 0;
        cr.start(0, static_cast<long>(H), true);  // direct cache-miss start
        st.stream().sync();
        CK(cr.finished() && std::isfinite(cr.took()) && sums[0] == exp_host_sub);

        cr.prefetch(0, 1, 0, 8);  // mismatched group/range before start
        sums[0] = 0;
        cr.start(0, static_cast<long>(H), true);
        st.stream().sync();
        CK(sums[0] == exp_host_sub);

        cr.prefetch(target_g, target_g + 1, 0, static_cast<long>(H));
        sums[0] = 0;
        cr.start(0, static_cast<long>(H), true);
        st.stream().sync();
        CK(cr.finished() && std::isfinite(cr.took()) && sums[0] == exp_host_sub);

        // path_reader cache-miss, mismatched prefetch, throwing prefetch, and untimed follow-up preserving host wait.
        pr.set_groups(target_g, target_g + 1);
        sums[2] = 0;
        pr.start(0, static_cast<long>(S), true);
        st.stream().sync();
        CK(sums[2] == exp_ssd);

        pr.prefetch(target_g, target_g + 1, 0, 4);
        sums[2] = 0;
        pr.start(0, static_cast<long>(S), true);
        st.stream().sync();
        CK(sums[2] == exp_ssd);
        const double first_took = pr.took();
        CK(std::isfinite(first_took) && first_took > 0.0);
        CK(throws_any([&] { pr.stage(target_g, nullptr, 0, 1); }));
        CK(throws_any([&] { pr.prefetch(target_g, target_g + 1, 0, static_cast<long>(S + 1)); }));
        pr.prefetch(target_g, target_g + 1, 0, static_cast<long>(S));
        sums[2] = 0;
        pr.start(0, static_cast<long>(S), false);  // untimed call must preserve earlier timed took()
        st.stream().sync();
        CK(sums[2] == exp_ssd && pr.took() == first_took);

        // Single-half path_reader (two_halves_ == false: slots == batch == max_slots) across 4 consecutive rounds.
        {
            auto emu_single = xmem::open_path("emu", {{"pages", "128"}, {"page", "4096"}, {"slots", "4"}, {"batch", "4"}});
            xmem::path_reader<uint32_t> pr1(
                s2, *emu_single, st.stream().get(), 4,
                [&](uint64_t, const uint32_t* ptr, uint64_t cnt, cudaStream_t cs) {
                    sum_slice_k<<<1, 128, 0, cs>>>(ptr, cnt * E, &sums[3]);
                });
            std::vector<uint32_t> seg(S * E);
            for (uint64_t u = 0; u < S; u++)
                for (uint64_t e = 0; e < E; e++)
                    seg[u * E + e] = stream_word(target_g, V + H + u, e);
            pr1.stage(target_g, seg.data(), 0, S);
            pr1.set_groups(target_g, target_g + 1);
            for (int r = 0; r < 4; r++) {
                sums[3] = 0;
                pr1.prefetch(target_g, target_g + 1, 0, static_cast<long>(S));
                pr1.start(0, static_cast<long>(S), false);
                st.stream().sync();
                CK(sums[3] == exp_ssd);
            }
        }

        // Double open() refuses cleanly without wiping already-opened stream views.
        CK(throws_any([&] { st.open(); }));
        CK(s2.opened() && s2.vram(target_g).size() == V * E && s2.host(target_g).size() == H * E);

        // reader_runner splitting host home across copy_reader, stream_reader (host_mapped), and inline_reader.
        uint64_t cpu_sum = 0;
        xmem::copy_reader<uint32_t> split_copy(
            s2, st.stream().get(), 1, H,
            [&](uint64_t, const uint32_t* ptr, uint64_t cnt, cudaStream_t cs) {
                sum_slice_k<<<1, 128, 0, cs>>>(ptr, cnt * E, &sums[0]);
            });
        split_copy.set_groups(target_g, target_g + 1);
        xmem::split::stream_reader mapped_r(
            st.stream().get(),
            [&](long lo, long hi) { sum_home_k<<<1, 128, 0, st.stream().get()>>>(s2.host_mapped(target_g).data(), E, lo, hi, &sums[1]); });
        xmem::split::inline_reader cpu_r(
            [&](long lo, long hi) { cpu_sum += cpu_sum_range(s2.host(target_g).data(), E, lo, hi); });

        xmem::split::model m;
        m.pairs = {{"copy", 0, {}}, {"mapped", 0, {}}, {"cpu", 0, {}}};
        for (auto& p : m.pairs)
            p.rate = 1e6;
        auto plan_p = std::make_shared<xmem::split::plan_policy>(m, 0);
        auto fo_p = std::make_shared<xmem::split::finish_order>(static_cast<long>(H / 2), false, 1);
        auto fastest = std::make_shared<xmem::split::fastest_of>(std::vector<std::shared_ptr<xmem::split::policy>>{plan_p, fo_p});
        xmem::split::reader_runner rr(fastest, {&split_copy, &mapped_r, &cpu_r});
        for (int step = 0; step < 6; step++) {
            rr.begin(0, static_cast<long>(H));
            cpu_sum = 0;
            uint64_t gpu_total = 0;
            for (int sync = 0; sync < 2; sync++) {
                sums[0] = sums[1] = 0;
                rr.run();
                st.stream().sync();
                gpu_total += sums[0] + sums[1];
            }
            CK(gpu_total + cpu_sum == 2 * exp_host_sub);
        }
        rr.begin(0, static_cast<long>(H));
        for (int k = 0; k < 3; k++)
            CK(std::isfinite(plan_p->current().pairs[k].rate) && plan_p->current().pairs[k].rate > 0);
        // Verify cache_load_tracker feeding real non-zero xmem::counters() deltas into plan_policy.
        const size_t page_b = size_t{1} << xmem::page_shift_of(test_opts.drives.page);
        xmem::split::cache_load_tracker tracker(page_b, {{{"dimm:0", 1.0}}, {{"ssd:0", 1.0}}, {{"ssd:0", 1.0}}}, 0.5);
        std::vector<uint32_t> chost(4096, 42u);
        xmem::copy(chost, cbuf, st.stream());
        unsigned long long c_before[4]{}, c_after[4]{};
        st.counters(c_before);
        tracker.sample_store(st, 1.0);
        sums[0] = 0;
        read_cached_k<<<1, 128, 0, st.stream().get()>>>(cbuf.view(), &sums[0]);
        st.stream().sync();
        st.counters(c_after);
        CK(sums[0] == 4096ull * 42ull && c_after[1] > c_before[1]);
        tracker.sample_store(st, 2.0);
        tracker.apply(*plan_p);
        CK(plan_p->current().load.count("dimm:0") && plan_p->current().load.at("dimm:0") > 0.0);

        // Verify VRAM home values directly via GPU kernel.
        verify_units_k<<<1, 128, 0, st.stream().get()>>>(s2.vram(target_g).data(), target_g, 0, V, E, wrong);
        st.stream().sync();
        CK(*wrong == 0 && !st.status());
    }

    // 2. Stream-only store (no cached buffers), reservation carve + return, status(), and reader after close.
    {
        xmem::stream<float> closed_s;
        std::unique_ptr<xmem::copy_reader<float>> dangling_cr;
        {
            xmem::options test_opts;
            xmem::store only(test_opts);
            CK(throws_any([&] { (void) only.status(); }));
            // 2 * 4096 * 2048 * 4 B = 64 MiB VRAM home + 64 MiB host home.
            closed_s = only.allocate_stream<float>(2, 8192, 2048, {4096, 4096, 0});
            size_t free_before = 0, free_mid = 0;
            CK(cudaMemGetInfo(&free_before, &total) == cudaSuccess);
            only.open();
            CK(closed_s.vram(1).size() == 4096 * 2048 && closed_s.host(1).size() == 4096 * 2048);
            CK(cudaMemGetInfo(&free_mid, &total) == cudaSuccess);
            CK(free_mid + (60 << 20) <= free_before);
            CK(!only.status());
            CK(throws_any([&] { (void) only.cache(); }));
            dangling_cr = std::make_unique<xmem::copy_reader<float>>(
                closed_s, only.stream().get(), 1, 8, [](uint64_t, const float*, uint64_t, cudaStream_t) {});
        }
        CK(!closed_s.opened());
        CK(throws_any([&] { dangling_cr->start(0, 4, false); }));
        dangling_cr.reset();
    }

    // 3. Optional real NVMe SSD stream queues (activated when XMEM_PART and XMEM_STREAM_QUEUES >= 1 are set).
    const xmem::options live_opts = xmem::options::from_env();
    if (!live_opts.drives.parts.empty() && live_opts.drives.stream_queues.value_or(0) >= 1) {
        xmem::store st(live_opts);
        auto buf = st.allocate<uint64_t>(4096);
        constexpr uint64_t G = 4, V = 4, H = 4, S = 8, U = V + H + S, E = 512;
        auto s = st.allocate_stream<uint32_t>(G, U, E, {V, H, S});
        st.open();

        std::vector<uint64_t> cdata(4096);
        for (uint64_t i = 0; i < cdata.size(); i++)
            cdata[i] = i ^ 0x55aa55aa55aa55aaull;
        xmem::copy(cdata, buf, st.stream());

        uint64_t match_g = 0;
        uint64_t cur_lo = 0;
        xmem::ssd_reader<uint32_t> sr(
            s, st.stream().get(),
            [&](uint64_t g, const uint32_t* ptr, uint64_t cnt, cudaStream_t cs) {
                verify_units_k<<<2, 256, 0, cs>>>(ptr, g, V + H + cur_lo, cnt, E, wrong);
                match_g += g;
            });
        for (uint64_t g = 0; g < G; g++) {
            std::vector<uint32_t> data(S * E);
            for (uint64_t u = 0; u < S; u++)
                for (uint64_t e = 0; e < E; e++)
                    data[u * E + e] = stream_word(g, V + H + u, e);
            sr.stage(g, data.data(), 0, S);
        }
        cur_lo = 0;
        sr.set_groups(0, 1);
        sr.prefetch(0, 1, 0, static_cast<long>(S));
        sr.start(0, static_cast<long>(S), true);
        cur_lo = 2;
        for (uint64_t g = 1; g < G; g++) {
            sr.set_groups(g, g + 1);
            sr.prefetch(g, g + 1, 2, static_cast<long>(S));
            sr.start(2, static_cast<long>(S), true);
        }
        st.stream().sync();
        CK(sr.finished() && std::isfinite(sr.took()) && match_g == 6 && *wrong == 0 && !st.status());

        std::vector<uint64_t> cback(4096);
        xmem::copy(buf, cback, st.stream());
        CK(cback == cdata);
        std::printf("SSD STREAM OK\n");
    }

    cudaFreeHost(sums);
    cudaFreeHost(wrong);
    CK(cudaMemGetInfo(&free1, &total) == cudaSuccess);
    CK(free1 + (16 << 20) >= free0);
    std::printf("STREAM OK\n");
    return 0;
}

int main() { return xmem::guarded("stream", run); }
