// bench_multireader --method cpu_sync: the host submits each wave and waits for it.
#pragma once
#include "zerosm/multireader/gemm.cuh"

namespace xmem::arbiter::multireader {
namespace {  // internal linkage: one program (bench_multireader.cu) includes the parts

// GPU-driven CPU-synchronous baseline: copies each batch's GPU-resident Reqs D2H + syncs, pushes on CPU,
// synchronously drains completions, and launches downstream consumer_verify_kernel + sync.
double run_cpu_sync(BenchCtx& b)
{
    std::vector<StreamGuard> comps;
    std::vector<uint64_t> sent(b.K, 0), got(b.K, 0), verified_got(b.K, 0);
    std::vector<CuDevicePtrGuard> d_reqs(b.K);
    std::vector<PinnedHostGuard<Req>> h_stages(b.K);
    std::vector<std::vector<uint64_t>> t_wave(b.K);
    for (uint32_t r = 0; r < b.K; ++r) {
        comps.emplace_back(CU_STREAM_NON_BLOCKING);
        t_wave[r].assign(b.r_depth[r], 0);
        const size_t n_reqs = static_cast<size_t>(b.r_depth[r]) * b.r_batch[r];
        d_reqs[r] = CuDevicePtrGuard(n_reqs * sizeof(Req));
        h_stages[r] = PinnedHostGuard<Req>(b.r_batch[r]);
        PinnedHostGuard<Req> h_init(n_reqs);
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            const auto init_batch = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r], b.r_lba_span[r], b.lba_bytes,
                                                    b.r_block_step[r], b.r_block_off[r]);
            std::memcpy(h_init.ptr + static_cast<size_t>(s) * b.r_batch[r], init_batch.data(), b.r_batch[r] * sizeof(Req));
        }
        check_cu(cuMemcpyHtoDAsync(d_reqs[r].ptr, h_init.ptr, n_reqs * sizeof(Req), comps[r].s), "init cpu reqs");
        drain_stream_nonblocking(comps[r].s);
    }
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        bool started_meas = false;
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            if (!started_meas && mono_ns() >= warm_end) {
                b.begin_measure();
                started_meas = true;
            }
            for (uint32_t r = 0; r < b.K; ++r) {
                const uint32_t cap = b.r_depth[r] * b.r_batch[r];
                while (sent[r] - verified_got[r] < cap) {
                    const uint32_t slot = static_cast<uint32_t>((sent[r] / b.r_batch[r]) % b.r_depth[r]);
                    if (sent[r] % b.r_batch[r] == 0) t_wave[r][slot] = mono_ns();
                    const CUdeviceptr sdev = d_reqs[r].ptr + static_cast<size_t>(slot) * b.r_batch[r] * sizeof(Req);
                    check_cu(cuMemcpyDtoHAsync(h_stages[r].ptr, sdev, b.r_batch[r] * sizeof(Req), comps[r].s),
                             "cpu_sync req d2h");
                    drain_stream_nonblocking(comps[r].s);
                    bool ok = true;
                    for (uint32_t i = 0; i < b.r_batch[r]; ++i) {
                        if (!b.ring_ptrs[r]->req.push(h_stages[r].ptr[i])) { ok = false; break; }
                    }
                    if (!ok) break;
                    sent[r] += b.r_batch[r];
                }
                Cpl c;
                while (b.ring_ptrs[r]->cpl.pop(c)) {
                    ++got[r];
                    if (got[r] % b.r_batch[r] == 0) {
                        const uint32_t slot = static_cast<uint32_t>(((got[r] / b.r_batch[r]) - 1) % b.r_depth[r]);
                        const uint64_t now = mono_ns();
                        if (b.verify_k) {
                            const uint64_t lba_base = r * b.lba_span;
                            const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                            Req* sptr = reinterpret_cast<Req*>(d_reqs[r].ptr + static_cast<size_t>(slot) * b.r_batch[r] * sizeof(Req));
                            consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(comps[r].s)>>>(
                                r, lba_base, b.r_lba_span[r], stride, b.r_lba_stride[r], b.lba_mode ? 1U : 0U, b.sectors_per_4k_shift,
                                reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]), sptr, b.r_batch[r], b.d_err, b.d_ver);
                            check_rt(cudaGetLastError(), "cpu_sync consumer launch");
                            drain_stream_nonblocking(comps[r].s);
                        }
                        verified_got[r] = got[r];
                        if (now >= warm_end) {
                            b.comp_waves[r]++;
                            b.comp_reqs[r] += b.r_batch[r];
                            if (r == 0 || b.is_qos) b.lats_us[r].push_back((mono_ns() - t_wave[r][slot]) / 1e3);
                        }
                    }
                }
            }
        }
        for (uint32_t r = 0; r < b.K; ++r) drain_stream_nonblocking(comps[r].s);
    });
}

}  // namespace
}  // namespace xmem::arbiter::multireader
