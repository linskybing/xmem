// bench_multireader --method zerosm: waves through the arbiter's zero-SM channel; the content check.
#pragma once
#include "core/threads.h"
#include "zerosm/multireader/gemm.cuh"

namespace xmem::arbiter::multireader {
namespace {  // internal linkage: one program (bench_multireader.cu) includes the parts

double run_zerosm(BenchCtx& b)
{
    std::vector<std::unique_ptr<ZeroSmChannel<RING_CAP>>> chans;
    StopArbGuard stop_arb_guard{b.stop_arb};
    for (uint32_t r = 0; r < b.K; ++r) {
        chans.push_back(std::make_unique<ZeroSmChannel<RING_CAP>>(b.ring_ptrs[r], b.r_batch[r], b.r_depth[r], false, !b.verify_k));
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            chans.back()->stage_host_reqs(s, slot_reqs(b, r, s).data());
        }
        chans.back()->sync_all();
    }

    struct SlotState { bool active = false; bool warm = false; uint64_t t_start = 0; };
    std::vector<std::vector<SlotState>> slots(b.K);
    std::vector<uint32_t> next_slot(b.K, 0);
    for (uint32_t r = 0; r < b.K; ++r) slots[r].resize(b.r_depth[r]);
    std::vector<double> wave_ns(b.K, 0);  // ARB_RATE_GBPS split evenly: reader r's wave k not before t0 + k x wave_ns[r]
    std::vector<uint64_t> waves(b.K, 0);
    if (b.opt.rate_gbps > 0)
        for (uint32_t r = 0; r < b.K; ++r) wave_ns[r] = double(b.K) * b.r_batch[r] * b.r_bytes[r] / b.opt.rate_gbps;

    // Paced (ARB_RATE_GBPS) or not is decided once: the unpaced instantiation has no pacing code.
    std::vector<uint32_t> oldest(b.K, 0);  // per reader, the slot whose completion is seen next (slots complete in order)
    const auto loop = [&](auto paced, uint64_t t0, uint64_t warm_end, uint64_t end_ns) {
        bool started_meas = false;
        cli::IdleWait idle(b.opt.idle_ns, b.opt.idle_spin_ns);
        const auto due = [&] {  // the next time this thread has work for sure
            double d = double(started_meas ? end_ns : warm_end);
            if constexpr (decltype(paced)::value)
                for (uint32_t r = 0; r < b.K; ++r) d = std::min(d, double(t0) + double(waves[r]) * wave_ns[r]);
            return d;
        };
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            if (!started_meas && mono_ns() >= warm_end) {
                b.begin_measure();
                started_meas = true;
            }
            bool worked = false;
            for (uint32_t r = 0; r < b.K; ++r) {
                auto& ch = *chans[r];
                // Per slot visit, one clock read: reap the oldest wave if it completed (a paced reader reuses a slot only
                // depth waves later, so completions are seen as they land), then issue into the next free slot.
                for (uint32_t d = 0; d < 2 * b.r_depth[r]; ++d) {
                    const uint32_t so = oldest[r], s = next_slot[r];
                    const bool done = slots[r][so].active && ch.slot_available(so);
                    SlotState& st = slots[r][s];
                    if (!done && st.active) break;
                    const uint64_t now = mono_ns();
                    if (done) {
                        SlotState& sd = slots[r][so];
                        if (sd.warm && now >= warm_end) {
                            b.comp_waves[r]++;
                            b.comp_reqs[r] += b.r_batch[r];
                            if (r == 0 || b.is_qos) b.lats_us[r].push_back((now - sd.t_start) / 1e3);
                        }
                        sd.active = false;
                        oldest[r] = (so + 1) % b.r_depth[r];
                        worked = true;
                    }
                    if (st.active) continue;  // reaped an older wave; this slot is still in flight
                    if (now >= end_ns) break;
                    if constexpr (decltype(paced)::value) {
                        if (cli::not_yet(double(now), double(t0), waves[r], wave_ns[r])) {
                            if (done) continue;  // keep reaping
                            break;
                        }
                        ++waves[r];
                    }
                    ch.enqueue_io_wave(s);
                    if (b.verify_k) {
                        ch.begin_compute(s);
                        const uint64_t lba_base = r * b.lba_span;
                        const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                        Req* sptr = reinterpret_cast<Req*>(ch.slot_dev_ptr(s));
                        consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(ch.comp_stream())>>>(
                            r, lba_base, b.r_lba_span[r], stride, b.r_lba_stride[r], b.lba_mode ? 1U : 0U, b.sectors_per_4k_shift,
                            reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]), sptr, b.r_batch[r], b.d_err, b.d_ver);
                        check_rt(cudaGetLastError(), "consumer_verify_kernel launch");
                        ch.end_compute(s);
                    }
                    st.active = true;
                    st.warm = (now >= warm_end);
                    st.t_start = now;
                    next_slot[r] = (s + 1) % b.r_depth[r];
                    worked = true;
                }
            }
            if (idle.on()) idle.after_poll(worked, double(mono_ns()), due);
        }
        for (uint32_t r = 0; r < b.K; ++r) {
            chans[r]->sync_all();
            for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
                if (slots[r][s].active && slots[r][s].warm) {
                    b.comp_waves[r]++;
                    b.comp_reqs[r] += b.r_batch[r];
                }
            }
        }
    };
    ProfilerRange window;
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t t0, uint64_t warm_end, uint64_t end_ns) {
        if (b.opt.rate_gbps > 0) loop(std::true_type{}, t0, warm_end, end_ns);
        else loop(std::false_type{}, t0, warm_end, end_ns);
    });
}

// --check 1: after the window, every slot of every reader against the kernel's read of its block (content_check.h). With
// --consumer none a slot's request never changes (built once, re-sent every wave), so the slot holds that block.
ContentCount check_slots(const BenchCtx& b, const MultiDriveCpuP2P& md)
{
    const std::vector<std::string>& parts = b.opt.parts;
    std::vector<xmem::unique_fd> held;
    std::vector<int> fds;  // -1 where open failed: that drive's pages count as unreadable
    for (const std::string& p : parts) fds.push_back(held.emplace_back(open(("/dev/" + p).c_str(), O_RDONLY | O_DIRECT)).get());
    ContentCount c;
    for (uint32_t r = 0; r < b.K; ++r) {
        std::vector<Req> reqs;
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            const auto w = slot_reqs(b, r, s);
            reqs.insert(reqs.end(), w.begin(), w.end());
        }
        std::vector<uint8_t> got(static_cast<size_t>(b.r_depth[r]) * b.r_batch[r] * b.r_bytes[r]);
        const bool copied = cuMemcpyDtoH(got.data(), b.ext_bases[r], got.size()) == CUDA_SUCCESS;
        check_reader(r, reqs, copied ? got.data() : nullptr, r * b.lba_span, md, fds, parts, c, stderr);
    }
    if (c.lines > MAX_LINES) std::fprintf(stderr, "content,lines,%llu more not printed\n", static_cast<unsigned long long>(c.lines - MAX_LINES));
    return c;
}

}  // namespace
}  // namespace xmem::arbiter::multireader
