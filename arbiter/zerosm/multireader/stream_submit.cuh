// bench_multireader --method stream_submit: a one-block kernel per wave writes the requests.
#pragma once
#include "zerosm/multireader/gemm.cuh"

namespace xmem::arbiter::multireader {
namespace {  // internal linkage: one program (bench_multireader.cu) includes the parts

// Non-persistent 1-block submission kernel baseline: writes B requests and sets req.tail.
__global__ void stream_submit_kernel(
    Req* d_reqs, uint32_t batch, Req* h_req_slots, volatile uint64_t* h_req_tail, uint64_t next_tail)
{
    if (batch == 0) return;
    const uint32_t b = threadIdx.x;
    if (b < batch) {
        const uint64_t pos = (next_tail - batch) + b;
        h_req_slots[pos & (RING_CAP - 1)] = d_reqs[b];
    }
    __syncthreads();
    if (b == 0) {
        __threadfence_system();
        *h_req_tail = next_tail;
        __threadfence_system();
    }
}

double run_stream_submit(BenchCtx& b)
{
    std::vector<StreamGuard> ios, comps;
    std::vector<std::vector<EventGuard>> io_ev(b.K), slot_ev(b.K);
    std::vector<CuDevicePtrGuard> d_reqs(b.K);
    std::vector<uint64_t> sub(b.K, 0);
    for (uint32_t r = 0; r < b.K; ++r) {
        ios.emplace_back(CU_STREAM_NON_BLOCKING);
        comps.emplace_back(CU_STREAM_NON_BLOCKING);
        d_reqs[r] = CuDevicePtrGuard(static_cast<size_t>(b.r_depth[r]) * b.r_batch[r] * sizeof(Req));
        PinnedHostGuard<Req> h_stage(b.r_batch[r]);
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            io_ev[r].emplace_back(CU_EVENT_DISABLE_TIMING);
            slot_ev[r].emplace_back(CU_EVENT_DISABLE_TIMING);
            const auto init_batch = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r], b.r_lba_span[r], b.lba_bytes,
                                                    b.r_block_step[r], b.r_block_off[r]);
            std::memcpy(h_stage.ptr, init_batch.data(), b.r_batch[r] * sizeof(Req));
            check_cu(cuMemcpyHtoDAsync(d_reqs[r].ptr + static_cast<size_t>(s) * b.r_batch[r] * sizeof(Req),
                                       h_stage.ptr, b.r_batch[r] * sizeof(Req), ios[r].s),
                     "init copy");
            drain_stream_nonblocking(ios[r].s);
            check_cu(cuEventRecord(slot_ev[r][s].e, comps[r].s), "init ev");
        }
    }
    struct SlotState { bool active = false; bool warm = false; uint64_t t_start = 0; };
    std::vector<std::vector<SlotState>> slots(b.K);
    std::vector<uint32_t> next_slot(b.K, 0);
    for (uint32_t r = 0; r < b.K; ++r) slots[r].resize(b.r_depth[r]);
    struct StreamUnblocker {
        BenchCtx& b;
        std::vector<StreamGuard>& ios;
        std::vector<StreamGuard>& comps;
        ~StreamUnblocker()
        {
            static constexpr uint32_t UNBLOCK_DRAIN_MS = 1000;
            for (uint32_t r = 0; r < b.K; ++r) {
                if (!drain_stream_nothrow(ios[r].s)) {
                    b.ring_ptrs[r]->cpl.tail.store(WAIT_RELEASE_ALL, std::memory_order_release);
                    drain_stream_nothrow(ios[r].s, UNBLOCK_DRAIN_MS);
                }
                drain_stream_nothrow(comps[r].s);
            }
        }
    } stream_unblocker{b, ios, comps};
    StopArbGuard stop_arb_guard{b.stop_arb};

    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        bool started_meas = false;
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            if (!started_meas && mono_ns() >= warm_end) {
                b.begin_measure();
                started_meas = true;
            }
            for (uint32_t r = 0; r < b.K; ++r) {
                for (uint32_t d = 0; d < b.r_depth[r]; ++d) {
                    const uint32_t s = next_slot[r];
                    SlotState& st = slots[r][s];
                    if (st.active) {
                        const CUresult qr = cuEventQuery(slot_ev[r][s].e);
                        if (qr == CUDA_ERROR_NOT_READY) break;
                        check_cu(qr, "stream_submit slot_ev query");
                    }
                    const uint64_t now = mono_ns();
                    if (st.active) {
                        if (st.warm && now >= warm_end) {
                            b.comp_waves[r]++;
                            b.comp_reqs[r] += b.r_batch[r];
                            if (r == 0 || b.is_qos) b.lats_us[r].push_back((now - st.t_start) / 1e3);
                        }
                        st.active = false;
                    }
                    if (now >= end_ns) break;
                    const uint64_t next = sub[r] + b.r_batch[r];
                    Req* sptr = reinterpret_cast<Req*>(d_reqs[r].ptr + static_cast<size_t>(s) * b.r_batch[r] * sizeof(Req));
                    Req* hr_slot = reinterpret_cast<Req*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, slot));
                    auto* hr_tail = reinterpret_cast<volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, tail));
                    stream_submit_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(ios[r].s)>>>(
                        sptr, b.r_batch[r], hr_slot, hr_tail, next);
                    check_rt(cudaGetLastError(), "stream_submit_kernel launch");
                    const CUdeviceptr d_ct = b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, tail);
                    const CUdeviceptr d_ch = b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, head);
                    check_cu(cuStreamWaitValue64(ios[r].s, d_ct, next, CU_STREAM_WAIT_VALUE_GEQ), "wait cpl");
                    check_cu(cuStreamWriteValue64(ios[r].s, d_ch, next, CU_STREAM_WRITE_VALUE_DEFAULT), "write head");
                    check_cu(cuEventRecord(io_ev[r][s].e, ios[r].s), "io_ev");
                    if (b.verify_k) {
                        check_cu(cuStreamWaitEvent(comps[r].s, io_ev[r][s].e, 0), "wait io_ev");
                        const uint64_t lba_base = r * b.lba_span;
                        const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                        consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(comps[r].s)>>>(
                            r, lba_base, b.r_lba_span[r], stride, b.r_lba_stride[r], b.lba_mode ? 1U : 0U, b.sectors_per_4k_shift,
                            reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]), sptr, b.r_batch[r], b.d_err, b.d_ver);
                        check_rt(cudaGetLastError(), "consumer_verify_kernel launch");
                        check_cu(cuEventRecord(slot_ev[r][s].e, comps[r].s), "slot_ev");
                    } else {
                        check_cu(cuEventRecord(slot_ev[r][s].e, ios[r].s), "slot_ev_io");
                    }
                    sub[r] = next;
                    st.active = true;
                    st.warm = (now >= warm_end);
                    st.t_start = now;
                    next_slot[r] = (s + 1) % b.r_depth[r];
                }
            }
        }
        for (uint32_t r = 0; r < b.K; ++r) {
            drain_stream_nonblocking(ios[r].s);
            drain_stream_nonblocking(comps[r].s);
            for (uint32_t s = 0; s < b.r_depth[r]; ++s)
                if (slots[r][s].active && slots[r][s].warm) { b.comp_waves[r]++; b.comp_reqs[r] += b.r_batch[r]; }
        }
    });
}

}  // namespace
}  // namespace xmem::arbiter::multireader
