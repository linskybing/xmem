// bench_multireader --method persistent_2sm / copilot_split: a persistent two-SM kernel serves every reader.
#pragma once
#include "zerosm/multireader/gemm.cuh"

namespace xmem::arbiter::multireader {
namespace {  // internal linkage: one program (bench_multireader.cu) includes the parts

// Persistent 2-SM multi-reader worker: covers persistent_2sm (copilot_mode=0) and copilot_split (copilot_mode=1).
// Warps 0..15 across 2 blocks serve readers round-robin with pipelined slots (B requests per wave).
__global__ void persistent_2sm_multireader_kernel(
    DevRingPtrs* readers, uint32_t num_readers, int copilot_mode,
    volatile uint32_t* stop_flag, uint64_t max_cycles,
    volatile uint64_t* per_reader_done, uint64_t* err_cnt, uint64_t* verified_cnt)
{
    if (num_readers == 0) return;
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t num_warps = (gridDim.x * blockDim.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t t0 = clock64();

    uint64_t sent[16] = {};
    uint64_t done[16] = {};
    const uint32_t slots_cap = 16;
    while (true) {
        const uint32_t st = *stop_flag;
        if (st != 0 || (clock64() - t0) > max_cycles) break;

        for (uint32_t r = warp_id; r < num_readers; r += num_warps) {
            DevRingPtrs& rp = readers[r];
            const uint32_t idx = r / num_warps;
            const uint32_t b_cnt = rp.batch;
            const uint32_t d_cnt = rp.depth < slots_cap ? rp.depth : slots_cap;

            while ((sent[idx] - done[idx]) < static_cast<uint64_t>(d_cnt) * b_cnt) {
                const uint64_t cur = sent[idx];
                const uint64_t wave = cur / b_cnt;
                const uint32_t slot = static_cast<uint32_t>(wave % d_cnt);
                uint32_t rem = 0;
                if (lane == 0) rem = atomicAdd(&rp.slot_rem[slot], 0U);
                rem = __shfl_sync(0xffffffffu, rem, 0);
                if (rem != 0) break;
                if (lane == 0) atomicExch(&rp.slot_rem[slot], b_cnt);
                __syncwarp();

                for (uint32_t i = lane; i < b_cnt; i += 32) {
                    const uint64_t tag = cur + i;
                    const uint64_t spr = rp.req_bytes / rp.req_lba_bytes;
                    const uint64_t nblks = rp.max_lbas / spr;
                    const uint64_t lba = ((tag * rp.lba_block_step + rp.lba_block_off) % nblks) * spr;
                    const uint64_t off = (static_cast<uint64_t>(slot) * b_cnt + i) * rp.req_bytes;
                    const uint64_t pos = (cur + i) & (RING_CAP - 1);
                    rp.h_req_slot[pos] = Req{tag, lba, off, r, rp.req_bytes, xmem::NVME_READ};
                }
                __threadfence_system();
                __syncwarp();
                if (lane == 0) {
                    *rp.h_req_tail = cur + b_cnt;
                    __threadfence_system();
                }
                sent[idx] = cur + b_cnt;
                if (d_cnt == 1) break;
            }

            while (done[idx] < sent[idx]) {
                const uint64_t cur_done = done[idx];
                uint64_t c_tail = 0;
                if (lane == 0) c_tail = copilot_mode ? *rp.d_barrier : *rp.h_cpl_tail;
                c_tail = __shfl_sync(0xffffffffu, c_tail, 0);
                if (c_tail <= cur_done) break;
                const uint64_t avail = c_tail - cur_done;
                const uint32_t chunk = avail > 32ULL ? 32U : static_cast<uint32_t>(avail);
                __threadfence_system();
                uint32_t my_slot = 0;
                if (lane < chunk) {
                    const uint64_t tag = rp.h_cpl_slot[(cur_done + lane) & (RING_CAP - 1)].tag;
                    my_slot = static_cast<uint32_t>((tag / b_cnt) % d_cnt);
                    if (rp.verify) {
                        const uint32_t bi = static_cast<uint32_t>(tag % b_cnt);
                        const uint64_t spr = rp.req_bytes / rp.req_lba_bytes;
                        const uint64_t nblks = rp.max_lbas / spr;
                        const uint64_t lba = ((tag * rp.lba_block_step + rp.lba_block_off) % nblks) * spr;
                        const uint64_t off = (static_cast<uint64_t>(my_slot) * b_cnt + bi) * rp.req_bytes;
                        const uint64_t exp = rp.lba_mode
                            ? lba_magic((rp.lba_base + lba) / rp.sectors_per_4k)
                            : emu_magic(r, rp.lba_base + lba, tag);
                        if (rp.d_ext_words[off >> 3] != exp)
                            atomicAdd(reinterpret_cast<unsigned long long*>(err_cnt), 1ULL);
                        rp.d_ext_words[off >> 3] = 0;
                        atomicAdd(reinterpret_cast<unsigned long long*>(verified_cnt), 1ULL);
                    }
                }
                if (rp.verify) __threadfence_system();
                __syncwarp();
                if (lane < chunk) atomicSub(&rp.slot_rem[my_slot], 1U);
                __syncwarp();
                const uint64_t next_done = cur_done + chunk;
                if (lane == 0) {
                    *rp.h_cpl_head = next_done;
                    per_reader_done[r] = next_done;
                    __threadfence_system();
                }
                done[idx] = next_done;
            }
        }
        if (lane == 0) __nanosleep(200);
    }
}

double run_persistent_2sm(BenchCtx& b)
{
    const bool is_copilot = (b.opt.method == "copilot_split");
    StreamGuard persist_stream(CU_STREAM_NON_BLOCKING);
    PinnedHostGuard<DevRingPtrs> h_rp(b.K);
    RtDeviceMem<uint64_t> d_barriers(b.K);
    check_rt(cudaMemset(d_barriers.ptr, 0, b.K * sizeof(uint64_t)), "memset d_barriers");
    PinnedHostGuard<uint64_t> h_barriers_stage(b.K);
    PinnedHostGuard<uint32_t> h_stop_flag(16, cudaHostAllocMapped);
    PinnedHostGuard<uint64_t> h_done_arr(b.K, cudaHostAllocMapped);
    __atomic_store_n(h_stop_flag.ptr, 0U, __ATOMIC_RELEASE);
    memset(h_done_arr.ptr, 0, b.K * sizeof(uint64_t));

    RtDeviceMem<DevRingPtrs> d_rp(b.K);
    for (uint32_t r = 0; r < b.K; ++r) {
        h_rp.ptr[r].h_req_slot = reinterpret_cast<Req*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, slot));
        h_rp.ptr[r].h_req_tail = reinterpret_cast<volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, tail));
        h_rp.ptr[r].h_cpl_slot = reinterpret_cast<const volatile Cpl*>(b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, slot));
        h_rp.ptr[r].h_cpl_tail = reinterpret_cast<const volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, tail));
        h_rp.ptr[r].h_cpl_head = reinterpret_cast<volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, head));
        h_rp.ptr[r].d_ext_words = reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]);
        h_rp.ptr[r].d_barrier = d_barriers.ptr + r;
        h_rp.ptr[r].lba_base = r * b.lba_span;
        h_rp.ptr[r].max_lbas = b.r_lba_span[r];
        h_rp.ptr[r].batch = b.r_batch[r];
        h_rp.ptr[r].depth = b.r_depth[r];
        h_rp.ptr[r].req_bytes = b.r_bytes[r];
        h_rp.ptr[r].verify = b.verify_k ? 1U : 0U;
        h_rp.ptr[r].lba_mode = b.lba_mode ? 1U : 0U;
        h_rp.ptr[r].req_lba_bytes = b.lba_bytes;
        h_rp.ptr[r].sectors_per_4k = b.sectors_per_4k;
        h_rp.ptr[r].lba_block_step = b.r_block_step[r];
        h_rp.ptr[r].lba_block_off = b.r_block_off[r];
        std::memset(h_rp.ptr[r].slot_rem, 0, sizeof(h_rp.ptr[r].slot_rem));
    }
    check_cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_rp.ptr), h_rp.ptr, b.K * sizeof(DevRingPtrs), persist_stream.s), "copy d_rp");

    CUdeviceptr d_stop_dev = 0, d_done_dev = 0;
    check_cu(cuMemHostGetDevicePointer(&d_stop_dev, h_stop_flag.ptr, 0), "devptr stop");
    check_cu(cuMemHostGetDevicePointer(&d_done_dev, h_done_arr.ptr, 0), "devptr done");

    std::atomic<bool> stop_cop{false};
    std::thread cop_thread;
    StreamGuard cop_stream(CU_STREAM_NON_BLOCKING);
    if (is_copilot) {
        cop_thread = std::thread([&]() {
            try {
                check_cu(cuCtxSetCurrent(b.cu_ctx), "cop set ctx");
                std::vector<uint64_t> last_seen(b.K, 0);
                while (!stop_cop.load(std::memory_order_acquire)) {
                    bool any = false;
                    for (uint32_t r = 0; r < b.K; ++r) {
                        const uint64_t ct = b.ring_ptrs[r]->cpl.tail.load(std::memory_order_acquire);
                        if (ct != last_seen[r]) {
                            last_seen[r] = ct;
                            any = true;
                        }
                        h_barriers_stage.ptr[r] = last_seen[r];
                    }
                    if (any) {
                        check_cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_barriers.ptr), h_barriers_stage.ptr,
                                                   b.K * sizeof(uint64_t), cop_stream.s),
                                 "cop htod barrier");
                        drain_stream_nonblocking(cop_stream.s);
                    } else {
                        std::this_thread::yield();
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xmem::arbiter: cop_thread error: %s\n", e.what());
                b.arb_error->store(true, std::memory_order_release);
            }
        });
    }
    struct PersistJoiner {
        uint32_t* stop_flag;
        CUstream ps;
        std::atomic<bool>& stop_cop;
        std::thread& ct;
        PersistJoiner(uint32_t* sf, CUstream s, std::atomic<bool>& sc, std::thread& th)
            : stop_flag(sf), ps(s), stop_cop(sc), ct(th) {}
        ~PersistJoiner()
        {
            if (stop_flag) __atomic_store_n(stop_flag, 1U, __ATOMIC_RELEASE);
            drain_stream_nothrow(ps);
            stop_cop.store(true, std::memory_order_release);
            if (ct.joinable()) ct.join();
        }
        PersistJoiner(const PersistJoiner&) = delete;
        PersistJoiner& operator=(const PersistJoiner&) = delete;
    } persist_joiner(h_stop_flag.ptr, persist_stream.s, stop_cop, cop_thread);

    const uint64_t max_cycles = (b.opt.dur_ms + b.opt.warm_ms + 30000ULL) * 3000000ULL;
    persistent_2sm_multireader_kernel<<<dim3(2), dim3(256), 0, reinterpret_cast<cudaStream_t>(persist_stream.s)>>>(
        d_rp.ptr, b.K, is_copilot ? 1 : 0, reinterpret_cast<volatile uint32_t*>(d_stop_dev),
        max_cycles, reinterpret_cast<volatile uint64_t*>(d_done_dev), b.d_err, b.d_ver);
    check_rt(cudaGetLastError(), "persistent_2sm_multireader_kernel launch");

    std::vector<uint64_t> warm_base(b.K, 0), prev_done(b.K, 0);
    std::vector<uint64_t> wave_t(b.K, 0);
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        bool captured_warm = false;
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter/copilot failed");
            const uint64_t now = mono_ns();
            if (!captured_warm && now >= warm_end) {
                for (uint32_t r = 0; r < b.K; ++r) {
                    warm_base[r] = __atomic_load_n(h_done_arr.ptr + r, __ATOMIC_ACQUIRE);
                    prev_done[r] = warm_base[r];
                    wave_t[r] = now;
                }
                captured_warm = true;
                b.begin_measure();
            }
            if (captured_warm && b.is_qos) {
                const uint64_t d0 = __atomic_load_n(h_done_arr.ptr, __ATOMIC_ACQUIRE);
                if (d0 > prev_done[0]) {
                    b.lats_us[0].push_back((now - wave_t[0]) / static_cast<double>(d0 - prev_done[0]) / 1e3);
                    prev_done[0] = d0;
                    wave_t[0] = now;
                }
            }
            std::this_thread::yield();
        }
        for (uint32_t r = 0; r < b.K; ++r) {
            const uint64_t tot = __atomic_load_n(h_done_arr.ptr + r, __ATOMIC_ACQUIRE);
            b.comp_reqs[r] = (tot >= warm_base[r]) ? (tot - warm_base[r]) : 0;
            b.comp_waves[r] = b.comp_reqs[r] / b.r_batch[r];
        }
    });
}

}  // namespace
}  // namespace xmem::arbiter::multireader
