// Traditional Linux CPU storage I/O baseline (O_DIRECT pread -> host bounce buffer -> cudaMemcpyHtoDAsync -> sync)
// for end-to-end comparison against kernel-bypass NVMe P2P DMA + Zero-SM.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cuda_raii.h"
#include "extent.h"
#include "ring.h"

namespace xmem::arbiter {

struct LinuxCpuIoResult {
    double meas_s = 0.0;
    std::vector<uint64_t> comp_waves;
    std::vector<uint64_t> comp_reqs;
    std::vector<std::vector<double>> lats_us;
};

template <class VerifyFn>
inline LinuxCpuIoResult run_linux_cpu_io(
    CUcontext cu_ctx, const std::vector<std::string>& parts, uint32_t K,
    const std::vector<uint32_t>& r_batch, const std::vector<uint32_t>& r_depth,
    const std::vector<uint32_t>& r_bytes, const std::vector<CUdeviceptr>& ext_bases,
    uint64_t lba_span_per_reader, const std::vector<uint64_t>& r_block_step,
    const std::vector<uint64_t>& r_block_off, uint32_t warm_ms, uint64_t dur_ms, bool is_qos,
    bool verify_k, VerifyFn&& verify_fn, std::atomic<bool>* gemm_measure = nullptr)
{
    if (parts.empty()) throw std::invalid_argument("linux_cpu_io requires --parts or ARB_PART");

    std::vector<FdGuard> fds;
    fds.reserve(parts.size());
    for (const std::string& p : parts) {
        const std::string dev = "/dev/" + p;
        FdGuard fg(open(dev.c_str(), O_RDONLY | O_DIRECT | O_EXCL));
        if (fg.get() < 0)
            throw std::runtime_error("linux_cpu_io: open " + dev + " (O_RDONLY|O_DIRECT|O_EXCL): " + std::strerror(errno));
        fds.push_back(std::move(fg));
    }

    auto mono = []() -> uint64_t {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    };

    LinuxCpuIoResult res;
    res.comp_waves.assign(K, 0);
    res.comp_reqs.assign(K, 0);
    res.lats_us.resize(K);

    struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
    std::vector<CuDevicePtrGuard> d_reqs(K);
    std::vector<std::unique_ptr<uint8_t, AlignedFree>> h_bounce_mem(K);
    std::vector<HostRegGuard> h_bounce_reg(K);
    for (uint32_t r = 0; r < K; ++r) {
        const size_t batch_bytes = static_cast<size_t>(r_batch[r]) * r_bytes[r];
        h_bounce_mem[r].reset(static_cast<uint8_t*>(aligned_alloc(4096, batch_bytes)));
        if (!h_bounce_mem[r])
            throw std::runtime_error("linux_cpu_io: aligned_alloc bounce buffer failed");
        h_bounce_reg[r] = HostRegGuard(h_bounce_mem[r].get(), batch_bytes, 0);
        d_reqs[r] = CuDevicePtrGuard(static_cast<size_t>(r_depth[r]) * r_batch[r] * sizeof(Req));
    }

    const uint64_t t0 = mono();
    const uint64_t warm_end = t0 + static_cast<uint64_t>(warm_ms) * 1000000ULL;
    const uint64_t end_ns = warm_end + dur_ms * 1000000ULL;

    std::atomic<unsigned> worker_errs{0};
    std::atomic<bool> meas_started{false};
    std::vector<std::thread> workers;
    workers.reserve(K);
    struct WorkersJoiner {
        std::vector<std::thread>& ws;
        std::atomic<bool>* gemm;
        ~WorkersJoiner()
        {
            for (auto& th : ws) if (th.joinable()) th.join();
            if (gemm) gemm->store(false, std::memory_order_release);
        }
    } joiner{workers, gemm_measure};
    for (uint32_t r = 0; r < K; ++r) {
        res.lats_us[r].reserve(16384);
        workers.emplace_back([&, r]() {
            try {
                check_cu(cuCtxSetCurrent(cu_ctx), "linux_cpu_io cuCtxSetCurrent");
                StreamGuard s(CU_STREAM_NON_BLOCKING);
                const size_t n_fds = fds.size();
                const uint32_t batch = r_batch[r];
                const uint32_t bytes = r_bytes[r];
                const uint64_t pages_per_req = bytes / 4096ULL;
                const uint64_t num_blocks = std::max<uint64_t>(1ULL, lba_span_per_reader / pages_per_req);
                const uint64_t block_step = r_block_step[r];
                const uint64_t block_off = r_block_off[r];
                const uint64_t lba_base = r * lba_span_per_reader;
                PinnedHostGuard<Req> h_req_stage(batch);
                uint64_t tag = 0;
                uint32_t slot = 0;

                for (;;) {
                    const uint64_t w0 = mono();
                    if (w0 >= end_ns) break;
                    if (gemm_measure && w0 >= warm_end && !meas_started.load(std::memory_order_relaxed)) {
                        if (!meas_started.exchange(true, std::memory_order_acq_rel))
                            gemm_measure->store(true, std::memory_order_release);
                    }
                    const uint64_t wave_off_bytes = static_cast<uint64_t>(slot) * batch * bytes;
                    for (uint32_t b = 0; b < batch; ++b) {
                        const uint64_t t_cur = tag + b;
                        const uint64_t rel_lba = ((t_cur * block_step + block_off) % num_blocks) * pages_per_req;
                        const uint64_t part_lba = lba_base + rel_lba;
                        const StripeAddr sa = stripe_global_to_local(part_lba, STRIPE_4K, n_fds);
                        uint8_t* dst_h = h_bounce_mem[r].get() + static_cast<size_t>(b) * bytes;
                        size_t got = 0;
                        while (got < bytes) {
                            const ssize_t rc = pread(fds[sa.drive].get(), dst_h + got, bytes - got,
                                                     static_cast<off_t>(sa.lba * 4096ULL + got));
                            if (rc <= 0) {
                                worker_errs.fetch_add(1U, std::memory_order_relaxed);
                                return;
                            }
                            got += static_cast<size_t>(rc);
                        }
                        const uint64_t vram_off = wave_off_bytes + static_cast<uint64_t>(b) * bytes;
                        h_req_stage.ptr[b] = Req{t_cur, rel_lba, vram_off, r, bytes, 0x02};
                    }
                    check_cu(cuMemcpyHtoDAsync(ext_bases[r] + wave_off_bytes, h_bounce_mem[r].get(),
                                               static_cast<size_t>(batch) * bytes, s.s),
                             "linux_cpu_io payload htod");
                    if (verify_k) {
                        const CUdeviceptr d_rslot = d_reqs[r].ptr + static_cast<size_t>(slot) * batch * sizeof(Req);
                        check_cu(cuMemcpyHtoDAsync(d_rslot, h_req_stage.ptr, batch * sizeof(Req), s.s),
                                 "linux_cpu_io req htod");
                        verify_fn(r, reinterpret_cast<Req*>(d_rslot), batch, s.s);
                    }
                    drain_stream_nonblocking(s.s);
                    const uint64_t now = mono();
                    if (now >= warm_end) {
                        res.comp_waves[r]++;
                        res.comp_reqs[r] += batch;
                        if (r == 0 || is_qos) res.lats_us[r].push_back((now - w0) / 1e3);
                    }
                    tag += batch;
                    slot = (slot + 1) % r_depth[r];
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xmem::arbiter: linux_cpu_io worker %u failed: %s\n", r, e.what());
                worker_errs.fetch_add(1U, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : workers) th.join();
    if (gemm_measure) gemm_measure->store(false, std::memory_order_release);
    res.meas_s = (mono() - warm_end) / 1e9;
    if (worker_errs.load(std::memory_order_acquire) != 0)
        throw std::runtime_error("linux_cpu_io worker failed");
    return res;
}

}  // namespace xmem::arbiter
