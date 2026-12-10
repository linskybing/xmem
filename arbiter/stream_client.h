// Zero-SM CUDA stream-ordered drop-in adapter for Arbiter shared rings: keeps application CUstreams and kernels
// untouched while submitting I/O with 0 SMs and synchronizing downstream GPU work via cuStreamBatchMemOp WaitValue64.
// Set CUDA_MODULE_LOADING=EAGER (and CUDA_DEVICE_MAX_CONNECTIONS=32 when >8 streams) so lazy kernel loads never stall behind WaitValue64.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "extent.h"
#include "arch.h"
#include "cli.h"
#include "client.h"
#include "cuda_raii.h"
#include "ring.h"
#include "tenant.h"
#include "xmem/backend.h"
#include "xproc.h"

namespace xmem::arbiter {

inline DriveBinding make_binding(const Tenant& t, uint64_t first_byte = 0, uint32_t max_transfer = MAX_TRANSFER,
                                 uint32_t stripe_bytes = 4096)
{
    if (!t.r || !t.rp.lba) throw std::invalid_argument("make_binding: uninitialized Tenant");
    uint64_t lba_base = 0;
    if (first_byte) {
        if (first_byte < t.rp.lo || ((first_byte - t.rp.lo) % t.rp.lba) != 0)
            throw std::invalid_argument("make_binding: first_byte misaligned or before tenant partition");
        lba_base = (first_byte - t.rp.lo) / t.rp.lba;
    }
    return DriveBinding{t.r, t.sock, t.extent, lba_base, t.rp.lba, max_transfer, stripe_bytes};
}

class ArbStreamClient {
public:
    static constexpr uint32_t DEPTH = 4;

    ArbStreamClient(std::vector<DriveBinding> drives, bool ordered_cpl = true, bool map_shm = true, uint32_t max_batch = 256)
        : ordered_cpl_(ordered_cpl), max_batch_(max_batch), validator_(drives),
          entry_ev_(CU_EVENT_DISABLE_TIMING)
    {
        if (!max_batch_ || max_batch_ > XRING / 4)
            throw std::invalid_argument("ArbStreamClient: max_batch must be in [1, XRING/4]");

        int least_prio = 0, greatest_prio = 0;
        check_cu(cuCtxGetStreamPriorityRange(&least_prio, &greatest_prio), "ArbStreamClient: priority range");
        const uint64_t amort = std::max<uint64_t>(max_batch_, XRING / 8);

        drives_.reserve(drives.size());
        for (const DriveBinding& b : drives) {
            auto ds = std::make_unique<DriveStream>();
            ds->rings = b.rings;
            ds->sock = b.sock;
            ds->extent = b.extent;
            ds->lba_base = b.lba_base;
            ds->lba_shift = arch::ctz64(b.lba_bytes);
            ds->cpl_amort = amort;
            if (map_shm)
                ds->host_reg = HostRegGuard(b.rings, sizeof(XRings), CU_MEMHOSTREGISTER_DEVICEMAP);

            using ReqRing = Ring<Req, XRING>;
            using CplRing = Ring<Cpl, XRING>;
            CUdeviceptr base = 0;
            check_cu(cuMemHostGetDevicePointer(&base, b.rings, 0), "ArbStreamClient: cuMemHostGetDevicePointer");
            ds->d_req_tail = base + offsetof(XRings, req) + offsetof(ReqRing, tail);
            ds->d_cpl_tail = base + offsetof(XRings, cpl) + offsetof(CplRing, tail);
            ds->d_cpl_head = base + offsetof(XRings, cpl) + offsetof(CplRing, head);

            ds->submitted = b.rings->req.tail.load(std::memory_order_acquire);
            ds->last_cpl_head = b.rings->cpl.head.load(std::memory_order_acquire);
            ds->failed0 = b.rings->failed.load(std::memory_order_relaxed);
            ds->tmp_reqs.reserve(max_batch_);

            for (uint32_t s = 0; s < DEPTH; ++s) {
                ds->h_stage[s] = PinnedHostGuard<Req>(max_batch_);
                ds->d_stage[s] = CuDevicePtrGuard(size_t(max_batch_) * sizeof(Req));
                ds->copy_done_ev[s] = EventGuard(CU_EVENT_DISABLE_TIMING);
            }
            ds->sub_stream = StreamGuard(CU_STREAM_NON_BLOCKING, greatest_prio);
            drives_.push_back(std::move(ds));
        }
    }

    explicit ArbStreamClient(DriveBinding drive, bool ordered_cpl = true, bool map_shm = true, uint32_t max_batch = 256)
        : ArbStreamClient(std::vector<DriveBinding>{drive}, ordered_cpl, map_shm, max_batch)
    {}

    ~ArbStreamClient()
    {
        for (auto& ds : drives_) drain_stream_nothrow(ds->sub_stream.s);
    }

    ArbStreamClient(const ArbStreamClient&) = delete;
    ArbStreamClient& operator=(const ArbStreamClient&) = delete;

    void read_async(uint64_t dev_off, uint64_t file_off, uint32_t bytes, CUstream user_stream, bool strict_prior_order = false)
    {
        const IoOp op = IoOp::read(dev_off, file_off, bytes);
        io_batch_async(&op, 1, user_stream, strict_prior_order);
    }

    void write_async(uint64_t dev_off, uint64_t file_off, uint32_t bytes, CUstream user_stream, bool strict_prior_order = false)
    {
        const IoOp op = IoOp::write(dev_off, file_off, bytes);
        io_batch_async(&op, 1, user_stream, strict_prior_order);
    }

    void io_batch_async(const IoOp* ops, uint32_t n, CUstream user_stream, bool strict_prior_order = false)
    {
        if (!n) return;
        size_t drv_dummy = 0;
        for (uint32_t i = 0; i < n; ++i) validator_.validate_op(ops[i], drv_dummy);

        // Capture prior work on user_stream once before emitting WaitValue64 barriers so multi-wave/multi-drive I/O pipelines in parallel.
        if (strict_prior_order)
            check_cu(cuEventRecord(entry_ev_.e, user_stream), "ArbStreamClient: record entry_ev");

        if (drives_.size() == 1) {
            DriveStream& ds = *drives_[0];
            uint32_t off = 0;
            while (off < n) {
                const uint32_t k = std::min(max_batch_, n - off);
                ds.tmp_reqs.resize(k);
                for (uint32_t i = 0; i < k; ++i) {
                    const IoOp& o = ops[off + i];
                    ds.tmp_reqs[i] = Req{next_tag_++, ds.lba_base + (o.file_off >> ds.lba_shift), o.dev_off, ds.extent, o.bytes, o.op};
                }
                const bool emit_barrier = (off + k == n) || !ordered_cpl_ ||
                                          (ds.submitted + k - ds.last_cpl_head) >= ds.cpl_amort ||
                                          (ds.submitted + k - ds.rings->cpl.head.load(std::memory_order_relaxed)) > XRING / 2;
                submit_drive_wave(ds, ds.tmp_reqs.data(), k, user_stream, strict_prior_order, emit_barrier);
                off += k;
            }
            return;
        }

        for (auto& ds : drives_) ds->tmp_reqs.clear();
        for (uint32_t i = 0; i < n; ++i) {
            const IoOp& o = ops[i];
            DriveStream& ds = *drives_[validator_.route(o.file_off)];
            ds.tmp_reqs.push_back(Req{next_tag_++, ds.lba_base + (o.file_off >> ds.lba_shift), o.dev_off, ds.extent, o.bytes, o.op});
        }
        // Phase A: submit all drives' waves first, deferring WaitValue64 barriers on user_stream until final waves where possible.
        for (auto& ds : drives_) {
            const uint32_t total = uint32_t(ds->tmp_reqs.size());
            if (!total) continue;
            for (uint32_t off = 0; off < total;) {
                const uint32_t k = std::min(max_batch_, total - off);
                const bool last_wave = (off + k == total);
                const bool need_mid = !ordered_cpl_ ||
                                      (ds->submitted + k - ds->last_cpl_head) >= ds->cpl_amort ||
                                      (ds->submitted + k - ds->rings->cpl.head.load(std::memory_order_relaxed)) > XRING / 2;
                submit_drive_wave(*ds, ds->tmp_reqs.data() + off, k, user_stream, strict_prior_order, !last_wave && need_mid);
                off += k;
            }
        }
        // Phase B: emit final completion barriers for all touched drives so downstream user_stream kernels wait for every drive.
        for (auto& ds : drives_) {
            if (!ds->tmp_reqs.empty()) emit_wait_barrier(*ds, user_stream);
        }
    }

    void flush_heads(CUstream user_stream)
    {
        for (auto& ds : drives_) {
            if (ds->submitted != ds->last_cpl_head) {
                check_cu(cuStreamWriteValue64(user_stream, ds->d_cpl_head, ds->submitted, CU_STREAM_WRITE_VALUE_DEFAULT),
                         "ArbStreamClient: flush_heads");
                ds->last_cpl_head = ds->submitted;
            }
        }
    }

    uint64_t check_failures() const noexcept
    {
        uint64_t failed = 0;
        for (const auto& ds : drives_)
            failed += ds->rings->failed.load(std::memory_order_relaxed) - ds->failed0;
        return failed;
    }

private:
    struct DriveStream {
        XRings* rings = nullptr;
        int sock = -1;
        uint32_t extent = 0;
        uint64_t lba_base = 0;
        unsigned lba_shift = 12;
        CUdeviceptr d_req_tail = 0;
        CUdeviceptr d_cpl_tail = 0;
        CUdeviceptr d_cpl_head = 0;
        uint64_t submitted = 0;
        uint64_t last_cpl_head = 0;
        uint64_t failed0 = 0;
        uint64_t cpl_amort = 1;
        uint32_t wave_idx = 0;
        uint32_t last_gpu_slot = 0;
        bool gpu_sub_pending = false;
        std::array<bool, DEPTH> slot_used{};
        std::vector<Req> tmp_reqs;
        HostRegGuard host_reg;
        std::array<PinnedHostGuard<Req>, DEPTH> h_stage;
        std::array<CuDevicePtrGuard, DEPTH> d_stage;
        std::array<EventGuard, DEPTH> copy_done_ev;
        StreamGuard sub_stream;
    };

    static void maybe_wake(DriveStream& ds) noexcept
    {
        if (ds.sock >= 0) wake(*ds.rings, ds.sock);
    }

    void wait_headroom(DriveStream& ds, uint32_t count)
    {
        if (!ordered_cpl_ && ds.rings->cpl.tail.load(std::memory_order_acquire) < ds.submitted) {
            const double deadline = cli::now_ns() + double(xmem::TIMEOUT_NS);
            unsigned idle = 0;
            while (ds.rings->cpl.tail.load(std::memory_order_acquire) < ds.submitted) {
                maybe_wake(ds);
                if (cli::now_ns() > deadline)
                    throw std::runtime_error("ArbStreamClient: timed out waiting for unordered completion barrier");
                if (++idle >= 64) arch::cpu_relax();
            }
        }
        const uint64_t cur_head = ds.rings->cpl.head.load(std::memory_order_acquire);
        if ((ds.submitted - cur_head) + count <= XRING) return;

        const double deadline = cli::now_ns() + double(xmem::TIMEOUT_NS);
        unsigned idle = 0;
        while ((ds.submitted - ds.rings->cpl.head.load(std::memory_order_acquire)) + count > XRING) {
            maybe_wake(ds);
            if (cli::now_ns() > deadline)
                throw std::runtime_error("ArbStreamClient: timed out waiting for ring headroom");
            if (++idle >= 64) arch::cpu_relax();
        }
    }

    void emit_wait_barrier(DriveStream& ds, CUstream user_stream)
    {
        CUstreamBatchMemOpParams ops[2]{};
        unsigned n_ops = 0;
        ops[n_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
        ops[n_ops].waitValue.address = ds.d_cpl_tail;
        ops[n_ops].waitValue.value64 = ds.submitted;
        ops[n_ops].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        ++n_ops;

        if ((ds.submitted - ds.last_cpl_head) >= ds.cpl_amort ||
            (ds.submitted - ds.rings->cpl.head.load(std::memory_order_relaxed)) > XRING / 2) {
            ops[n_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
            ops[n_ops].writeValue.address = ds.d_cpl_head;
            ops[n_ops].writeValue.value64 = ds.submitted;
            ops[n_ops].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
            ++n_ops;
            ds.last_cpl_head = ds.submitted;
        }
        check_cu(cuStreamBatchMemOp(user_stream, n_ops, ops, 0), "ArbStreamClient: cuStreamBatchMemOp");
    }

    void submit_drive_wave(DriveStream& ds, const Req* reqs, uint32_t count, CUstream user_stream, bool strict_prior_order,
                           bool emit_barrier)
    {
        wait_headroom(ds, count);
        const uint64_t cur = ds.submitted;
        const uint64_t next = cur + count;

        if (!strict_prior_order) {
            if (__builtin_expect(ds.gpu_sub_pending, 0)) {
                check_cu(cuEventSynchronize(ds.copy_done_ev[ds.last_gpu_slot].e), "ArbStreamClient: sync prior GPU sub");
                ds.gpu_sub_pending = false;
            }
            const unsigned pushed = ds.rings->req.push_batch(reqs, count);
            if (pushed != count)
                throw std::logic_error("ArbStreamClient: unexpected ring full after headroom wait");
            maybe_wake(ds);
        } else {
            const uint32_t s = ds.wave_idx++ & (DEPTH - 1);
            if (ds.slot_used[s])
                check_cu(cuEventSynchronize(ds.copy_done_ev[s].e), "ArbStreamClient: sync stage slot");
            std::memcpy(ds.h_stage[s].ptr, reqs, size_t(count) * sizeof(Req));
            check_cu(cuStreamWaitEvent(ds.sub_stream.s, entry_ev_.e, 0), "ArbStreamClient: wait entry_ev");
            check_cu(cuMemcpyHtoDAsync(ds.d_stage[s].ptr, ds.h_stage[s].ptr, size_t(count) * sizeof(Req), ds.sub_stream.s),
                     "ArbStreamClient: HtoD stage");
            const uint64_t ring_idx = cur & (XRING - 1);
            const uint32_t first = uint32_t(std::min<uint64_t>(count, XRING - ring_idx));
            check_cu(cuMemcpyDtoHAsync(&ds.rings->req.slot[ring_idx], ds.d_stage[s].ptr, size_t(first) * sizeof(Req), ds.sub_stream.s),
                     "ArbStreamClient: DtoH req");
            if (first < count) {
                check_cu(cuMemcpyDtoHAsync(&ds.rings->req.slot[0], ds.d_stage[s].ptr + size_t(first) * sizeof(Req),
                                           size_t(count - first) * sizeof(Req), ds.sub_stream.s),
                         "ArbStreamClient: DtoH req wrap");
            }
            check_cu(cuStreamWriteValue64(ds.sub_stream.s, ds.d_req_tail, next, CU_STREAM_WRITE_VALUE_DEFAULT),
                     "ArbStreamClient: write req_tail");
            check_cu(cuEventRecord(ds.copy_done_ev[s].e, ds.sub_stream.s), "ArbStreamClient: record copy_done");
            ds.slot_used[s] = true;
            ds.last_gpu_slot = s;
            ds.gpu_sub_pending = true;
            maybe_wake(ds);
        }

        ds.submitted = next;
        if (emit_barrier) emit_wait_barrier(ds, user_stream);
    }

    bool ordered_cpl_ = true;
    uint32_t max_batch_ = 256;
    uint64_t next_tag_ = 1;
    ArbClient validator_;
    EventGuard entry_ev_;
    std::vector<std::unique_ptr<DriveStream>> drives_;
};

}  // namespace xmem::arbiter
