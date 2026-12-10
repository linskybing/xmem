// Zero-SM multi-reader channel bridging CUDA stream async I/O to Arbiter shared rings:
// sub_stream executes Copy-Engine batch Req transfers + WriteValue64(req.tail) while wait_stream pipelines
// WaitValue64(cpl.tail)/WriteValue64(cpl.head) without blocking subsequent wave submissions;
// comp_stream runs downstream consumer kernels overlapped via GPU-side events and mapped 64-bit completion sequences.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "cuda_raii.h"
#include "ring.h"

namespace xmem::arbiter {

template <unsigned N>
class ZeroSmChannel {
public:
    static_assert((N & (N - 1)) == 0, "ring capacity must be power of two");

    ZeroSmChannel(TenantRings<N>* rings, uint32_t batch, uint32_t depth, bool map_shm = true, bool io_only = false)
        : rings_(rings), batch_(batch), depth_(depth), io_only_(io_only),
          cpl_amort_(std::max<uint64_t>(batch, N / 8))
    {
        if (!rings_ || !batch_ || !depth_ || N % batch_ != 0 ||
            static_cast<uint64_t>(depth_) * batch_ + cpl_amort_ >= N) {
            throw std::invalid_argument("zerosm: batch must divide N and depth*batch + amort < N");
        }

        if (map_shm)
            host_reg_ = HostRegGuard(rings_, sizeof(TenantRings<N>), CU_MEMHOSTREGISTER_DEVICEMAP);
        CUdeviceptr base = 0;
        check_cu(cuMemHostGetDevicePointer(&base, rings_, 0), "cuMemHostGetDevicePointer");
        using TRings = TenantRings<N>;
        using ReqRing = Ring<Req, N>;
        using CplRing = Ring<Cpl, N>;
        d_req_tail_ = base + offsetof(TRings, req) + offsetof(ReqRing, tail);
        d_cpl_tail_ = base + offsetof(TRings, cpl) + offsetof(CplRing, tail);
        d_cpl_head_ = base + offsetof(TRings, cpl) + offsetof(CplRing, head);

        int least_prio = 0;
        int greatest_prio = 0;
        check_cu(cuCtxGetStreamPriorityRange(&least_prio, &greatest_prio), "cuCtxGetStreamPriorityRange");
        sub_stream_ = StreamGuard(CU_STREAM_NON_BLOCKING, greatest_prio);
        wait_stream_ = StreamGuard(CU_STREAM_NON_BLOCKING, greatest_prio);
        h_stage_ = PinnedHostGuard<Req>(batch_);
        d_req_stage_ = CuDevicePtrGuard(static_cast<size_t>(depth_) * batch_ * sizeof(Req));
        done_seq_ = MappedAtomicU64(0);

        slot_target_.assign(depth_, 0);
        slot_inflight_.assign(depth_, false);
        if (!io_only_) {
            comp_stream_ = StreamGuard(CU_STREAM_NON_BLOCKING, greatest_prio);
            io_done_.reserve(depth_);
            for (uint32_t i = 0; i < depth_; ++i) io_done_.emplace_back(CU_EVENT_DISABLE_TIMING);
        }
    }

    ~ZeroSmChannel()
    {
        static constexpr uint32_t UNBLOCK_DRAIN_MS = 1000;
        drain_stream_nothrow(sub_stream_.s);
        if (!drain_stream_nothrow(wait_stream_.s) && rings_) {
            rings_->cpl.tail.store(UINT64_MAX, std::memory_order_release);
            drain_stream_nothrow(wait_stream_.s, UNBLOCK_DRAIN_MS);
        }
        drain_stream_nothrow(comp_stream_.s);
    }

    ZeroSmChannel(const ZeroSmChannel&) = delete;
    ZeroSmChannel& operator=(const ZeroSmChannel&) = delete;

    // Upload batch descriptors into device staging slot via pinned buffer on sub_stream_ so Stream 0 is never touched.
    void stage_host_reqs(uint32_t slot, const Req* reqs)
    {
        std::memcpy(h_stage_.ptr, reqs, batch_ * sizeof(Req));
        check_cu(cuMemcpyHtoDAsync(slot_dev_ptr(slot), h_stage_.ptr, batch_ * sizeof(Req), sub_stream_.s),
                 "stage_host_reqs");
        drain_stream_nonblocking(sub_stream_.s);
    }

    CUdeviceptr slot_dev_ptr(uint32_t slot) const
    {
        return d_req_stage_.ptr + static_cast<size_t>(slot) * batch_ * sizeof(Req);
    }

    // Lock-free poll: checks ring headroom and GPU-written 64-bit sequence completion without CUDA driver overhead.
    bool slot_available(uint32_t slot) const
    {
        const uint64_t inflight = submitted_ - rings_->cpl.head.load(std::memory_order_acquire);
        if (inflight + batch_ > N) return false;
        if (!slot_inflight_[slot]) return true;
        return done_seq_.host()->load(std::memory_order_acquire) >= slot_target_[slot];
    }

    // Zero-kernel pipelined submission and completion wait across decoupled sub_stream_ and wait_stream_:
    //   sub_stream_: CE D2H batch -> WriteValue64(req.tail)
    //   wait_stream_: WaitValue64(cpl.tail >= next) -> [WriteValue64(cpl.head)] -> [WriteValue64(done_seq)]
    // count: the slot's first count requests (0: all batch); a shorter wave may leave later ones crossing the ring's end.
    uint64_t enqueue_io_wave(uint32_t slot, uint32_t count = 0)
    {
        if (!count) count = batch_;
        if (count > batch_) throw std::invalid_argument("zerosm: a wave larger than the batch");
        const uint64_t cur = submitted_;
        const uint64_t next = cur + count;
        const uint64_t ring_idx = cur & (N - 1), head = std::min<uint64_t>(count, N - ring_idx);
        check_cu(cuMemcpyDtoHAsync(&rings_->req.slot[ring_idx], slot_dev_ptr(slot), head * sizeof(Req), sub_stream_.s),
                 "ce dtoh req");
        if (head < count)
            check_cu(cuMemcpyDtoHAsync(&rings_->req.slot[0], slot_dev_ptr(slot) + head * sizeof(Req), (count - head) * sizeof(Req),
                                       sub_stream_.s), "ce dtoh req (wrapped)");
        check_cu(cuStreamWriteValue64(sub_stream_.s, d_req_tail_, next, CU_STREAM_WRITE_VALUE_DEFAULT),
                 "fe write req_tail");

        CUstreamBatchMemOpParams ops[3]{};
        unsigned int n_ops = 0;

        ops[n_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
        ops[n_ops].waitValue.address = d_cpl_tail_;
        ops[n_ops].waitValue.value64 = next;
        ops[n_ops].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        ++n_ops;

        if ((next - last_cpl_head_) >= cpl_amort_) {
            ops[n_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
            ops[n_ops].writeValue.address = d_cpl_head_;
            ops[n_ops].writeValue.value64 = next;
            ops[n_ops].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
            ++n_ops;
            last_cpl_head_ = next;
        }

        if (io_only_) {
            ops[n_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
            ops[n_ops].writeValue.address = done_seq_.dev();
            ops[n_ops].writeValue.value64 = next;
            ops[n_ops].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
            ++n_ops;
        }

        check_cu(cuStreamBatchMemOp(wait_stream_.s, n_ops, ops, 0), "fe batch wait ops");
        if (!io_only_) check_cu(cuEventRecord(io_done_[slot].e, wait_stream_.s), "record io_done");
        slot_target_[slot] = next;
        slot_inflight_[slot] = true;
        submitted_ = next;
        return cur;
    }

    void begin_compute(uint32_t slot)
    {
        if (!io_only_) check_cu(cuStreamWaitEvent(comp_stream_.s, io_done_[slot].e, 0), "comp wait io_done");
    }

    void end_compute(uint32_t slot)
    {
        if (!io_only_) {
            check_cu(cuStreamWriteValue64(comp_stream_.s, done_seq_.dev(), slot_target_[slot],
                                          CU_STREAM_WRITE_VALUE_DEFAULT),
                     "comp write done_seq");
        }
    }

    void sync_all()
    {
        drain_stream_nonblocking(sub_stream_.s);
        if (wait_stream_.s && submitted_ != last_cpl_head_) {
            check_cu(cuStreamWriteValue64(wait_stream_.s, d_cpl_head_, submitted_, CU_STREAM_WRITE_VALUE_DEFAULT),
                     "flush cpl_head");
            last_cpl_head_ = submitted_;
        }
        drain_stream_nonblocking(wait_stream_.s);
        if (!io_only_) drain_stream_nonblocking(comp_stream_.s);
    }

    CUstream comp_stream() const { return comp_stream_.s; }
    // Work that fills a slot on this stream lands before the slot's wave is copied, and after its previous copy.
    CUstream sub_stream() const { return sub_stream_.s; }
    uint64_t submitted() const { return submitted_; }

private:
    TenantRings<N>* rings_ = nullptr;
    uint32_t batch_ = 1;
    uint32_t depth_ = 1;
    bool io_only_ = false;
    uint64_t cpl_amort_ = 1;
    CUdeviceptr d_req_tail_ = 0;
    CUdeviceptr d_cpl_tail_ = 0;
    CUdeviceptr d_cpl_head_ = 0;
    // Member order ensures streams drain in ~ZeroSmChannel() before mapped/device buffers unregister or free.
    HostRegGuard host_reg_;
    PinnedHostGuard<Req> h_stage_;
    MappedAtomicU64 done_seq_;
    CuDevicePtrGuard d_req_stage_;
    StreamGuard sub_stream_;
    StreamGuard wait_stream_;
    StreamGuard comp_stream_;
    std::vector<EventGuard> io_done_;
    std::vector<uint64_t> slot_target_;
    std::vector<bool> slot_inflight_;
    uint64_t submitted_ = 0;
    uint64_t last_cpl_head_ = 0;
};

}  // namespace xmem::arbiter
