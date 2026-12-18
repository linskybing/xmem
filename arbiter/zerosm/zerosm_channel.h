// Zero-SM multi-reader channel bridging CUDA stream async I/O to Arbiter shared rings:
// sub_stream executes Copy-Engine batch Req transfers + WriteValue64(req.tail) while wait_stream pipelines
// WaitValue64(cpl.tail)/WriteValue64(cpl.head) without blocking subsequent wave submissions;
// comp_stream runs downstream consumer kernels overlapped via GPU-side events and mapped 64-bit completion sequences.
// WaveChannel: waves whose size the deciding kernel decides; requests in mapped host memory, a per-wave done word
// (the GPU half of wave_done.h); RelayOps: its relay arm's stream (wave_relay.h).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#ifdef __CUDACC__
#include <cuda/atomic>
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

#include "core/cuda_raii.h"
#include "sched/ring.h"
#include "zerosm/wave_done.h"
#include "zerosm/wave_relay.h"
#include "xmem/nvme/cq_mark.h"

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

        const int greatest_prio = greatest_stream_priority();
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
            rings_->cpl.tail.store(WAIT_RELEASE_ALL, std::memory_order_release);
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

// One wave for its deciding kernel, a launch argument. Any thread claims an index j and fills req[j] if j < batch; then
// every thread of every CTA calls close() once (it holds a __syncthreads), and the CTA that closes last writes k, then s.
struct WaveWriter {
    Req* req;           // the wave slot's batch requests, mapped host memory
    uint32_t* k;        // header, mapped
    uint64_t* seq;      // header, mapped, stored last
    uint32_t* scratch;  // device: requests claimed, CTAs closed; zero between launches
    uint32_t batch;
    uint64_t s;
#ifdef __CUDACC__
    // Past batch a request is only counted, so the host refuses the whole wave (k > batch).
    __device__ uint32_t claim() const { return atomicAdd(scratch, 1u); }
    __device__ void close() const
    {
        __syncthreads();
        if (threadIdx.x | threadIdx.y | threadIdx.z) return;
        // Cumulative: thread 0's fence covers every store of its CTA ordered before it by the barrier.
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
        if (atomicAdd(scratch + 1, 1u) + 1 != gridDim.x * gridDim.y * gridDim.z) return;
        cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);  // every CTA's
        *k = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*scratch).load(cuda::memory_order_relaxed);
        scratch[0] = scratch[1] = 0;  // the next launch on the stream starts after this one ends
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*seq).store(s, cuda::memory_order_release);
    }
#endif
};

// The consumer's view of wave s: its requests, done, err and k in mapped host memory; relay arm: its slot's CQ spans
// and the word the host reads its count from.
struct WaveView {
    const Req* req;
    uint64_t* done;
    uint32_t* err;
    uint32_t* k;
    uint64_t s;
    const CqSpans* spans;  // nullptr: the default arm
    const CqSpan* span;
    uint32_t* cq_bad;
#ifdef __CUDACC__
    __device__ bool ready() const
    {
        return cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*done).load(cuda::memory_order_acquire) >= s;
    }
    // After ready(): non-zero fails the whole wave (wave_done.h). Relay arm: the wave's failed completions reach err
    // only after done; relay_failed sees them at once.
    __device__ uint32_t failed() const { return cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(*err).load(cuda::memory_order_relaxed); }
    __device__ uint32_t count() const { return cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(*k).load(cuda::memory_order_relaxed); }
    // After ready(), relay arm: the failed ones of the wave's CQ entries t, t + of, ... (cq_failed); summed over
    // t < of, non-zero fails the whole wave. 0 in the default arm.
    __device__ uint32_t relay_failed(uint32_t t, uint32_t of) const { return spans ? cq_failed(*spans, span, s, t, of) : 0; }
    // Relay arm, one thread of each CTA once it has that sum n, before end_compute: once used[w] >= s the host adds it
    // to err[w] and releases the wave's CQ entries. Stores only n != 0 (the host zeroed the word at open), the same n
    // from every CTA. Nothing in the default arm.
    __device__ void relay_report(uint32_t n) const
    {
        if (spans && n) cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(*cq_bad).store(n, cuda::memory_order_relaxed);
    }
#endif
};

// Waves the GPU sizes. Wave s is the s-th launch, from 1, of the deciding kernel on
// sub_stream(); it owns wave slot w = s % slots (its batch requests and WaveSlot words, mapped for WaveDone). No GPU
// thread waits: launch s waits on its stream for used[w] >= s - slots, the consumer of s for done[w] >= s, and then
// writes used[w] = s. The host thread launches at most `ahead` waves past the last published one (default slots: launch
// s cannot start before wave s - slots is published anyway), so it never blocks inside a launch behind a wait that only
// the reaper can release; keep ahead x 5 stream operations well under the driver's launch queue.
class WaveChannel {
public:
    // relay: the relay arm's queues (0: the default arm); launch s waits for used[w] on the host, not on its stream,
    // and the application calls begin_compute(s) only once can_compute(s): streams share FIFO work queues (2 by default
    // for an MPS client), so a stream wait enqueued before the stream write that releases it can hold that write
    // behind itself.
    WaveChannel(uint32_t batch, uint32_t slots, uint32_t ahead = 0, unsigned relay = 0)
        : batch_(batch), n_(slots), ahead_(ahead ? ahead : slots), relay_(relay)
    {
        if (!batch || !slots) throw std::invalid_argument("wave channel: empty batch or slots");
        slot_ = PinnedHostGuard<WaveSlot>(slots, cudaHostAllocMapped);
        for (uint32_t w = 0; w < slots; w++) new (&slot_.ptr[w]) WaveSlot();
        req_ = PinnedHostGuard<Req>(size_t{slots} * batch, cudaHostAllocMapped);
        check_cu(cuMemHostGetDevicePointer(&d_slot_, slot_.ptr, 0), "wave slots device pointer");
        check_cu(cuMemHostGetDevicePointer(&d_req_, req_.ptr, 0), "wave requests device pointer");
        if (relay) {
            spans_ = PinnedHostGuard<CqSpans>(slots, cudaHostAllocMapped);
            for (uint32_t w = 0; w < slots; w++) new (&spans_.ptr[w]) CqSpans();
            span_ = PinnedHostGuard<CqSpan>(size_t{slots} * relay, cudaHostAllocMapped);
            check_cu(cuMemHostGetDevicePointer(&d_spans_, spans_.ptr, 0), "wave span headers device pointer");
            check_cu(cuMemHostGetDevicePointer(&d_span_, span_.ptr, 0), "wave spans device pointer");
        }
        scratch_ = CuDevicePtrGuard(2 * sizeof(uint32_t));
        check_cu(cuMemsetD32(scratch_.ptr, 0, 2), "wave scratch");
        const int prio = greatest_stream_priority();
        sub_ = StreamGuard(CU_STREAM_NON_BLOCKING, prio);
        comp_ = StreamGuard(CU_STREAM_NON_BLOCKING, prio);
        ret_ = StreamGuard(CU_STREAM_NON_BLOCKING, prio);
        rel_ = StreamGuard(CU_STREAM_NON_BLOCKING, prio);
        consumed_ = EventGuard(CU_EVENT_DISABLE_TIMING);
    }

    ~WaveChannel()
    {
        static constexpr uint32_t UNBLOCK_DRAIN_MS = 1000;
        if (drain_stream_nothrow(sub_.s) && drain_stream_nothrow(comp_.s) && drain_stream_nothrow(ret_.s) &&
            drain_stream_nothrow(rel_.s))
            return;
        for (uint32_t w = 0; w < n_; w++) {  // a wave never published: fail it, release every wait, then free
            slot_.ptr[w].host.err.store(UINT32_MAX, std::memory_order_relaxed);
            slot_.ptr[w].host.done.store(WAIT_RELEASE_ALL, std::memory_order_release);
            slot_.ptr[w].gpu.used.store(WAIT_RELEASE_ALL, std::memory_order_release);
        }
        drain_stream_nothrow(sub_.s, UNBLOCK_DRAIN_MS);
        drain_stream_nothrow(comp_.s, UNBLOCK_DRAIN_MS);
        drain_stream_nothrow(ret_.s, UNBLOCK_DRAIN_MS);
        if (drain_stream_nothrow(rel_.s, UNBLOCK_DRAIN_MS)) return;
        // CQ waits only the drive can release: a free may block on them, or pull the done words from under their writes.
        std::fprintf(stderr, "xmem::arbiter: wave channel destroyed with relay CQ waits pending; its memory is kept\n");
        slot_.ptr = nullptr, req_.ptr = nullptr, spans_.ptr = nullptr, span_.ptr = nullptr, scratch_.ptr = 0;
    }

    WaveChannel(const WaveChannel&) = delete;
    WaveChannel& operator=(const WaveChannel&) = delete;

    // The next wave is within `ahead` of the last published one (read from the done words in host memory, no CUDA call);
    // relay arm: and its slot's last consumer has ended.
    bool can_launch() const
    {
        const uint64_t s = launched_ + 1;
        if (relay_ && s > n_ && slot(s).gpu.used.load(std::memory_order_acquire) < s - n_) return false;
        return s <= ahead_ || slot(s - ahead_).host.done.load(std::memory_order_acquire) >= s - ahead_;
    }
    // Relay arm: begin_compute(s) may be called, the relay's done write of wave s (or of a later one) being enqueued or s
    // published by the host. Default arm: always. No CUDA call.
    bool can_compute(uint64_t s) const
    {
        return !relay_ || relayed() >= s || slot(s).host.done.load(std::memory_order_acquire) >= s;
    }
    // Wave s, after the consumer of the slot's last wave: launch(writer, sub_stream()) enqueues the deciding kernel and
    // returns its launch status. s is taken only if that succeeds, so a failed launch is retried as the same wave (its
    // wait, enqueued again, is the same). Returns 0, enqueuing nothing, while !can_launch(). One thread.
    template <class Launch> uint64_t launch_wave(Launch&& launch)
    {
        if (!can_launch()) return 0;
        const uint64_t s = launched_ + 1;
        WaveSlot& g = slot(s);
        if (s > n_ && !relay_)
            check_cu(cuStreamWaitValue64(sub_.s, dev(&g.gpu.used), s - n_, CU_STREAM_WAIT_VALUE_GEQ), "wave: wait used");
        const WaveWriter wv{reinterpret_cast<Req*>(d_req_) + (s % n_) * batch_, reinterpret_cast<uint32_t*>(dev(&g.gpu.k)),
                            reinterpret_cast<uint64_t*>(dev(&g.gpu.s)), reinterpret_cast<uint32_t*>(scratch_.ptr), batch_, s};
        check_rt(launch(wv, sub_.s), "wave: deciding kernel launch");
        launched_ = s;
        return s;
    }
    // The consumer of wave s runs on comp_stream() between these two.
    void begin_compute(uint64_t s) { wait_done(comp_.s, s); }
    void end_compute(uint64_t s) { write_used(comp_.s, s); }
    // Sensitivity arms: the consumer of wave s ran on comp_stream() without begin_compute, so it may read before done.
    // Its slot is retired on a stream of its own, after that consumer and done[w] >= s, so the next consumer never waits
    // for done; clear(stream) enqueues what the slot needs in between and returns its launch status.
    template <class Clear> void retire(uint64_t s, Clear&& clear)
    {
        check_cu(cuEventRecord(consumed_.e, comp_.s), "wave: consumer end");
        check_cu(cuStreamWaitEvent(ret_.s, consumed_.e, 0), "wave: retire after the consumer");
        wait_done(ret_.s, s);
        check_rt(clear(ret_.s), "wave: retire launch");
        write_used(ret_.s, s);
    }
    WaveView view(uint64_t s)
    {
        WaveSlot& g = slot(s);
        return {reinterpret_cast<const Req*>(d_req_) + (s % n_) * batch_, reinterpret_cast<uint64_t*>(dev(&g.host.done)),
                reinterpret_cast<uint32_t*>(dev(&g.host.err)), reinterpret_cast<uint32_t*>(dev(&g.gpu.k)), s,
                relay_ ? reinterpret_cast<const CqSpans*>(d_spans_) + s % n_ : nullptr,
                relay_ ? reinterpret_cast<const CqSpan*>(d_span_) + (s % n_) * relay_ : nullptr,
                reinterpret_cast<uint32_t*>(dev(&g.gpu.cq_bad))};
    }

    // Relay arm, before wave s's done write is enqueued: its i-th span, read by its consumer after done (relay_failed).
    void relay_span(uint64_t s, unsigned i, const CqSpan& x)
    {
        if (i >= relay_) throw std::logic_error("wave relay: more spans than queues");
        span_.ptr[(s % n_) * relay_ + i] = x;
        spans_.ptr[s % n_] = {s, i + 1};
    }
    // Relay arm, on a stream of its own (the issuing thread's): wait for CQ entry m at cq (flush: then make the peer
    // writes that reached the GPU before it visible, as the default arm's host flush does); write done[w] = s.
    void relay_wait(CUdeviceptr cq, cq_mark m, bool flush)
    {
        const unsigned how = (m.phase ? CU_STREAM_WAIT_VALUE_AND : CU_STREAM_WAIT_VALUE_NOR) | (flush ? CU_STREAM_WAIT_VALUE_FLUSH : 0);
        check_cu(cuStreamWaitValue32(rel_.s, cq + m.dw3_offset(), m.wait_value(), how), "wave relay: wait cq");
    }
    void relay_done(uint64_t s)
    {
        check_cu(cuStreamWriteValue64(rel_.s, dev(&slot(s).host.done), s, CU_STREAM_WRITE_VALUE_DEFAULT), "wave relay: write done");
        relayed_.store(s, std::memory_order_release);
    }

    WaveSlot* slots() const { return slot_.ptr; }                                         // for WaveDone
    const Req* requests(uint64_t s) const { return req_.ptr + (s % n_) * batch_; }  // host view of wave s's slot
    CUstream sub_stream() const { return sub_.s; }
    CUstream comp_stream() const { return comp_.s; }
    CUstream relay_stream() const { return rel_.s; }
    uint64_t launched() const { return launched_; }
    uint64_t relayed() const { return relayed_.load(std::memory_order_acquire); }  // the relay's last done write enqueued

private:
    void wait_done(CUstream st, uint64_t s)
    {
        check_cu(cuStreamWaitValue64(st, dev(&slot(s).host.done), s, CU_STREAM_WAIT_VALUE_GEQ), "wave: wait done");
    }
    void write_used(CUstream st, uint64_t s)
    {
        check_cu(cuStreamWriteValue64(st, dev(&slot(s).gpu.used), s, CU_STREAM_WRITE_VALUE_DEFAULT), "wave: write used");
    }
    WaveSlot& slot(uint64_t s) const { return slot_.ptr[s % n_]; }
    template <class T> CUdeviceptr dev(T* field) const
    {
        static_assert(sizeof(T) == sizeof(uint64_t) || sizeof(T) == sizeof(uint32_t), "a 32- or 64-bit word");
        return d_slot_ + (reinterpret_cast<const char*>(field) - reinterpret_cast<const char*>(slot_.ptr));
    }

    uint32_t batch_;
    uint32_t n_;
    uint32_t ahead_;
    unsigned relay_;  // queues
    uint64_t launched_ = 0;
    std::atomic<uint64_t> relayed_{0};  // relay arm: the last wave whose done write is enqueued
    // Memory before streams: the streams are destroyed, after their drain, before the memory they wait on.
    PinnedHostGuard<WaveSlot> slot_;
    PinnedHostGuard<Req> req_;
    PinnedHostGuard<CqSpans> spans_;  // relay arm: per slot
    PinnedHostGuard<CqSpan> span_;    // relay arm: per slot, one per queue
    CUdeviceptr d_slot_ = 0;
    CUdeviceptr d_req_ = 0;
    CUdeviceptr d_spans_ = 0, d_span_ = 0;
    CuDevicePtrGuard scratch_;
    StreamGuard sub_;
    StreamGuard comp_;
    StreamGuard ret_;      // retire()
    StreamGuard rel_;      // relay arm
    EventGuard consumed_;  // retire(): the consumer's end on comp_
};

// CqRelay's Ops (wave_relay.h) on a WaveChannel: cq[q] is the device address of queue q's CQ of `entries` entries;
// flush: the wave's last wait flushes the peer writes (CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES); data in VRAM need it
// on a GPU that does not order peer writes itself (CpuP2P refuses one with neither).
struct RelayOps {
    WaveChannel& ch;
    std::vector<CUdeviceptr> cq;
    uint32_t entries;
    bool flush;
    void span(uint64_t s, unsigned i, unsigned q, uint64_t first, uint32_t n)
    {
        ch.relay_span(s, i, {cq.at(q), entries, uint32_t(first), n});
    }
    void wait(unsigned q, cq_mark m, bool last) { ch.relay_wait(cq.at(q), m, flush && last); }
    void done(uint64_t s) { ch.relay_done(s); }
};

}  // namespace xmem::arbiter
