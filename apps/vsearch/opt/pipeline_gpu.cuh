// Private to vsearch.cu, included after pipeline_cuda.cuh. VSEARCH_PIPELINE=2 for the gpu arm (xmem direct):
// Jessie's V1 schedule (pipeline_schedule.h, two batches in flight, one read at a time) with the read done by GPU
// threads on their own stream, so the FAISS search of the next batch overlaps the current read.
//
// One xmem::device holds 2 x cap L1 slots: batch slot s reads into slots [s * cap, (s + 1) * cap). Slot j's VRAM is at
// l1 + j * PAGE and its PRPs are bus[j], bus[slots + j] (nvme_backend.cuh), so a slot offset is all the kernel needs.
// A slot is reused only after its batch retired (rerank and results done), and reads are issued one at a time.
//
// VSEARCH_FAISS_SYNC: stream (default) waits only for FAISS's default stream after a search, so an in-flight read kernel
// on our non-blocking stream does not hold it; device keeps V0's cudaDeviceSynchronize (for A/B and as a fallback).
#pragma once

// Build guard (~/README.md Safety Rules, 2026-12-16): a tree without the gpu-hang fix (system fence after each command
// entry, st.mmio doorbells in include/xmem/nvme.cuh and ptx.cuh) hangs the NVMe controller at depth > 8. The fix added
// xmem::mmio_store; an unpatched tree has no such function, so this file does not compile against it.
__device__ inline void gpu_pipe_requires_hang_fix(volatile uint32_t* p) { xmem::mmio_store(p, 0); }

// VSEARCH_READ_PRIORITY: high (default) creates the read stream (gpu V2) and the cache stream (xcache V2) at the
// context's greatest priority, so their pending blocks reach SMs before FAISS's; normal: the default priority, for A/B.
// A priority orders blocks waiting for an SM only: running blocks are not preempted and warps within an SM are not.
inline bool read_priority_high()
{
    const std::string p = xmem::env_str("VSEARCH_READ_PRIORITY", "high");
    if (p != "high" && p != "normal") throw std::runtime_error("VSEARCH_READ_PRIORITY must be high or normal");
    return p == "high";
}

inline xmem::arbiter::StreamGuard read_stream(bool high)
{
    int least = 0, greatest = 0;
    xmem::arbiter::check_cu(cuCtxGetStreamPriorityRange(&least, &greatest), "stream priority range");
    xmem::arbiter::StreamGuard g;
    xmem::arbiter::check_cu(cuStreamCreateWithPriority(&g.s, CU_STREAM_NON_BLOCKING, high ? greatest : least),
                            "read stream");
    return g;
}

__global__ void gpu_pipe_reads(xmem::cache c, const uint64_t* page, uint64_t n, unsigned depth, uint64_t page0,
                               uint64_t slot0, unsigned long long* failed)
{
    unsigned r = 0;
    xmem::nvme_queue* q = xmem::warp_queue(c.dev, depth, blockIdx.x * blockDim.x + threadIdx.x, r);
    if (!q) return;
    for (uint64_t j = r; j < n; j += depth)
        if (xmem::nvme_io(*q, c.dev.nsid[0], xmem::NVME_READ, c.dev.lba0[0] + (page0 + page[j]) * c.dev.lbas, c.dev.lbas,
                          c.dev.bus[slot0 + j], c.dev.bus[c.dev.slots + slot0 + j])) {
            atomicAdd(failed, 1ull);
            return;
        }
}

class gpu_pipe_reader {
public:
    gpu_pipe_reader(const xmem::drive_options& o, size_t cap, unsigned depth, uint64_t first)
        : cap_(cap), hw_(uint32_t(2 * cap), 0, 0, nullptr, o), depth_(depth), page0_(first / PAGE),
          d_page_{device_buffer<uint64_t>("gpu pipeline device page list 0", cap),
                  device_buffer<uint64_t>("gpu pipeline device page list 1", cap)},
          h_page_{pipeline_pinned<uint64_t>("gpu pipeline host page list 0", cap),
                  pipeline_pinned<uint64_t>("gpu pipeline host page list 1", cap)},
          d_failed_(device_buffer<unsigned long long>("gpu pipeline device failure count", 1)),
          h_failed_(pipeline_pinned<unsigned long long>("gpu pipeline host failure count", 1)),
          stream_(read_stream(read_priority_high())), done_(CU_EVENT_DISABLE_TIMING)
    {
        if (2 * cap > UINT32_MAX) throw std::runtime_error("gpu pipeline: 2 x BATCH x R slots must fit 32 bits");
        if (xmem::page_bytes(hw_.get()) != PAGE) throw std::runtime_error("gpu: XMEM_PAGE must be 4096");
        if (!depth || depth > hw_.get().dev.nq * xmem::IDS)
            throw std::runtime_error("gpu: VSEARCH_DEPTH from 1 to XMEM_QUEUES x 63");
        *h_failed_.ptr = 0;
    }

    char* destination(unsigned slot) const
    {
        return reinterpret_cast<char*>(hw_.get().l1) + size_t(slot) * cap_ * PAGE;
    }

    void start(unsigned slot, const plan& p)
    {
        if (busy_) throw std::logic_error("gpu pipeline: a read is already in flight");
        if (slot > 1) throw std::logic_error("gpu pipeline: slot out of range");
        const uint64_t n = p.page.size();
        if (n > cap_) throw std::logic_error("gpu pipeline: a plan larger than its slot");
        std::copy(p.page.begin(), p.page.end(), h_page_[slot].ptr);
        const auto st = reinterpret_cast<cudaStream_t>(stream_.s);
        started_ = now_ms();
        check_rt(cudaMemsetAsync(d_failed_.ptr, 0, sizeof(unsigned long long), st), "gpu pipeline: clear failures");
        if (n) {
            check_rt(cudaMemcpyAsync(d_page_[slot].ptr, h_page_[slot].ptr, n * sizeof(uint64_t), cudaMemcpyHostToDevice, st),
                     "gpu pipeline: page list to VRAM");
            const unsigned nq = hw_.get().dev.nq, t = nq * xmem::warp_queue_threads(depth_, nq);
            gpu_pipe_reads<<<(t + 127) / 128, std::min(t, 128u), 0, st>>>(hw_.get(), d_page_[slot].ptr, n, depth_, page0_,
                                                                       uint64_t(slot) * cap_, d_failed_.ptr);
            check_rt(cudaGetLastError(), "gpu pipeline: read kernel launch");
        }
        check_rt(cudaMemcpyAsync(h_failed_.ptr, d_failed_.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st),
                 "gpu pipeline: failures to host");
        xmem::arbiter::check_cu(cuEventRecord(done_.e, stream_.s), "gpu pipeline: record read completion");
        n_ = n;
        busy_ = true;
    }

    bool collect(uring_coordinator::result& out)
    {
        if (!busy_) throw std::logic_error("gpu pipeline: no read in flight");
        const CUresult status = cuEventQuery(done_.e);
        if (status == CUDA_ERROR_NOT_READY) return false;
        xmem::arbiter::check_cu(status, "gpu pipeline: query read completion");
        busy_ = false;
        if (*h_failed_.ptr) throw std::runtime_error("gpu: " + std::to_string(*h_failed_.ptr) + " reads failed or timed out");
        if (hw_.needs_p2p_flush())  // this GPU may show a completion before the data it follows
            xmem::arbiter::check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                               CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER), "gpu: flush peer writes");
        out.bytes = {n_ * PAGE, 0};
        out.elapsed_ms = now_ms() - started_;
        return true;
    }

    void drain()
    {
        if (busy_) xmem::arbiter::log_cu_err(cuEventSynchronize(done_.e), "gpu pipeline: drain the read after failure");
        busy_ = false;
    }

private:
    size_t cap_;
    xmem::device hw_;
    unsigned depth_;
    uint64_t page0_;
    xmem::arbiter::RtDeviceMem<uint64_t> d_page_[2];
    xmem::arbiter::PinnedHostGuard<uint64_t> h_page_[2];
    xmem::arbiter::RtDeviceMem<unsigned long long> d_failed_;
    xmem::arbiter::PinnedHostGuard<unsigned long long> h_failed_;
    xmem::arbiter::StreamGuard stream_;
    xmem::arbiter::EventGuard done_;
    uint64_t n_ = 0;
    double started_ = 0;
    bool busy_ = false;
};

// cuda_pipeline (pipeline_cuda.cuh) with the uring coordinator replaced by gpu_pipe_reader and an optional
// stream-only wait after FAISS. Every other step (copies, plan, rerank, retirement, checks) is the same.
class gpu_pipeline {
public:
    gpu_pipeline(const setup& s, const layout& l, uint64_t ntotal, const matrix& queries, const truth& gt,
                 faiss::Index& index, const float* device_queries, gpu_pipe_reader& reader, cudaStream_t faiss_stream,
                 bool device_sync, const pipeline_parameters& cfg)
        : s_(s), l_(l), ntotal_(ntotal), queries_(queries), gt_(gt), index_(index), d_queries_(device_queries),
          cfg_(cfg), reader_(reader), faiss_stream_(faiss_stream), device_sync_(device_sync),
          blocks_(queries.n / cfg.batch), metrics_(cfg.batches),
          slots_{{s.cap, cfg.batch * K, reader.destination(0)}, {s.cap, cfg.batch * K, reader.destination(1)}}
    {
        if (!cfg_.dump_path.empty()) dump_.open(cfg_.dump_path, cfg_.warm, cfg_.batches, cfg_.batch, blocks_, cfg_.candidates, K);
    }

    int run()
    {
        fprintf(stderr, "vsearch: pipeline_depth=2 arm=gpu faiss_sync=%s read_priority=%s\n", device_sync_ ? "device" : "stream",
                read_priority_high() ? "high" : "normal");
        pipeline_schedule schedule(2);
        try {
            run_pipeline_phase(schedule, cfg_.warm, 0, 0, *this);
            metrics_.start();
            run_pipeline_phase(schedule, cfg_.warm + cfg_.batches, metrics_.start_ms, cfg_.interval_ms, *this);
        } catch (...) {
            reader_.drain();
            xmem::arbiter::log_rt_err(cudaDeviceSynchronize(), "drain pipeline CUDA operations after failure");
            throw;
        }
        const double seconds = (now() - metrics_.start_ms) / 1e3;
        const auto& last = slots_[(cfg_.warm + cfg_.batches - 1) % 2];
        int bad = -1;
        if (cfg_.verify_mode == "sampled")
            verify_batch(verified_, false, last.cand.ptr, last.off.ptr, last.destination, where_, s_, l_, ntotal_, last.pages);
        if (cfg_.verify_mode.empty())
            bad = check(last.cand.ptr, last.off.ptr, last.destination, where_, s_, l_, ntotal_, last.pages);
        return metrics_.finish(seconds, s_, where_, cfg_.batch, cfg_.candidates, cfg_.nprobe, true,
                               cfg_.verify_mode, verified_, bad, dump_);
    }

    double now() const { return now_ms(); }

    void wait(double next, bool pending) const
    {
        if (pending) {
            std::this_thread::yield();
        } else if (next > now()) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(std::min(10.0, next - now())));
        }
    }

    void search(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        batch.start = now();
        allocation_stage("FAISS search (including GPU workspace)", 0, true, [&] {
            index_.search(int64_t(cfg_.batch), device_query_block(ticket), int64_t(cfg_.candidates),
                          batch.d_approx.ptr, batch.d_cand.ptr);
            if (device_sync_)
                check_rt(cudaDeviceSynchronize(), "FAISS candidate output completion");
            else
                check_rt(cudaStreamSynchronize(faiss_stream_), "FAISS candidate output completion (FAISS stream)");
        });
        batch.searched = now();
    }

    bool search_ready(batch_ticket) const { return true; }

    void copy_candidates(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        check_rt(cudaMemcpyAsync(batch.cand.ptr, batch.d_cand.ptr, s_.cap * sizeof(int64_t),
                                 cudaMemcpyDeviceToHost, batch.runtime_stream()), "pipeline candidates to host");
        batch.record();
    }

    bool candidates_ready(batch_ticket ticket) const { return slots_[ticket.slot].ready(); }

    void plan(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        make_plan(batch.cand.ptr, s_.cap, ntotal_, l_, batch.pages);
        if (!batch.pages.page.empty() && batch.pages.page.back() >= s_.len / PAGE)
            throw std::logic_error("a page outside the range");
        offsets(batch.pages, l_, where_, batch.off.ptr);
        check_rt(cudaMemcpyAsync(batch.d_off.ptr, batch.off.ptr, s_.cap * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, batch.runtime_stream()), "pipeline offsets to device");
        batch.record();
    }

    bool metadata_ready(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        if (!batch.ready()) return false;
        batch.planned = now();
        return true;
    }

    void read(batch_ticket ticket) { reader_.start(ticket.slot, slots_[ticket.slot].pages); }

    bool read_ready(batch_ticket ticket) { return reader_.collect(slots_[ticket.slot].read); }

    void rerank(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        batch.rerank_start = now();
        const uint64_t r = cfg_.candidates;
        const unsigned threads = std::min<unsigned>(256, unsigned(r + 31) / 32 * 32);
        const auto stream = batch.runtime_stream();
        ::rerank<<<unsigned(cfg_.batch), threads, r * 13, stream>>>(device_query_block(ticket), l_.dim,
            batch.d_cand.ptr, batch.d_off.ptr, batch.destination, unsigned(r), batch.d_top.ptr, batch.d_distances.ptr);
        check_rt(cudaGetLastError(), "pipeline rerank launch");
        check_rt(cudaMemcpyAsync(batch.top.ptr, batch.d_top.ptr, cfg_.batch * K * sizeof(int64_t),
                                 cudaMemcpyDeviceToHost, stream), "pipeline result IDs to host");
        check_rt(cudaMemcpyAsync(batch.distances.ptr, batch.d_distances.ptr, cfg_.batch * K * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream), "pipeline result distances to host");
        batch.record();
    }

    bool results_ready(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        if (!batch.ready()) return false;
        batch.finished = now();
        return true;
    }

    void retire(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        const bool warm = ticket.id < cfg_.warm;
        if (cfg_.verify_mode == "exhaustive")
            verify_batch(verified_, true, batch.cand.ptr, batch.off.ptr, batch.destination, where_, s_, l_, ntotal_, batch.pages);
        if (warm && !dump_) return;
        const score sum = collect_score(queries_, gt_, dump_, ticket.id, warm, cfg_.batch, cfg_.candidates,
                                        cfg_.tolerance, batch.cand.ptr, batch.top.ptr, batch.distances.ptr);
        if (warm) return;
        const double times[] = {batch.searched - batch.start, batch.planned - batch.searched,
                                batch.read.elapsed_ms, batch.finished - batch.rerank_start};
        metrics_.record(ticket.id - cfg_.warm, ticket.arrival, batch.start, batch.finished, times,
                        batch.pages.page.size(), batch.read.bytes.drive, batch.read.bytes.host, sum, cfg_.batch, true);
    }

private:
    const float* device_query_block(batch_ticket ticket) const
    {
        return d_queries_ + pipeline_query_block(ticket, blocks_) * cfg_.batch * l_.dim;
    }

    const setup& s_;
    const layout& l_;
    uint64_t ntotal_;
    const matrix& queries_;
    const truth& gt_;
    faiss::Index& index_;
    const float* d_queries_;
    const pipeline_parameters& cfg_;
    gpu_pipe_reader& reader_;
    cudaStream_t faiss_stream_;
    bool device_sync_;
    const place where_ = place::pages;
    uint64_t blocks_;
    run_measurements metrics_;
    result_dump dump_;
    verification verified_;
    pipeline_batch slots_[2];
};
