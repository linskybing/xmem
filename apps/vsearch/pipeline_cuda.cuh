// Private to vsearch.cu. Uses the driver's rerank, verifier and reporting functions.
#pragma once

template <class T>
static auto pipeline_pinned(const char* owner, size_t count)
{
    return allocation_stage(owner, count * sizeof(T), true, [=] { return xmem::arbiter::PinnedHostGuard<T>(count); });
}

struct pipeline_parameters {
    uint64_t batch, candidates, warm, batches, nprobe;
    double interval_ms, tolerance;
    std::string verify_mode, dump_path;
};

struct pipeline_batch {
    pipeline_batch(size_t cap, size_t top_count, char* destination)
        : destination(destination),
          cand(pipeline_pinned<int64_t>("pipeline host candidates", cap)),
          top(pipeline_pinned<int64_t>("pipeline host result IDs", top_count)),
          distances(pipeline_pinned<float>("pipeline host result distances", top_count)),
          off(pipeline_pinned<uint64_t>("pipeline host offsets", cap)),
          d_cand(device_buffer<int64_t>("pipeline device candidates", cap)),
          d_approx(device_buffer<float>("pipeline device FAISS distances", cap)),
          d_off(device_buffer<uint64_t>("pipeline device offsets", cap)),
          d_top(device_buffer<int64_t>("pipeline device result IDs", top_count)),
          d_distances(device_buffer<float>("pipeline device result distances", top_count)),
          stream(CU_STREAM_NON_BLOCKING), completion(CU_EVENT_DISABLE_TIMING)
    {
        pages.page.reserve(cap);
        pages.id.reserve(cap);
        pages.slot.reserve(cap);
        pages.rank.reserve(cap);
        pages.order.reserve(cap);
        reads.page.reserve(cap);
    }

    cudaStream_t runtime_stream() const { return reinterpret_cast<cudaStream_t>(stream.s); }

    void record() { xmem::arbiter::check_cu(cuEventRecord(completion.e, stream.s), "record pipeline slot completion"); }

    bool ready() const
    {
        const CUresult status = cuEventQuery(completion.e);
        if (status == CUDA_ERROR_NOT_READY) return false;
        xmem::arbiter::check_cu(status, "query pipeline slot completion");
        return true;
    }

    char* const destination;
    xmem::arbiter::PinnedHostGuard<int64_t> cand, top;
    xmem::arbiter::PinnedHostGuard<float> distances;
    xmem::arbiter::PinnedHostGuard<uint64_t> off;
    xmem::arbiter::RtDeviceMem<int64_t> d_cand;
    xmem::arbiter::RtDeviceMem<float> d_approx;
    xmem::arbiter::RtDeviceMem<uint64_t> d_off;
    xmem::arbiter::RtDeviceMem<int64_t> d_top;
    xmem::arbiter::RtDeviceMem<float> d_distances;
    xmem::arbiter::StreamGuard stream;
    xmem::arbiter::EventGuard completion;
    plan pages;
    plan reads;              // VSEARCH_URING_CACHE: the batch's pages not yet cached, read into read_to
    char* read_to = nullptr;
    uring_coordinator::result read{};
    double start = 0, searched = 0, planned = 0, rerank_start = 0, finished = 0;
};

class cuda_pipeline {
public:
    cuda_pipeline(const setup& s, const layout& l, uint64_t ntotal, const matrix& queries,
                  const truth& gt, faiss::Index& index, const float* device_queries,
                  CUcontext context, uring_reader& reader, const pipeline_parameters& cfg)
        : s_(s), l_(l), ntotal_(ntotal), queries_(queries), gt_(gt), index_(index), d_queries_(device_queries),
          cfg_(cfg), where_(reader.where()), blocks_(queries.n / cfg.batch), metrics_(cfg.batches),
          second_(device_buffer<char>("pipeline second device staging allocation",
                                      s.cap * (where_ == place::pages ? PAGE : l.record))),
          slots_{{s.cap, cfg.batch * K, reader.destination()}, {s.cap, cfg.batch * K, second_.ptr}},
          cache_(make_uring_cache(s, l, ntotal, where_)), coordinator_(reader, context)
    {
        if (!cfg_.dump_path.empty()) dump_.open(cfg_.dump_path, cfg_.warm, cfg_.batches, cfg_.batch, blocks_, cfg_.candidates, K);
    }

    int run()
    {
        fprintf(stderr, "vsearch: pipeline_depth=2\n");
        pipeline_schedule schedule(2);
        try {
            run_pipeline_phase(schedule, cfg_.warm, 0, 0, *this);
            metrics_.start();
            run_pipeline_phase(schedule, cfg_.warm + cfg_.batches, metrics_.start_ms, cfg_.interval_ms, *this);
        } catch (...) {
            coordinator_.join();
            xmem::arbiter::log_rt_err(cudaDeviceSynchronize(), "drain pipeline CUDA operations after failure");
            throw;
        }
        const double seconds = (now() - metrics_.start_ms) / 1e3;
        const auto& last = slots_[(cfg_.warm + cfg_.batches - 1) % 2];
        int bad = -1;
        if (cfg_.verify_mode == "sampled")
            verify_batch(verified_, false, last.cand.ptr, last.off.ptr, vectors(last),
                         where_, s_, l_, ntotal_, last.pages, cached_bytes());
        if (cfg_.verify_mode.empty())
            bad = check(last.cand.ptr, last.off.ptr, vectors(last), where_, s_, l_, ntotal_, last.pages, cached_bytes());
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
            // The deployed FAISS stream API and implementation are version dependent.
            // Keep V0's device-wide barrier before handing candidate outputs to our stream.
            check_rt(cudaDeviceSynchronize(), "FAISS candidate output completion");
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
        if (cache_) batch.read_to = cache_->admit(batch.pages, l_, batch.reads, batch.off.ptr);
        else offsets(batch.pages, l_, where_, batch.off.ptr);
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

    void read(batch_ticket ticket)
    {
        const auto& batch = slots_[ticket.slot];
        if (cache_) coordinator_.start(ticket, batch.reads, batch.read_to);
        else coordinator_.start(ticket, batch.pages, batch.destination);
    }

    bool read_ready(batch_ticket ticket) { return coordinator_.collect(ticket, slots_[ticket.slot].read); }

    void rerank(batch_ticket ticket)
    {
        auto& batch = slots_[ticket.slot];
        batch.rerank_start = now();
        const uint64_t r = cfg_.candidates;
        const unsigned threads = std::min<unsigned>(256, unsigned(r + 31) / 32 * 32);
        const auto stream = batch.runtime_stream();
        ::rerank<<<unsigned(cfg_.batch), threads, r * 13, stream>>>(device_query_block(ticket), l_.dim,
            batch.d_cand.ptr, batch.d_off.ptr, vectors(batch), unsigned(r), batch.d_top.ptr, batch.d_distances.ptr);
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
        const bool exhaustive = cfg_.verify_mode == "exhaustive";
        if (exhaustive)
            verify_batch(verified_, true, batch.cand.ptr, batch.off.ptr, vectors(batch),
                         where_, s_, l_, ntotal_, batch.pages, cached_bytes());
        if (warm && !dump_) return;
        const score sum = collect_score(queries_, gt_, dump_, ticket.id, warm, cfg_.batch, cfg_.candidates,
                                        cfg_.tolerance, batch.cand.ptr, batch.top.ptr, batch.distances.ptr);
        if (warm) return;
        const double times[] = {batch.searched - batch.start, batch.planned - batch.searched,
                                batch.read.elapsed_ms, batch.finished - batch.rerank_start};
        metrics_.record(ticket.id - cfg_.warm, ticket.arrival, batch.start, batch.finished, times,
                        (cache_ ? batch.reads : batch.pages).page.size(), batch.read.bytes.drive, batch.read.bytes.host, sum, cfg_.batch, true);
    }

private:
    // Where the re-rank finds a batch's vectors: the cache, or the batch's own slot.
    const char* vectors(const pipeline_batch& b) const { return cache_ ? cache_->base() : b.destination; }
    uint64_t cached_bytes() const { return cache_ ? cache_->bytes() : 0; }  // 0: the checks take the plan's extent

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
    place where_;
    uint64_t blocks_;
    run_measurements metrics_;
    result_dump dump_;
    verification verified_;
    xmem::arbiter::RtDeviceMem<char> second_;
    pipeline_batch slots_[2];
    std::unique_ptr<uring_page_cache> cache_;  // before the coordinator, so it outlives the reads into it
    uring_coordinator coordinator_;  // joined before any slot or destination is destroyed
};
