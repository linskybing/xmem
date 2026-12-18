// xmem::ssd_reader, a split::reader over a stream's home (xmem/stream.h).
#pragma once
#include "xmem/stream.h"
#include "xmem/nvme/queue_pair.h"
#include "xmem/split/split_run.cuh"

namespace xmem {

// Reader over a stream's SSD home [0, homes.ssd) driven by host-issued NVMe P2P on xmem::device stream queues
// into the stream's alternating pinned VRAM transfer page sets, a layer ahead.
template <class T> class ssd_reader : public split::reader {
public:
    using compute_fn = std::function<void(uint64_t group, const T* vram_ptr, uint64_t count, cudaStream_t stream)>;

    ssd_reader(const stream<T>& s, cudaStream_t compute_stream, compute_fn compute)
        : rec_(detail::stream_state(s)), compute_stream_(compute_stream), compute_(std::move(compute)),
          set_done_{split::detail::event(false), split::detail::event(false)}, last_(false)
    {
        if (!rec_ || !rec_->opened || !rec_->place.ssd || !rec_->dev)
            throw std::invalid_argument("xmem::ssd_reader: opened stream with SSD home on a live real-SSD store required");
        if (!compute_stream_ || !compute_)
            throw std::invalid_argument("xmem::ssd_reader: non-null compute stream and callback required");
        dev_ = rec_->dev;
        if (!dev_->stream_queue_count())
            throw std::invalid_argument("xmem::ssd_reader: store has 0 stream queues (set XMEM_STREAM_QUEUES >= 1)");
        const uint32_t nd = dev_->drive_count();
        const uint32_t nq = dev_->stream_queue_count();
        qstate_.resize(static_cast<size_t>(nd) * nq);
        for (uint32_t d = 0; d < nd; d++)
            for (uint32_t q = 0; q < nq; q++) {
                const auto& qi = dev_->stream_queue(d, q);
                q_state& qs = qstate_[static_cast<size_t>(d) * nq + q];
                qs.qp.sq = qi.sq, qs.qp.cq = qi.cq, qs.qp.sq_db = qi.sq_db, qs.qp.cq_db = qi.cq_db;
                for (unsigned id = 0; id < IDS; id++)
                    qs.freeid[id] = id;
            }
        drives_.resize(nd);
        for (uint32_t d = 0; d < nd; d++) {
            drives_[d].nsid = dev_->drive_nsid(d);
            drives_[d].extent = dev_->stream_extent(d);
            drives_[d].cmds.reserve(256);
        }
        g_lo_ = 0, g_hi_ = std::min<uint64_t>(1, rec_->groups);
        try {
            workers_.reserve(nd);
            for (uint32_t d = 0; d < nd; d++)
                workers_.emplace_back([this, d] { serve_drive(d); });
        } catch (...) {
            {
                std::lock_guard<std::mutex> g(mu_);
                stop_ = true;
            }
            work_cv_.notify_all();
            for (auto& t : workers_)
                if (t.joinable())
                    t.join();
            throw;
        }
    }

    ~ssd_reader() override
    {
        if (round_active_)
            (void) wait_nvme_round();
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        work_cv_.notify_all();
        for (auto& t : workers_)
            if (t.joinable())
                t.join();
    }
    ssd_reader(const ssd_reader&) = delete;
    ssd_reader& operator=(const ssd_reader&) = delete;

    void set_groups(uint64_t g_lo, uint64_t g_hi)
    {
        if (g_lo > g_hi || g_hi > rec_->groups)
            throw std::out_of_range("xmem::ssd_reader: group range out of bounds");
        g_lo_ = g_lo, g_hi_ = g_hi;
    }

    // Writes host_src bytes for group g's SSD units [u_lo, u_hi) directly to the stream's NVMe pages.
    void stage(uint64_t g, const T* host_src, uint64_t u_lo, uint64_t u_hi)
    {
        if (!rec_->opened || !rec_->dev)
            throw std::runtime_error("xmem::ssd_reader: store closed");
        if (g >= rec_->groups || u_lo > u_hi || u_hi > rec_->place.ssd)
            throw std::out_of_range("xmem::ssd_reader: stage range out of bounds");
        if (u_lo == u_hi)
            return;
        if (!host_src)
            throw std::invalid_argument("xmem::ssd_reader: null host_src");
        if ((u_lo * rec_->unit_bytes) % rec_->page_bytes != 0)
            throw std::invalid_argument("xmem::ssd_reader: stage u_lo byte offset must be page-aligned");
        pref_.valid = false;
        if (round_active_) {
            (void) wait_nvme_round();
            round_active_ = false;
        }
        detail::stream_ck(cudaEventSynchronize(set_done_[0].get()), "ssd_reader stage sync");
        const uint64_t n_bytes = (u_hi - u_lo) * rec_->unit_bytes;
        const uint64_t n_pages = detail::ceil_div_u64(n_bytes, rec_->page_bytes);
        const uint64_t first_pg = g * rec_->ssd_pages_per_group + (u_lo * rec_->unit_bytes) / rec_->page_bytes;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(host_src);
        std::vector<uint8_t> pad(rec_->xfer_slots * rec_->page_bytes, 0);
        for (uint64_t done = 0; done < n_pages; done += rec_->xfer_slots) {
            const uint64_t m = std::min(rec_->xfer_slots, n_pages - done);
            const uint64_t off = done * rec_->page_bytes;
            const uint64_t take = std::min<uint64_t>(m * rec_->page_bytes, n_bytes - off);
            std::memcpy(pad.data(), src + off, take);
            if (take < m * rec_->page_bytes)
                std::memset(pad.data() + take, 0, m * rec_->page_bytes - take);
            detail::stream_ck(cudaMemcpy(rec_->xfer_vram[0], pad.data(), m * rec_->page_bytes, cudaMemcpyHostToDevice),
                              "ssd_reader stage H2D");
            detail::stream_ck(cudaStreamSynchronize(nullptr), "ssd_reader stage H2D sync");  // pageable H2D returns before DMA lands
            detail::range_plan rp;
            rp.spans.push_back({g, first_pg + done, m, 0, 0, 0});
            rp.total_pages = m;
            launch_nvme_round(rp, 0, NVME_WRITE);
            const uint64_t errs = wait_nvme_round();
            round_active_ = false;
            if (errs)
                throw std::runtime_error("xmem::ssd_reader: NVMe write error count " + std::to_string(errs));
        }
    }

    // Starts NVMe P2P reads for [g_lo, g_hi) x [lo, hi) into the alternate transfer page set.
    void prefetch(uint64_t g_lo, uint64_t g_hi, long lo, long hi)
    {
        if (!rec_->opened || !rec_->dev)
            throw std::runtime_error("xmem::ssd_reader: store closed");
        if (g_lo > g_hi || g_hi > rec_->groups || lo < 0 || hi < lo || static_cast<uint64_t>(hi) > rec_->place.ssd)
            throw std::out_of_range("xmem::ssd_reader: prefetch range out of bounds");
        pref_.valid = false;
        if (round_active_) {
            (void) wait_nvme_round();
            round_active_ = false;
        }
        if (hi == lo || g_lo == g_hi)
            return;
        const int set = active_ ^ 1;
        const detail::range_plan rp = detail::plan_ssd_range(
            *rec_, g_lo, g_hi, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi), rec_->page_bytes, 0, rec_->ssd_pages_per_group);
        if (rp.total_pages > rec_->xfer_slots)
            throw std::out_of_range("xmem::ssd_reader: round pages exceed transfer_slots()");
        detail::stream_ck(cudaEventSynchronize(set_done_[set].get()), "ssd_reader wait transfer set");
        launch_nvme_round(rp, set, NVME_READ);
        pref_ = {true, set, g_lo, g_hi, lo, hi, rp};
    }

    void start(long lo, long hi, bool timed) override
    {
        if (!rec_->opened || !rec_->dev)
            throw std::runtime_error("xmem::ssd_reader: store closed");
        if (hi > lo && g_hi_ > g_lo_ && (lo < 0 || static_cast<uint64_t>(hi) > rec_->place.ssd))
            throw std::out_of_range("xmem::ssd_reader: unit range out of bounds");
        if (timed && !from_)
            from_ = std::make_unique<split::detail::event>(true), to_ = std::make_unique<split::detail::event>(true);
        const double t0 = timed ? steady_seconds() : 0.0;
        if (hi > lo && g_hi_ > g_lo_) {
            const bool hit = pref_.valid && pref_.g_lo == g_lo_ && pref_.g_hi == g_hi_ && pref_.lo == lo && pref_.hi == hi;
            int set = active_ ^ 1;
            detail::range_plan rp;
            if (hit) {
                set = pref_.set;
                rp = std::move(pref_.plan);
                pref_.valid = false;
            } else {
                pref_.valid = false;
                rp = detail::plan_ssd_range(
                    *rec_, g_lo_, g_hi_, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi), rec_->page_bytes, 0, rec_->ssd_pages_per_group);
                if (rp.total_pages > rec_->xfer_slots)
                    throw std::out_of_range("xmem::ssd_reader: round pages exceed transfer_slots()");
                if (round_active_) {
                    (void) wait_nvme_round();
                    round_active_ = false;
                }
                detail::stream_ck(cudaEventSynchronize(set_done_[set].get()), "ssd_reader wait transfer set");
                launch_nvme_round(rp, set, NVME_READ);
            }
            const uint64_t errs = wait_nvme_round();
            round_active_ = false;
            if (errs)
                throw std::runtime_error("xmem::ssd_reader: NVMe read error count " + std::to_string(errs));
            if (dev_->needs_p2p_flush())
                detail::stream_ck(cudaDeviceFlushGPUDirectRDMAWrites(cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
                                                                     cudaFlushGPUDirectRDMAWritesToOwner),
                                  "cudaDeviceFlushGPUDirectRDMAWrites");
            active_ = set;
            if (timed) {
                host_wait_s_ = std::max(0.0, steady_seconds() - t0);
                detail::stream_ck(cudaEventRecord(from_->get(), compute_stream_), "ssd_reader timer start");
            }
            uint8_t* const vptr = rec_->xfer_vram[set];
            for (const auto& sp : rp.spans) {
                const T* gptr = reinterpret_cast<const T*>(static_cast<const void*>(vptr + sp.slot0 * rec_->page_bytes + sp.byte_off));
                compute_(sp.g, gptr, sp.n_units, compute_stream_);
            }
            detail::stream_ck(cudaEventRecord(set_done_[set].get(), compute_stream_), "ssd_reader set done");
            if (timed)
                detail::stream_ck(cudaEventRecord(to_->get(), compute_stream_), "ssd_reader timer end");
        } else {
            if (round_active_) {
                (void) wait_nvme_round();
                round_active_ = false;
            }
            pref_.valid = false;
            if (timed) {
                host_wait_s_ = 0.0;
                detail::stream_ck(cudaEventRecord(from_->get(), compute_stream_), "ssd_reader timer start");
                detail::stream_ck(cudaEventRecord(to_->get(), compute_stream_), "ssd_reader timer end");
            }
        }
        detail::stream_ck(cudaEventRecord(last_.get(), compute_stream_), "ssd_reader last");
        started_ = true;
    }

    bool finished() override { return !started_ || split::detail::event_ready(last_.get()); }

    double took() override
    {
        if (!from_)
            return std::numeric_limits<double>::quiet_NaN();
        return host_wait_s_ + split::detail::elapsed(*from_, *to_);
    }

private:
    struct cmd {
        uint64_t local_page = 0;
        uint32_t slot = 0;
    };
    struct drive_round {
        uint32_t nsid = 0;
        lba_extent extent{};
        std::vector<cmd> cmds;
    };
    struct q_state {
        queue_pair<QD> qp;
        unsigned nfree = IDS;
        unsigned freeid[IDS] = {};
        uint8_t busy[IDS] = {};
    };
    struct prefetch_state {
        bool valid = false;
        int set = 0;
        uint64_t g_lo = 0, g_hi = 0;
        long lo = 0, hi = 0;
        detail::range_plan plan;
    };

    void launch_nvme_round(const detail::range_plan& rp, int set, uint8_t op)
    {
        const uint32_t nd = static_cast<uint32_t>(drives_.size());
        for (auto& dr : drives_)
            dr.cmds.clear();
        for (const auto& sp : rp.spans) {
            for (uint64_t k = 0; k < sp.pages; k++) {
                const uint64_t spage = rec_->ssd_page_base + sp.page0 + k;
                const uint32_t d = static_cast<uint32_t>(spage % nd);
                const uint64_t local = spage / nd;
                if (!drives_[d].extent.contains(local))
                    throw std::out_of_range("xmem::ssd_reader: page outside partition extent");
                drives_[d].cmds.push_back({local, static_cast<uint32_t>(sp.slot0 + k)});
            }
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            round_op_ = op;
            round_set_ = set;
            round_errs_ = 0;
            round_left_ = static_cast<int>(nd);
            round_seq_++;
            round_active_ = true;
        }
        work_cv_.notify_all();
    }

    uint64_t wait_nvme_round()
    {
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [&] { return round_left_ == 0; });
        return round_errs_;
    }

    bool post_one(uint32_t d, uint32_t q, unsigned id, const cmd& c)
    {
        const auto& qi = dev_->stream_queue(d, q);
        q_state& qs = qstate_[static_cast<size_t>(d) * dev_->stream_queue_count() + q];
        const drive_round& dr = drives_[d];
        if (!dr.extent.contains(c.local_page))
            return false;
        const uint64_t slot_bus = rec_->xfer_bus[round_set_][static_cast<size_t>(d) * rec_->xfer_slots + c.slot];
        const unsigned pieces = static_cast<unsigned>(rec_->page_bytes / MPS);
        uint64_t prp2 = 0;
        if (pieces == 2) {
            prp2 = slot_bus + MPS;
        } else if (pieces > 2) {
            uint64_t* const list = qi.prp_host[id];
            for (unsigned k = 1; k < pieces; k++)
                list[k - 1] = slot_bus + static_cast<uint64_t>(k) * MPS;
            prp2 = qi.prp_bus[id];
        }
        nvme_rw_entry(qs.qp.entry(), round_op_, id, dr.nsid, slot_bus, prp2, dr.extent.lba(c.local_page), dr.extent.lbas);
        return true;
    }

    uint64_t run_drive(uint32_t d)
    {
        const std::vector<cmd>& cmds = drives_[d].cmds;
        const size_t n = cmds.size();
        if (!n)
            return 0;
        if (dead_.load())
            return n;
        const uint32_t nq = dev_->stream_queue_count();
        std::vector<size_t> next(nq);
        size_t live = 0, issued = 0;
        uint64_t errs = 0;
        auto fill = [&](uint32_t q) {
            q_state& qs = qstate_[static_cast<size_t>(d) * nq + q];
            bool any = false;
            while (next[q] < n && qs.nfree) {
                const unsigned id = qs.freeid[--qs.nfree];
                qs.busy[id] = 1;
                if (!post_one(d, q, id, cmds[next[q]])) {
                    qs.busy[id] = 0;
                    qs.freeid[qs.nfree++] = id;
                    dead_ = true;
                    break;
                }
                next[q] += nq;
                live++, issued++, any = true;
            }
            if (any)
                qs.qp.kick();
        };
        for (uint32_t q = 0; q < nq; q++) {
            next[q] = q;
            fill(q);
            if (dead_.load())
                return errs + live + (n - issued);
        }
        auto last = std::chrono::steady_clock::now();
        while (live || issued < n) {
            if (dead_.load())
                return errs + live + (n - issued);
            bool any = false;
            for (uint32_t q = 0; q < nq; q++) {
                q_state& qs = qstate_[static_cast<size_t>(d) * nq + q];
                unsigned got = 0;
                uint32_t dw3 = 0;
                while (qs.qp.next(dw3)) {
                    const unsigned id = dw3 & 0xffffu;
                    if (id >= IDS || !qs.busy[id]) {  // unknown or duplicate id: distrust controller
                        dead_ = true;
                        return errs + live + (n - issued) + 1;
                    }
                    qs.busy[id] = 0;
                    qs.freeid[qs.nfree++] = id;
                    if (dw3 >> 17)
                        errs++;
                    live--, got++;
                }
                if (got) {
                    qs.qp.ack();
                    fill(q);
                    any = true;
                }
            }
            if (any)
                last = std::chrono::steady_clock::now();
            else if (std::chrono::steady_clock::now() - last > std::chrono::nanoseconds(TIMEOUT_NS)) {
                dead_ = true;
                return errs + live + (n - issued);
            }
        }
        return errs;
    }

    void serve_drive(uint32_t d)
    {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_cv_.wait(lk, [&] { return stop_ || round_seq_ > seen; });
                if (stop_ && round_seq_ <= seen)
                    return;
                seen = round_seq_;
            }
            const uint64_t e = run_drive(d);
            std::lock_guard<std::mutex> g(mu_);
            round_errs_ += e;
            if (--round_left_ == 0)
                idle_cv_.notify_all();
        }
    }

    std::shared_ptr<detail::stream_record> rec_;
    device* dev_ = nullptr;
    cudaStream_t compute_stream_;
    compute_fn compute_;
    uint64_t g_lo_ = 0, g_hi_ = 0;
    prefetch_state pref_;
    int active_ = 0;
    bool started_ = false;
    double host_wait_s_ = 0.0;
    split::detail::event set_done_[2], last_;
    std::unique_ptr<split::detail::event> from_, to_;

    std::vector<drive_round> drives_;
    std::vector<q_state> qstate_;
    std::vector<std::thread> workers_;
    std::atomic<bool> dead_{false};
    std::mutex mu_;
    std::condition_variable work_cv_, idle_cv_;
    uint64_t round_seq_ = 0, round_errs_ = 0;
    int round_left_ = 0, round_set_ = 0;
    uint8_t round_op_ = NVME_READ;
    bool round_active_ = false;
    bool stop_ = false;
};

}  // namespace xmem
