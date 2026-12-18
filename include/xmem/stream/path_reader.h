// xmem::path_reader, a split::reader over a stream's home (xmem/stream.h).
#pragma once
#include "xmem/stream.h"
#include "xmem/paths/path.h"
#include "xmem/split/split_run.cuh"

namespace xmem {

// Reader over a stream's SSD home [0, homes.ssd) backed by any xmem::path plugin (e.g. emu or rdma).
template <class T> class path_reader : public split::reader {
public:
    using compute_fn = std::function<void(uint64_t group, const T* vram_ptr, uint64_t count, cudaStream_t stream)>;

    path_reader(const stream<T>& s, path& p, cudaStream_t compute_stream, uint64_t max_round_slots, compute_fn compute,
                uint64_t page_base = 0)
        : rec_(detail::stream_state(s)), path_(p), writable_(dynamic_cast<writable*>(&p)), compute_stream_(compute_stream),
          caps_(p.capabilities()), max_slots_(max_round_slots), page_base_(page_base), compute_(std::move(compute)),
          set_done_{split::detail::event(false), split::detail::event(false)}, last_(false)
    {
        if (!rec_ || !rec_->opened || !rec_->place.ssd)
            throw std::invalid_argument("xmem::path_reader: opened stream with an SSD home required");
        if (!compute_stream_ || !compute_)
            throw std::invalid_argument("xmem::path_reader: non-null compute stream and callback required");
        const uint64_t total_pages = page_base_ + rec_->groups * ssd_pages_per_group();
        if (total_pages > caps_.pages)
            throw std::out_of_range("xmem::path_reader: stream SSD extent exceeds path pages");
        if (!max_slots_ || max_slots_ > caps_.slots || max_slots_ > caps_.batch)
            throw std::invalid_argument("xmem::path_reader: max_round_slots must fit path slots and batch");
        two_halves_ = caps_.slots >= 2 * max_slots_;
        g_lo_ = 0, g_hi_ = std::min<uint64_t>(1, rec_->groups);
        for (int b = 0; b < 2; b++) {
            if (caps_.dest == dest::host) {
                uint8_t* ptr = nullptr;
                detail::stream_ck(cudaMalloc(&ptr, max_slots_ * caps_.page_bytes), "path_reader VRAM buffer");
                vram_buf_[b].reset(ptr);
            }
        }
    }

    ~path_reader() override
    {
        if (in_flight_)
            (void) path_.wait();
    }
    path_reader(const path_reader&) = delete;
    path_reader& operator=(const path_reader&) = delete;

    uint64_t ssd_pages_per_group() const { return detail::ceil_div_u64(rec_->place.ssd * rec_->unit_bytes, caps_.page_bytes); }

    void set_groups(uint64_t g_lo, uint64_t g_hi)
    {
        if (g_lo > g_hi || g_hi > rec_->groups)
            throw std::out_of_range("xmem::path_reader: group range out of bounds");
        g_lo_ = g_lo, g_hi_ = g_hi;
    }

    // Populates the path backing store from host memory for group g's units [u_lo, u_hi) (SSD home relative).
    void stage(uint64_t g, const T* host_src, uint64_t u_lo, uint64_t u_hi)
    {
        if (!rec_->opened)
            throw std::system_error(make_error_code(errc::usage), "xmem::path_reader: store closed");
        if (!writable_)
            throw std::runtime_error("xmem::path_reader: path is not writable");
        if (g >= rec_->groups || u_lo > u_hi || u_hi > rec_->place.ssd)
            throw std::out_of_range("xmem::path_reader: stage range out of bounds");
        if (u_lo == u_hi)
            return;
        if (!host_src)
            throw std::invalid_argument("xmem::path_reader: null host_src");
        if ((u_lo * rec_->unit_bytes) % caps_.page_bytes != 0)
            throw std::invalid_argument("xmem::path_reader: stage u_lo byte offset must be page-aligned");
        if (in_flight_) {
            (void) path_.wait();
            in_flight_ = false;
        }
        pref_.valid = false;
        detail::stream_ck(cudaEventSynchronize(set_done_[0].get()), "path_reader stage sync 0");
        detail::stream_ck(cudaEventSynchronize(set_done_[1].get()), "path_reader stage sync 1");
        const uint64_t n_bytes = (u_hi - u_lo) * rec_->unit_bytes;
        const uint64_t p0 = page_base_ + g * ssd_pages_per_group() + (u_lo * rec_->unit_bytes) / caps_.page_bytes;
        const uint64_t n_pages = detail::ceil_div_u64(n_bytes, caps_.page_bytes);
        const uint64_t chunk_cap = std::min<uint64_t>(caps_.batch, caps_.slots);
        std::vector<uint8_t> scratch;
        if (caps_.dest == dest::gpu)
            scratch.resize(caps_.page_bytes);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(host_src);
        for (uint64_t done = 0; done < n_pages; done += chunk_cap) {
            const uint64_t m = std::min(chunk_cap, n_pages - done);
            std::vector<move> moves(m);
            for (uint64_t k = 0; k < m; k++) {
                const uint64_t off = (done + k) * caps_.page_bytes;
                const uint64_t take = std::min<uint64_t>(caps_.page_bytes, n_bytes - off);
                uint8_t* slot = path_.slots() + k * caps_.page_bytes;
                if (caps_.dest == dest::host) {
                    std::memcpy(slot, src + off, take);
                    if (take < caps_.page_bytes)
                        std::memset(slot + take, 0, caps_.page_bytes - take);
                } else {
                    std::memcpy(scratch.data(), src + off, take);
                    if (take < caps_.page_bytes)
                        std::memset(scratch.data() + take, 0, caps_.page_bytes - take);
                    detail::stream_ck(cudaMemcpy(slot, scratch.data(), caps_.page_bytes, cudaMemcpyHostToDevice),
                                      "path_reader stage H2D");
                }
                moves[k] = {p0 + done + k, static_cast<uint32_t>(k)};
            }
            if (caps_.dest == dest::gpu)  // pageable H2D cudaMemcpy <= 64 KiB returns before DMA lands in VRAM
                detail::stream_ck(cudaStreamSynchronize(nullptr), "path_reader stage H2D sync");
            writable_->write(moves.data(), moves.size());
            if (path_.wait() != 0)
                throw std::runtime_error("xmem::path_reader: stage write failed");
        }
    }

    // Starts an asynchronous path::read for [g_lo, g_hi) x [lo, hi) ahead of start().
    void prefetch(uint64_t g_lo, uint64_t g_hi, long lo, long hi)
    {
        if (!rec_->opened)
            throw std::system_error(make_error_code(errc::usage), "xmem::path_reader: store closed");
        if (g_lo > g_hi || g_hi > rec_->groups || lo < 0 || hi < lo || static_cast<uint64_t>(hi) > rec_->place.ssd)
            throw std::out_of_range("xmem::path_reader: prefetch range out of bounds");
        pref_.valid = false;
        drain_inflight();
        if (hi == lo || g_lo == g_hi)
            return;
        const int set = two_halves_ ? (active_ ^ 1) : 0;
        const detail::range_plan rp = detail::plan_ssd_range(
            *rec_, g_lo, g_hi, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi), caps_.page_bytes, page_base_, ssd_pages_per_group());
        if (rp.total_pages > max_slots_)
            throw std::out_of_range("xmem::path_reader: round pages exceed max_round_slots");
        detail::stream_ck(cudaEventSynchronize(set_done_[set].get()), "path_reader wait set");
        issue_read(rp, set);
        pref_ = {true, set, g_lo, g_hi, lo, hi, rp};
    }

    void start(long lo, long hi, bool timed) override
    {
        if (!rec_->opened)
            throw std::system_error(make_error_code(errc::usage), "xmem::path_reader: store closed");
        if (hi > lo && g_hi_ > g_lo_ && (lo < 0 || static_cast<uint64_t>(hi) > rec_->place.ssd))
            throw std::out_of_range("xmem::path_reader: unit range out of bounds");
        if (timed && !from_)
            from_ = std::make_unique<split::detail::event>(true), to_ = std::make_unique<split::detail::event>(true);
        const double t0 = timed ? steady_seconds() : 0.0;
        if (hi > lo && g_hi_ > g_lo_) {
            const bool hit = pref_.valid && pref_.g_lo == g_lo_ && pref_.g_hi == g_hi_ && pref_.lo == lo && pref_.hi == hi;
            int set = two_halves_ ? (active_ ^ 1) : 0;
            detail::range_plan rp;
            if (hit) {
                set = pref_.set;
                rp = std::move(pref_.plan);
                pref_.valid = false;
                if (in_flight_) {
                    const uint64_t errs = path_.wait();
                    in_flight_ = false;
                    if (errs)
                        throw std::runtime_error("xmem::path_reader: read failed");
                }
            } else {
                pref_.valid = false;
                rp = detail::plan_ssd_range(
                    *rec_, g_lo_, g_hi_, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi), caps_.page_bytes, page_base_, ssd_pages_per_group());
                if (rp.total_pages > max_slots_)
                    throw std::out_of_range("xmem::path_reader: round pages exceed max_round_slots");
                drain_inflight();
                detail::stream_ck(cudaEventSynchronize(set_done_[set].get()), "path_reader wait set");
                issue_read(rp, set);
                const uint64_t errs = path_.wait();
                in_flight_ = false;
                if (errs)
                    throw std::runtime_error("xmem::path_reader: read failed");
            }
            const int vbuf = vbuf_ ^ 1;
            vbuf_ = vbuf;
            active_ = set;
            if (timed) {
                host_wait_s_ = std::max(0.0, steady_seconds() - t0);
                detail::stream_ck(cudaEventRecord(from_->get(), compute_stream_), "path_reader timer start");
            }
            const uint32_t slot_base = static_cast<uint32_t>(set) * static_cast<uint32_t>(max_slots_);
            uint8_t* vptr = nullptr;
            if (caps_.dest == dest::host) {
                detail::stream_ck(cudaMemcpyAsync(vram_buf_[vbuf].get(), path_.slots() + slot_base * caps_.page_bytes,
                                                  rp.total_pages * caps_.page_bytes, cudaMemcpyHostToDevice, compute_stream_),
                                  "path_reader H2D copy");
                detail::stream_ck(cudaEventRecord(set_done_[set].get(), compute_stream_), "path_reader set done");
                vptr = vram_buf_[vbuf].get();
            } else {
                vptr = path_.slots() + slot_base * caps_.page_bytes;
            }
            for (const auto& sp : rp.spans) {
                const T* gptr = reinterpret_cast<const T*>(static_cast<const void*>(vptr + sp.slot0 * caps_.page_bytes + sp.byte_off));
                compute_(sp.g, gptr, sp.n_units, compute_stream_);
            }
            if (caps_.dest == dest::gpu)
                detail::stream_ck(cudaEventRecord(set_done_[set].get(), compute_stream_), "path_reader set done");
            if (timed)
                detail::stream_ck(cudaEventRecord(to_->get(), compute_stream_), "path_reader timer end");
        } else {
            drain_inflight();
            pref_.valid = false;
            if (timed) {
                host_wait_s_ = 0.0;
                detail::stream_ck(cudaEventRecord(from_->get(), compute_stream_), "path_reader timer start");
                detail::stream_ck(cudaEventRecord(to_->get(), compute_stream_), "path_reader timer end");
            }
        }
        detail::stream_ck(cudaEventRecord(last_.get(), compute_stream_), "path_reader last");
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
    struct prefetch_state {
        bool valid = false;
        int set = 0;
        uint64_t g_lo = 0, g_hi = 0;
        long lo = 0, hi = 0;
        detail::range_plan plan;
    };

    void issue_read(const detail::range_plan& rp, int set)
    {
        const uint32_t slot_base = static_cast<uint32_t>(set) * static_cast<uint32_t>(max_slots_);
        std::vector<move> moves;
        moves.reserve(rp.total_pages);
        for (const auto& sp : rp.spans)
            for (uint64_t k = 0; k < sp.pages; k++)
                moves.push_back({sp.page0 + k, static_cast<uint32_t>(slot_base + sp.slot0 + k)});
        path_.read(moves.data(), moves.size());
        in_flight_ = true;
    }

    void drain_inflight()
    {
        if (in_flight_) {
            (void) path_.wait();
            in_flight_ = false;
        }
    }

    std::shared_ptr<detail::stream_record> rec_;
    path& path_;
    writable* writable_ = nullptr;
    cudaStream_t compute_stream_;
    caps caps_;
    uint64_t max_slots_, page_base_;
    uint64_t g_lo_ = 0, g_hi_ = 0;
    compute_fn compute_;
    bool two_halves_ = false;
    bool in_flight_ = false;
    bool started_ = false;
    int active_ = 0, vbuf_ = 0;
    double host_wait_s_ = 0.0;
    prefetch_state pref_;
    detail::dev_buf_ptr vram_buf_[2];
    split::detail::event set_done_[2], last_;
    std::unique_ptr<split::detail::event> from_, to_;
};

}  // namespace xmem
