// xmem::copy_reader, a split::reader over a stream's home (xmem/stream.h).
#pragma once
#include "xmem/stream.h"
#include "xmem/split/split_run.cuh"

namespace xmem {

// Reader over a stream's host home [0, homes.host): copies [lo, hi) for active groups into alternating GPU page sets
// via cudaMemcpy2DAsync on an internal copy stream, synchronizes on compute_stream, and invokes compute(g, ptr, n, stream).
template <class T> class copy_reader : public split::reader {
public:
    using compute_fn = std::function<void(uint64_t group, const T* vram_ptr, uint64_t count, cudaStream_t stream)>;

    copy_reader(const stream<T>& s, cudaStream_t compute_stream, uint64_t max_groups, uint64_t max_units, compute_fn compute)
        : rec_(detail::stream_state(s)), compute_stream_(compute_stream), max_groups_(max_groups), max_units_(max_units),
          compute_(std::move(compute)), queued_(false),
          copied_{split::detail::event(false), split::detail::event(false)},
          set_done_{split::detail::event(false), split::detail::event(false)}, last_(false)
    {
        if (!rec_ || !rec_->opened)
            throw std::invalid_argument("xmem::copy_reader: stream must be valid and opened");
        if (!compute_stream_ || !compute_)
            throw std::invalid_argument("xmem::copy_reader: non-null compute stream and callback required");
        if (!max_groups_ || max_groups_ > rec_->groups)
            throw std::invalid_argument("xmem::copy_reader: max_groups out of range");
        if (max_units_ > rec_->place.host)
            throw std::invalid_argument("xmem::copy_reader: max_units exceeds host home");
        g_lo_ = 0, g_hi_ = std::min<uint64_t>(1, rec_->groups);
        copy_stream_ = detail::make_nonblocking_stream();
        for (int b = 0; b < 2; b++) {
            if (max_units_) {
                uint8_t* p = nullptr;
                detail::stream_ck(cudaMalloc(&p, max_groups_ * max_units_ * rec_->unit_bytes), "copy page set");
                sets_[b].reset(p);
            }
        }
    }

    ~copy_reader() override
    {
        if (copy_stream_)
            freed(cudaStreamSynchronize(copy_stream_.get()), "copy_reader copy stream");
    }
    copy_reader(const copy_reader&) = delete;
    copy_reader& operator=(const copy_reader&) = delete;

    void set_groups(uint64_t g_lo, uint64_t g_hi)
    {
        check_groups(g_lo, g_hi);
        g_lo_ = g_lo, g_hi_ = g_hi;
    }

    // Copies [g_lo, g_hi) x [lo, hi) ahead of time into the alternate page set on the internal copy stream.
    void prefetch(uint64_t g_lo, uint64_t g_hi, long lo, long hi)
    {
        if (!rec_->opened)
            throw std::system_error(make_error_code(errc::usage), "xmem::copy_reader: store closed");
        check_groups(g_lo, g_hi);
        pref_.valid = false;
        if (hi <= lo || g_hi <= g_lo)
            return;
        check_range(lo, hi);
        const int next = active_ ^ 1;
        enqueue_copy(next, g_lo, g_hi, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi));
        pref_ = {true, next, g_lo, g_hi, lo, hi};
    }

    void start(long lo, long hi, bool timed) override
    {
        if (!rec_->opened)
            throw std::system_error(make_error_code(errc::usage), "xmem::copy_reader: store closed");
        if (hi > lo && g_hi_ > g_lo_)
            check_range(lo, hi);
        if (timed && !from_)
            from_ = std::make_unique<split::detail::event>(true), to_ = std::make_unique<split::detail::event>(true);
        if (timed)
            detail::stream_ck(cudaEventRecord(from_->get(), compute_stream_), "copy_reader timer start");
        if (hi > lo && g_hi_ > g_lo_) {
            int s = active_ ^ 1;
            const bool hit = pref_.valid && pref_.g_lo == g_lo_ && pref_.g_hi == g_hi_ && pref_.lo == lo && pref_.hi == hi;
            if (hit) {
                s = pref_.set;
            } else {
                detail::stream_ck(cudaEventRecord(queued_.get(), compute_stream_), "copy_reader queued");
                detail::stream_ck(cudaStreamWaitEvent(copy_stream_.get(), queued_.get(), 0), "copy_reader wait queued");
                enqueue_copy(s, g_lo_, g_hi_, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi));
            }
            pref_.valid = false;
            active_ = s;
            detail::stream_ck(cudaStreamWaitEvent(compute_stream_, copied_[s].get(), 0), "copy_reader wait copied");
            const uint64_t cnt = static_cast<uint64_t>(hi - lo);
            const uint64_t stride = cnt * rec_->unit_elems;
            const T* base = reinterpret_cast<const T*>(static_cast<const void*>(sets_[s].get()));
            for (uint64_t g = g_lo_; g < g_hi_; g++)
                compute_(g, base + (g - g_lo_) * stride, cnt, compute_stream_);
            detail::stream_ck(cudaEventRecord(set_done_[s].get(), compute_stream_), "copy_reader set done");
        } else {
            pref_.valid = false;
        }
        if (timed)
            detail::stream_ck(cudaEventRecord(to_->get(), compute_stream_), "copy_reader timer end");
        detail::stream_ck(cudaEventRecord(last_.get(), compute_stream_), "copy_reader last");
        started_ = true;
    }

    bool finished() override { return !started_ || split::detail::event_ready(last_.get()); }

    double took() override
    {
        return from_ ? split::detail::elapsed(*from_, *to_) : std::numeric_limits<double>::quiet_NaN();
    }

private:
    void check_groups(uint64_t g_lo, uint64_t g_hi) const
    {
        if (g_lo > g_hi || g_hi > rec_->groups || g_hi - g_lo > max_groups_)
            throw std::out_of_range("xmem::copy_reader: group range out of bounds");
    }
    void check_range(long lo, long hi) const
    {
        if (lo < 0 || hi < lo || static_cast<uint64_t>(hi) > rec_->place.host ||
            static_cast<uint64_t>(hi - lo) > max_units_)
            throw std::out_of_range("xmem::copy_reader: unit range out of bounds");
    }
    void enqueue_copy(int set, uint64_t g_lo, uint64_t g_hi, uint64_t u_lo, uint64_t u_hi)
    {
        detail::stream_ck(cudaStreamWaitEvent(copy_stream_.get(), set_done_[set].get(), 0), "copy_reader wait set");
        const size_t width = (u_hi - u_lo) * rec_->unit_bytes;
        const size_t spitch = rec_->place.host * rec_->unit_bytes;
        const size_t height = g_hi - g_lo;
        const uint8_t* src = rec_->host + (g_lo * rec_->place.host + u_lo) * rec_->unit_bytes;
        detail::stream_ck(cudaMemcpy2DAsync(sets_[set].get(), width, src, spitch, width, height, cudaMemcpyHostToDevice,
                                            copy_stream_.get()),
                          "copy_reader cudaMemcpy2DAsync");
        detail::stream_ck(cudaEventRecord(copied_[set].get(), copy_stream_.get()), "copy_reader record copied");
    }

    struct prefetch_state {
        bool valid = false;
        int set = 0;
        uint64_t g_lo = 0, g_hi = 0;
        long lo = 0, hi = 0;
    };

    std::shared_ptr<detail::stream_record> rec_;
    cudaStream_t compute_stream_;
    uint64_t max_groups_, max_units_;
    uint64_t g_lo_ = 0, g_hi_ = 0;
    compute_fn compute_;
    detail::cu_stream_ptr copy_stream_;
    detail::dev_buf_ptr sets_[2];
    split::detail::event queued_, copied_[2], set_done_[2], last_;
    std::unique_ptr<split::detail::event> from_, to_;
    prefetch_state pref_;
    int active_ = 0;
    bool started_ = false;
};

}  // namespace xmem
