// xmem::stream<T>: multi-home typed container of groups x units x unit_elems allocated through xmem::store before
// open(). Each group holds units split contiguously across VRAM, pinned mapped host RAM, and SSD extents; views
// vram(g), host(g), and host_mapped(g) serve kernels and CPU code, and copy_reader, path_reader, and ssd_reader
// expose those homes as xmem::split::reader adapters.
#pragma once

#include <cuda.h>
#include <cuda/std/span>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "xmem/error.h"
#include "xmem/host.h"
#include "xmem/path.h"
#include "xmem/split_run.cuh"

namespace xmem {

template <class Cache> class basic_store;

// Per-group unit partition across tiers: [0, vram) in VRAM, [vram, vram + host) in pinned mapped host RAM,
// [vram + host, vram + host + ssd) on SSD extents (units per group = vram + host + ssd).
struct homes {
    uint64_t vram = 0, host = 0, ssd = 0;
};

namespace detail {

inline uint64_t ceil_div_u64(uint64_t a, uint64_t b) { return a ? (a - 1) / b + 1 : 0; }

inline void stream_ck(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::system_error(make_error_code(errc::cuda), std::string("xmem::stream: ") + what + ": " + cudaGetErrorString(e));
}

struct cuda_mem_free {
    void operator()(uint8_t* p) const { freed(cudaFree(p), "stream GPU buffer"); }
};
struct cuda_stream_destroy {
    void operator()(cudaStream_t s) const { freed(cudaStreamDestroy(s), "stream copy stream"); }
};

using dev_buf_ptr = std::unique_ptr<uint8_t, cuda_mem_free>;
using cu_stream_ptr = std::unique_ptr<CUstream_st, cuda_stream_destroy>;

inline cu_stream_ptr make_nonblocking_stream()
{
    cudaStream_t s = nullptr;
    stream_ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    return cu_stream_ptr(s);
}

struct stream_record {
    uint64_t groups = 0, units = 0, unit_elems = 0, unit_bytes = 0;
    homes place{};
    uint64_t ssd_page_base = 0, ssd_pages_per_group = 0;
    uint64_t xfer_slots = 0;  // transfer slots per page set (two sets when place.ssd > 0)
    size_t page_bytes = 0;
    uint32_t nd = 0;
    uint8_t* vram = nullptr;
    uint8_t* host = nullptr;
    uint8_t* host_dev = nullptr;
    uint8_t* xfer_vram[2] = {};
    std::vector<uint64_t> xfer_bus[2];  // flattened [drive * xfer_slots + slot] bus addresses
    device* dev = nullptr;              // non-owning; cleared on ~basic_store() or open() reset
    bool opened = false;
};

template <class Stream> const std::shared_ptr<stream_record>& stream_state(const Stream& s);

struct range_plan {
    struct span_info {
        uint64_t g = 0;
        uint64_t page0 = 0;
        uint64_t pages = 0;
        uint64_t slot0 = 0;
        uint64_t byte_off = 0;  // offset inside first slot
        uint64_t n_units = 0;
    };
    std::vector<span_info> spans;
    uint64_t total_pages = 0;
};

// Maps [g_lo, g_hi) x [u_lo, u_hi) (SSD home relative) into consecutive transfer slots and logical SSD pages.
inline range_plan plan_ssd_range(const stream_record& r, uint64_t g_lo, uint64_t g_hi, uint64_t u_lo, uint64_t u_hi,
                                 size_t page_bytes, uint64_t page_base, uint64_t pages_per_group)
{
    range_plan p;
    if (g_lo >= g_hi || u_lo >= u_hi)
        return p;
    const uint64_t b0 = u_lo * r.unit_bytes;
    const uint64_t b1 = u_hi * r.unit_bytes;
    const uint64_t p_first = b0 / page_bytes;
    const uint64_t p_last = (b1 - 1) / page_bytes;
    const uint64_t p_cnt = p_last - p_first + 1;
    const uint64_t off_in_first = b0 - p_first * page_bytes;
    const uint64_t n_units = u_hi - u_lo;
    p.spans.reserve(g_hi - g_lo);
    for (uint64_t g = g_lo; g < g_hi; g++) {
        p.spans.push_back({g, page_base + g * pages_per_group + p_first, p_cnt, p.total_pages, off_in_first, n_units});
        p.total_pages += p_cnt;
    }
    return p;
}

}  // namespace detail

template <class T> class stream {
public:
    using value_type = T;
    using size_type = uint64_t;

    stream() = default;
    stream(stream&&) noexcept = default;
    stream& operator=(stream&&) noexcept = default;
    stream(const stream&) = delete;
    stream& operator=(const stream&) = delete;

    bool valid() const noexcept { return rec_ != nullptr; }
    bool opened() const noexcept { return rec_ && rec_->opened; }
    uint64_t groups() const { return req("groups()").groups; }
    uint64_t units() const { return req("units()").units; }
    uint64_t unit_elems() const { return req("unit_elems()").unit_elems; }
    uint64_t unit_bytes() const { return req("unit_bytes()").unit_bytes; }
    homes placement() const { return req("placement()").place; }
    size_t page_bytes() const { return open_req("page_bytes()").page_bytes; }
    uint64_t ssd_pages_per_group() const { return open_req("ssd_pages_per_group()").ssd_pages_per_group; }
    uint64_t transfer_slots() const { return open_req("transfer_slots()").xfer_slots; }

    cuda::std::span<T> vram(uint64_t g) const { return span_for(g, open_req("vram()").vram, rec_->place.vram); }
    cuda::std::span<T> host(uint64_t g) const { return span_for(g, open_req("host()").host, rec_->place.host); }
    cuda::std::span<T> host_mapped(uint64_t g) const { return span_for(g, open_req("host_mapped()").host_dev, rec_->place.host); }

private:
    template <class> friend class basic_store;
    template <class Stream> friend const std::shared_ptr<detail::stream_record>& detail::stream_state(const Stream&);
    explicit stream(std::shared_ptr<detail::stream_record> rec) : rec_(std::move(rec)) {}

    const detail::stream_record& req(const char* what) const
    {
        if (!rec_)
            throw std::system_error(make_error_code(errc::usage), std::string("xmem::stream: moved from in ") + what);
        return *rec_;
    }
    const detail::stream_record& open_req(const char* what) const
    {
        const detail::stream_record& r = req(what);
        if (!r.opened)
            throw std::system_error(make_error_code(errc::usage), std::string("xmem::stream: ") + what + " before store::open()");
        return r;
    }
    cuda::std::span<T> span_for(uint64_t g, uint8_t* base, uint64_t home_units) const
    {
        if (g >= rec_->groups)
            throw std::out_of_range("xmem::stream: group index out of range");
        if (!home_units)
            return {};
        const uint64_t elems = home_units * rec_->unit_elems;
        return {reinterpret_cast<T*>(static_cast<void*>(base)) + g * elems, static_cast<size_t>(elems)};
    }

    std::shared_ptr<detail::stream_record> rec_;
};

namespace detail {
template <class Stream> inline const std::shared_ptr<stream_record>& stream_state(const Stream& s) { return s.rec_; }
}  // namespace detail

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
        const double t0 = timed ? split::now_seconds() : 0.0;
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
                host_wait_s_ = std::max(0.0, split::now_seconds() - t0);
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
        for (auto& qs : qstate_)
            for (unsigned id = 0; id < IDS; id++)
                qs.freeid[id] = id;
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
        const double t0 = timed ? split::now_seconds() : 0.0;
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
                host_wait_s_ = std::max(0.0, split::now_seconds() - t0);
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
        unsigned tail = 0, head = 0, phase = 1, nfree = IDS;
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
        uint32_t* const e = qi.sq + static_cast<size_t>(qs.tail) * 16;
        std::memset(e, 0, 64);
        e[0] = round_op_ | (id << 16);
        e[1] = dr.nsid;
        e[6] = static_cast<uint32_t>(slot_bus);
        e[7] = static_cast<uint32_t>(slot_bus >> 32);
        e[8] = static_cast<uint32_t>(prp2);
        e[9] = static_cast<uint32_t>(prp2 >> 32);
        const uint64_t lba = dr.extent.lba(c.local_page);
        e[10] = static_cast<uint32_t>(lba);
        e[11] = static_cast<uint32_t>(lba >> 32);
        e[12] = dr.extent.lbas - 1;
        qs.tail = (qs.tail + 1) % QD;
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
            const auto& qi = dev_->stream_queue(d, q);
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
            if (any) {
                std::atomic_thread_fence(std::memory_order_release);
                *qi.sq_db = qs.tail;
            }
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
                const auto& qi = dev_->stream_queue(d, q);
                q_state& qs = qstate_[static_cast<size_t>(d) * nq + q];
                unsigned got = 0;
                for (;;) {
                    const uint32_t dw3 = __atomic_load_n(&qi.cq[qs.head * 4 + 3], __ATOMIC_ACQUIRE);
                    if (((dw3 >> 16) & 1u) != qs.phase)
                        break;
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
                    if (++qs.head == QD)
                        qs.head = 0, qs.phase ^= 1;
                }
                if (got) {
                    *qi.cq_db = qs.head;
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
