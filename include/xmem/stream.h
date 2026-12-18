// xmem::stream<T>: multi-home typed container of groups x units x unit_elems allocated through xmem::store before
// open(). Each group holds units split contiguously across VRAM, pinned mapped host RAM, and SSD extents; views
// vram(g), host(g), and host_mapped(g) serve kernels and CPU code; the readers in xmem/stream/ (copy_reader, path_reader,
// ssd_reader) expose those homes as xmem::split::reader adapters.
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
#include "xmem/nvme/host.h"

namespace xmem {

template <class Cache> class basic_store;

// Per-group unit partition across tiers: [0, vram) in VRAM, [vram, vram + host) in pinned mapped host RAM,
// [vram + host, vram + host + ssd) on SSD extents (units per group = vram + host + ssd).
struct homes {
    uint64_t vram = 0, host = 0, ssd = 0;
};

namespace detail {

inline uint64_t ceil_div_u64(uint64_t a, uint64_t b) { return a ? (a - 1) / b + 1 : 0; }

inline void stream_ck(cudaError_t e, const char* what) { check_cuda(e, "xmem::stream", what); }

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

}  // namespace xmem
