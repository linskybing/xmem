// xmem::store: buffers of typed elements in pages that live in GPU memory (L1), pinned host RAM (L2) and, if configured,
// an SSD (options.h: XMEM_PART, XMEM_EMU=1 or none); allocate<T>(n) before open() gives an owning buffer<T>, xmem::copy
// moves data between host memory and a buffer on a stream, kernels take buffer::view(). Usage: docs/usage.md.
#pragma once

#include <cuda/std/span>
#include <cuda/stream>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "xmem/array.cuh"
#include "xmem/emu.cuh"
#include "xmem/error.h"
#include "xmem/host.h"
#include "xmem/options.h"
#include "xmem/stream.h"

namespace xmem {

template <class Cache> class basic_store;
namespace detail {
struct copier;
}

// n elements of T from element first of its store's pages (page-aligned), owned: freed pages read as zeros again. The
// store outlives its buffers, as a memory resource its allocations.
template <class T, class Cache = store_cache> class buffer {
public:
    using value_type = T;
    using size_type = uint64_t;

    buffer(buffer&& o) noexcept : store_(o.store_), first_(o.first_), n_(o.n_) { o.store_ = nullptr; }
    buffer& operator=(buffer&& o) noexcept
    {
        if (this != &o) {
            release();
            store_ = o.store_, first_ = o.first_, n_ = o.n_, o.store_ = nullptr;
        }
        return *this;
    }
    buffer(const buffer&) = delete;
    buffer& operator=(const buffer&) = delete;
    ~buffer() { release(); }

    uint64_t size() const { return n_; }
    // The buffer as a kernel's array (converts to array<const T>); after open().
    array<T, Cache> view() const { return make_array<T>(store().cache(), first_, n_); }
    // The same, checked on every access (as std::vector::at).
    checked_array<T, Cache> checked_view() const { return make_checked_array<T>(store().cache(), first_, n_); }
    basic_store<Cache>& store() const;  // throws on a moved-from buffer
    uint64_t first() const { return first_; }  // in the cache's page space

private:
    friend class basic_store<Cache>;
    buffer(basic_store<Cache>* s, uint64_t first, uint64_t n) : store_(s), first_(first), n_(n) {}
    void release() noexcept;

    basic_store<Cache>* store_;
    uint64_t first_, n_;
};

namespace detail {

// Elements [lo, hi) moved between the cache and the stage (element lo at stage[0]), one warp per page; whole pages
// p0 .. p0 + n - 1 the host took (taken[p - p0] not CLAIMED) are skipped. See docs/design.md, "Store".
template <bool LOAD, class T, class Cache>
__global__ void move_pages(Cache c, uint64_t lo, uint64_t hi, T* stage, const uint32_t* taken, uint64_t p0, uint64_t n)
{
    const uint64_t per = page_bytes(c) / sizeof(T), warps = static_cast<uint64_t>(gridDim.x) * blockDim.x / WARP;
    const unsigned lane = lane_id();
    for (uint64_t p = lo / per + (blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x) / WARP; p * per < hi; p += warps) {
        if (p - p0 < n && taken[p - p0] != CLAIMED)  // p < p0 wraps past n
            continue;
        const uint64_t a = max(lo, p * per), b = min(hi, (p + 1) * per);
        T* s = stage + (a - lo);
        if (b - a < per) {  // a partial page: the cache reads (or zero-fills) the rest
            for (uint64_t k = a + lane; k < b; k += WARP) {
                T v = LOAD ? s[k - a] : T{};
                access(c, k, v, LOAD);
                if (!LOAD)
                    s[k - a] = v;
            }
            __syncwarp();  // lanes that left early wait: the warp fills each whole page in one turn (see cursor::fill)
            continue;
        }
        cursor<Cache> cur(c);  // holds the page while the warp copies it, none after
        const T* from = s;
        T* to = s;
        if constexpr (LOAD)
            to = cur.template fill<T>(a);
        else
            from = cur.template hold<T>(a);  // where it is: no L1 page leaves to make room for a page read once
        if (!to || !from)  // the warp gave up (the cache has an error: status() reports it)
            continue;
        if ((a - lo) * sizeof(T) % sizeof(uint4) == 0) {  // whole pages from an aligned stage: the core's page copy
            copy_page(reinterpret_cast<uint8_t*>(to), reinterpret_cast<const uint8_t*>(from), page_bytes(c), __activemask(), false);
        } else {
            for (uint64_t k = lane; k < per; k += WARP)
                to[k] = LOAD ? from[k] : vload(from[k]);  // a held slot is read past this SM's L1 (see cursor::hold)
            __syncwarp();
        }
    }
}

// One thread per page p0 + k (k < n): taken[k] = the core's answer for a host write (LOAD) or read of the page; then
// give_pages finishes the host's moves (publishes the pages written, gives back the references of those read).
template <bool LOAD, class Cache> __global__ void take_pages(Cache c, uint64_t p0, uint64_t n, uint32_t* taken, bool new_slot)
{
    const uint64_t k = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    if (k >= n)
        return;
    if constexpr (LOAD)
        taken[k] = take_for_host_write(c, p0 + k, new_slot);
    else
        taken[k] = take_for_host_read(c, p0 + k);
}
template <bool LOAD, class Cache> __global__ void give_pages(Cache c, uint64_t p0, uint64_t n, const uint32_t* taken)
{
    const uint64_t k = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    if (k >= n || taken[k] == CLAIMED)
        return;
    if constexpr (LOAD)
        written_by_host(c, p0 + k, taken[k]);
    else if ((taken[k] & TIER) == L2)  // ZERO: nothing held
        unref(c, p0 + k);
}

// One thread per page p0 + k (k < n): the page reads as zeros again (forget).
template <class Cache> __global__ void discard_pages(Cache c, uint64_t p0, uint64_t n)
{
    const uint64_t k = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    if (k < n)
        forget(c, p0 + k);
}

struct pinned_free {
    void operator()(uint8_t* p) const { freed(cudaFreeHost(p), "the store's pinned memory"); }
};
struct device_free {
    void operator()(uint8_t* p) const { freed(cudaFree(p), "the page of zeros"); }
};
struct stream_free {
    void operator()(cudaStream_t s) const { freed(cudaStreamDestroy(s), "the store's stream"); }
};
struct event_free {
    void operator()(cudaEvent_t e) const { freed(cudaEventDestroy(e), "an event of the store"); }
};

}  // namespace detail

template <class Cache = store_cache> class basic_store {
    static_assert(zero_pages<typename Cache::policy>, "a store's cache reads never-written pages as zeros: with_zero_pages<Policy>");

public:
    explicit basic_store(const options& o = options::from_env())
        : drives_(o.drives), shift_(page_shift_of(o.drives.page)), l1_bytes_(o.l1_bytes), l2_bytes_(o.l2_bytes),
          kind_(!o.drives.parts.empty() ? REAL : o.emu ? EMU : NONE)
    {
    }

    // n elements of T (1, 2, 4 or 8 bytes); before open(). Its pages follow the previous allocation's.
    template <class T> [[nodiscard]] buffer<T, Cache> allocate(uint64_t n)
    {
        static_assert(element_ok<T>, "scalar elements of 1, 2, 4 or 8 bytes");
        if (opened_)
            fail(errc::usage, "allocate after open()");
        const uint64_t page = uint64_t{1} << shift_;
        if (!n)
            fail(errc::usage, "allocate of 0 elements");
        if (n > UINT64_MAX / sizeof(T) - page)
            fail(errc::usage, "allocate of " + std::to_string(n) + " elements of " + std::to_string(sizeof(T)) + " B: too large");
        const uint64_t first = pages_ * (page / sizeof(T));
        pages_ += (n * sizeof(T) + page - 1) / page;
        return {this, first, n};
    }

    // Stream container of groups x units x unit_elems of T, allocated before open(); its homes are carved in open()
    // before the cache's L2 and L1 are sized.
    template <class T>
    [[nodiscard]] xmem::stream<T> allocate_stream(uint64_t groups, uint64_t units, uint64_t unit_elems, const homes& h,
                                                  uint64_t transfer_pages = 0)
    {
        static_assert(std::is_trivially_copyable<T>::value && !std::is_empty<T>::value && alignof(T) <= 256,
                      "xmem::stream requires non-empty trivially copyable elements with alignment <= 256");
        if (opened_)
            fail(errc::usage, "allocate_stream after open()");
        if (!groups || !units || !unit_elems)
            fail(errc::usage, "allocate_stream dimensions must be > 0");
        if (h.vram > units || h.host > units - h.vram || h.ssd != units - h.vram - h.host)
            fail(errc::usage, "allocate_stream homes (vram + host + ssd) must equal units");
        if (unit_elems > UINT64_MAX / sizeof(T))
            fail(errc::usage, "allocate_stream unit size overflows");
        const uint64_t unit_bytes = unit_elems * sizeof(T);
        if (units > UINT64_MAX / unit_bytes || groups > UINT64_MAX / (units * unit_bytes))
            fail(errc::usage, "allocate_stream byte size overflows");
        if (groups * units * unit_bytes > SIZE_MAX || transfer_pages > SIZE_MAX / MAX_PAGE / 2)
            fail(errc::usage, "allocate_stream exceeds addressable size");
        auto rec = std::make_shared<detail::stream_record>();
        rec->groups = groups;
        rec->units = units;
        rec->unit_elems = unit_elems;
        rec->unit_bytes = unit_bytes;
        rec->place = h;
        rec->xfer_slots = transfer_pages;
        streams_.push_back(rec);
        return xmem::stream<T>(std::move(rec));
    }

    // Lays out the allocations, sizes the tiers, attaches the SSD (none, real or emulated, started) and makes stream().
    void open()
    {
        if (opened_)
            fail(errc::usage, "open() twice");
        std::vector<std::shared_ptr<detail::stream_record>> live;
        for (const auto& w : streams_)
            if (auto r = w.lock())
                live.push_back(std::move(r));
        if (!pages_ && live.empty())
            fail(errc::usage, "open() before any allocate");
        if (pages_ && kind_ == EMU)
            require_eager_loading();
        for (const auto& r : live) {
            r->opened = false;
            r->dev = nullptr;
            r->nd = 0;
            r->vram = r->host = r->host_dev = r->xfer_vram[0] = r->xfer_vram[1] = nullptr;
            r->xfer_bus[0].clear(), r->xfer_bus[1].clear();
        }
        streams_.clear();
        for (const auto& r : live)
            streams_.push_back(r);
        ssd_.reset(), emu_.reset();  // a retried open(): the old device lets go of its partitions and memory first
        stream_vram_p2p_.release(), stream_vram_dev_.reset(), stream_host_.reset();
        l2_mem_.reset(), image_.reset(), zeros_.reset();
        for (int b = 0; b < 2; b++)
            stage_[b].reset(), taken_[b].reset();
        l2_host_ = nullptr, l2_dev_ = nullptr, extra_ssd_pages_ = 0;
        ck(cudaGetDevice(&gpu_), "current device");
        page_ = size_t{1} << shift_;

        // 1 & 2: Carve every live stream's host home (pinned mapped), VRAM home, and (when real SSD stream queues
        // exist) P2P transfer page sets BEFORE sizing L2/L1.
        bool has_ssd_streams = false;
        const bool alloc_xfer = kind_ == REAL && drives_.stream_queues.value_or(0) > 0;
        size_t total_stream_host = 0, total_stream_vram = 0, total_xfer_vram = 0;
        struct stream_layout {
            size_t host_off = 0, vram_off = 0, xfer_off[2] = {};
        };
        std::vector<stream_layout> layout(live.size());
        const auto add_sz = [](size_t a, size_t b, const char* what) {
            if (b > SIZE_MAX - a)
                fail(errc::usage, what);
            return a + b;
        };
        const auto align_sz = [&](size_t v, size_t a, const char* what) {
            const size_t r = v % a;
            return r ? add_sz(v, a - r, what) : v;
        };
        for (size_t i = 0; i < live.size(); i++) {
            detail::stream_record& r = *live[i];
            r.page_bytes = page_;
            r.ssd_pages_per_group = detail::ceil_div_u64(r.place.ssd * r.unit_bytes, page_);
            if (r.groups && r.ssd_pages_per_group > (UINT64_MAX - extra_ssd_pages_) / r.groups)
                fail(errc::usage, "stream SSD extent overflows");
            r.ssd_page_base = extra_ssd_pages_;
            extra_ssd_pages_ += r.groups * r.ssd_pages_per_group;
            has_ssd_streams = has_ssd_streams || r.place.ssd > 0;
            r.xfer_slots = (alloc_xfer && r.place.ssd) ? (r.xfer_slots ? r.xfer_slots : r.ssd_pages_per_group) : 0;
            const uint64_t h64 = r.groups * r.place.host * r.unit_bytes;
            if (h64) {
                if (h64 > SIZE_MAX)
                    fail(errc::usage, "stream host home size overflows");
                total_stream_host = align_sz(total_stream_host, 256, "stream host size overflows");
                layout[i].host_off = total_stream_host;
                total_stream_host = add_sz(total_stream_host, static_cast<size_t>(h64), "stream host size overflows");
            }
            const uint64_t v64 = r.groups * r.place.vram * r.unit_bytes;
            if (v64) {
                if (v64 > SIZE_MAX)
                    fail(errc::usage, "stream VRAM home size overflows");
                total_stream_vram = align_sz(total_stream_vram, 256, "stream VRAM size overflows");
                layout[i].vram_off = total_stream_vram;
                total_stream_vram = add_sz(total_stream_vram, static_cast<size_t>(v64), "stream VRAM size overflows");
            }
        }
        if (alloc_xfer && has_ssd_streams) {
            for (size_t i = 0; i < live.size(); i++) {
                const detail::stream_record& r = *live[i];
                if (!r.place.ssd || !r.xfer_slots)
                    continue;
                if (r.xfer_slots > SIZE_MAX / page_)
                    fail(errc::usage, "stream transfer slots size overflows");
                const size_t xbytes = static_cast<size_t>(r.xfer_slots) * page_;
                for (int b = 0; b < 2; b++) {
                    total_xfer_vram = align_sz(total_xfer_vram, 65536, "stream transfer VRAM overflows");  // 4 KiB PRP pieces stay in one 64 KiB page
                    layout[i].xfer_off[b] = total_xfer_vram;
                    total_xfer_vram = add_sz(total_xfer_vram, xbytes, "stream transfer VRAM overflows");
                }
            }
        }
        if (total_stream_host) {
            stream_host_ = pinned_alloc(total_stream_host, "stream host home");
            uint8_t* hdev = nullptr;
            ck(cudaHostGetDevicePointer(&hdev, stream_host_.get(), 0), "stream host device pointer");
            for (size_t i = 0; i < live.size(); i++)
                if (live[i]->place.host) {
                    live[i]->host = stream_host_.get() + layout[i].host_off;
                    live[i]->host_dev = hdev + layout[i].host_off;
                }
        }
        if (total_stream_vram) {
            uint8_t* vbase = nullptr;
            ck(cudaMalloc(&vbase, total_stream_vram), "stream VRAM");
            stream_vram_dev_.reset(vbase);
            for (size_t i = 0; i < live.size(); i++)
                if (live[i]->place.vram)
                    live[i]->vram = vbase + layout[i].vram_off;
        }
        if (total_xfer_vram) {
            stream_vram_p2p_ = detail::alloc_p2p_vram(total_xfer_vram);
            uint8_t* const xbase = reinterpret_cast<uint8_t*>(stream_vram_p2p_.ptr);
            for (size_t i = 0; i < live.size(); i++)
                if (live[i]->place.ssd && live[i]->xfer_slots)
                    for (int b = 0; b < 2; b++)
                        live[i]->xfer_vram[b] = xbase + layout[i].xfer_off[b];
        }

        // 3: Size L2 and L1 from remaining free host RAM / VRAM when cached buffers were allocated.
        uint8_t* image = nullptr;
        if (pages_) {
            l2_ = l2_bytes_ ? *l2_bytes_ / page_ : auto_l2();
            fit_ = l2_ >= pages_;
            if (kind_ == NONE && !fit_)
                fail(errc::usage, "no SSD (set XMEM_PART or XMEM_EMU=1) and host RAM holds " +
                                      std::to_string(l2_ * page_) + " of the " + std::to_string(pages_ * page_) +
                                      " bytes allocated (XMEM_L2_BYTES)");
            if (l2_) {  // CUDA packs small pinned allocations 2 KiB apart: one MPS more, the start rounded up
                l2_mem_ = pinned_alloc(pieces(shift_, l2_) * MPS + MPS, "L2");
                l2_host_ = l2_mem_.get() + (-reinterpret_cast<uintptr_t>(l2_mem_.get()) & (MPS - 1));
                ck(cudaHostGetDevicePointer(&l2_dev_, l2_host_, 0), "L2 device pointer");
            }
            for (int b = 0; b < 2; b++) {  // a chunk's stage and the core's answers for its whole pages
                stage_[b] = pinned_alloc(STAGE_BYTES, "staging");
                taken_[b] = pinned_alloc(((STAGE_BYTES >> shift_) + 1) * sizeof(uint32_t), "page list");
                ck(cudaHostGetDevicePointer(&stage_d_[b], stage_[b].get(), 0), "staging device pointer");
                ck(cudaHostGetDevicePointer(&taken_d_[b], taken_[b].get(), 0), "page list device pointer");
            }
            if (kind_ == EMU && !fit_) {
                image_ = pinned_alloc(pages_ * page_, "emulator image");
                ck(cudaHostGetDevicePointer(&image, image_.get(), 0), "image device pointer");
            }
            l1_ = l1_bytes_ ? *l1_bytes_ / page_ : auto_l1();
            if (!l1_ || !room(l1_))
                fail(errc::usage, "XMEM_L1_BYTES: " + std::to_string(l1_ * page_) +
                                      " B of L1 do not fit in free VRAM, or are less than a page");
            if (l1_ >= L1 || l2_ >= L1)
                fail(errc::usage, "more than 2^30 pages of L1 or L2: set larger pages (XMEM_PAGE)");
        } else {
            l1_ = 0, l2_ = 0, fit_ = true;
        }
        if (!stream_) {  // an open() that failed may be tried again
            cudaStream_t s = nullptr;
            ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
            stream_.reset(s);
        }
        if (pages_) {
            for (event_handle* e : {&staged_[0], &staged_[1], &took_[0], &took_[1]})
                if (!*e) {
                    cudaEvent_t x = nullptr;
                    ck(cudaEventCreateWithFlags(&x, cudaEventDisableTiming), "event");
                    e->reset(x);
                }
        }

        // 4: Attach devices (and pin stream VRAM for peer DMA when a real SSD serves streams).
        attach(image, has_ssd_streams);
        if (kind_ == REAL && has_ssd_streams && stream_vram_p2p_.len) {
            const std::vector<std::vector<uint64_t>> vbus =
                ssd_->pin_vram(stream_vram_p2p_.ptr, stream_vram_p2p_.handle, stream_vram_p2p_.len);
            const uint32_t nd = ssd_->drive_count();
            for (size_t i = 0; i < live.size(); i++) {
                detail::stream_record& r = *live[i];
                if (!r.place.ssd)
                    continue;
                r.nd = nd;
                r.dev = ssd_.get();
                for (int b = 0; b < 2; b++) {
                    r.xfer_bus[b].resize(static_cast<size_t>(nd) * r.xfer_slots);
                    for (uint32_t d = 0; d < nd; d++)
                        for (uint64_t s = 0; s < r.xfer_slots; s++) {
                            const uint64_t off = layout[i].xfer_off[b] + s * page_;
                            r.xfer_bus[b][static_cast<size_t>(d) * r.xfer_slots + s] =
                                vbus[d][off >> 16] + (off & 0xffff);
                        }
                }
            }
        }
        if (pages_) {
            uint8_t* z = nullptr;
            ck(cudaMalloc(&z, page_), "the page of zeros");
            zeros_.reset(z);
            ck(cudaMemset(z, 0, page_), "the page of zeros");
            c_.zeros = z;
            ck(adopt_l2(c_, nullptr, 0, false, true), "page table");  // nothing written yet: every page reads as zeros
            if (kind_ == EMU)
                emu_->start(EMU_LAT_NS, EMU_IOPS, EMU_MBPS * 1000000);
        }
        for (const auto& r : live)
            r->opened = true;
        opened_ = true;
    }

private:
    friend struct detail::copier;
    template <class, class> friend class buffer;
    struct whole {  // whole pages first .. first + n - 1 of a chunk
        uint64_t first = 0, n = 0;
    };

    // Whole pages go straight into L2 slots (every page when L2 holds them all, else those already there); pages in L1
    // or held, and partial pages, through the stage and a kernel (docs/design.md, "Store").
    // Pages taken for the host and not given back yet: a copy that throws gives them back here, so no kernel waits on
    // them (their contents are then undefined).
    template <bool LOAD> struct held {
        const basic_store* s;
        cudaStream_t st;
        whole w[2] = {};
        ~held()
        {
            for (int b = 0; b < 2; b++)
                if (w[b].n)
                    detail::give_pages<LOAD><<<blocks(w[b].n), BLOCK, 0, st>>>(s->c_, w[b].first, w[b].n, s->taken_d_[b]);
        }
    };

    template <class T> void load(const buffer<T, Cache>& h, const T* data, uint64_t count, uint64_t at, cudaStream_t st)
    {
        const std::lock_guard<std::mutex> one(copying_);
        const uint64_t per = STAGE_BYTES / sizeof(T);
        held<true> g{this, st};
        whole* w = g.w;
        // A chunk's take goes out with the previous chunk's work, ahead of its kernel: the host waits for the take alone
        // and copies the chunk while the previous chunk's kernel runs.
        const auto take = [&](uint64_t done, int b) {
            const uint64_t lo = h.first() + at + done;
            w[b] = l2_ ? whole_pages<T>(lo, lo + std::min(per, count - done)) : whole{};
            if (w[b].n)
                detail::take_pages<true><<<blocks(w[b].n), BLOCK, 0, st>>>(c_, w[b].first, w[b].n, taken_dev(b), fit_);
            ck(cudaEventRecord(took_[b].get(), st), "copy");
        };
        chunks(h, count, at, st, "copy", [&](uint64_t done, uint64_t n, int b) {
            if (!done)
                take(0, b);
            ck(cudaEventSynchronize(took_[b].get()), "copy");  // the host writes the slots it was given
            const uint64_t lo = h.first() + at + done, hi = lo + n;
            walk<true, T>(lo, hi, w[b], b, [&](uint64_t e, uint32_t j, uint64_t m) { memcpy(l2_slot(j), data + done + (e - lo), m * page_); },
                          [&](uint64_t a, uint64_t e) {
                              memcpy(stage_[b].get() + (a - lo) * sizeof(T), data + done + (a - lo), (e - a) * sizeof(T));
                          });
            const whole given = w[b];
            if (given.n)
                detail::give_pages<true><<<blocks(given.n), BLOCK, 0, st>>>(c_, given.first, given.n, taken_dev(b));
            w[b] = whole{};
            if (done + n < count)  // its page list's previous reader, two chunks back, is earlier on the stream
                take(done + n, b ^ 1);
            detail::move_pages<true><<<grid(n * sizeof(T)), BLOCK, 0, st>>>(c_, lo, hi, stage_dev<T>(b), taken_dev(b), given.first, given.n);
        }, [](uint64_t, uint64_t, int) {});
    }

    // Whole pages in L2 the host copies straight from their slots (held meanwhile), pages never written it zeroes; the
    // rest come through a kernel and the stage.
    template <class T> void fetch(const buffer<T, Cache>& h, T* out, uint64_t count, uint64_t at, cudaStream_t st)
    {
        const std::lock_guard<std::mutex> one(copying_);
        held<false> g{this, st};
        chunks(h, count, at, st, "copy", [&](uint64_t done, uint64_t n, int b) {
            const uint64_t lo = h.first() + at + done, hi = lo + n;
            const whole w = whole_pages<T>(lo, hi);
            if (w.n)
                detail::take_pages<false><<<blocks(w.n), BLOCK, 0, st>>>(c_, w.first, w.n, taken_dev(b), false);
            g.w[b] = w;
            detail::move_pages<false><<<grid(n * sizeof(T)), BLOCK, 0, st>>>(c_, lo, hi, stage_dev<T>(b), taken_dev(b), w.first, w.n);
        }, [&](uint64_t done, uint64_t n, int b) {
            const uint64_t lo = h.first() + at + done, hi = lo + n;
            const whole w = whole_pages<T>(lo, hi);
            walk<false, T>(lo, hi, w, b, [&](uint64_t e, uint32_t s, uint64_t m) {
                T* u = out + done + (e - lo);
                if (s == ZERO)
                    memset(u, 0, m * page_);
                else
                    memcpy(u, l2_slot(s & ~TIER), m * page_);
            }, [&](uint64_t a, uint64_t e) { memcpy(out + done + (a - lo), stage_[b].get() + (a - lo) * sizeof(T), (e - a) * sizeof(T)); });
            if (w.n)  // the pages held for the copy may move again
                detail::give_pages<false><<<blocks(w.n), BLOCK, 0, st>>>(c_, w.first, w.n, taken_dev(b));
            g.w[b] = whole{};
        });
    }

    // Pages of the bytes [lo, lo + bytes) read as zeros again, on stream(); before open() nothing was written.
    void discard(uint64_t lo, uint64_t bytes) noexcept
    {
        if (!opened_)
            return;
        const uint64_t p0 = lo >> shift_, n = ((lo + bytes + page_ - 1) >> shift_) - p0;
        detail::discard_pages<<<blocks(n), BLOCK, 0, stream_.get()>>>(c_, p0, n);
        if (cudaGetLastError() != cudaSuccess && !deferred_)
            deferred_ = make_error_code(errc::cuda);
    }

public:
    // The store's non-blocking stream (with XMEM_EMU=1 the emulator's kernel never ends: cudaDeviceSynchronize would
    // not return).
    cuda::stream_ref stream() const
    {
        opened("stream()");
        return cuda::stream_ref(stream_.get());
    }
    // Once the work is synchronised: the first device failure (data read or written since may be wrong), else a
    // checked access outside its array, else a failure while freeing a buffer; {} for none.
    [[nodiscard]] std::error_code status() const
    {
        opened("status()");
        if (!pages_)
            return deferred_;
        if (const std::error_code e = device_error(error(cache())))
            return e;
        const unsigned m = misuse(cache());
        if (m)
            return make_error_code(m == ~0u ? errc::cuda : errc::misuse);
        return deferred_;
    }

    const Cache& cache() const
    {
        opened("the cache");
        if (!pages_)
            fail(errc::usage, "the cache: no cached buffers allocated");
        return c_;
    }
    // L1 hits, L2 hits, SSD reads, SSD writes so far.
    void counters(unsigned long long n[4]) const { ck(xmem::counters(cache(), n), "counters"); }
    uint64_t pages() const { return pages_; }
    uint64_t l1() const { return l1_; }
    uint64_t l2() const { return l2_; }

    ~basic_store()
    {
        if (stream_)
            freed(cudaStreamSynchronize(stream_.get()), "(waiting for the store's kernels)");  // while the SSD still answers
        for (const auto& w : streams_)
            if (auto r = w.lock())
                r->dev = nullptr, r->opened = false;
        ssd_.reset();  // its queues go before the memory they use; the emulator stops first
        emu_.reset();
    }
    basic_store(const basic_store&) = delete;
    basic_store& operator=(const basic_store&) = delete;

private:
    enum { NONE, REAL, EMU };
    using pinned = std::unique_ptr<uint8_t, detail::pinned_free>;
    using stream_handle = std::unique_ptr<CUstream_st, detail::stream_free>;
    using event_handle = std::unique_ptr<CUevent_st, detail::event_free>;
    // Fixed, not knobs: no run varies them. Reserves leave the OS and the caller's own buffers room; the emulated SSD is one
    // fixed shape that paces tests; staging: two buffers, so one fills while a kernel drains the other.
    static constexpr uint64_t HOST_RESERVE = 4ull << 30, VRAM_RESERVE = 512ull << 20;
    static constexpr uint64_t EMU_LAT_NS = 70000, EMU_IOPS = 330000, EMU_MBPS = 680;
    static constexpr size_t STAGE_BYTES = 32ull << 20;
    static constexpr unsigned BLOCK = 128, MAX_BLOCKS = 1024;
    static constexpr uint64_t MIN_L1 = 64;  // pages: below this the cache only thrashes

    [[noreturn]] static void fail(errc e, const std::string& what) { throw std::system_error(make_error_code(e), "xmem::store: " + what); }
    static void ck(cudaError_t e, const char* what)
    {
        if (e != cudaSuccess)
            fail(errc::cuda, std::string(what) + ": " + cudaGetErrorString(e));
    }
    template <class T> void mine(const buffer<T, Cache>& h, const char* what) const
    {
        opened(what);
        if (h.store_ != this)
            fail(errc::usage, std::string(what) + ": a buffer of another store");
    }
    void opened(const char* what) const
    {
        if (!opened_)
            fail(errc::usage, std::string(what) + " before open()");
        int gpu = -1;
        if (cudaGetDevice(&gpu) != cudaSuccess || gpu != gpu_)
            fail(errc::usage, std::string(what) + " with another CUDA device current than at open()");
    }
    static pinned pinned_alloc(size_t bytes, const char* what)
    {
        uint8_t* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess)
            fail(errc::cuda, std::string(what) + ": cudaHostAlloc of " + std::to_string(bytes) + " B");
        return pinned(p);
    }
    template <class T> whole whole_pages(uint64_t lo, uint64_t hi) const
    {
        const uint64_t per = page_ / sizeof(T), a = (lo + per - 1) / per, e = hi / per;
        return e > a ? whole{a, e - a} : whole{};
    }
    // Chunk [lo, hi) (elements) for the host: direct(e, taken, m) for each run of m whole pages the core gave the host
    // in consecutive L2 slots (or, fetching, never written: ZERO), e the run's first element; staged(a, e) for each run
    // [a, e) of elements between them, which go through the stage.
    template <bool LOAD, class T, class Direct, class Staged>
    void walk(uint64_t lo, uint64_t hi, whole w, int b, Direct direct, Staged staged) const
    {
        const uint64_t per = page_ / sizeof(T);
        const uint32_t* taken = taken_host(b);
        uint64_t run = lo;
        for (uint64_t k = 0; k < w.n;) {
            const uint32_t s = taken[k];
            if (s == CLAIMED) {
                k++;
                continue;
            }
            const bool zeros = !LOAD && s == ZERO;  // a fetch's never-written pages: equal answers, not consecutive slots
            uint64_t m = 1;
            while (k + m < w.n && taken[k + m] == (zeros ? ZERO : s + m))
                m++;
            const uint64_t e = (w.first + k) * per;
            if (e > run)
                staged(run, e);
            direct(e, s, m);
            run = e + m * per, k += m;
        }
        if (hi > run)
            staged(run, hi);
    }
    uint8_t* l2_slot(uint32_t j) const { return l2_host_ + (static_cast<size_t>(j) << shift_); }
    uint32_t* taken_host(int b) const { return reinterpret_cast<uint32_t*>(taken_[b].get()); }
    uint32_t* taken_dev(int b) const { return taken_d_[b]; }
    static unsigned blocks(uint64_t threads) { return static_cast<unsigned>((threads + BLOCK - 1) / BLOCK); }
    template <class T> T* stage_dev(int b) const { return reinterpret_cast<T*>(stage_d_[b]); }
    // Blocks for one warp per page of a chunk of `bytes`, at most MAX_BLOCKS and at most one warp per two L1 slots (each
    // warp holds a page in L1: more would only wait for slots).
    unsigned grid(size_t bytes) const
    {
        const size_t warps = std::min<size_t>((bytes >> shift_) + 2, std::max<uint64_t>(l1_ / 2, 1));  // + 2: partial ends
        return static_cast<unsigned>(std::min<size_t>(MAX_BLOCKS, (warps + BLOCK / WARP - 1) / (BLOCK / WARP)));
    }

    // Elements [at, at + count) of h in staging-sized chunks: start(done, n, stage) fills or drains stage b on st,
    // finish(done, n, stage) runs once that work is done; two stages alternate.
    template <class T, class Start, class Finish>
    void chunks(const buffer<T, Cache>& h, uint64_t count, uint64_t at, cudaStream_t st, const char* what, Start start, Finish finish)
    {
        mine(h, what);
        if (at > h.size() || count > h.size() - at)
            fail(errc::usage, std::string(what) + ": elements " + std::to_string(at) + " to " + std::to_string(at + count) +
                                  " of a buffer of " + std::to_string(h.size()));
        const uint64_t per = STAGE_BYTES / sizeof(T);
        uint64_t last_done = 0, last_n = 0;
        int b = 0;
        for (uint64_t done = 0; done < count; done += per, b ^= 1) {
            const uint64_t n = std::min(per, count - done);
            ck(cudaEventSynchronize(staged_[b].get()), "staging");  // the buffer's previous chunk is through
            start(done, n, b);
            ck(cudaGetLastError(), what);
            ck(cudaEventRecord(staged_[b].get(), st), "staging");
            if (done) {
                ck(cudaEventSynchronize(staged_[b ^ 1].get()), what);
                finish(last_done, last_n, b ^ 1);
            }
            last_done = done, last_n = n;
        }
        if (count) {
            ck(cudaEventSynchronize(staged_[b ^ 1].get()), what);
            finish(last_done, last_n, b ^ 1);
        }
    }

    void attach(uint8_t* image, bool has_ssd_streams)
    {
        if (kind_ == REAL) {
            if (pages_ || has_ssd_streams) {
                ssd_ = std::make_unique<device>(static_cast<uint32_t>(l1_), static_cast<uint32_t>(l2_), pages_,
                                                l2_ ? l2_host_ : nullptr, drives_, extra_ssd_pages_);
                if (pages_)
                    c_ = Cache(ssd_->get());
            }
        } else if (pages_) {  // with no SSD every page fits: the controller is never started and its "image" never touched
            emu_ = std::make_unique<emu_device>(static_cast<uint32_t>(l1_), static_cast<uint32_t>(l2_), DEFAULT_QUEUES, pages_, shift_,
                                                true, image ? image : l2_dev_, l2_ ? l2_dev_ : nullptr);
            c_ = Cache(emu_->c);
        }
    }

    uint64_t auto_l2() const
    {
        uint64_t avail = 0;  // kB
        std::ifstream f("/proc/meminfo");
        for (std::string key; f >> key >> avail && key != "MemAvailable:";)
            f.ignore(std::numeric_limits<std::streamsize>::max(), '\n');  // the rest of the line
        avail = f ? avail * 1024 : 0;
        const uint64_t all = pages_ * page_, need = 2 * STAGE_BYTES + HOST_RESERVE;
        avail = avail > need ? avail - need : 0;
        if (avail >= all)
            return pages_;
        const uint64_t image = kind_ == EMU ? all : 0;
        return avail > image ? (avail - image) / page_ : 0;
    }

    // Whether n1 L1 pages, their state and the reserve fit in free VRAM.
    bool room(uint64_t n1) const
    {
        size_t free = 0, total = 0;
        ck(cudaMemGetInfo(&free, &total), "free VRAM");
        const size_t nd = kind_ == REAL ? drives_.parts.size() : 1;
        return VRAM_RESERVE + n1 * page_ + state_bytes(pages_, n1, l2_) + page_ + slot_table_bytes(nd, n1 + l2_) <= free;  // + the page of zeros
    }

    uint64_t auto_l1() const
    {
        uint64_t lo = std::min(MIN_L1, pages_), hi = pages_;  // the most L1 slots that fit, beside their state
        if (!room(lo))
            fail(errc::usage, "not enough free VRAM for L1");
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo + 1) / 2;
            room(mid) ? lo = mid : hi = mid - 1;
        }
        return lo;
    }

    drive_options drives_;
    uint32_t shift_;
    std::optional<uint64_t> l1_bytes_, l2_bytes_;
    int kind_, gpu_ = -1;
    uint64_t pages_ = 0, l1_ = 0, l2_ = 0, extra_ssd_pages_ = 0;
    size_t page_ = 0;
    bool fit_ = false, opened_ = false;
    pinned l2_mem_, image_, stage_[2], taken_[2], stream_host_;
    uint8_t* stage_d_[2] = {};
    uint32_t* taken_d_[2] = {};
    std::unique_ptr<uint8_t, detail::device_free> zeros_, stream_vram_dev_;
    detail::vram_block stream_vram_p2p_;
    std::vector<std::weak_ptr<detail::stream_record>> streams_;
    std::mutex copying_;  // one copy at a time uses the stages
    uint8_t *l2_host_ = nullptr, *l2_dev_ = nullptr;
    stream_handle stream_;
    event_handle staged_[2], took_[2];  // took_: a load chunk's slots are given (take_pages done)
    Cache c_{};
    std::error_code deferred_;  // a buffer's pages could not be freed (status)
    std::unique_ptr<device> ssd_;  // after the memory it uses: destroyed first
    std::unique_ptr<emu_device> emu_;
};

template <class T, class Cache> basic_store<Cache>& buffer<T, Cache>::store() const
{
    if (!store_)
        throw std::system_error(make_error_code(errc::usage), "xmem::buffer: moved from");
    return *store_;
}
template <class T, class Cache> void buffer<T, Cache>::release() noexcept
{
    if (store_)
        store_->discard(first_ * sizeof(T), n_ * sizeof(T));
    store_ = nullptr;
}

namespace detail {
struct copier {
    template <class T, class C> static void in(const T* src, uint64_t n, buffer<T, C>& dst, uint64_t at, cudaStream_t s)
    {
        dst.store().load(dst, src, n, at, s);
    }
    template <class T, class C> static void out(const buffer<T, C>& src, T* dst, uint64_t n, uint64_t at, cudaStream_t s)
    {
        src.store().fetch(src, dst, n, at, s);
    }
};
}  // namespace detail

// src into dst from element at, ordered on s; returns once the copy is complete, as a copy from pageable memory does.
// Copies on one store run one at a time (they share its stages); no kernel may use dst meanwhile.
template <class T, class Cache>
void copy(cuda::std::span<const cuda::std::type_identity_t<T>> src, buffer<T, Cache>& dst, cuda::stream_ref s, uint64_t at = 0)
{
    detail::copier::in(src.data(), src.size(), dst, at, s.get());
}
template <class T, class Cache> void copy(cuda::std::span<const cuda::std::type_identity_t<T>> src, buffer<T, Cache>& dst)
{
    copy(src, dst, dst.store().stream());
}
// dst.size() elements of src from element at into dst, ordered on s; returns once dst holds them. No kernel may write
// src meanwhile.
template <class T, class Cache>
void copy(const buffer<T, Cache>& src, cuda::std::span<cuda::std::type_identity_t<T>> dst, cuda::stream_ref s, uint64_t at = 0)
{
    detail::copier::out(src, dst.data(), dst.size(), at, s.get());
}
template <class T, class Cache> void copy(const buffer<T, Cache>& src, cuda::std::span<cuda::std::type_identity_t<T>> dst)
{
    copy(src, dst, src.store().stream());
}

using store = basic_store<>;

}  // namespace xmem
