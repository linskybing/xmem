// Where a store's open() puts each live stream: its SSD pages after those already placed, its host and VRAM homes in
// two shared allocations, and with stream queues on a real SSD two transfer page sets in a third.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "xmem/core/pages.h"
#include "xmem/error.h"
#include "xmem/stream.h"

namespace xmem::detail {

using live_records = std::vector<std::shared_ptr<stream_record>>;

struct stream_layout {
    size_t host_off = 0, vram_off = 0, xfer_off[2] = {};
};
struct stream_plan {  // each live stream's place in the three shared allocations, and their sizes
    std::vector<stream_layout> layout;
    size_t host = 0, vram = 0, xfer = 0;
    bool has_ssd = false;
};

[[noreturn]] inline void plan_fail(const std::string& what)
{
    throw std::system_error(make_error_code(errc::usage), "xmem::store: " + what);
}

inline size_t add_size(size_t a, size_t b, const char* what)
{
    if (b > SIZE_MAX - a)
        plan_fail(what);
    return a + b;
}
inline size_t align_size(size_t v, size_t a, const char* what)
{
    const size_t r = v % a;
    return r ? add_size(v, a - r, what) : v;
}

// A stream's SSD pages follow the previous stream's; its host and VRAM homes go 256 B aligned into the shared ones.
inline void place_homes(stream_record& r, size_t page, bool alloc_xfer, uint64_t& ssd_pages, stream_plan& p, stream_layout& lay)
{
    r.page_bytes = page;
    r.ssd_pages_per_group = ceil_div_u64(r.place.ssd * r.unit_bytes, page);
    if (r.groups && r.ssd_pages_per_group > (UINT64_MAX - ssd_pages) / r.groups)
        plan_fail("stream SSD extent overflows");
    r.ssd_page_base = ssd_pages;
    ssd_pages += r.groups * r.ssd_pages_per_group;
    p.has_ssd = p.has_ssd || r.place.ssd > 0;
    r.xfer_slots = (alloc_xfer && r.place.ssd) ? (r.xfer_slots ? r.xfer_slots : r.ssd_pages_per_group) : 0;
    const uint64_t h64 = r.groups * r.place.host * r.unit_bytes;
    if (h64) {
        if (h64 > SIZE_MAX)
            plan_fail("stream host home size overflows");
        p.host = align_size(p.host, 256, "stream host size overflows");
        lay.host_off = p.host;
        p.host = add_size(p.host, static_cast<size_t>(h64), "stream host size overflows");
    }
    const uint64_t v64 = r.groups * r.place.vram * r.unit_bytes;
    if (v64) {
        if (v64 > SIZE_MAX)
            plan_fail("stream VRAM home size overflows");
        p.vram = align_size(p.vram, 256, "stream VRAM size overflows");
        lay.vram_off = p.vram;
        p.vram = add_size(p.vram, static_cast<size_t>(v64), "stream VRAM size overflows");
    }
}

// Two transfer page sets per stream with an SSD home, each from a GPU page boundary: 4 KiB PRP pieces stay in one page.
inline void place_transfer_pages(const live_records& live, size_t page, stream_plan& p)
{
    for (size_t i = 0; i < live.size(); i++) {
        const stream_record& r = *live[i];
        if (!r.place.ssd || !r.xfer_slots)
            continue;
        if (r.xfer_slots > SIZE_MAX / page)
            plan_fail("stream transfer slots size overflows");
        const size_t xbytes = static_cast<size_t>(r.xfer_slots) * page;
        for (int b = 0; b < 2; b++) {
            p.xfer = align_size(p.xfer, GPU_PAGE, "stream transfer VRAM overflows");
            p.layout[i].xfer_off[b] = p.xfer;
            p.xfer = add_size(p.xfer, xbytes, "stream transfer VRAM overflows");
        }
    }
}

// page: the store's page size; alloc_xfer: real SSD stream queues exist; ssd_pages: SSD pages already placed, advanced.
inline stream_plan plan_streams(const live_records& live, size_t page, bool alloc_xfer, uint64_t& ssd_pages)
{
    stream_plan p;
    p.layout.resize(live.size());
    for (size_t i = 0; i < live.size(); i++)
        place_homes(*live[i], page, alloc_xfer, ssd_pages, p, p.layout[i]);
    if (alloc_xfer && p.has_ssd)
        place_transfer_pages(live, page, p);
    return p;
}

}  // namespace xmem::detail
