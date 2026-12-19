// Private to vsearch.cu, included before pipeline_cuda.cuh. VSEARCH_URING_CACHE=1 (pipelined uring, VSEARCH_COPY=pages):
// io_uring with a VRAM page cache of the same capacity and admission as xcache's (opt/xcache.cuh), so the cache and the
// read path can be compared apart. In the plan step the host looks every page of the batch up in a page -> slot table;
// the pages not yet cached get the next free slots and are the only ones read (io_uring into the host staging, each
// chunk copied to its contiguous new slots); the re-rank finds every vector in the cache. Capacity VSEARCH_CACHE_PAGES
// (default as xcache: min(dataset pages, 2^20) = 4 GiB). pages_per_batch then counts the pages read from the SSD.
#pragma once
#include <memory>
#include <stdexcept>
#include <vector>

class uring_page_cache {
public:
    // range_pages: pages of [FIRST, FIRST + LEN); slots: VRAM pages
    uring_page_cache(uint64_t range_pages, uint64_t slots)
        : slot_(range_pages, EMPTY), slots_(slots), vram_(device_buffer<char>("uring page cache", slots * PAGE))
    {
    }
    const char* base() const { return vram_.ptr; }
    uint64_t bytes() const { return next_ * PAGE; }  // filled so far: where a valid offset can point

    // Admits p's pages; the misses (ascending, as p.page) go to `reads`, every candidate's vector offset to off.
    // Returns where reads' slot 0 lands: the misses take consecutive slots, so the staged copies stay contiguous.
    // A hit on a page the previous batch is still reading is safe: reads run one at a time, in order, and each ends after
    // its copies to VRAM (pipeline_schedule.h read_, host_staging::finish), before this batch's read and re-rank.
    char* admit(const plan& p, const layout& l, plan& reads, uint64_t* off)
    {
        reads.page.clear();
        const uint64_t first = next_;
        for (uint64_t pg : p.page) {
            if (pg >= slot_.size()) throw std::logic_error("uring cache: a page outside the range");
            if (slot_[pg] != EMPTY) continue;
            // shortcut: append-only, never evicts (xcache at 4 GiB never evicted in these runs); add CLOCK for runs that fill it
            if (next_ == slots_) throw std::runtime_error("uring cache: full; raise VSEARCH_CACHE_PAGES");
            slot_[pg] = uint32_t(next_++);
            reads.page.push_back(pg);
        }
        for (size_t c = 0; c < p.rank.size(); c++) {
            const int32_t k = p.rank[c];
            off[c] = k < 0 ? NONE : uint64_t(slot_[p.page[p.slot[k]]]) * PAGE + uint64_t(p.id[k]) % l.per_page * l.record;
        }
        return vram_.ptr + first * PAGE;
    }

private:
    static constexpr uint32_t EMPTY = ~0u;
    std::vector<uint32_t> slot_;  // per page of the range: its cache slot, EMPTY if not cached
    uint64_t slots_, next_ = 0;
    xmem::arbiter::RtDeviceMem<char> vram_;
};

// The cache for a pipelined uring run, or none (VSEARCH_URING_CACHE unset or 0).
inline std::unique_ptr<uring_page_cache> make_uring_cache(const setup& s, const layout& l, uint64_t ntotal, place where)
{
    if (xmem::env_u64("VSEARCH_URING_CACHE", 0, 0, 1) == 0) return nullptr;
    if (where != place::pages) throw std::runtime_error("VSEARCH_URING_CACHE=1 needs VSEARCH_COPY=pages (the cache holds pages)");
    const uint64_t dpages = l.pages(ntotal);
    const uint64_t slots = xmem::env_u64("VSEARCH_CACHE_PAGES", std::min<uint64_t>(dpages, 1ull << 20), 1, UINT32_MAX - 1);
    if (slots < s.cap) throw std::runtime_error("uring cache: VSEARCH_CACHE_PAGES must hold one batch's pages (BATCH x R)");
    fprintf(stderr, "vsearch: uring cache %llu pages (%.2f GiB)\n", (unsigned long long)slots, double(slots) * PAGE / (1ull << 30));
    return std::make_unique<uring_page_cache>(s.len / PAGE, slots);
}
