// One batch's page list: the distinct pages that hold its candidates, ascending (slot j of the read gets page[j]), and
// the way back from every candidate to its vector: the distinct candidate ids, ascending, each one's slot, and each
// candidate's index among them. Built on the host for every arm alike.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "data.h"

namespace vsearch {

constexpr uint64_t NONE = ~0ull;  // the offset of a missing candidate

struct plan {
    std::vector<uint64_t> page;   // the reads: slot j holds page[j]
    std::vector<int64_t> id;      // distinct candidate ids, ascending
    std::vector<uint32_t> slot;   // per distinct id: the slot of its page (ascending with the id)
    std::vector<int32_t> rank;    // per candidate: its id's index in `id`, -1 for none
    std::vector<std::pair<int64_t, uint32_t>> order;  // (id, candidate), kept so a batch allocates nothing
};

// cand: n candidate ids (-1: none, as FAISS returns); every other id must lie in [0, ntotal).
inline void make_plan(const int64_t* cand, size_t n, uint64_t ntotal, const layout& l, plan& p)
{
    if (n > INT32_MAX) throw std::invalid_argument("too many candidates in one batch");
    p.page.clear(), p.id.clear(), p.slot.clear(), p.order.clear(), p.rank.assign(n, -1);
    for (size_t c = 0; c < n; c++) {
        if (cand[c] == -1) continue;
        if (cand[c] < 0 || uint64_t(cand[c]) >= ntotal) throw std::runtime_error("a candidate id outside the dataset");
        p.order.emplace_back(cand[c], uint32_t(c));
    }
    std::sort(p.order.begin(), p.order.end());
    for (const auto& [id, c] : p.order) {
        if (p.id.empty() || p.id.back() != id) {
            const uint64_t pg = l.page_of(uint64_t(id));
            if (p.page.empty() || p.page.back() != pg) p.page.push_back(pg);
            p.id.push_back(id);
            p.slot.push_back(uint32_t(p.page.size() - 1));
        }
        p.rank[c] = int32_t(p.id.size() - 1);
    }
}

// Replicated layout: each of n drives holds the whole range at the same offset, and page pg is read from drive pg % n,
// into the same slot as with one drive; so any n reads the same bytes and each drive serves about 1/n of a batch.
inline unsigned drive_of(uint64_t pg, size_t n) { return unsigned(pg % n); }

// Per-drive page counts and exclusive prefix offsets for partitioning `page` by drive_of(pg, nd).
inline void drive_partition(const std::vector<uint64_t>& page, size_t nd, std::vector<uint32_t>& count, std::vector<uint32_t>& offset)
{
    if (!nd || page.size() > UINT32_MAX) throw std::invalid_argument("drive_partition: invalid drive count or page count");
    count.assign(nd, 0);
    for (uint64_t pg : page) count[drive_of(pg, nd)]++;
    offset.resize(nd);
    uint32_t pos = 0;
    for (size_t r = 0; r < nd; r++) offset[r] = pos, pos += count[r];
}

// The first slot of share r of t contiguous shares of n slots (share t is n): how a reader splits a batch over its rings.
inline size_t share(size_t n, size_t r, size_t t) { return n * r / t; }

// Where a reader leaves the vectors: in the plan's page slots, one record per distinct id (in id order), or the whole
// packed range (all vectors resident).
enum class place { pages, records, packed };

// Byte of distinct id k's vector in the page slots.
inline uint64_t in_slots(const plan& p, const layout& l, size_t k)
{
    return p.slot[k] * PAGE + uint64_t(p.id[k]) % l.per_page * l.record;
}

// Per candidate, the byte of its vector in the reader's VRAM (NONE for none).
inline void offsets(const plan& p, const layout& l, place w, uint64_t* off)
{
    for (size_t c = 0; c < p.rank.size(); c++) {
        const int32_t k = p.rank[c];
        off[c] = k < 0 ? NONE : w == place::pages ? in_slots(p, l, k) : w == place::records ? uint64_t(k) * l.record
                                                                                              : l.offset(uint64_t(p.id[k]));
    }
}

inline void offsets(const plan& p, const layout& l, place w, std::vector<uint64_t>& off)
{
    off.resize(p.rank.size());
    offsets(p, l, w, off.data());
}

// first[c]: the first distinct id whose page is in chunk c (slots [c * chunk, (c + 1) * chunk)); first[chunks] = ids.
inline void chunk_firsts(const plan& p, uint32_t chunk, std::vector<uint32_t>& first)
{
    const size_t chunks = (p.page.size() + chunk - 1) / chunk;
    first.resize(chunks + 1);
    for (size_t c = 0; c <= chunks; c++)
        first[c] = uint32_t(std::lower_bound(p.slot.begin(), p.slot.end(), uint64_t(c) * chunk) - p.slot.begin());
}

}  // namespace vsearch
