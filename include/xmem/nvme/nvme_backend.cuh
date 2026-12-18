// GPU-issued NVMe as a cache backend (backend.h); real SSDs, the emulator and the tests' controller all serve it.
// Page p is page p / nd of drive p % nd; each warp uses the queue of its SM and warp slot on that drive.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "xmem/core/backend.h"
#include "xmem/core/drives.h"
#include "xmem/core/pages.h"
#include "xmem/nvme/nvme.cuh"
#include "xmem/options.h"
#include "xmem/core/process.h"

namespace xmem {

constexpr unsigned MPS = NVME_PAGE;  // unsigned: device-side PRP arithmetic stays 32-bit
constexpr unsigned PRP_ENTRY = 8;   // bytes of a PRP entry (one bus address)
constexpr unsigned PRP_LIST = 128;  // bytes of PRP list per slot: 15 entries after PRP1, pages up to 64 KiB
static_assert(uint64_t{PRP_LIST} / PRP_ENTRY * MPS >= MAX_PAGE, "a slot's PRP list covers the largest page");

struct nvme_backend {
    struct state {               // inside the cache, passed by value to kernels
        uint64_t lba0[DRIVES] = {};  // per drive: LBA of its first page
        uint64_t pages[DRIVES] = {};  // per drive: page count within its partition
        uint32_t nsid[DRIVES] = {};
        uint32_t nd = 0, nq = 0;     // drives; queues per drive
        uint32_t lbas = 0, slots = 0;  // LBAs per page; slots of the cache (L1's, then L2's)
        uint64_t* bus = nullptr; // per drive: PRP1 of each slot, then each slot's PRP2 (docs/design.md, "NVMe queues")
        nvme_queue* q = nullptr; // nd * nq: each drive's queues together
    };
    struct ticket {               // a sent command: its queue and ring position (NO_POS: never sent)
        nvme_queue* q;
        unsigned long long pos;
    };

    __device__ static ticket submit_read(const state& s, uint64_t page, uint32_t slot, unsigned* notify = nullptr)
    {
        return submit(s, NVME_READ, page, slot, notify);
    }
    __device__ static ticket submit_write(const state& s, uint64_t page, uint32_t slot)
    {
        return submit(s, NVME_WRITE, page, slot, nullptr);
    }
    __device__ static unsigned wait(const state&, ticket t) { return t.pos == NO_POS ? NOT_SENT : nvme_take(*t.q, t.pos); }
    __device__ static unsigned wait_ahead(const state&, ticket t, const unsigned* notify)
    {
        return t.pos == NO_POS ? NOT_SENT : nvme_result(*t.q, notify);
    }

    // One Flush per drive, all sent before any is waited for; the first failure's status.
    __device__ static unsigned flush(const state& s)
    {
        constexpr uint64_t NO_LBA = 0, ONE_BLOCK = 1, NO_PRP = 0;  // a Flush moves no data
        ticket t[DRIVES];
        for (uint32_t d = 0; d < s.nd; d++) {
            nvme_queue& q = s.q[size_t{d} * s.nq];
            t[d] = {&q, nvme_submit(q, nvme_claim(q), s.nsid[d], NVME_FLUSH, NO_LBA, ONE_BLOCK, NO_PRP, NO_PRP)};
        }
        unsigned first = 0;
        for (uint32_t d = 0; d < s.nd; d++) {
            const unsigned st = wait(s, t[d]);
            first = first ? first : st;
        }
        return first;
    }

private:
    static constexpr uint32_t SM_HASH = 0x9E3779B1u, SLOT_HASH = 0x85EBCA77u, HASH_SHIFT = 16;  // multiplicative hashing
    // Queue of drive d for the calling warp: its SM and warp slot together, so small grids (which the block scheduler
    // places on every other SM first) still use every queue.
    __device__ static nvme_queue& queue(const state& s, uint32_t d)
    {
        return s.q[d * s.nq + ((sm_id() * SM_HASH + warp_slot() * SLOT_HASH) >> HASH_SHIFT) % s.nq];
    }

    // nvme_claim waits for the ring position's id while taking completions for others (rule 3).
    __device__ static ticket submit(const state& s, uint8_t op, uint64_t page, uint32_t slot, unsigned* notify)
    {
        if (!s.nd || s.nd > DRIVES)
            return {nullptr, NO_POS};
        const uint32_t d = page % s.nd;
        const uint64_t local = page / s.nd;
        const lba_extent ext{s.lba0[d], s.pages[d], s.lbas};
        if (!ext.contains(local))  // refuse out-of-partition LBAs before claiming a queue slot
            return {nullptr, NO_POS};
        nvme_queue& q = queue(s, d);
        const unsigned long long pos = nvme_claim(q);  // first: see nvme_claim
        const uint64_t* bus = s.bus + static_cast<size_t>(d) * 2 * s.slots;
        return {&q, nvme_submit(q, pos, s.nsid[d], op, ext.lba(local), s.lbas, bus[slot], bus[s.slots + slot], notify)};
    }
};
static_assert(can_write<nvme_backend>, "the NVMe backend writes");

// Threads per queue when depth GPU threads, one command each in flight, share nq queues in whole warps.
__host__ __device__ inline unsigned warp_queue_threads(unsigned depth, unsigned nq)
{
    return ((depth + nq - 1) / nq + WARP - 1) / WARP * WARP;
}

// Thread i's queue of drive 0 in a grid of nq * warp_queue_threads(depth, nq) threads (depth >= 1) in blocks of whole
// warps: queue j takes threads [j * per_q, (j + 1) * per_q), so the lanes of one warp never write two queues' doorbells
// (docs/design.md, NVMe queues), and runs the first depth / nq of them (+1 for j < depth % nq); nullptr for the rest.
// rank: the thread's place in [0, depth), with rank % nq its queue. At most IDS run per queue while depth <= nq * IDS.
__device__ inline nvme_queue* warp_queue(const nvme_backend::state& s, unsigned depth, unsigned i, unsigned& rank)
{
    const unsigned per_q = warp_queue_threads(depth, s.nq), j = i / per_q, k = i % per_q;
    if (j >= s.nq || k >= depth / s.nq + (j < depth % s.nq))
        return nullptr;
    rank = k * s.nq + j;
    return &s.q[j];
}

// 4 KiB pieces of memory that n slots of 1 << shift bytes take (pages under 4 KiB share them).
inline size_t pieces(uint32_t shift, size_t n) { return ((n << shift) + MPS - 1) / MPS; }

// Host RAM the PRP lists need: none up to two MPS pages (PRP1 and PRP2 cover them), else PRP_LIST per slot and drive.
inline size_t prp_list_bytes(uint32_t shift, size_t nd, size_t slots)
{
    return (size_t{1} << shift) > size_t{2} * MPS ? (size_t{PRP_LIST} * nd * slots + MPS - 1) / MPS * MPS : 0;
}

// VRAM the PRP1 and PRP2 of every slot take, per drive.
inline size_t slot_table_bytes(size_t nd, size_t slots) { return 2 * sizeof(uint64_t) * nd * slots; }

// Uploads each slot's PRP1 and PRP2 for every drive (s.nd set). piece: per drive, the bus address of every 4 KiB piece
// of the L1 slots' memory, then of L2's; lists: prp_list_bytes of host RAM for the PRP lists; lists_bus: per drive, the
// address of each of its 4 KiB pieces.
inline cudaError_t set_slots(nvme_backend::state& s, uint32_t shift, uint32_t n1, uint32_t n2,
                             const std::vector<uint64_t>& piece, uint64_t* lists, const uint64_t* lists_bus)
{
    const size_t page = size_t{1} << shift, n = page / MPS, slots = size_t{n1} + n2, per = piece.size() / s.nd;
    const size_t list_pieces = prp_list_bytes(shift, s.nd, slots) / MPS;
    std::vector<uint64_t> v(2 * slots * s.nd);  // PRP1, then PRP2, of each slot
    for (size_t d = 0; d < s.nd; d++)
        for (size_t i = 0; i < slots; i++) {
            const size_t at = (i < n1 ? i : i - n1) * page, k = d * per + (i < n1 ? 0 : pieces(shift, n1)) + at / MPS;
            const size_t list = (d * slots + i) * PRP_LIST;  // this drive's list for the slot holds its own addresses
            uint64_t* prp = &v[d * 2 * slots + i];
            prp[0] = piece[k] + at % MPS;
            if (n == 2)
                prp[slots] = piece[k + 1];
            else if (n > 2) {
                std::copy(&piece[k + 1], &piece[k + n], lists + list / PRP_ENTRY);
                prp[slots] = lists_bus[d * list_pieces + list / MPS] + list % MPS;
            }
        }
    if (cudaError_t e = cudaMalloc(&s.bus, v.size() * sizeof(uint64_t)))
        return e;
    s.slots = static_cast<uint32_t>(slots);
    return cudaMemcpy(s.bus, v.data(), v.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
}

// Frees what set_slots allocated.
inline cudaError_t free_slots(nvme_backend::state& s)
{
    const cudaError_t e = cudaFree(s.bus);
    s.bus = nullptr;
    return e;
}

}  // namespace xmem
