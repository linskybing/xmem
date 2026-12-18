// Where an NVMe completion queue holds the completion of a ring position, and the phase tag that entry carries once it
// is posted: the controller posts in ring order, phase 1 on the first lap over zeroed memory, flipped every lap. No
// CUDA calls, so host tests check it; nvme_wait (host.h) and the arbiter's relay arm (wave_relay.h, host and GPU) build
// on it.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define XMEM_CQ_HD __host__ __device__
#else
#define XMEM_CQ_HD
#endif

namespace xmem {

constexpr uint64_t CQE_BYTES = 16, CQE_DW3 = 12;  // completion entry; byte offset of its DW3
constexpr uint32_t CQE_PHASE = 1u << 16;         // phase tag, in DW3

struct cq_mark {
    uint32_t entry;  // the CQ entry of the position
    bool phase;      // its phase tag once posted: wait until set (AND), else until clear (NOR)
    XMEM_CQ_HD constexpr uint64_t dw3_offset() const { return entry * CQE_BYTES + CQE_DW3; }
    constexpr uint32_t wait_value() const { return phase ? CQE_PHASE : ~CQE_PHASE; }
};

// position: completions posted before it since the queue was created; entries: the CQ's size.
XMEM_CQ_HD constexpr cq_mark cq_mark_at(uint64_t position, uint32_t entries)
{
    return {uint32_t(position % entries), (position / entries) % 2 == 0};
}

}  // namespace xmem
