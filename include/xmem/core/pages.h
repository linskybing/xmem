// Page sizes the hardware fixes, and the bus address of a byte of pinned VRAM.
#pragma once
#include <cstdint>
#include <vector>

namespace xmem {

constexpr uint64_t NVME_PAGE = 4096;     // NVMe memory page (CC.MPS 0): one PRP entry points into one
constexpr uint64_t GPU_PAGE = 64 << 10;  // the unit VRAM is pinned in: one bus address per page

// Bus address of byte off of a pinned VRAM range, from its per-GPU_PAGE addresses.
inline uint64_t bus_at(const std::vector<uint64_t>& pages, uint64_t off) { return pages[off / GPU_PAGE] + off % GPU_PAGE; }

}  // namespace xmem
