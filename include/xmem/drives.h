// The SSDs the environment names: XMEM_PART, the partitions that hold the array, and XMEM_QUEUES, GPU queues on each.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xmem {

constexpr unsigned DRIVES = 8;   // SSDs one array can be striped over
constexpr unsigned QUEUES = 16;  // GPU queues over all SSDs: one 64 KiB VRAM page of page-aligned completion queues

// The comma-separated items of environment variable name, at most `most` (one per SSD: a value for an SSD that is
// not there is a mistake); none when unset.
inline std::vector<std::string> env_list(const char* name, size_t most = SIZE_MAX)
{
    std::vector<std::string> v;
    for (const char* s = getenv(name); s; s = strchr(s, ',') ? strchr(s, ',') + 1 : nullptr)
        v.emplace_back(s, strcspn(s, ","));
    if (v.size() > most)
        throw std::runtime_error(std::string("xmem: ") + name + " has more than " + std::to_string(most) + " items");
    return v;
}

// The partitions XMEM_PART names: 1 to DRIVES, none empty.
inline std::vector<std::string> parts()
{
    const std::vector<std::string> v = env_list("XMEM_PART");
    if (v.empty() || v.size() > DRIVES || std::count(v.begin(), v.end(), ""))
        throw std::runtime_error("xmem: set XMEM_PART to the partition that holds the array, e.g. nvme0n1p3, or to at most " +
                                 std::to_string(DRIVES) + " partitions on different SSDs, comma-separated, to stripe it");
    return v;
}

// GPU queues on each of nd SSDs, from XMEM_QUEUES: 1 to QUEUES / nd; default 8, or QUEUES / nd if that is fewer.
inline uint32_t queues_per_drive(size_t nd)
{
    const char* s = getenv("XMEM_QUEUES");
    const uint64_t most = QUEUES / nd, n = s ? strtoull(s, nullptr, 0) : std::min<uint64_t>(8, most);
    if (!n || n > most)  // none: the device side would divide by zero choosing a queue
        throw std::runtime_error("xmem: XMEM_QUEUES must be 1 to " + std::to_string(most) + " with " + std::to_string(nd) +
                                 " SSDs (" + std::to_string(QUEUES) + " queues over all)");
    return n;
}

}  // namespace xmem
