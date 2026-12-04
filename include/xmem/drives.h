// The SSDs the environment names: XMEM_PART, the partitions that hold the array, and XMEM_QUEUES, GPU queues on each.
#pragma once
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace xmem {

constexpr unsigned DRIVES = 8;   // SSDs one array can be striped over
constexpr unsigned QUEUES = 16;  // GPU queues over all SSDs: one 64 KiB VRAM page of page-aligned completion queues

// v as an unsigned decimal or 0x number in x; false if v is empty, signed, spaced, not a number or too large.
inline bool to_u64(const std::string& v, uint64_t& x)
{
    char* end = nullptr;
    errno = 0;
    const int base = v.rfind("0x", 0) == 0 || v.rfind("0X", 0) == 0 ? 16 : 10;  // base 0 would read 0100 as octal
    x = v.empty() || v[0] < '0' || v[0] > '9' ? 0 : strtoull(v.c_str(), &end, base);
    return end && !*end && errno != ERANGE;
}

// Environment variable name as such a number; def when unset.
inline uint64_t env_u64(const char* name, uint64_t def)
{
    const char* s = getenv(name);
    uint64_t x = def;
    if (s && !to_u64(s, x))
        throw std::runtime_error(std::string("xmem: ") + name + " is not an unsigned number: " + s);
    return x;
}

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

// Partitions that hold the array: 1 to DRIVES, each a block device name (empty, ".", ".." or a '/' would leave
// /sys/class/block and /dev, where the name is looked up).
inline std::vector<std::string> checked_parts(std::vector<std::string> v)
{
    const auto bad = [](const std::string& s) { return s.empty() || s == "." || s == ".." || s.find('/') != s.npos; };
    if (v.empty() || v.size() > DRIVES || std::any_of(v.begin(), v.end(), bad))
        throw std::runtime_error("xmem: set XMEM_PART to the partition that holds the array, e.g. nvme0n1p3, or to at most " +
                                 std::to_string(DRIVES) + " partitions on different SSDs, comma-separated, to stripe it");
    return v;
}

// PCI address bdf (domain:bus:device.function in hex, nothing after it) as the device id /dev/xmem maps addresses
// for; false if bdf is not one (it also names a /sys/bus/pci/devices entry, so nothing else may pass).
inline bool pci_id(const std::string& bdf, uint32_t& id)
{
    unsigned dom, bus, dev, fn;
    int end = 0;
    if (bdf.empty() || !isxdigit((unsigned char) bdf[0]) ||  // %x would take blanks, a sign and 0x first
        sscanf(bdf.c_str(), "%x:%x:%x.%x%n", &dom, &bus, &dev, &fn, &end) != 4 || end != (int) bdf.size() || dom > 0xffff ||
        bus > 0xff || dev > 0x1f || fn > 7)
        return false;
    id = dom << 16 | bus << 8 | dev << 3 | fn;
    return true;
}

// The partitions XMEM_PART names.
inline std::vector<std::string> parts() { return checked_parts(env_list("XMEM_PART")); }

// GPU queues on each of nd SSDs: 1 to QUEUES / nd; unset: 8, or QUEUES / nd if that is fewer.
inline uint32_t checked_queues(std::optional<uint64_t> n, size_t nd)
{
    const uint64_t most = QUEUES / nd;
    if (!n)
        return std::min<uint64_t>(8, most);
    if (!*n || *n > most)  // none: the device side would divide by zero choosing a queue
        throw std::runtime_error("xmem: XMEM_QUEUES must be 1 to " + std::to_string(most) + " with " + std::to_string(nd) +
                                 " SSDs (" + std::to_string(QUEUES) + " queues over all)");
    return *n;
}

// Environment variable name as a number; none when unset.
inline std::optional<uint64_t> env_opt(const char* name)
{
    return getenv(name) ? std::optional<uint64_t>(env_u64(name, 0)) : std::nullopt;
}

// GPU queues on each of nd SSDs, from XMEM_QUEUES.
inline uint32_t queues_per_drive(size_t nd) { return checked_queues(env_opt("XMEM_QUEUES"), nd); }

// What xmem::device takes from the environment, for callers that name their drives themselves instead of setting
// variables: parts as XMEM_PART; nvme and qid as XMEM_NVME / XMEM_QID (an empty or missing item: from sysfs); queues
// per drive as XMEM_QUEUES and page bytes as XMEM_PAGE (unset: the defaults). The device checks every field.
struct drive_options {
    std::vector<std::string> parts, nvme, qid;
    std::optional<uint64_t> queues, page;
    static drive_options from_env()
    {
        return {env_list("XMEM_PART"), env_list("XMEM_NVME"), env_list("XMEM_QID"), env_opt("XMEM_QUEUES"),
                env_opt("XMEM_PAGE")};
    }
};

}  // namespace xmem
