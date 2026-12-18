// Checks of the SSDs a configuration names (the partitions that hold the array, the GPU queues on each) and of the
// numbers it gives; options.h reads them from the environment.
#pragma once
#include <dirent.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace xmem {

constexpr unsigned DRIVES = 8;   // SSDs one array can be striped over
constexpr unsigned QUEUES = 32;  // GPU queues over all SSDs; each takes 4 KiB of pinned VRAM for its completion queue
constexpr unsigned DEFAULT_QUEUES = 8;  // per SSD, when XMEM_QUEUES is unset

// Partition LBA bounds for one drive: whole pages in [0, pages) map to [lba0, lba0 + pages * lbas).
struct lba_extent {
    uint64_t lba0 = 0, pages = 0;
    uint32_t lbas = 0;
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr bool contains(uint64_t drive_page) const noexcept
    {
        return lbas != 0 && drive_page < pages;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr uint64_t lba(uint64_t drive_page) const noexcept
    {
        return lba0 + drive_page * lbas;
    }
};

// v as an unsigned decimal or 0x number in x; false if v is empty, signed, spaced, not a number or too large.
inline bool to_u64(const std::string& v, uint64_t& x)
{
    char* end = nullptr;
    errno = 0;
    const int base = v.rfind("0x", 0) == 0 || v.rfind("0X", 0) == 0 ? 16 : 10;  // base 0 would read 0100 as octal
    x = v.empty() || v[0] < '0' || v[0] > '9' ? 0 : strtoull(v.c_str(), &end, base);
    return end && !*end && errno != ERANGE;
}

// v as a finite decimal number in x; false if v is empty, spaced, not a number, inf or nan.
inline bool to_f64(const std::string& v, double& x)
{
    char* end = nullptr;
    x = v.empty() || isspace((unsigned char) v[0]) ? NAN : strtod(v.c_str(), &end);
    return end && !*end && std::isfinite(x);
}

// s as an unsigned number in [lo, hi] (to_u64), else std::runtime_error naming what.
inline uint64_t u64_in(const std::string& s, const std::string& what, uint64_t lo = 0, uint64_t hi = UINT64_MAX)
{
    uint64_t x = 0;
    if (!to_u64(s, x) || x < lo || x > hi)
        throw std::runtime_error("xmem: " + what + " must be a number from " + std::to_string(lo) + " to " + std::to_string(hi) +
                                 ": " + s);
    return x;
}

// s as a finite number >= lo (to_f64), else std::runtime_error naming what.
inline double f64_in(const std::string& s, const std::string& what, double lo)
{
    double x = 0;
    if (!to_f64(s, x) || x < lo) {
        char bound[32];
        snprintf(bound, sizeof bound, "%g", lo);  // to_string would print 1e-9 as 0.000000
        throw std::runtime_error("xmem: " + what + " must be a number >= " + bound + ": " + s);
    }
    return x;
}

// Command-line argument i as such a number; def when there are not that many arguments.
inline uint64_t arg_u64(int argc, char** argv, int i, uint64_t def, uint64_t lo = 0, uint64_t hi = UINT64_MAX)
{
    return i < argc ? u64_in(argv[i], "argument " + std::to_string(i), lo, hi) : def;
}
inline unsigned arg_u32(int argc, char** argv, int i, unsigned def, unsigned lo = 0, unsigned hi = UINT32_MAX)
{
    return static_cast<unsigned>(arg_u64(argc, argv, i, def, lo, hi));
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

// PCI address bdf as sysfs writes it (dddd:bb:dd.f, hex) as the device id /dev/xmem maps addresses for; false if bdf
// is not one (it also names a /sys/bus/pci/devices entry, so nothing else may pass).
inline bool pci_id(const std::string& bdf, uint32_t& id)
{
    if (bdf.size() != 12)
        return false;
    for (size_t i = 0; i < bdf.size(); i++)  // fixed widths: a blank, a sign, 0x or a short field fails
        if (i == 4 || i == 7 ? bdf[i] != ':' : i == 10 ? bdf[i] != '.' : !isxdigit(static_cast<unsigned char>(bdf[i])))
            return false;
    const auto hex = [&](size_t at, size_t n) { return static_cast<uint32_t>(std::stoul(bdf.substr(at, n), nullptr, 16)); };
    const uint32_t dev = hex(8, 2), fn = hex(11, 1);
    if (dev > 0x1f || fn > 7)
        return false;
    id = hex(0, 4) << 16 | hex(5, 2) << 8 | dev << 3 | fn;
    return true;
}

// A partition or whole namespace as an issuer needs it, from the sysfs tree at `sys` ("/sys", or a test's tree). given:
// its controller's PCI address from the caller (XMEM_NVME), "" = from sysfs. The LBAs go to the namespace's own
// controller only: device/device names it; a multipath head names none, so given must be a controller of the head's
// subsystem (same subsysnqn), else it is refused.
struct namespace_info {
    std::string bdf;             // the controller
    uint32_t pci = 0;            // its id for /dev/xmem
    uint32_t nsid = 0, lba_bytes = 0;
    uint64_t lba0 = 0;           // first LBA (a partition's start; 0 for the whole namespace)
    uint64_t bytes = 0;          // size
    uint64_t max_transfer = 0;   // bytes per command
    int linux_queues = -1;       // Linux's I/O queues on the controller; -1: sysfs does not say (a multipath head)
};
inline namespace_info probe(const std::string& sys, const std::string& part, const std::string& given)
{
    const auto fail = [&](const std::string& why) { throw std::runtime_error("xmem: " + part + ": " + why); };
    const auto num = [&](const std::string& p) {
        uint64_t v;
        if (!(std::ifstream(p) >> v)) fail("cannot read " + p);
        return v;
    };
    const auto word = [](const std::string& p) { std::string s; std::ifstream(p) >> s; return s; };
    checked_parts({part});
    const std::string at = sys + "/class/block/" + part;
    const bool whole = ::access((at + "/partition").c_str(), F_OK) != 0;
    const std::string disk = whole ? at : at + "/..";
    namespace_info n;
    n.lba_bytes = num(disk + "/queue/logical_block_size");
    n.max_transfer = num(disk + "/queue/max_hw_sectors_kb") * 1024;
    n.nsid = num(disk + "/nsid");
    n.bytes = num(at + "/size") * 512;
    if (!n.lba_bytes)
        fail("logical block size 0");
    n.lba0 = whole ? 0 : num(at + "/start") * 512 / n.lba_bytes;
    char real[PATH_MAX];
    const std::string found = realpath((disk + "/device/device").c_str(), real) ? strrchr(real, '/') + 1 : "";
    n.bdf = given.empty() ? found : given;
    if (!pci_id(n.bdf, n.pci))  // before it names a sysfs path
        fail(n.bdf.empty() ? "sysfs names no controller; set XMEM_NVME, e.g. 0000:01:00.0" : "XMEM_NVME " + n.bdf + " is not a PCI address");
    if (!found.empty() && n.bdf != found)
        fail("XMEM_NVME " + n.bdf + " is not its controller (" + found + ")");
    if (found.empty()) {  // multipath head: given must be one of the subsystem's controllers
        const std::string nqn = word(disk + "/device/subsysnqn");
        bool ours = false;
        if (DIR* d = nqn.empty() || n.bdf.empty() ? nullptr : opendir((sys + "/bus/pci/devices/" + n.bdf + "/nvme").c_str())) {
            while (dirent* e = readdir(d))
                ours = ours || (e->d_name[0] != '.' && word(sys + "/bus/pci/devices/" + n.bdf + "/nvme/" + e->d_name + "/subsysnqn") == nqn);
            closedir(d);
        }
        if (!ours)
            fail("sysfs names no controller; set XMEM_NVME to a controller of its subsystem, e.g. 0000:01:00.0");
    }
    if (DIR* d = opendir((disk + "/mq").c_str())) {
        n.linux_queues = 0;
        while (dirent* e = readdir(d))
            n.linux_queues += e->d_name[0] != '.';
        closedir(d);
    }
    return n;
}

// GPU queues on each of nd SSDs: 1 to QUEUES / nd; unset: DEFAULT_QUEUES, or its double shared by the SSDs if that is fewer.
inline uint32_t checked_queues(std::optional<uint64_t> n, size_t nd)
{
    const uint64_t most = QUEUES / nd;
    if (!n)
        return std::min<uint64_t>(DEFAULT_QUEUES, 2 * DEFAULT_QUEUES / nd);
    if (!*n || *n > most)  // none: the device side would divide by zero choosing a queue
        throw std::runtime_error("xmem: XMEM_QUEUES must be 1 to " + std::to_string(most) + " with " + std::to_string(nd) +
                                 " SSDs (" + std::to_string(QUEUES) + " queues over all)");
    return *n;
}

// Host-issued stream queues on each SSD (follow GPU queues at qid0 + gpu_queues..): 0 when unset.
inline uint32_t checked_stream_queues(std::optional<uint64_t> n, uint32_t gpu_queues)
{
    if (gpu_queues > 0xffffu)
        throw std::runtime_error("xmem: GPU queue count exceeds 65535");
    if (!n)
        return 0;
    const uint64_t most = 0xffffu - gpu_queues;
    if (*n > most)
        throw std::runtime_error("xmem: XMEM_STREAM_QUEUES must be 0 to " + std::to_string(most));
    return static_cast<uint32_t>(*n);
}

}  // namespace xmem
