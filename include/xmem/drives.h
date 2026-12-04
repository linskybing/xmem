// The SSDs the environment names: XMEM_PART, the partitions that hold the array, and XMEM_QUEUES, GPU queues on each.
#pragma once
#include <dirent.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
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

// Environment variable name, or def when unset or empty.
inline std::string env_str(const char* name, const std::string& def = "")
{
    const char* s = getenv(name);
    return s && *s ? s : def;
}
// Environment variable name as such a number; def when unset (set but empty is refused, as any other non-number).
inline uint64_t env_u64(const char* name, uint64_t def, uint64_t lo = 0, uint64_t hi = UINT64_MAX)
{
    const char* s = getenv(name);
    return s ? u64_in(s, name, lo, hi) : def;
}
inline double env_f64(const char* name, double def, double lo)
{
    const char* s = getenv(name);
    return s ? f64_in(s, name, lo) : def;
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
