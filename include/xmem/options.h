// xmem's configuration: every environment variable the library reads, parsed in one place and refused by name when
// bad (options::parse; options::from_env reads the process's environment). Nothing else in the library reads the
// environment, and xmem never writes it. Programs read their own variables (TMPDIR, ARB_*) through env_str and kin.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/core/drives.h"

namespace xmem {

// The value of environment variable name; none when unset.
using lookup = std::function<std::optional<std::string>(const char* name)>;

inline std::optional<std::string> process_env(const char* name)
{
    const char* s = std::getenv(name);
    return s ? std::optional<std::string>(s) : std::nullopt;
}

// Variable name, or def when unset or empty.
inline std::string env_str(const char* name, const std::string& def = "")
{
    const std::optional<std::string> s = process_env(name);
    return s && !s->empty() ? *s : def;
}
// Variable name as a number from lo to hi; def when unset (set but empty is refused, as any other non-number).
inline uint64_t env_u64(const char* name, uint64_t def, uint64_t lo = 0, uint64_t hi = UINT64_MAX)
{
    const std::optional<std::string> s = process_env(name);
    return s ? u64_in(*s, name, lo, hi) : def;
}
inline double env_f64(const char* name, double def, double lo)
{
    const std::optional<std::string> s = process_env(name);
    return s ? f64_in(*s, name, lo) : def;
}

// The comma-separated items of value s of variable name, at most `most` (one per SSD: a value for an SSD that is not
// there is a mistake); none when unset.
inline std::vector<std::string> items(const char* name, const std::optional<std::string>& s, size_t most = SIZE_MAX)
{
    std::vector<std::string> v;
    for (size_t at = 0; s;) {
        const size_t comma = s->find(',', at);
        v.push_back(s->substr(at, comma - at));
        if (comma == std::string::npos)
            break;
        at = comma + 1;
    }
    if (v.size() > most)
        throw std::runtime_error(std::string("xmem: ") + name + " has more than " + std::to_string(most) + " items");
    return v;
}
inline std::vector<std::string> env_list(const char* name, size_t most = SIZE_MAX) { return items(name, process_env(name), most); }

constexpr uint64_t MIN_PAGE = 512, MAX_PAGE = 64 << 10, DEFAULT_PAGE = 4096;  // bytes the cache moves at a time

// Page bytes (a power of two from MIN_PAGE to MAX_PAGE, unset: DEFAULT_PAGE) as a shift; the drives check their block.
inline uint32_t page_shift_of(std::optional<uint64_t> bytes)
{
    const uint64_t b = bytes.value_or(DEFAULT_PAGE);
    if (b < MIN_PAGE || b > MAX_PAGE || (b & (b - 1)))
        throw std::runtime_error("xmem: XMEM_PAGE must be a power of two from " + std::to_string(MIN_PAGE) + " to " +
                                 std::to_string(MAX_PAGE));
    return static_cast<uint32_t>(__builtin_ctzll(b));
}

// What xmem::device takes, for callers that name their drives themselves: parts as XMEM_PART; nvme and qid as
// XMEM_NVME / XMEM_QID (an empty or missing item: from sysfs, or qid from the claim); queues per drive as XMEM_QUEUES,
// host stream queues as XMEM_STREAM_QUEUES (unset: 0), page bytes as XMEM_PAGE (unset: the defaults), and dev as
// XMEM_DEV (a claim's node for the one drive; unset: /dev/xmem). The device checks every field.
struct drive_options {
    std::vector<std::string> parts, nvme, qid;
    std::optional<uint64_t> queues, page;
    std::optional<uint64_t> stream_queues;
    std::string dev;
    static drive_options from_env();
};

struct options {
    drive_options drives;  // XMEM_PART, XMEM_NVME, XMEM_QID, XMEM_QUEUES, XMEM_PAGE, XMEM_STREAM_QUEUES, XMEM_DEV
    bool emu = false;      // XMEM_EMU=1: an SSD played by the GPU over host RAM
    std::optional<uint64_t> l1_bytes, l2_bytes;  // XMEM_L1_BYTES, XMEM_L2_BYTES: the store's tiers (unset: from free memory)
    std::string paths;     // XMEM_PATHS: path instances, for entry points (registry.h)

    static options parse(const lookup& env)
    {
        const auto number = [&](const char* name) {
            const std::optional<std::string> s = env(name);
            return s ? std::optional<uint64_t>(u64_in(*s, name)) : std::nullopt;
        };
        options o;
        o.drives = {items("XMEM_PART", env("XMEM_PART")), items("XMEM_NVME", env("XMEM_NVME")),
                    items("XMEM_QID", env("XMEM_QID")), number("XMEM_QUEUES"), number("XMEM_PAGE"),
                    number("XMEM_STREAM_QUEUES"), env("XMEM_DEV").value_or("")};
        const std::optional<std::string> emu = env("XMEM_EMU");
        o.emu = emu && u64_in(*emu, "XMEM_EMU", 0, 1);
        o.l1_bytes = number("XMEM_L1_BYTES"), o.l2_bytes = number("XMEM_L2_BYTES");
        o.paths = env("XMEM_PATHS").value_or("");
        (void) page_shift_of(o.drives.page);  // these three only check (they throw on a bad value)
        if (!o.drives.parts.empty()) {
            const uint32_t nq = checked_queues(o.drives.queues, checked_parts(o.drives.parts).size());
            (void) checked_stream_queues(o.drives.stream_queues, nq);
        } else if (o.drives.stream_queues) {
            (void) checked_stream_queues(o.drives.stream_queues, 0);
        }
        if (!o.drives.parts.empty() && o.emu)
            throw std::runtime_error("xmem: set XMEM_PART (a real SSD) or XMEM_EMU=1 (an emulated one), not both");
        return o;
    }
    static options from_env() { return parse(process_env); }
};

inline drive_options drive_options::from_env() { return options::from_env().drives; }

// Page size from XMEM_PAGE, as a shift.
inline uint32_t page_shift() { return page_shift_of(options::from_env().drives.page); }

}  // namespace xmem
