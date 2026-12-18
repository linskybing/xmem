// Content check of a finished run: each destination slot, copied back from GPU memory, against the kernel's read of the
// same bytes (as arb_tenant's ARB_VERIFY, here on the timed reads themselves). Host only; the caller opens the drives.
#pragma once
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sched/extent.h"

namespace xmem::arbiter {

constexpr uint8_t CANARY = 0xa5;  // filled into the slots before the run, as ARB_VERIFY: a read that never landed leaves it
constexpr uint64_t MAX_LINES = 64;  // lines printed per run; the rest only counted

// Empty if --check 1 fits the run: each slot then holds one fixed block, re-read every wave.
inline std::string check_refusal(const std::string& issuer, const std::string& method, const std::string& consumer,
                                 const std::string& workload)
{
    return issuer == "nvme" && method == "zerosm" && consumer == "none" && workload == "scale"
               ? ""
               : "--check 1 needs --issuer nvme --method zerosm --consumer none --workload scale";
}

// The drive (index in partition order) and the byte offset in its partition that a request reads.
struct Source {
    size_t drive;
    uint64_t byte;
};

// unlanded: the slot still holds the canary where the drive holds other bytes; unproven: the drive holds the canary.
enum class Verdict { match, differs, unlanded, unproven };

struct PageCheck {
    Verdict verdict;
    size_t word;  // first differing 8-byte word
    uint64_t got, want;
};

inline bool all_of_byte(const uint8_t* p, uint8_t b) { return std::all_of(p, p + NVME_PAGE, [b](uint8_t x) { return x == b; }); }

inline PageCheck check_page(const uint8_t* got, const uint8_t* want)
{
    if (all_of_byte(want, CANARY)) return {Verdict::unproven, 0, 0, 0};
    for (size_t w = 0; w < NVME_PAGE / 8; w++) {
        uint64_t g, e;
        std::memcpy(&g, got + w * 8, 8);
        std::memcpy(&e, want + w * 8, 8);
        if (g != e) return {all_of_byte(got, CANARY) ? Verdict::unlanded : Verdict::differs, w, g, e};
    }
    return {Verdict::match, 0, 0, 0};
}

// unreadable: no reference or no copy-back; zero: matched all-zero (never-written) blocks, whose address is not shown;
// ambiguous: matched non-zero blocks that another drive holds at the same offset, whose drive is not shown.
struct ContentCount {
    uint64_t pages = 0, differs = 0, unlanded = 0, unproven = 0, unreadable = 0, zero = 0, ambiguous = 0, lines = 0;
    uint64_t bad() const { return differs + unlanded + unproven + unreadable; }
};

inline void line(ContentCount& c, FILE* out, const char* what, const std::string& label, uint64_t byte, size_t word = 0,
                 uint64_t got = 0, uint64_t want = 0)
{
    if (c.lines++ < MAX_LINES)
        std::fprintf(out, "content,%s,%s,byte=%llu,word=%zu,got=%016llx,want=%016llx\n", what, label.c_str(),
                     static_cast<unsigned long long>(byte), word, static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want));
}

inline void unreadable(ContentCount& c, FILE* out, const std::string& label, uint64_t byte, size_t n)
{
    c.pages += n / NVME_PAGE;
    c.unreadable += n / NVME_PAGE;
    line(c, out, "unreadable", label, byte);
}

using AlignedBytes = std::unique_ptr<uint8_t, decltype(&free)>;
inline AlignedBytes aligned_bytes(size_t n)  // O_DIRECT needs aligned buffers
{
    AlignedBytes p(static_cast<uint8_t*>(aligned_alloc(NVME_PAGE, n)), &free);
    if (!p) throw std::runtime_error("content check: host memory");
    return p;
}

// n bytes copied back from GPU memory (got) against pread of src's drive, page by page; a matched non-zero page also
// against the same offset of every other drive. Each bad or ambiguous page is a line with the label, partition byte
// offset and first differing word.
inline void check_read(const std::vector<int>& fds, Source src, const uint8_t* got, size_t n, const std::string& label,
                       ContentCount& c, FILE* out)
{
    if (n == 0 || n % NVME_PAGE || src.byte % NVME_PAGE || src.drive >= fds.size())
        throw std::invalid_argument("content check: unaligned read or no such drive at " + label);
    const AlignedBytes want = aligned_bytes(n), other = aligned_bytes(n);
    if (pread(fds[src.drive], want.get(), n, off_t(src.byte)) != ssize_t(n)) return unreadable(c, out, label, src.byte, n);
    std::vector<char> dup(n / NVME_PAGE, 0);
    for (size_t d = 0; d < fds.size(); d++)
        if (d != src.drive && pread(fds[d], other.get(), n, off_t(src.byte)) == ssize_t(n))
            for (size_t p = 0; p < n; p += NVME_PAGE) dup[p / NVME_PAGE] |= !std::memcmp(other.get() + p, want.get() + p, NVME_PAGE);
    for (size_t p = 0; p < n; p += NVME_PAGE) {
        const PageCheck k = check_page(got + p, want.get() + p);
        c.pages++;
        if (k.verdict == Verdict::match) {
            if (all_of_byte(want.get() + p, 0)) c.zero++;
            else if (dup[p / NVME_PAGE]) c.ambiguous++, line(c, out, "ambiguous", label, src.byte + p);
            continue;
        }
        const char* what = k.verdict == Verdict::differs ? "differs" : k.verdict == Verdict::unlanded ? "unlanded" : "unproven";
        (k.verdict == Verdict::differs ? c.differs : k.verdict == Verdict::unlanded ? c.unlanded : c.unproven)++;
        line(c, out, what, label, src.byte + p, k.word, k.got, k.want);
    }
}

// The partition byte a command LBA reads: drive_lba, then (drive LBA - lba0) x that drive's LBA size.
template <class Drives>
inline Source source_of(const Drives& d, uint64_t lba)
{
    const DriveLba p = drive_lba(lba, d);
    const DriveMap m = d.drive_map(p.drive);
    return {p.drive, (p.lba - m.lba0) * m.lba_bytes};
}

// One reader's requests as the run sent them; got: its extent copied back (nullptr: the copy failed); first: its first
// command LBA; drives: the issuer's geometry (MultiDriveCpuP2P).
template <class Drives>
void check_reader(uint32_t r, const std::vector<Req>& reqs, const uint8_t* got, uint64_t first, const Drives& drives,
                  const std::vector<int>& fds, const std::vector<std::string>& parts, ContentCount& c, FILE* out)
{
    for (const Req& q : reqs) {
        const Source src = source_of(drives, first + q.lba);
        const std::string label = "reader=" + std::to_string(r) + ",slot=" + std::to_string(q.offset / q.bytes) +
                                  ",drive=" + std::to_string(src.drive) + ",part=" + parts.at(src.drive);
        if (got) check_read(fds, src, got + q.offset, q.bytes, label, c, out);
        else unreadable(c, out, label, src.byte, q.bytes);
    }
}

// PASS: every expected page read and matched, at least nonzero_pct % on non-zero blocks and at most ambiguous_pct %
// ambiguous; FAIL: a bad page or another page count; else INCONCLUSIVE.
inline const char* content_result(const ContentCount& c, uint64_t expected, unsigned nonzero_pct, unsigned ambiguous_pct)
{
    if (c.bad() || c.pages != expected || expected == 0) return "FAIL";
    if ((c.pages - c.zero) * 100 < uint64_t(nonzero_pct) * c.pages || c.ambiguous * 100 > uint64_t(ambiguous_pct) * c.pages)
        return "INCONCLUSIVE";
    return "PASS";
}

}  // namespace xmem::arbiter
