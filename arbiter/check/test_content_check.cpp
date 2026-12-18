// Tests of content_check.h and extent.h's drive_lba (the mapping MultiDriveCpuP2P::submit uses): where a command LBA
// lands on striped drives of mixed LBA size, page verdicts, a whole reader's check against temporary files standing in
// for the drives, the run's result, the refusals of --check 1. No GPU, no drive.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "check/content_check.h"
#include "check/pattern.h"
#include "xmem/core/drives.h"
#include "xmem/main.h"
#include "xmem/options.h"

using namespace xmem::arbiter;
static int fails = 0;
static void check(bool ok, const char* what) { printf("  %s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; }

constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;

static void put(std::vector<uint8_t>& v, size_t at, uint64_t x) { std::memcpy(v.data() + at, &x, 8); }

static std::vector<uint8_t> pattern_pages(uint64_t byte, size_t pages, uint64_t salt = 0)
{
    std::vector<uint8_t> v(pages * NVME_PAGE);
    for (size_t w = 0; w < v.size() / 8; w++) put(v, w * 8, pattern_word(salt + byte + w * 8));
    return v;
}

struct TempDrive {  // a sparse temporary file in place of a partition
    int fd = -1;
    TempDrive()
    {
        std::string path = xmem::env_str("TMPDIR", "/tmp") + "/test_content_check.XXXXXX";
        fd = mkstemp(path.data());
        if (fd < 0) throw std::runtime_error("mkstemp");
        unlink(path.c_str());
    }
    ~TempDrive() { close(fd); }
    void write(uint64_t byte, const std::vector<uint8_t>& v) const
    {
        if (pwrite(fd, v.data(), v.size(), off_t(byte)) != ssize_t(v.size())) throw std::runtime_error("pwrite");
    }
};

static FILE* temp_out()
{
    FILE* f = tmpfile();
    if (!f) throw std::runtime_error("tmpfile");
    return f;
}

static std::string read_all(FILE* f)
{
    std::string s(1 << 16, '\0');
    rewind(f);
    s.resize(fread(s.data(), 1, s.size(), f));
    fclose(f);
    return s;
}

static size_t count_of(const std::string& s, const std::string& what)
{
    size_t n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + 1)) n++;
    return n;
}

// Drives as MultiDriveCpuP2P exposes them to drive_lba / source_of: partition start, LBAs per command LBA, LBA size.
struct Geo {
    std::vector<DriveMap> maps;
    uint64_t stripe = STRIPE_4K;
    uint64_t stripe_lbas() const { return stripe; }
    size_t num_drives() const { return maps.size(); }
    DriveMap drive_map(size_t d) const { return maps.at(d); }
};

// Two readers' requests as bench_multireader builds them (tag = slot x batch + b, offset = tag x bytes), on drives whose
// partitions start at lba0 and have LBA sizes lba_bytes; command LBAs are in the largest size.
struct Run : Geo {
    uint32_t readers = 2, depth = 2, batch = 3, bytes = 128 << 10;
    uint64_t span = 8 * GiB / NVME_PAGE;  // command LBAs per reader: reader 1 starts past 4 GiB on each drive
    std::vector<Req> reqs(uint32_t r) const
    {
        std::vector<Req> v;
        const uint64_t spr = bytes / NVME_PAGE;
        for (uint64_t tag = 0; tag < uint64_t(depth) * batch; tag++)
            v.push_back(Req{tag, ((tag * 7 + r * 5) % 1000) * spr, tag * bytes, r, bytes, 0x02});
        return v;
    }
    uint64_t pages() const { return uint64_t(readers) * depth * batch * bytes / NVME_PAGE; }
};

// Writes every request's bytes on its drive (salted per drive; same: unsalted, on every drive), returns each reader's
// extent as it should land.
static std::vector<std::vector<uint8_t>> fill(const Run& run, const std::vector<TempDrive>& drives, bool same, bool zero)
{
    std::vector<std::vector<uint8_t>> ext(run.readers);
    // never written: holes read as zeros, as an unwritten LBA does
    if (zero && std::any_of(drives.begin(), drives.end(), [](const TempDrive& d) { return ftruncate(d.fd, off_t(16 * GiB)) != 0; }))
        throw std::runtime_error("ftruncate");
    for (uint32_t r = 0; r < run.readers; r++) {
        ext[r].assign(uint64_t(run.depth) * run.batch * run.bytes, CANARY);
        for (const Req& q : run.reqs(r)) {
            const Source s = source_of(run, r * run.span + q.lba);
            const std::vector<uint8_t> v = zero ? std::vector<uint8_t>(q.bytes, 0) : pattern_pages(s.byte, q.bytes / NVME_PAGE, same ? 0 : s.drive << 40);
            if (same) for (const TempDrive& d : drives) d.write(s.byte, v);
            else if (!zero) drives[s.drive].write(s.byte, v);
            std::memcpy(ext[r].data() + q.offset, v.data(), v.size());
        }
    }
    return ext;
}

static ContentCount check_run(const Run& run, const std::vector<TempDrive>& drives, const std::vector<std::vector<uint8_t>>& ext,
                              FILE* out, bool lose_reader1 = false)
{
    std::vector<int> fds;
    std::vector<std::string> parts;
    for (size_t d = 0; d < drives.size(); d++) fds.push_back(drives[d].fd), parts.push_back("p" + std::to_string(d));
    ContentCount c;
    for (uint32_t r = 0; r < run.readers; r++)
        check_reader(r, run.reqs(r), lose_reader1 && r == 1 ? nullptr : ext[r].data(), r * run.span, run, fds, parts, c, out);
    return c;
}

static int run_tests()
{
    puts("drive_lba");
    const Geo one{{{2048, 1, 4096}}};
    const DriveLba a = drive_lba(12345, one);
    check(a.drive == 0 && a.lba == 2048 + 12345, "one drive: its partition start plus the LBA, not striped");
    const Geo three{{{100, 1, 4096}, {200, 8, 512}, {300, 1, 4096}}};  // drive 1 has 512 B LBAs: 8 per command LBA
    const DriveLba b0 = drive_lba(64 + 3, three), b1 = drive_lba(3 * 64 + 5, three);
    check(b0.drive == 1 && b0.lba == 200 + 3 * 8 && b1.drive == 0 && b1.lba == 100 + 64 + 5,
          "three drives: 256 KiB stripes in turn, a 512 B drive's LBA scaled by 8");
    const Source s0 = source_of(three, 64 + 3), s1 = source_of(three, 3 * 64 + 5);
    check(s0.drive == 1 && s0.byte == 3 * 8 * 512 && s1.drive == 0 && s1.byte == (64 + 5) * NVME_PAGE,
          "source_of: the same drive, the byte offset within its partition in its own LBA size");
    bool inverse = true;  // the raw-partition seeder's map undoes it
    const Geo flat{std::vector<DriveMap>(3, DriveMap{0, 1, 4096})};
    for (uint64_t g = 0; g < 100000; g += 7) {
        const DriveLba p = drive_lba(g, flat);
        inverse = inverse && stripe_local_to_global_4k(p.lba, p.drive, 3) == g;
    }
    check(inverse, "the raw-partition seeder's stripe map is its inverse");
    const DriveLba big = drive_lba(5 * GiB / NVME_PAGE + 7, one);
    check((big.lba - 2048) * NVME_PAGE == 5 * GiB + 7 * NVME_PAGE && source_of(one, 5 * GiB / NVME_PAGE + 7).byte == 5 * GiB + 7 * NVME_PAGE,
          "an LBA past 4 GiB keeps its high bits");

    puts("check_page");
    const std::vector<uint8_t> want = pattern_pages(0, 1), zero(NVME_PAGE, 0), canary(NVME_PAGE, CANARY);
    std::vector<uint8_t> got = want;
    check(check_page(got.data(), want.data()).verdict == Verdict::match, "equal bytes match");
    got[4000] ^= 1;
    const PageCheck d = check_page(got.data(), want.data());
    uint64_t w500;
    std::memcpy(&w500, want.data() + 4000, 8);
    check(d.verdict == Verdict::differs && d.word == 500 && d.want == w500 && d.got == (w500 ^ 1), "one changed byte: differs, word 500, both values");
    check(check_page(canary.data(), want.data()).verdict == Verdict::unlanded, "the canary where the drive has data: unlanded");
    check(check_page(canary.data(), zero.data()).verdict == Verdict::unlanded, "the canary where the drive has zeros: unlanded");
    check(check_page(zero.data(), zero.data()).verdict == Verdict::match, "zeros landed over the canary: match");
    check(check_page(canary.data(), canary.data()).verdict == Verdict::unproven, "the drive holds the canary itself: unproven");

    puts("check_reader: 2 readers x 2 slots x 3 requests of 128 KiB, 2 drives (4 KiB and 512 B LBAs, partitions at 8 and 16 MiB)");
    Run run;
    run.maps = {{8 * MiB / NVME_PAGE, 1, 4096}, {16 * MiB / 512, 8, 512}};
    {
        std::vector<TempDrive> drives(2);
        auto ext = fill(run, drives, false, false);
        FILE* out = temp_out();
        const ContentCount clean = check_run(run, drives, ext, out);
        check(clean.pages == run.pages() && clean.bad() == 0 && clean.zero == 0 && clean.ambiguous == 0 &&
                  content_result(clean, run.pages(), 100, 0) == std::string("PASS"),
              "every page of both readers matches, past 4 GiB too: PASS");
        check(read_all(out).empty(), "a clean run prints nothing");
        const Req bad = run.reqs(1)[4];  // reader 1, slot 4: one word of page 5 wrong, page 9 never landed
        ext[1][bad.offset + 5 * NVME_PAGE + 3 * 8] ^= 0x80;
        std::memset(ext[1].data() + bad.offset + 9 * NVME_PAGE, CANARY, NVME_PAGE);
        out = temp_out();
        const ContentCount c = check_run(run, drives, ext, out);
        const std::string log = read_all(out);
        const Source s = source_of(run, run.span + bad.lba);
        const std::string head = "reader=1,slot=4,drive=" + std::to_string(s.drive) + ",part=p" + std::to_string(s.drive) + ",byte=";
        check(c.differs == 1 && c.unlanded == 1 && content_result(c, run.pages(), 100, 0) == std::string("FAIL"), "1 differs + 1 unlanded: FAIL");
        check(log.find("content,differs," + head + std::to_string(s.byte + 5 * NVME_PAGE) + ",word=3,") != std::string::npos &&
                  log.find("content,unlanded," + head + std::to_string(s.byte + 9 * NVME_PAGE) + ",word=0,") != std::string::npos &&
                  count_of(log, "\n") == 2,
              "each bad page printed with reader, slot, drive, partition byte offset (past 4 GiB) and word; nothing else");
        out = temp_out();
        const ContentCount lost = check_run(run, drives, fill(run, drives, false, false), out, true);
        check(lost.unreadable == run.pages() / 2 && lost.pages == run.pages() && content_result(lost, run.pages(), 100, 0) == std::string("FAIL") &&
                  count_of(read_all(out), "content,unreadable,reader=1,") == run.depth * run.batch,
              "a reader whose copy-back failed: its pages unreadable, counted, FAIL, no exception");
    }
    {
        std::vector<TempDrive> drives(2);
        const ContentCount z = check_run(run, drives, fill(run, drives, false, true), stderr);
        check(z.bad() == 0 && z.zero == run.pages() && content_result(z, run.pages(), 100, 0) == std::string("INCONCLUSIVE"),
              "a whole run on never-written (all-zero) blocks: INCONCLUSIVE, not PASS");
        check(content_result(z, run.pages(), 0, 0) == std::string("PASS"), "unless the non-zero floor is set to 0 %");
    }
    {
        std::vector<TempDrive> drives(2);
        FILE* out = temp_out();
        const ContentCount dup = check_run(run, drives, fill(run, drives, true, false), out);
        const std::string log = read_all(out);
        check(dup.bad() == 0 && dup.ambiguous == run.pages() && content_result(dup, run.pages(), 100, 0) == std::string("INCONCLUSIVE"),
              "drives holding identical data: every page ambiguous, INCONCLUSIVE");
        check(content_result(dup, run.pages(), 100, 100) == std::string("PASS"), "unless the ambiguous ceiling is 100 %");
        check(count_of(log, "content,ambiguous,") == MAX_LINES,
              "ambiguous pages printed up to the cap");
        check(dup.lines == run.pages(), "every line counted, printed or not");
    }
    {
        Run tiny = run;
        tiny.readers = 1;
        std::vector<TempDrive> drives(2);
        const ContentCount c = check_run(tiny, drives, fill(tiny, drives, false, false), stderr);
        check(content_result(c, tiny.pages() + 1, 100, 0) == std::string("FAIL"), "a page count other than readers x depth x batch x bytes / 4 KiB: FAIL");
        check(content_result(ContentCount{}, 0, 0, 100) == std::string("FAIL"), "zero pages never pass");
    }
    {
        TempDrive one_drive;
        ContentCount c;
        const std::vector<uint8_t> page = pattern_pages(0, 2);
        check_read({one_drive.fd}, {0, 4 * GiB}, page.data(), page.size(), "past the end", c, stderr);
        check(c.unreadable == 2 && c.pages == 2, "a short reference read: unreadable pages, never an exception");
        bool refused = false;
        try {
            check_read({one_drive.fd}, {0, 0}, page.data(), 100, "odd size", c, stderr);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused && c.pages == 2, "a size that is not whole pages is refused (a caller bug)");
    }

    puts("check_refusal");
    check(check_refusal("nvme", "zerosm", "none", "scale").empty(), "nvme, zerosm, consumer none, scale: accepted");
    check(!check_refusal("emu", "zerosm", "none", "scale").empty() && !check_refusal("nvme", "persistent_2sm", "none", "scale").empty() &&
              !check_refusal("nvme", "zerosm", "kernel", "scale").empty() && !check_refusal("nvme", "zerosm", "none", "qos").empty(),
          "emulated issuer, another method, a consumer kernel, the qos workload: refused");
    return fails ? 1 : 0;
}

int main() { return xmem::guarded("test_content_check", run_tests); }
