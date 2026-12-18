// The data check of `ssd io` (bench/io_reads.cuh) on the soft controller, with blocks of 512 B and 4096 B, lanes that
// ring per command and in lockstep, several queues: a run on unchanged data has no mismatch; a byte changed on the
// drive after the reference was taken is reported with its LBA and both digests; reads that complete without their
// data are all reported as buffers not written; a reference page equal to the poison pattern is refused.
// Usage: io_verify   (file in $TMPDIR, default /tmp)
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../../bench/io_reads.cuh"
#include "../check.h"
#include "../softnvme.h"
#include "xmem/nvme/host.h"
#include "xmem/main.h"

using namespace xmem::bench;

constexpr unsigned SHIFT = 12, PAGE = 1u << SHIFT, QUEUES = 4, DEPTH = 96;  // a warp per queue, 24 of its lanes reading
constexpr uint64_t PAGES = 256, BAD = 7, RUN_NS = 300'000'000;              // BAD: the page that is changed
constexpr unsigned TRIES = 20;                                              // runs for a random read to meet BAD

// One run of the kernel over the file's pages, checked against ref.
template <bool LOCKSTEP>
static io_verify::result reads(const xmem::cache& c, unsigned threads, const std::vector<uint64_t>& ref)
{
    const io_verify check(ref, PAGE);
    unsigned long long* n;  // origin, done, failed
    CK(!cudaMallocManaged(&n, 3 * sizeof(*n)));
    n[0] = n[1] = n[2] = 0;
    io_reads<LOCKSTEP, true><<<1, threads>>>(c, DEPTH, 0, PAGES, 0, RUN_NS, n, nullptr, 0, n + 1, n + 2, check.state());
    CK(!cudaDeviceSynchronize());
    CK(n[1] && !n[2]);
    cudaFree(n);
    return check.read();
}

template <bool LOCKSTEP>
static void cases(int fd, unsigned blk)
{
    const unsigned threads = QUEUES * xmem::warp_queue_threads(DEPTH, QUEUES);
    soft_device dev(std::vector<int>{fd}, blk, threads, 0, 0, SHIFT, 0, QUEUES);
    dev.controller().defer = true;
    const std::vector<uint64_t> ref = digests_read(fd, 0, PAGES * PAGE, PAGE);
    CK(ref == digests_fill(0, PAGES, PAGE));

    io_verify::result r = reads<LOCKSTEP>(dev.get(), threads, ref);
    CK(r.verified && !r.mismatches && !r.unwritten && r.first.empty() && r.check_ns);

    uint64_t word = fill_word(BAD, 100) ^ 0x10000;  // one byte of page BAD
    CK(pwrite(fd, &word, sizeof word, BAD * PAGE + 100 * 8) == ssize_t(sizeof word));
    const uint64_t changed = digests_read(fd, BAD * PAGE, PAGE, PAGE)[0];
    r = reads<LOCKSTEP>(dev.get(), threads, ref);
    for (unsigned k = 1; k < TRIES && !r.mismatches; k++)  // a slow host reads few pages per run
        r = reads<LOCKSTEP>(dev.get(), threads, ref);
    CK(r.mismatches && r.mismatches < r.verified && !r.unwritten && !r.first.empty());
    for (const mismatch& m : r.first)
        CK(m.lba == BAD * (PAGE / blk) && m.expected == ref[BAD] && m.got == changed && m.lane < threads && m.queue < QUEUES);
    word ^= 0x10000;
    CK(pwrite(fd, &word, sizeof word, BAD * PAGE + 100 * 8) == ssize_t(sizeof word));

    dev.controller().drop_reads = true;
    r = reads<LOCKSTEP>(dev.get(), threads, ref);
    CK(r.verified && r.mismatches == r.verified && r.unwritten == r.verified && r.first.size() == verify_state::KEPT);
    CK(!dev.controller().violations());
}

static int run()
{
    std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-io-verify-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> page(PAGE / 8);
    for (uint64_t p = 0; p < PAGES; p++) {
        for (unsigned i = 0; i < page.size(); i++)
            page[i] = fill_word(p, i);
        CK(pwrite(fd, page.data(), PAGE, p * PAGE) == PAGE);
    }
    const std::vector<uint64_t> unwritten(PAGE / 8, POISON);  // a reference page like this is refused before any read
    bool refused = false;
    try {
        io_verify(std::vector<uint64_t>{digest(unwritten.data(), unwritten.size())}, PAGE);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CK(refused);
    for (unsigned blk : {512u, 4096u}) {
        cases<false>(fd, blk);
        cases<true>(fd, blk);
    }
    close(fd);
    printf("IO VERIFY OK\n");
    return 0;
}

int main() { return xmem::guarded("io_verify", run); }
