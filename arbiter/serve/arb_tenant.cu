// Arbiter tenant: one process (an MPS client when run under MPS) that allocates a VMM extent, pins it through its own
// /dev/xmem file for the drive's controller, hands both fds to arb_server over the unix socket (the server adopts the
// pin and reads the bus addresses from the kernel), waits for the start byte, and keeps N requests outstanding on its ring.
//   arb_tenant ID KIND OP BYTES N LBA_SPAN_GiB SECONDS     KIND greedy|qd (same meaning as bench_arbiter), OP r|w
// env: ARB_PART (the drive, for its controller), ARB_SOCK, ARB_WARM (2 s, not measured), ARB_EXTENT_MB (64), ARB_CORE (pin, optional),
//      ARB_TENANT_SLEEP_US (0; X: a loop turn that sent nothing and found no completion sleeps X us),
//      XMEM_DEV (a claim's node to pin through instead of /dev/xmem, charged to that claim),
//      XMEM_LAT_SAMPLES, XMEM_LAT_DUMP (qd latencies: room, and raw file XMEM_LAT_DUMP.ID; bench/latency.h; beside it
//        XMEM_LAT_DUMP.ID.t, each sample's completion time in ms since the window start, float32, same order),
//      ARB_VERIFY (0; K: after the window, K more reads (OP r only), each into its own place of the extent, compared with
//      pread(O_DIRECT) of the same bytes of ARB_PART, which needs read access to it; the server counts them in its totals)
//      ARB_VERIFY_ALL (0; 1, OP r: EVERY read checked on the GPU against pattern.h, written beforehand to [0, ARB_PATTERN_MiB)
//        of ARB_PART by pattern_fill; reads go to the extent's slots in order, a slot group is checked once all its reads are
//        back and is zeroed by the check, so a read that never lands fails; uses SMs, so it is a correctness run, not a rate)
//      ARB_OOB (0; 1: every LBA past the tenant's range, 2: every destination past its extent, 3: another tenant's extent
//        (id XOR 1), 4: an LBA whose end wraps past 2^64; each must be refused:
//        exit 0 only if no request was served)
//      ARB_VERIFY_NOW (0; 1, OP r: the GPU owns the completion ring (verify_now.cuh) and checks every read the moment its
//        completion appears; a late or wrong word fails; uses one block of SMs; exclusive with the other checks)
//      ARB_RATE_GBPS (0: unpaced; X: request k is not sent before start + k x BYTES / X, so the rate is at most X GB/s,
//        N still bounding what is outstanding)
// OP w: the extent is first filled with a pattern that differs every 8 bytes and is never zero, so every block written is
//   non-zero and tells where in the extent it came from (content checks treat an all-zero block as unwritten).
// prints: register,ID,pin_ms,hello_ms   then   window,ID,start_epoch_ns (the window start on the wall clock)   then   tenant,ID,kind,op,bytes,completed,iops,gbps,p50_us,p99_us,p999_us,max_gap_ms,rejected
//   pin_ms: opening the node and XMEM_PIN; hello_ms: hello sent to reply received (the server's import, adopt and rings)
//   latency (qd only): push to pop on the tenant's clock, closed loop
//   max_gap_ms: longest wait between two completions while measuring (the fault cell's stall test)
//   with ARB_VERIFY_NOW instead of the tenant line: verify_now,ID,issued,checked,late,bad,failed,iops
//   then, with ARB_OOB: oob,ID,mode,refused,served
//   then, with ARB_VERIFY_ALL: verify_all,ID,reads_checked,failed_reads,bad_words
//   then, with ARB_VERIFY: verify,ID,reads,bad   (bad: reads that failed or whose bytes in VRAM differ from the drive's)
#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../../bench/latency.h"
#include "core/threads.h"
#include "core/cuda_raii.h"
#include "sched/extent.h"
#include "check/pattern.h"
#include "check/verify_now.cuh"
#include "serve/tenant.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

// The reads still out drained, then k reads into places 0..k-1 of the extent (a pattern first, so a read that never
// landed is caught) at random LBAs of the span, each compared once its completion is seen with the same bytes read by
// pread(O_DIRECT) from fd (the partition); returns the reads that failed or differ.
static unsigned verify(XRings& r, int sock, unsigned out, int fd, CUdeviceptr va, const Reply& rp, uint32_t extent,
                       uint32_t bytes, uint64_t slots, unsigned k, std::mt19937_64& rng, uint64_t tag)
{
    const double end = cli::now_ns() + xmem::TIMEOUT_NS;
    const auto in_time = [&] { if (cli::now_ns() > end) throw std::runtime_error("ARB_VERIFY: reads not completed in time"); };
    for (Cpl c; out; in_time())
        while (out && r.cpl.pop(c)) out--;
    if (cuMemsetD8(va, 0xa5, uint64_t(k) * bytes) || cuCtxSynchronize()) throw std::runtime_error("ARB_VERIFY: fill the extent");
    std::vector<uint64_t> lba(k);
    for (unsigned i = 0; i < k; i++) {
        lba[i] = rng() % slots * bytes / rp.lba;
        if (!r.req.push(Req{tag + i, lba[i], uint64_t(i) * bytes, extent, bytes, xmem::NVME_READ})) throw std::runtime_error("ARB_VERIFY: ring full");
    }
    wake(r, sock);
    std::vector<char> ok(k);
    for (unsigned got = 0; got < k; in_time())
        for (Cpl c; got < k && r.cpl.pop(c); got++)
            if (c.tag - tag < k) ok[c.tag - tag] = !c.status;
    std::vector<uint8_t> vram(bytes);
    void* disk = aligned_alloc(4096, bytes);  // O_DIRECT: aligned buffer
    if (!disk) throw std::runtime_error("ARB_VERIFY: host memory");
    unsigned bad = 0;
    for (unsigned i = 0; i < k; i++)
        bad += !ok[i] || cuMemcpyDtoH(vram.data(), va + uint64_t(i) * bytes, bytes) ||
               pread(fd, disk, bytes, off_t(rp.lo + lba[i] * rp.lba)) != ssize_t(bytes) || memcmp(disk, vram.data(), bytes);
    free(disk);
    return bad;
}

// Every word of n contiguous slots against the pattern at its partition offset, then zeroed; lba ~0: a failed read, skipped.
__global__ void check_slots(uint64_t* base, const uint64_t* lba, unsigned n, uint32_t words, uint64_t lba_bytes, uint64_t lo,
                            unsigned long long* bad)
{
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < uint64_t(n) * words; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t s = i / words, w = i % words;
        if (lba[s] == ~0ull) continue;
        if (base[i] != pattern_word(lo + lba[s] * lba_bytes + w * 8)) atomicAdd(bad, 1ull);
        base[i] = 0;
    }
}

// ARB_VERIFY_ALL: the extent's slots in G groups; tag t goes to slot t % slots. A group is reissued only after its check ran.
class FullCheck {
public:
    static constexpr unsigned G = 4;
    FullCheck(CUdeviceptr va, uint64_t slots, uint32_t bytes, const Reply& rp)
        : va_(va), g_(slots / G), bytes_(bytes), lba_bytes_(rp.lba), lo_(rp.lo), lba_(slots)
    {
        if (g_ == 0) throw std::runtime_error("ARB_VERIFY_ALL: the extent holds fewer than 4 requests");
        if (cuStreamCreate(&st_, CU_STREAM_NON_BLOCKING) || cuMemAlloc(&lba_d_, slots * 8) || cuMemAlloc(&bad_d_, 8) || cuMemsetD8(bad_d_, 0, 8) ||
            cuMemsetD8(va, 0, slots * bytes) || cuCtxSynchronize())
            throw std::runtime_error("ARB_VERIFY_ALL: stream / memory");
        for (auto& e : ev_) if (cuEventCreate(&e, CU_EVENT_DISABLE_TIMING)) throw std::runtime_error("ARB_VERIFY_ALL: event");
    }
    uint64_t slot(uint64_t tag) const { return tag % (g_ * G); }
    // May tag be issued? At a group's first slot the group's previous check must be finished.
    bool may_issue(uint64_t tag)
    {
        const unsigned k = unsigned(slot(tag) / g_);
        if (slot(tag) % g_ || !busy_[k]) return true;
        const CUresult q = cuEventQuery(ev_[k]);
        if (q == CUDA_ERROR_NOT_READY) return false;
        if (q != CUDA_SUCCESS) throw std::runtime_error("ARB_VERIFY_ALL: check kernel failed");
        busy_[k] = false;
        return true;
    }
    void issued(uint64_t tag, uint64_t lba) { lba_[slot(tag)] = lba; }
    void completed(uint64_t tag, bool ok)
    {
        const unsigned k = unsigned(slot(tag) / g_);
        if (!ok) lba_[slot(tag)] = ~0ull, failed_++;
        if (++done_[k] == g_) launch(k, g_);
    }
    // After every outstanding read is back: the groups that were only partly issued.
    void finish()
    {
        for (unsigned k = 0; k < G; k++)
            if (done_[k]) launch(k, unsigned(done_[k]));  // reads fill a group from its first slot, so these are slots 0..done-1
        unsigned long long bad = 0;
        if (cuStreamSynchronize(st_) || cuMemcpyDtoH(&bad, bad_d_, 8)) throw std::runtime_error("ARB_VERIFY_ALL: result");
        bad_ = bad;
    }
    unsigned long long checked = 0, failed_ = 0, bad_ = 0;

private:
    void launch(unsigned k, unsigned n)
    {
        const uint64_t first = uint64_t(k) * g_;
        if (cuMemcpyHtoDAsync(lba_d_ + first * 8, &lba_[first], n * 8ull, st_)) throw std::runtime_error("ARB_VERIFY_ALL: copy");
        check_slots<<<256, 256, 0, (cudaStream_t)st_>>>((uint64_t*)(va_ + first * bytes_), (const uint64_t*)(lba_d_ + first * 8), n,
                                                       bytes_ / 8, lba_bytes_, lo_, (unsigned long long*)bad_d_);
        if (cudaGetLastError() != cudaSuccess || cuEventRecord(ev_[k], st_)) throw std::runtime_error("ARB_VERIFY_ALL: launch");
        busy_[k] = true, done_[k] = 0, checked += n;
    }
    CUdeviceptr va_, lba_d_ = 0, bad_d_ = 0;
    uint64_t g_;
    uint32_t bytes_;
    uint64_t lba_bytes_, lo_;
    std::vector<uint64_t> lba_;
    CUstream st_ = nullptr;
    CUevent ev_[G]{};
    bool busy_[G]{};
    uint64_t done_[G]{};
};

// ARB_VERIFY_NOW: issue only (slot = tag % slots, LBA into the mapped table first); the kernel hands entries back.
static int run_now(uint32_t id, const Tenant& tn, uint32_t bytes, unsigned n, uint64_t slots_span, uint64_t ext, double warm,
                   double secs, std::mt19937_64& rng)
{
    XRings* r = tn.r;
    const uint64_t slots = ext / bytes;
    HostRegGuard reg(r, sizeof(XRings), CU_MEMHOSTREGISTER_DEVICEMAP);
    PinnedHostGuard<uint64_t> lba(slots, cudaHostAllocMapped);
    PinnedHostGuard<int> stop(1, cudaHostAllocMapped);
    stop.ptr[0] = 0;
    CUdeviceptr rd = 0, lba_d = 0, stop_d = 0;
    check_cu(cuMemHostGetDevicePointer(&rd, r, 0), "rings"), check_cu(cuMemHostGetDevicePointer(&lba_d, lba.ptr, 0), "lba");
    check_cu(cuMemHostGetDevicePointer(&stop_d, stop.ptr, 0), "stop");
    CuDevicePtrGuard cnt(sizeof(NowCounts));
    check_cu(cuMemsetD8(cnt.ptr, 0, sizeof(NowCounts)), "counts"), check_cu(cuMemsetD8(tn.va, 0, ext), "zero extent");
    check_cu(cuCtxSynchronize(), "zero");
    StreamGuard ks(CU_STREAM_NON_BLOCKING);
    using CR = Ring<Cpl, XRING>;
    const CUdeviceptr c0 = rd + offsetof(XRings, cpl);
    verify_now<XRING><<<1, 256, 0, (cudaStream_t)ks.s>>>((const volatile Cpl*)(c0 + offsetof(CR, slot)), (volatile uint64_t*)(c0 + offsetof(CR, head)),
        (const volatile uint64_t*)(c0 + offsetof(CR, tail)), (uint64_t*)tn.va, (const volatile uint64_t*)lba_d, slots, bytes / 8, tn.rp.lba, tn.rp.lo,
        (const volatile int*)stop_d, (NowCounts*)cnt.ptr);
    check_cu(cudaGetLastError() == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED, "verify_now launch");
    const double t0 = cli::now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    uint64_t tag = 0, h0 = 0;
    bool in = false;
    while (cli::now_ns() < m1) {
        const uint64_t head = r->cpl.head.load(std::memory_order_acquire);
        if (!in && cli::now_ns() >= m0) in = true, h0 = head;
        const uint64_t tag0 = tag;
        for (; tag - head < n && tag - head < slots; tag++) {
            const uint64_t l = rng() % slots_span * bytes / tn.rp.lba;  // as the main path: request-aligned
            lba.ptr[tag % slots] = l;  // before the request: the kernel reads it after the completion
            if (!r->req.push(Req{tag, l, (tag % slots) * bytes, tn.extent, bytes, xmem::NVME_READ})) break;
        }
        if (tag != tag0) wake(*r, tn.sock);
    }
    const uint64_t h1 = r->cpl.head.load(std::memory_order_acquire);
    for (const double end = cli::now_ns() + xmem::TIMEOUT_NS; r->cpl.head.load(std::memory_order_acquire) < tag;)
        if (cli::now_ns() > end) throw std::runtime_error("ARB_VERIFY_NOW: reads not handed back in time");
    stop.ptr[0] = 1;
    check_cu(cuStreamSynchronize(ks.s), "verify_now");
    NowCounts c{};
    check_cu(cuMemcpyDtoH(&c, cnt.ptr, sizeof c), "counts");
    printf("verify_now,%u,%llu,%llu,%llu,%llu,%llu,%.0f\n", id, (unsigned long long)tag, c.checked, c.late, c.bad, c.failed,
           double(h1 - h0) / secs);
    return c.late || c.bad || c.failed || c.checked + c.failed != tag ? 1 : 0;
}

static int run(int argc, char** argv)
{
    if (argc != 8) throw std::runtime_error("usage: arb_tenant ID greedy|qd r|w BYTES N LBA_SPAN_GiB SECONDS");
    const std::string kind = argv[2], ops = argv[3];
    if ((kind != "greedy" && kind != "qd") || (ops != "r" && ops != "w")) throw std::runtime_error("KIND greedy|qd, OP r|w");
    const uint32_t id = xmem::u64_in(argv[1], "ID", 0, UINT32_MAX);
    const bool qd = kind == "qd";
    const uint8_t op = ops == "w" ? xmem::NVME_WRITE : xmem::NVME_READ;
    const uint64_t ext = xmem::env_u64("ARB_EXTENT_MB", 64, 1, 1024) << 20;
    const uint32_t bytes = xmem::u64_in(argv[4], "BYTES", 4096, ext);
    const unsigned n = xmem::u64_in(argv[5], "N", 1, XRING - 1);
    const uint64_t span = uint64_t(xmem::f64_in(argv[6], "LBA_SPAN_GiB", 0) * (1ull << 30));
    const double secs = xmem::f64_in(argv[7], "SECONDS", 1e-9), warm = xmem::env_f64("ARB_WARM", 2, 0);
    const double gbps = xmem::env_f64("ARB_RATE_GBPS", 0, 0), gap_ns = gbps > 0 ? bytes / gbps : 0;  // B / (GB/s) = ns
    const unsigned sleep_us = unsigned(xmem::env_u64("ARB_TENANT_SLEEP_US", 0, 0, 100000));
    const std::string sockp = xmem::env_str("ARB_SOCK"), part = xmem::env_str("ARB_PART");
    if (sockp.empty() || part.empty() || bytes % 4096 || ext % bytes || span < bytes) throw std::runtime_error("BYTES a multiple of 4096 dividing the extent, LBA span >= BYTES, ARB_SOCK and ARB_PART set");
    if (!xmem::env_str("ARB_CORE").empty()) cli::pin_to(xmem::env_u64("ARB_CORE", 0, 0, CPU_SETSIZE - 1));
    const xmem::namespace_info ns = xmem::probe("/sys", part, xmem::env_str("XMEM_NVME"));
    const unsigned nv = xmem::env_u64("ARB_VERIFY", 0, 0, std::min<uint64_t>(XRING - 1, ext / bytes));
    const int dfd = nv ? open(("/dev/" + part).c_str(), O_RDONLY | O_DIRECT) : -1;
    if (nv && (op != xmem::NVME_READ || dfd < 0)) throw std::runtime_error("ARB_VERIFY: OP r, and read access to /dev/" + part);
    const bool all = xmem::env_u64("ARB_VERIFY_ALL", 0, 0, 1);
    const unsigned oob = xmem::env_u64("ARB_OOB", 0, 0, 4);
    if (oob && (all || nv)) throw std::runtime_error("ARB_OOB: without the checks");
    const bool now = xmem::env_u64("ARB_VERIFY_NOW", 0, 0, 1);
    if (now && (op != xmem::NVME_READ || all || nv || oob)) throw std::runtime_error("ARB_VERIFY_NOW: OP r, alone");
    if (all && (op != xmem::NVME_READ || nv)) throw std::runtime_error("ARB_VERIFY_ALL: OP r, without ARB_VERIFY");

    const PrimaryContext cuda;
    const Tenant tn = join(id, ext, sockp, ns.pci, xmem::env_str("XMEM_DEV", "/dev/xmem"));
    XRings* r = tn.r;
    const Reply& rp = tn.rp;
    const int s = tn.sock;
    if (all && rp.lo + span > (xmem::env_u64("ARB_PATTERN_MiB", 4096, 1) << 20)) throw std::runtime_error("ARB_VERIFY_ALL: span beyond the pattern");
    if (now && rp.lo + span > (xmem::env_u64("ARB_PATTERN_MiB", 4096, 1) << 20)) throw std::runtime_error("ARB_VERIFY_NOW: span beyond the pattern");
    if (now) { std::mt19937_64 g(id + 1); return run_now(id, tn, bytes, n, span / bytes, ext, warm, secs, g); }
    std::unique_ptr<FullCheck> fc(all ? new FullCheck(tn.va, ext / bytes, bytes, rp) : nullptr);

    if (op == xmem::NVME_WRITE) {  // never-zero pattern: an odd constant times the word's position
        std::vector<uint64_t> fill(ext / sizeof(uint64_t));
        for (size_t i = 0; i < fill.size(); i++) fill[i] = (i + 1) * 0x9e3779b97f4a7c15ull;
        if (cuMemcpyHtoD(tn.va, fill.data(), ext) || cuCtxSynchronize()) throw std::runtime_error("fill the extent for writes");
    }
    std::mt19937_64 rng(id + 1);
    std::vector<double> sent(XRING);
    xmem::bench::samples lat(qd ? xmem::bench::sample_room() : 0), at(qd ? xmem::bench::sample_room() : 0);
    const uint64_t slots = span / bytes, offs = ext / bytes;
    const double t0 = cli::now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    const double wall_m0 = std::chrono::duration<double, std::nano>(std::chrono::system_clock::now().time_since_epoch()).count() + (m0 - cli::now_ns());
    unsigned out = 0;
    uint64_t tag = 0;
    unsigned long long done = 0, rejected = 0, served = 0;
    double last = 0, gap = 0;
    while (cli::now_ns() < m1) {
        const uint64_t tag0 = tag;
        while (out < n && (gap_ns == 0 || cli::now_ns() >= t0 + double(tag) * gap_ns)) {
            if (fc && !fc->may_issue(tag)) break;
            Req q{tag, rng() % slots * bytes / rp.lba, fc ? fc->slot(tag) * bytes : rng() % offs * bytes, tn.extent, bytes, op};
            if (oob == 1) q.lba += span / rp.lba;
            if (oob == 2) q.offset += ext;
            if (oob == 3) q.extent ^= 1;
            if (oob == 4) q.lba = ~0ull - 1;
            sent[tag % XRING] = cli::now_ns();
            if (!r->req.push(q)) break;
            if (fc) fc->issued(tag, q.lba);
            tag++, out++;
        }
        if (tag != tag0) wake(*r, s);  // a system call only if the server announced it sleeps
        unsigned got = 0;
        for (Cpl c; r->cpl.pop(c);) {
            got++;
            out--;
            const double t = cli::now_ns();
            if (fc) fc->completed(c.tag, !c.status);
            if (c.status == REJECTED || c.status) { rejected++; continue; }
            served++;
            if (t < m0) continue;
            if (last > 0) gap = std::max(gap, t - last);
            last = t, done++;
            if (qd) {
                lat.add(float((t - sent[c.tag % XRING]) / 1e3));
                at.add(float((t - m0) / 1e6));
            }
        }
        if (sleep_us && tag == tag0 && got == 0) usleep(sleep_us);
    }
    if (fc) {  // the reads still out, then the last partial groups
        for (const double end = cli::now_ns() + xmem::TIMEOUT_NS; out;) {
            for (Cpl c; out && r->cpl.pop(c); out--) fc->completed(c.tag, !c.status);
            if (cli::now_ns() > end) throw std::runtime_error("ARB_VERIFY_ALL: reads not completed in time");
        }
        fc->finish();
    }
    const unsigned bad = nv ? verify(*r, s, out, dfd, tn.va, rp, tn.extent, bytes, slots, nv, rng, tag) : 0;
    const std::string dump = xmem::env_str("XMEM_LAT_DUMP");  // one file per tenant: several run at once
    const xmem::bench::pct pc = xmem::bench::summarize(lat, qd && !dump.empty() ? dump + "." + std::to_string(id) : "");
    if (qd && !dump.empty()) xmem::bench::write_raw(at, dump + "." + std::to_string(id) + ".t");
    const double rate = static_cast<double>(done) / secs;
    printf("register,%u,%.3f,%.3f\n", id, tn.pin_ns / 1e6, tn.hello_ns / 1e6);
    printf("window,%u,%.0f\n", id, wall_m0);
    printf("tenant,%u,%s,%s,%u,%llu,%.0f,%.3f,%.1f,%.1f,%.1f,%.2f,%llu\n", id, qd ? "qd" : "greedy", op == 1 ? "w" : "r", bytes,
           done, rate, rate * bytes / 1e9, pc.p50, pc.p99, pc.p999, gap / 1e6, rejected);
    if (nv) printf("verify,%u,%u,%u\n", id, nv, bad);
    if (oob) printf("oob,%u,%u,%llu,%llu\n", id, oob, rejected, served);
    if (oob) return served == 0 && rejected > 0 ? 0 : 1;
    if (fc) printf("verify_all,%u,%llu,%llu,%llu\n", id, fc->checked, fc->failed_, fc->bad_);
    return bad || (fc && (fc->failed_ || fc->bad_)) ? 1 : 0;  // closing the socket tells the server this tenant is gone
}

int main(int argc, char** argv) { return xmem::guarded("arb_tenant", run, argc, argv); }
