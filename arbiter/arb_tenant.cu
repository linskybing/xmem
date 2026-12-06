// Arbiter tenant: one process (an MPS client when run under MPS) that allocates a VMM extent, pins it through its own
// /dev/xmem file for the drive's controller, hands both fds to arb_server over the unix socket (the server adopts the
// pin and reads the bus addresses from the kernel), waits for the start byte, and keeps N requests outstanding on its ring.
//   arb_tenant ID KIND OP BYTES N LBA_SPAN_GiB SECONDS     KIND greedy|qd (same meaning as bench_arbiter), OP r|w
// env: ARB_PART (the drive, for its controller), ARB_SOCK, ARB_WARM (2 s, not measured), ARB_EXTENT_MB (64), ARB_CORE (pin, optional),
//      XMEM_DEV (a claim's node to pin through instead of /dev/xmem, charged to that claim),
//      XMEM_LAT_SAMPLES, XMEM_LAT_DUMP (qd latencies: room, and raw file XMEM_LAT_DUMP.ID; bench/latency.h),
//      ARB_VERIFY (0; K: after the window, K more reads (OP r only), each into its own place of the extent, compared with
//      pread(O_DIRECT) of the same bytes of ARB_PART, which needs read access to it; the server counts them in its totals)
// prints: register,ID,pin_ms,hello_ms   then   tenant,ID,kind,op,bytes,completed,iops,gbps,p50_us,p99_us,p999_us,max_gap_ms,rejected
//   pin_ms: opening the node and XMEM_PIN; hello_ms: hello sent to reply received (the server's import, adopt and rings)
//   latency (qd only): push to pop on the tenant's clock, closed loop
//   max_gap_ms: longest wait between two completions while measuring (the fault cell's stall test)
//   then, with ARB_VERIFY: verify,ID,reads,bad   (bad: reads that failed or whose bytes in VRAM differ from the drive's)
#include <cuda.h>
#include <sys/ioctl.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../bench/latency.h"
#include "cli.h"
#include "extent.h"
#include "xmem/host.h"
#include "xproc.h"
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
        if (!r.req.push(Req{tag + i, lba[i], uint64_t(i) * bytes, extent, bytes, 0x02})) throw std::runtime_error("ARB_VERIFY: ring full");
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

static int run(int argc, char** argv)
{
    if (argc != 8) throw std::runtime_error("usage: arb_tenant ID greedy|qd r|w BYTES N LBA_SPAN_GiB SECONDS");
    const std::string kind = argv[2], ops = argv[3];
    if ((kind != "greedy" && kind != "qd") || (ops != "r" && ops != "w")) throw std::runtime_error("KIND greedy|qd, OP r|w");
    const uint32_t id = xmem::u64_in(argv[1], "ID", 0, UINT32_MAX);
    const bool qd = kind == "qd";
    const uint8_t op = ops == "w" ? 0x01 : 0x02;
    const uint64_t ext = xmem::env_u64("ARB_EXTENT_MB", 64, 1, 1024) << 20;
    const uint32_t bytes = xmem::u64_in(argv[4], "BYTES", 4096, ext);
    const unsigned n = xmem::u64_in(argv[5], "N", 1, XRING - 1);
    const uint64_t span = uint64_t(xmem::f64_in(argv[6], "LBA_SPAN_GiB", 0) * (1ull << 30));
    const double secs = xmem::f64_in(argv[7], "SECONDS", 1e-9), warm = xmem::env_f64("ARB_WARM", 2, 0);
    const std::string sockp = xmem::env_str("ARB_SOCK"), part = xmem::env_str("ARB_PART");
    if (sockp.empty() || part.empty() || bytes % 4096 || ext % bytes || span < bytes) throw std::runtime_error("BYTES a multiple of 4096 dividing the extent, LBA span >= BYTES, ARB_SOCK and ARB_PART set");
    if (!xmem::env_str("ARB_CORE").empty()) cli::pin_to(xmem::env_u64("ARB_CORE", 0, 0, CPU_SETSIZE - 1));
    const xmem::namespace_info ns = xmem::probe("/sys", part, xmem::env_str("XMEM_NVME"));
    const unsigned nv = xmem::env_u64("ARB_VERIFY", 0, 0, std::min<uint64_t>(XRING - 1, ext / bytes));
    const int dfd = nv ? open(("/dev/" + part).c_str(), O_RDONLY | O_DIRECT) : -1;
    if (nv && (op != 0x02 || dfd < 0)) throw std::runtime_error("ARB_VERIFY: OP r, and read access to /dev/" + part);

    CUdevice cd; CUcontext ctx;
    if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&ctx, cd) || cuCtxSetCurrent(ctx)) throw std::runtime_error("CUDA context");
    const CUmemAllocationProp prop = xmem::p2p_vram(cd);
    CUmemGenericAllocationHandle h; int vfd;
    if (cuMemCreate(&h, ext, &prop, 0)) throw std::runtime_error("cuMemCreate");
    if (cuMemExportToShareableHandle(&vfd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) throw std::runtime_error("export");
    CUdeviceptr va;
    CUmemAccessDesc acc{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    if (cuMemAddressReserve(&va, ext, 0, 0, 0) || cuMemMap(va, ext, 0, h, 0) || cuMemSetAccess(va, ext, &acc, 1)) throw std::runtime_error("map");
    const std::string node = xmem::env_str("XMEM_DEV", "/dev/xmem");
    const double p0 = cli::now_ns();
    const int xfd = open(node.c_str(), O_RDWR);
    std::vector<uint64_t> vb(ext / GPU_PAGE);  // the pin's addresses; the server reads its own copy from the kernel
    xmem::xmem_pin p{vfd, 0, ext, (uint64_t) vb.data(), ns.pci, 0, (uint64_t) va};
    if (xfd < 0 || ioctl(xfd, XMEM_PIN, &p)) throw std::runtime_error("pin through " + node + ": " + strerror(errno));
    const double pin_ns = cli::now_ns() - p0;

    const int s = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = addr(sockp);
    for (int i = 0; connect(s, (sockaddr*) &a, sizeof a); i++) { if (i > 600) throw std::runtime_error("connect"); usleep(100000); }
    Hello hl{id, ext};
    const int fds[2] = {vfd, xfd};
    const double h0 = cli::now_ns();
    send_fds(s, &hl, sizeof hl, fds, 2);
    Reply rp{};
    if (recv(s, &rp, sizeof rp, MSG_WAITALL) != sizeof rp || rp.ok <= 0 || !rp.lba) throw std::runtime_error("refused by the server");
    const double hello_ns = cli::now_ns() - h0;
    rp.shm[sizeof rp.shm - 1] = 0;
    const uint32_t extent = rp.ok - 1;
    XRings* r = map_rings(rp.shm, false);
    char go;
    if (recv(s, &go, 1, MSG_WAITALL) != 1) throw std::runtime_error("no start");

    std::mt19937_64 rng(id + 1);
    std::vector<double> sent(XRING);
    xmem::bench::samples lat(qd ? xmem::bench::sample_room() : 0);
    const uint64_t slots = span / bytes, offs = ext / bytes;
    const double t0 = cli::now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    unsigned out = 0;
    uint64_t tag = 0;
    unsigned long long done = 0, rejected = 0;
    double last = 0, gap = 0;
    while (cli::now_ns() < m1) {
        const uint64_t tag0 = tag;
        while (out < n) {
            Req q{tag, rng() % slots * bytes / rp.lba, rng() % offs * bytes, extent, bytes, op};
            sent[tag % XRING] = cli::now_ns();
            if (!r->req.push(q)) break;
            tag++, out++;
        }
        if (tag != tag0) wake(*r, s);  // a system call only if the server announced it sleeps
        for (Cpl c; r->cpl.pop(c);) {
            out--;
            const double t = cli::now_ns();
            if (c.status == REJECTED || c.status) { rejected++; continue; }
            if (t < m0) continue;
            if (last > 0) gap = std::max(gap, t - last);
            last = t, done++;
            if (qd) lat.add(float((t - sent[c.tag % XRING]) / 1e3));
        }
    }
    const unsigned bad = nv ? verify(*r, s, out, dfd, va, rp, extent, bytes, slots, nv, rng, tag) : 0;
    const std::string dump = xmem::env_str("XMEM_LAT_DUMP");  // one file per tenant: several run at once
    const xmem::bench::pct pc = xmem::bench::summarize(lat, qd && !dump.empty() ? dump + "." + std::to_string(id) : "");
    const double rate = static_cast<double>(done) / secs;
    printf("register,%u,%.3f,%.3f\n", id, pin_ns / 1e6, hello_ns / 1e6);
    printf("tenant,%u,%s,%s,%u,%llu,%.0f,%.3f,%.1f,%.1f,%.1f,%.2f,%llu\n", id, qd ? "qd" : "greedy", op == 1 ? "w" : "r", bytes,
           done, rate, rate * bytes / 1e9, pc.p50, pc.p99, pc.p999, gap / 1e6, rejected);
    if (nv) printf("verify,%u,%u,%u\n", id, nv, bad);
    return bad ? 1 : 0;  // closing the socket tells the server this tenant is gone
}

int main(int argc, char** argv) { return xmem::guarded("arb_tenant", run, argc, argv); }
