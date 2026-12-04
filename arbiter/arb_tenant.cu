// Arbiter tenant: one process (an MPS client when run under MPS) that allocates a VMM extent, pins it through its own
// /dev/xmem file for the drive's controller, hands both fds to arb_server over the unix socket (the server adopts the
// pin and reads the bus addresses from the kernel), waits for the start byte, and keeps N requests outstanding on its ring.
//   arb_tenant ID KIND OP BYTES N LBA_SPAN_GiB SECONDS     KIND greedy|qd (same meaning as bench_arbiter), OP r|w
// env: ARB_PART (the drive, for its controller), ARB_SOCK, ARB_WARM (2 s, not measured), ARB_EXTENT_MB (64), ARB_CORE (pin, optional)
// prints: tenant,ID,kind,op,bytes,completed,iops,gbps,p50_us,p99_us,max_gap_ms,rejected
//   max_gap_ms: longest wait between two completions while measuring (the fault cell's stall test)
#include <cuda.h>
#include <sys/ioctl.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cli.h"
#include "extent.h"
#include "xmem/host.h"
#include "xproc.h"

using namespace xmem::arbiter;
using cli::die;

int main(int argc, char** argv)
{
    cli::prog = "arb_tenant";
    if (argc != 8) die("usage: arb_tenant ID greedy|qd r|w BYTES N LBA_SPAN_GiB SECONDS");
    const std::string kind = argv[2], ops = argv[3];
    if ((kind != "greedy" && kind != "qd") || (ops != "r" && ops != "w")) die("KIND greedy|qd, OP r|w");
    const uint32_t id = cli::u64_in(argv[1], "ID", 0, UINT32_MAX);
    const bool qd = kind == "qd";
    const uint8_t op = ops == "w" ? 0x01 : 0x02;
    const uint64_t ext = cli::env_in("ARB_EXTENT_MB", 64, 1, 1024) << 20;
    const uint32_t bytes = cli::u64_in(argv[4], "BYTES", 4096, ext);
    const unsigned n = cli::u64_in(argv[5], "N", 1, XRING - 1);
    const uint64_t span = uint64_t(cli::f64_from(argv[6], "LBA_SPAN_GiB", 0) * (1ull << 30));
    const double secs = cli::f64_from(argv[7], "SECONDS", 1e-9), warm = cli::env_f64("ARB_WARM", 2, 0);
    const char* sockp = getenv("ARB_SOCK");
    const char* part = getenv("ARB_PART");
    if (!sockp || !part || bytes % 4096 || ext % bytes || span < bytes) die("BYTES a multiple of 4096 dividing the extent, LBA span >= BYTES, ARB_SOCK and ARB_PART set");
    if (getenv("ARB_CORE")) cli::pin_to(cli::env_in("ARB_CORE", 0, 0, CPU_SETSIZE - 1));
    xmem::namespace_info ns;
    try { ns = xmem::probe("/sys", part, getenv("XMEM_NVME") ? getenv("XMEM_NVME") : ""); } catch (const std::exception& e) { die(e.what()); }

    CUdevice cd; CUcontext ctx;
    if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&ctx, cd) || cuCtxSetCurrent(ctx)) die("CUDA context");
    const CUmemAllocationProp prop = xmem::p2p_vram(cd);
    CUmemGenericAllocationHandle h; int vfd;
    if (cuMemCreate(&h, ext, &prop, 0)) die("cuMemCreate");
    if (cuMemExportToShareableHandle(&vfd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) die("export");
    CUdeviceptr va;
    CUmemAccessDesc acc{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    if (cuMemAddressReserve(&va, ext, 0, 0, 0) || cuMemMap(va, ext, 0, h, 0) || cuMemSetAccess(va, ext, &acc, 1)) die("map");
    const int xfd = open("/dev/xmem", O_RDWR);
    std::vector<uint64_t> vb(ext / GPU_PAGE);  // the pin's addresses; the server reads its own copy from the kernel
    xmem::xmem_pin p{vfd, 0, ext, (uint64_t) vb.data(), ns.pci, 0, (uint64_t) va};
    if (xfd < 0 || ioctl(xfd, XMEM_PIN, &p)) die(std::string("pin: ") + strerror(errno));

    const int s = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = addr(sockp);
    for (int i = 0; connect(s, (sockaddr*) &a, sizeof a); i++) { if (i > 600) die("connect"); usleep(100000); }
    Hello hl{id, ext};
    const int fds[2] = {vfd, xfd};
    send_fds(s, &hl, sizeof hl, fds, 2);
    Reply rp{};
    if (recv(s, &rp, sizeof rp, MSG_WAITALL) != sizeof rp || rp.ok <= 0 || !rp.lba) die("refused by the server");
    rp.shm[sizeof rp.shm - 1] = 0;
    const uint32_t extent = rp.ok - 1;
    XRings* r = map_rings(rp.shm, false);
    char go;
    if (recv(s, &go, 1, MSG_WAITALL) != 1) die("no start");

    std::mt19937_64 rng(id + 1);
    std::vector<double> sent(XRING), lat;
    lat.reserve(1 << 22);
    const uint64_t slots = span / bytes, offs = ext / bytes;
    const double t0 = cli::now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    unsigned out = 0;
    uint64_t tag = 0;
    unsigned long long done = 0, rejected = 0;
    double last = 0, gap = 0;
    for (double now = t0; now < m1; now = cli::now_ns()) {
        while (out < n) {
            Req q{tag, rng() % slots * bytes / rp.lba, rng() % offs * bytes, extent, bytes, op};
            sent[tag % XRING] = cli::now_ns();
            if (!r->req.push(q)) break;
            tag++, out++;
        }
        for (Cpl c; r->cpl.pop(c);) {
            out--;
            const double t = cli::now_ns();
            if (c.status == REJECTED || c.status) { rejected++; continue; }
            if (t < m0) continue;
            if (last) gap = std::max(gap, t - last);
            last = t, done++;
            if (qd) lat.push_back((t - sent[c.tag % XRING]) / 1e3);
        }
    }
    std::sort(lat.begin(), lat.end());
    const double rate = done / secs;
    printf("tenant,%u,%s,%s,%u,%llu,%.0f,%.3f,%.1f,%.1f,%.2f,%llu\n", id, qd ? "qd" : "greedy", op == 1 ? "w" : "r", bytes, done,
           rate, rate * bytes / 1e9, lat.empty() ? 0.0 : lat[lat.size() / 2], lat.empty() ? 0.0 : lat[lat.size() * 99 / 100],
           gap / 1e6, rejected);
    return 0;  // closing the socket tells the server this tenant is gone
}
