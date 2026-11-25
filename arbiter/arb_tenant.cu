// Arbiter tenant: one process (an MPS client when run under MPS) that allocates an RDMA-capable VMM extent, hands its fd
// pins it through its own /dev/xmem file for the drive's controller, hands both fds and the bus addresses
// to arb_server over the unix socket, waits for the start byte, and keeps N requests outstanding on its ring.
//   arb_tenant ID KIND OP BYTES N LBA_SPAN_GiB SECONDS     KIND greedy|qd (same meaning as bench_arbiter), OP r|w
// env: ARB_PART (the drive, for its PCI address), ARB_SOCK, ARB_WARM (2 s, not measured), ARB_EXTENT_MB (64), ARB_CORE (pin, optional)
// prints: tenant,ID,kind,op,bytes,completed,iops,gbps,p50_us,p99_us,max_gap_ms,rejected
//   max_gap_ms: longest wait between two completions while measuring (the fault cell's stall test)
#include <cuda.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include <sys/ioctl.h>

#include <climits>
#include <cstdlib>
#include <fstream>
#include <string>

#include "extent.h"
#include "xmem/host.h"
#include "xproc.h"

using namespace xmem::arbiter;
static double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
[[noreturn]] static void die(const char* s) { fprintf(stderr, "arb_tenant: %s\n", s); exit(1); }

int main(int argc, char** argv)
{
    if (argc != 8) die("usage: arb_tenant ID greedy|qd r|w BYTES N LBA_SPAN_GiB SECONDS");
    const uint32_t id = atoi(argv[1]);
    const bool qd = !strcmp(argv[2], "qd");
    const uint8_t op = !strcmp(argv[3], "w") ? 0x01 : 0x02;
    const uint32_t bytes = atoi(argv[4]);
    const unsigned n = atoi(argv[5]);
    const uint64_t span = uint64_t(atof(argv[6]) * (1ull << 30));
    const double secs = atof(argv[7]), warm = getenv("ARB_WARM") ? atof(getenv("ARB_WARM")) : 2;
    const uint64_t ext = (getenv("ARB_EXTENT_MB") ? atoll(getenv("ARB_EXTENT_MB")) : 64) << 20;
    const char* sockp = getenv("ARB_SOCK");
    if (!sockp || !bytes || bytes % 4096 || ext % bytes || !n || n >= XRING || span < bytes) die("bad arguments or ARB_SOCK unset");
    if (getenv("ARB_CORE")) { cpu_set_t m; CPU_ZERO(&m); CPU_SET(atoi(getenv("ARB_CORE")), &m); pthread_setaffinity_np(pthread_self(), sizeof m, &m); }

    cuInit(0);
    CUdevice cd; CUcontext ctx;
    cuDeviceGet(&cd, 0); cuDevicePrimaryCtxRetain(&ctx, cd); cuCtxSetCurrent(ctx);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR; prop.allocFlags.gpuDirectRDMACapable = 1;
    CUmemGenericAllocationHandle h; int vfd;
    if (cuMemCreate(&h, ext, &prop, 0)) die("cuMemCreate (RDMA-capable)");
    if (cuMemExportToShareableHandle(&vfd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) die("export");
    CUdeviceptr va;
    CUmemAccessDesc acc{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    if (cuMemAddressReserve(&va, ext, 0, 0, 0) || cuMemMap(va, ext, 0, h, 0) || cuMemSetAccess(va, ext, &acc, 1)) die("map");
    const char* part = getenv("ARB_PART");
    char pci[PATH_MAX];
    unsigned dom, bus, dv, fn;
    if (!part || !realpath((std::string("/sys/class/block/") + part + "/device/device").c_str(), pci) ||
        sscanf(strrchr(pci, '/') + 1, "%x:%x:%x.%x", &dom, &bus, &dv, &fn) != 4) die("ARB_PART: no PCI address");
    const int xfd = open("/dev/xmem", O_RDWR);
    std::vector<uint64_t> vb(ext / GPU_PAGE);
    xmem::xmem_pin p{vfd, 0, ext, (uint64_t) vb.data(), dom << 16 | bus << 8 | dv << 3 | fn, 0, (uint64_t) va};
    if (xfd < 0 || ioctl(xfd, XMEM_PIN, &p)) { fprintf(stderr, "arb_tenant: pin: %s\n", strerror(errno)); exit(1); }

    const int s = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = addr(sockp);
    for (int i = 0; connect(s, (sockaddr*) &a, sizeof a); i++) { if (i > 600) die("connect"); usleep(100000); }
    Hello hl{id, ext};
    const int fds[2] = {vfd, xfd};
    send_fds(s, &hl, sizeof hl, fds, 2);
    if (send(s, vb.data(), vb.size() * 8, 0) != ssize_t(vb.size() * 8)) die("send bus addresses");
    Reply rp{};
    if (recv(s, &rp, sizeof rp, MSG_WAITALL) != sizeof rp || rp.ok <= 0) die("refused by the server");
    const uint32_t extent = rp.ok - 1;
    XRings* r = map_rings(rp.shm, false);
    char go;
    if (recv(s, &go, 1, MSG_WAITALL) != 1) die("no start");

    std::mt19937_64 rng(id + 1);
    std::vector<double> sent(XRING), lat;
    lat.reserve(1 << 22);
    const uint64_t slots = span / bytes, offs = ext / bytes;
    const double t0 = now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    unsigned out = 0;
    uint64_t tag = 0;
    unsigned long long done = 0, rejected = 0;
    double last = 0, gap = 0;
    for (double now = t0; now < m1; now = now_ns()) {
        while (out < n) {
            Req q{tag, rng() % slots * bytes / rp.lba, rng() % offs * bytes, extent, bytes, op};
            sent[tag % XRING] = now_ns();
            if (!r->req.push(q)) break;
            tag++, out++;
        }
        for (Cpl c; r->cpl.pop(c);) {
            out--;
            const double t = now_ns();
            if (c.status == REJECTED || c.status) { rejected++; continue; }
            if (t < m0) continue;
            if (last) gap = std::max(gap, t - last);
            last = t, done++;
            if (qd) lat.push_back((t - sent[c.tag % XRING]) / 1e3);
        }
    }
    std::sort(lat.begin(), lat.end());
    const double ops = done / secs;
    printf("tenant,%u,%s,%s,%u,%llu,%.0f,%.3f,%.1f,%.1f,%.2f,%llu\n", id, qd ? "qd" : "greedy", op == 1 ? "w" : "r", bytes, done,
           ops, ops * bytes / 1e9, lat.empty() ? 0.0 : lat[lat.size() / 2], lat.empty() ? 0.0 : lat[lat.size() * 99 / 100],
           gap / 1e6, rejected);
    return 0;  // closing the socket tells the server this tenant is gone
}
