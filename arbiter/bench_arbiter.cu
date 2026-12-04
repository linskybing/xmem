// Arbiter bench on one drive bound to xmem_nvme: tenants (threads of this process, each with a 64 MiB VRAM extent and
// an LBA range) push requests into their rings; one pinned thread runs serve() (rings -> checks -> Wfq -> CpuP2P issuer
// -> completion rings). Data SSD <-> VRAM by P2P only. Run as root.
//   bench_arbiter CONFIG SECONDS TENANT [TENANT ...]
//   TENANT = kind:op:bytes:weight:n:lba_lo_GiB:lba_hi_GiB   kind greedy (n requests kept outstanding) | qd (n outstanding,
//            latency recorded) | idle (a weight that submits nothing) ; op r | w ; LBAs are random, bytes-aligned, inside [lo, hi) GiB of the namespace
// env: ARB_PART (block device, e.g. nvme1n1, whole namespace), ARB_QUEUES (6), ARB_QDEPTH (63), ARB_CORES (45,46,47:
//      arbiter, then tenants round robin)
// prints per tenant: tenant,kind,op,bytes,weight,commands,iops,gbps,p50_us,p99_us,charged_share,rejected
//        then: total,iops,gbps,inflight_cap,depth_used,issuer_errors; then per class: class,op,bytes,n,mean_dispatch_to_completion_us
#include <cuda.h>
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "config.h"
#include "cpu_issuer.h"

using namespace xmem::arbiter;
static double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
[[noreturn]] static void die(const std::string& s) { fprintf(stderr, "bench_arbiter: %s\n", s.c_str()); exit(1); }
static uint64_t num(const std::string& p) { uint64_t v; std::ifstream f(p); if (!(f >> v)) die("read " + p); return v; }
static void pin_to(int cpu) { cpu_set_t m; CPU_ZERO(&m); CPU_SET(cpu, &m); pthread_setaffinity_np(pthread_self(), sizeof m, &m); }

struct Spec { bool qd, idle; uint8_t op; uint32_t bytes; double w; unsigned n; uint64_t lo, hi; };

// Records dispatch -> completion per (op, bytes) while measuring: the calibration-validity check (prereg-k2.md change b).
struct Recording : Issuer {
    Issuer& in; std::atomic<bool>& on;
    std::map<std::pair<uint8_t, uint32_t>, std::pair<double, unsigned long long>> obs;
    Recording(Issuer& i, std::atomic<bool>& m) : in(i), on(m) {}
    bool submit(const Cmd& c, double t) override { return in.submit(c, t); }
    unsigned reap(Done* out, unsigned max, double t) override
    {
        const unsigned n = in.reap(out, max, t);
        if (on) for (unsigned i = 0; i < n; i++) { auto& o = obs[{out[i].c.op, out[i].c.bytes}]; o.first += out[i].observed_ns; o.second++; }
        return n;
    }
    unsigned errors() const override { return in.errors(); }
};
constexpr unsigned RING = 4096;
constexpr uint64_t EXTENT = 64ull << 20;

int main(int argc, char** argv)
{
    if (argc < 4) die("usage: bench_arbiter CONFIG SECONDS TENANT [TENANT ...]");
    std::ifstream cf(argv[1]);
    if (!cf) die(std::string("open ") + argv[1]);
    Config cfg = parse_config(cf);
    const double secs = atof(argv[2]);
    std::vector<Spec> sp;
    for (int i = 3; i < argc; i++) {
        std::string s = argv[i];
        for (char& ch : s) if (ch == ':') ch = ' ';
        std::istringstream in(s);
        std::string kind, op; Spec x{};
        double lo, hi;
        if (!(in >> kind >> op >> x.bytes >> x.w >> x.n >> lo >> hi) || (kind != "greedy" && kind != "qd" && kind != "idle") ||
            (op != "r" && op != "w") || !x.n || x.n > RING / 2 || x.bytes % 4096 || !(x.w > 0) || !(lo < hi))
            die("bad tenant " + std::string(argv[i]));
        x.qd = kind == "qd", x.idle = kind == "idle", x.op = op == "w" ? 0x01 : 0x02, x.lo = uint64_t(lo * (1ull << 30)), x.hi = uint64_t(hi * (1ull << 30));
        sp.push_back(x);
    }
    const char* part = getenv("ARB_PART");
    if (!part) die("set ARB_PART");
    const std::string sys = std::string("/sys/class/block/") + part;
    if (::access((sys + "/partition").c_str(), F_OK) == 0) die("give the whole namespace");
    const uint32_t nsid = num(sys + "/nsid"), lba = num(sys + "/queue/logical_block_size");
    const uint64_t size = num(sys + "/size") * 512;
    for (const Spec& x : sp) if (x.hi > size) die("an LBA range is past the end of the drive");
    unsigned linux_q = 0;
    if (DIR* m = opendir((sys + "/mq").c_str())) { while (dirent* e = readdir(m)) linux_q += e->d_name[0] != '.'; closedir(m); }
    char pci[PATH_MAX];
    const std::string bdf = realpath((sys + "/device/device").c_str(), pci) ? strrchr(pci, '/') + 1 : "";
    unsigned dom, bus, dv, fn;
    if (sscanf(bdf.c_str(), "%x:%x:%x.%x", &dom, &bus, &dv, &fn) != 4) die("no PCI address");
    const uint32_t dma = dom << 16 | bus << 8 | dv << 3 | fn;
    const unsigned nq = getenv("ARB_QUEUES") ? atoi(getenv("ARB_QUEUES")) : 6, qd = getenv("ARB_QDEPTH") ? atoi(getenv("ARB_QDEPTH")) : 63;
    std::vector<int> cores{45, 46, 47};
    if (const char* c = getenv("ARB_CORES")) { cores.clear(); for (const char* p = c; *p;) { cores.push_back(atoi(p)); p = strchr(p, ','); p = p ? p + 1 : c + strlen(c); } }

    // VRAM extents: one per tenant, RDMA-capable VMM memory pinned through xmem.ko for this controller
    cuInit(0);
    CUdevice cd; CUcontext ctx;
    cuDeviceGet(&cd, 0); cuDevicePrimaryCtxRetain(&ctx, cd); cuCtxSetCurrent(ctx);
    const int pin_fd = open("/dev/xmem", O_RDWR);
    if (pin_fd < 0) die("open /dev/xmem");
    const uint32_t max_bytes = std::min<uint64_t>(num(sys + "/queue/max_hw_sectors_kb") * 1024, 131072);
    Extents ex(lba, max_bytes);
    for (uint32_t t = 0; t < sp.size(); t++) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR; prop.allocFlags.gpuDirectRDMACapable = 1;
        CUmemGenericAllocationHandle h; CUdeviceptr va; int vfd;
        if (cuMemCreate(&h, EXTENT, &prop, 0) || cuMemAddressReserve(&va, EXTENT, 0, 0, 0) || cuMemMap(va, EXTENT, 0, h, 0)) die("VRAM");
        CUmemAccessDesc a{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        if (cuMemSetAccess(va, EXTENT, &a, 1) || cuMemExportToShareableHandle(&vfd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) die("VRAM access");
        std::vector<uint64_t> vb(EXTENT / GPU_PAGE);
        xmem::xmem_pin p{vfd, 0, EXTENT, (uint64_t) vb.data(), dma, 0, (uint64_t) va};
        if (ioctl(pin_fd, XMEM_PIN, &p)) die("pin VRAM");
        ex.add({t, EXTENT, vb});
        ex.drive(t, {0, size / lba});  // LBAs are absolute here; each tenant's range is enforced by its generator below
    }
    CpuP2P is(bdf, dma, uint16_t(linux_q + 1), nq, qd, nsid, lba, ex);
    cfg.depth = std::min(cfg.depth, nq * qd);
    std::vector<double> w;
    for (const Spec& x : sp) w.push_back(x.w);
    Wfq q(cfg, w);

    std::vector<std::unique_ptr<TenantRings<RING>>> rings;
    std::vector<TenantRings<RING>*> rp;
    for (size_t t = 0; t < sp.size(); t++) { rings.emplace_back(new TenantRings<RING>()); rp.push_back(rings.back().get()); }
    std::atomic<bool> stop{false}, measuring{false};
    std::vector<std::vector<double>> lat(sp.size());
    std::vector<std::atomic<unsigned long long>> done(sp.size()), rejected(sp.size());
    std::vector<std::thread> th;
    const double t_start = now_ns();
    for (uint32_t t = 0; t < sp.size(); t++) th.emplace_back([&, t]() {
        pin_to(cores[1 + t % (cores.size() - 1)]);
        const Spec& x = sp[t];
        std::mt19937_64 rng(t + 1);
        std::vector<double> sent(RING);
        unsigned out = 0; uint64_t tag = 0;
        const uint64_t slots = (x.hi - x.lo) / x.bytes, offs = EXTENT / x.bytes;
        while (!stop && x.idle) std::this_thread::sleep_for(std::chrono::milliseconds(10));  // idle: holds a weight, submits nothing
        while (!stop) {
            while (out < x.n) {
                Req r{tag, (x.lo + rng() % slots * x.bytes) / lba, rng() % offs * x.bytes, t, x.bytes, x.op};
                sent[tag % RING] = now_ns();
                if (!rp[t]->req.push(r)) break;
                tag++, out++;
            }
            for (Cpl c; rp[t]->cpl.pop(c);) {
                out--;
                if (c.status == REJECTED) { rejected[t]++; continue; }
                if (measuring) { done[t]++; if (x.qd) lat[t].push_back((now_ns() - sent[c.tag % RING]) / 1e3); }
            }
        }
    });
    Recording rec(is, measuring);
    std::thread arb([&]() { pin_to(cores[0]); while (!stop) serve(rp, ex, q, rec, now_ns()); });
    std::this_thread::sleep_for(std::chrono::seconds(1));  // warm-up: calibration settles, queues fill
    std::vector<double> served0(sp.size());
    for (uint32_t t = 0; t < sp.size(); t++) served0[t] = q.served(t);
    measuring = true;
    const double m0 = now_ns();
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    measuring = false;
    const double m1 = now_ns();
    std::vector<double> served(sp.size());
    double ssum = 0;
    for (uint32_t t = 0; t < sp.size(); t++) ssum += served[t] = q.served(t) - served0[t];  // shortcut: read racing the arbiter thread; a stats snapshot under a lock once it matters
    stop = true;
    for (auto& x : th) x.join();
    arb.join();
    const double dt = (m1 - m0) / 1e9;
    double tot_ops = 0, tot_bytes = 0;
    for (uint32_t t = 0; t < sp.size(); t++) {
        auto& l = lat[t]; std::sort(l.begin(), l.end());
        const double ops = done[t] / dt, gb = ops * sp[t].bytes / 1e9;
        tot_ops += ops, tot_bytes += gb;
        printf("%u,%s,%s,%u,%.2f,%llu,%.0f,%.3f,%.1f,%.1f,%.4f,%llu\n", t, sp[t].qd ? "qd" : "greedy", sp[t].op == 0x01 ? "w" : "r",
               sp[t].bytes, sp[t].w, (unsigned long long) done[t].load(), ops, gb, l.empty() ? 0.0 : l[l.size() / 2],
               l.empty() ? 0.0 : l[l.size() * 99 / 100], ssum > 0 ? served[t] / ssum : 0.0, (unsigned long long) rejected[t].load());
    }
    printf("total,%.0f,%.3f,%u,%u,%u\n", tot_ops, tot_bytes, nq * qd, cfg.depth, is.errors());
    for (auto& [k, v] : rec.obs)  // per class: mean dispatch -> completion while measuring
        printf("class,%s,%u,%llu,%.1f\n", k.first == 0x01 ? "w" : "r", k.second, v.second, v.first / v.second / 1e3);
    (void) t_start;
    return is.errors() ? 3 : 0;
}
