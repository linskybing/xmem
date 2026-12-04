// Arbiter bench on one drive bound to xmem_nvme: tenants (threads of this process, each with a 64 MiB VRAM extent and
// an LBA range) push requests into their rings; one pinned thread runs serve() (rings -> checks -> Wfq -> CpuP2P issuer
// -> completion rings). Data SSD <-> VRAM by P2P only. Run as root.
//   bench_arbiter CONFIG SECONDS TENANT [TENANT ...]
//   TENANT = kind:op:bytes:weight:n:lba_lo_GiB:lba_hi_GiB   kind greedy (n requests kept outstanding) | qd (n outstanding,
//            latency recorded) | idle (a weight that submits nothing) ; op r | w ; LBAs are random, bytes-aligned, inside
//            [lo, hi) GiB of ARB_PART
// env: ARB_PART (partition or namespace, not mounted), ARB_QUEUES (6), ARB_QDEPTH (63), ARB_CORES (the arbiter's CPU,
//      then the tenants' round robin; default the last two CPUs this process may use)
// prints per tenant: tenant,kind,op,bytes,weight,commands,iops,gbps,p50_us,p99_us,charged_share,rejected
//        then: total,iops,gbps,inflight_cap,depth_used,issuer_errors; then per class: class,op,bytes,n,mean_dispatch_to_completion_us
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cli.h"
#include "config.h"
#include "cpu_issuer.h"

using namespace xmem::arbiter;
using cli::now_ns;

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

static int run(int argc, char** argv)
{
    if (argc < 4) throw std::runtime_error("usage: bench_arbiter CONFIG SECONDS kind:op:bytes:weight:n:lo_GiB:hi_GiB [...]");
    std::ifstream cf(argv[1]);
    if (!cf) throw std::runtime_error(std::string("open ") + argv[1]);
    Config cfg = parse_config(cf);
    const double secs = xmem::f64_in(argv[2], "SECONDS", 1e-9);
    std::vector<Spec> sp;
    for (int i = 3; i < argc; i++) {
        std::vector<std::string> f;
        for (const char* s = argv[i]; s; s = strchr(s, ':') ? strchr(s, ':') + 1 : nullptr)
            f.emplace_back(s, strcspn(s, ":"));
        if (f.size() != 7 || (f[0] != "greedy" && f[0] != "qd" && f[0] != "idle") || (f[1] != "r" && f[1] != "w"))
            throw std::runtime_error("bad tenant " + std::string(argv[i]));
        Spec x{};
        x.qd = f[0] == "qd", x.idle = f[0] == "idle", x.op = f[1] == "w" ? 0x01 : 0x02;
        x.bytes = xmem::u64_in(f[2], "bytes", 4096, EXTENT);  // > 0: the generators divide by it
        x.w = xmem::f64_in(f[3], "weight", 0);
        x.n = xmem::u64_in(f[4], "n", 1, RING / 2);
        const double lo = xmem::f64_in(f[5], "lba_lo_GiB", 0), hi = xmem::f64_in(f[6], "lba_hi_GiB", 0);
        x.lo = uint64_t(lo * (1ull << 30)), x.hi = uint64_t(hi * (1ull << 30));
        if (x.bytes % 4096 || EXTENT % x.bytes || x.hi <= x.lo || x.hi - x.lo < x.bytes)
            throw std::runtime_error("bad tenant " + std::string(argv[i]) + ": bytes a multiple of 4096 dividing 64 MiB, at least bytes between lo and hi");
        sp.push_back(x);
    }
    const char* part = getenv("ARB_PART");
    if (!part) throw std::runtime_error("set ARB_PART");
    const xmem::namespace_info ns = xmem::probe("/sys", part, getenv("XMEM_NVME") ? getenv("XMEM_NVME") : "");
    if (open(("/dev/" + std::string(part)).c_str(), O_RDONLY | O_EXCL) < 0)  // held to exit: refused while mounted or in use
        throw std::runtime_error(std::string("open /dev/") + part + " (O_EXCL): " + strerror(errno));
    if (ns.linux_queues < 0) throw std::runtime_error(std::string("cannot count Linux's queues of ") + part);
    for (const Spec& x : sp) if (x.hi > ns.bytes) throw std::runtime_error(std::string("an LBA range is past the end of ") + part);
    const unsigned qid0 = ns.linux_queues + 1;
    const unsigned nq = xmem::env_u64("ARB_QUEUES", 6, 1, 0xffff - qid0 + 1), qd = xmem::env_u64("ARB_QDEPTH", 63, 1, xmem::IDS);
    const std::vector<unsigned> cores = cli::cpus("ARB_CORES", 2);  // the arbiter's, then at least one for the tenants

    // VRAM extents: one per tenant, pinned through xmem.ko for this controller
    CUdevice cd; CUcontext ctx;
    if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&ctx, cd) || cuCtxSetCurrent(ctx)) throw std::runtime_error("CUDA context");
    const int pin_fd = open("/dev/xmem", O_RDWR);
    if (pin_fd < 0) throw std::runtime_error("open /dev/xmem");
    Extents ex(ns.lba_bytes, std::min<uint64_t>(ns.max_transfer, 131072));
    const CUmemAllocationProp prop = xmem::p2p_vram(cd);
    for (uint32_t t = 0; t < sp.size(); t++) {
        CUmemGenericAllocationHandle h; CUdeviceptr va; int vfd;
        if (cuMemCreate(&h, EXTENT, &prop, 0) || cuMemAddressReserve(&va, EXTENT, 0, 0, 0) || cuMemMap(va, EXTENT, 0, h, 0)) throw std::runtime_error("VRAM");
        CUmemAccessDesc a{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        if (cuMemSetAccess(va, EXTENT, &a, 1) || cuMemExportToShareableHandle(&vfd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) throw std::runtime_error("VRAM access");
        std::vector<uint64_t> vb(EXTENT / GPU_PAGE);
        xmem::xmem_pin p{vfd, 0, EXTENT, (uint64_t) vb.data(), ns.pci, 0, (uint64_t) va};
        if (ioctl(pin_fd, XMEM_PIN, &p)) throw std::runtime_error("pin VRAM");
        close(vfd);
        ex.add({t, EXTENT, vb});
        ex.drive(t, {ns.lba0, ns.bytes / ns.lba_bytes});  // the whole of ARB_PART; each tenant's range is kept by its generator below
    }
    CpuP2P is(ns.bdf, ns.pci, uint16_t(qid0), nq, qd, ns.nsid, ns.lba_bytes, ex);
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
    for (uint32_t t = 0; t < sp.size(); t++) th.emplace_back([&, t]() {
        cli::pin_to(cores[1 + t % (cores.size() - 1)]);
        const Spec& x = sp[t];
        std::mt19937_64 rng(t + 1);
        std::vector<double> sent(RING);
        unsigned out = 0; uint64_t tag = 0;
        const uint64_t slots = (x.hi - x.lo) / x.bytes, offs = EXTENT / x.bytes;
        while (!stop && x.idle) std::this_thread::sleep_for(std::chrono::milliseconds(10));  // idle: holds a weight, submits nothing
        while (!stop) {
            while (out < x.n) {
                Req r{tag, (x.lo + rng() % slots * x.bytes) / ns.lba_bytes, rng() % offs * x.bytes, t, x.bytes, x.op};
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
    std::vector<TenantStats> st(sp.size());
    std::thread arb([&]() {
        cli::pin_to(cores[0]);
        try {
            while (!stop) serve(rp, ex, q, rec, now_ns(), st);
        } catch (const std::exception& e) {  // no way back to main from this thread: report and end the process
            fprintf(stderr, "bench_arbiter: %s\n", e.what());
            std::_Exit(1);  // closing /dev/xmem deletes the queues
        }
    });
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
        const unsigned long long n = done[t];
        const double ops = static_cast<double>(n) / dt, gb = ops * sp[t].bytes / 1e9;
        tot_ops += ops, tot_bytes += gb;
        printf("%u,%s,%s,%u,%.2f,%llu,%.0f,%.3f,%.1f,%.1f,%.4f,%llu\n", t, sp[t].qd ? "qd" : "greedy", sp[t].op == 0x01 ? "w" : "r",
               sp[t].bytes, sp[t].w, n, ops, gb, l.empty() ? 0.0 : l[l.size() / 2],
               l.empty() ? 0.0 : l[l.size() * 99 / 100], ssum > 0 ? served[t] / ssum : 0.0, rejected[t].load());
    }
    printf("total,%.0f,%.3f,%u,%u,%u\n", tot_ops, tot_bytes, nq * qd, cfg.depth, is.errors());
    for (auto& [k, v] : rec.obs)  // per class: mean dispatch -> completion while measuring
        printf("class,%s,%u,%llu,%.1f\n", k.first == 0x01 ? "w" : "r", k.second, v.second, v.first / static_cast<double>(v.second) / 1e3);
    return is.errors() ? 3 : 0;
}

int main(int argc, char** argv)
{
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "bench_arbiter: %s\n", e.what());
        return 1;
    }
}
