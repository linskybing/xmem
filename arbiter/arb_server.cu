// Arbiter server: owns one drive's CPU-issued P2P issuer and the fair queue; tenants are other processes (arb_tenant).
// Each tenant connects to the unix socket and sends Hello with its VRAM export fd and the /dev/xmem fd holding its pin of
// that memory. The server checks the peer's user (SO_PEERCRED), imports and maps the memory (so it stays allocated if the
// tenant dies), moves the pin into the issuer's own /dev/xmem file (XMEM_ADOPT: the bus addresses come from the kernel,
// never from the tenant, and closing that file, also on a crash, deletes the queues before anything is unpinned),
// registers the extent and the tenant's LBA range, and answers with the name of the tenant's shared-memory ring. Once all
// N startup-cohort tenants are in, it sends each a start byte and serves. A tenant whose socket closes is dead: its
// queued requests are dropped, its completions discarded, and once its in-flight commands drain its extent is revoked,
// unpinned (XMEM_UNPIN_VRAM) and unmapped/released without restarting the server (unless the peer drive is stuck).
// Data SSD <-> VRAM by P2P only. Run as root, outside MPS.
//   arb_server CONFIG SECONDS weight:lba_lo_GiB:lba_hi_GiB[:uid] [...]   one per tenant id 0..N-1; LBAs relative to ARB_PART;
//     uid: the user that may register as that tenant (default: the server's). With a uid given the socket is open to every
//     user and the uid decides; without, only the server's user can connect.
// env: ARB_PART (partition or namespace, not mounted; XMEM_NVME: its controller where sysfs names none), ARB_SOCK (socket path), ARB_QUEUES (6), ARB_QDEPTH (63),
//      ARB_CORE (the CPU the serving thread runs on; unset: not pinned), ARB_WARM (2 s before measuring),
//      ARB_LIVENESS_MS (100: how often the tenants' sockets are checked), ARB_NULL (1: a null issuer, no command reaches the drive),
//      ARB_SPIN_US (0: never sleeps; else the serving thread sleeps after that long without work until a tenant wakes it),
//      ARB_FLUSH (1; 0, for timing only: completions go back without the GPU write flush, their data may not have landed)
//      ARB_HOLD_US (unset: a held completion waits at most one mean flush time; X: at most X us, so one GPU write flush
//        covers more completions; data are never returned before a flush)
//      ARB_RATIO_MS (0; X: every X ms of the window a ratio line)
// prints: with ARB_RATIO_MS, during the window: ratio,t_ms,inflight,inflight_cost_us,interference_us,ratio_class0[,...]
//         (calibration's observed / predicted per class, in config order)  then
//         tenant,id,weight,charged_share,served_cost,rejected,lost_completions,dead  then
//         server,window_s,issuer_errors,requests,busy_s,busy_ns_per_request  (requests and busy time over the whole run)  then
//         flush,needed,skipped,calls,total_s  (cuFlushGPUDirectRDMAWrites in the issuer's reap, over the whole run)
#include <cuda.h>
#include <signal.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

#include "cli.h"
#include "config.h"
#include "cpu_issuer.h"
#include "xproc.h"
#include "xmem/main.h"

using namespace xmem::arbiter;
constexpr time_t HELLO_SECONDS = 2;  // a client's hello must arrive within this

// A tenant: its weight, LBA range (bytes into ARB_PART), the user that may register as it, its connection, and its adopted VRAM extent.
struct T {
    double w = 0;
    uint64_t lo = 0, hi = 0;
    uid_t uid = 0;
    int sock = -1;
    XRings* r = nullptr;
    bool dead = false;
    CUmemGenericAllocationHandle mh = 0;
    CUdeviceptr va = 0;
    uint64_t vram_bytes = 0;
    uint64_t adopt_id = 0;
    bool reclaimed = false;
};

// weight:lo_GiB:hi_GiB[:uid] per argument; any_uid: some tenant names its user
static std::vector<T> parse_tenants(int argc, char** argv, int first, bool& any_uid)
{
    std::vector<T> ts;
    for (int i = first; i < argc; i++) {
        std::vector<std::string> f;
        for (const char* s = argv[i]; s; s = strchr(s, ':') ? strchr(s, ':') + 1 : nullptr)
            f.emplace_back(s, strcspn(s, ":"));
        if (f.size() != 3 && f.size() != 4) throw std::runtime_error(std::string("bad tenant ") + argv[i]);
        const double lo = xmem::f64_in(f[1], "lba_lo_GiB", 0), hi = xmem::f64_in(f[2], "lba_hi_GiB", 0);
        if (!(lo < hi)) throw std::runtime_error(std::string("bad tenant ") + argv[i]);
        const uid_t uid = f.size() == 4 ? uid_t(xmem::u64_in(f[3], "uid", 0, uid_t(-2))) : geteuid();
        any_uid = any_uid || f.size() == 4;
        ts.push_back({xmem::f64_in(f[0], "weight", 0), uint64_t(lo * (1ull << 30)), uint64_t(hi * (1ull << 30)), uid});
    }
    return ts;
}

// The listening socket at path: 0600 from birth (no moment in which another user could connect), or open to every
// user when tenants name their users (then SO_PEERCRED decides)
static int listen_at(const char* path, bool any_user)
{
    unlink(path);
    const int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = addr(path);
    const mode_t mask = umask(077);
    const bool bound = ls >= 0 && !bind(ls, (sockaddr*) &a, sizeof a);
    umask(mask);
    if (!bound || listen(ls, 16) || (any_user && chmod(path, 0666))) {
        if (ls >= 0) close(ls);
        throw std::runtime_error("listen on " + std::string(path));
    }
    return ls;
}

// One connection's registration: the hello and its two fds checked, the memory imported and mapped, the pin moved to the
// issuer, the extent and LBA range registered, the ring made and named in the reply; false if refused.
static bool register_one(int s, std::vector<T>& ts, const xmem::namespace_info& ns, Extents& ex, CpuP2P& is)
{
    Hello h{};
    int fds[MAX_FDS] = {-1, -1, -1, -1};
    const int nf = recv_fds(s, &h, sizeof h, fds);
    Reply rp{0, ns.lba_bytes, {}, 0};
    CUmemGenericAllocationHandle mh = 0;
    CUdeviceptr va = 0;
    bool mapped = false;
    auto refuse = [&](const char* why) {
        fprintf(stderr, "arb_server: refused a tenant: %s\n", why);
        send(s, &rp, sizeof rp, MSG_NOSIGNAL);
        close(s);
        for (int f : fds) if (f >= 0) close(f);
        if (mapped) cuMemUnmap(va, h.bytes);
        if (va) cuMemAddressFree(va, h.bytes);
        if (mh) cuMemRelease(mh);
        return false;
    };
    ucred cr{};
    socklen_t cl = sizeof cr;
    if (nf != 2) return refuse("expected two fds");
    if (h.tenant >= ts.size() || ts[h.tenant].sock >= 0) return refuse("unknown or duplicate tenant id");
    if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &cr, &cl) || cr.uid != ts[h.tenant].uid) return refuse("not this tenant's user");
    if (!h.bytes || h.bytes % GPU_PAGE || h.bytes > (1ull << 30)) return refuse("bad extent size");
    if (cuMemImportFromShareableHandle(&mh, (void*) (uintptr_t) fds[0], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) { mh = 0; return refuse("import"); }
    if (cuMemAddressReserve(&va, h.bytes, 0, 0, 0)) { va = 0; return refuse("reserve"); }
    mapped = !cuMemMap(va, h.bytes, 0, mh, 0);
    if (!mapped) return refuse("map");
    CUmemAccessDesc acc{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    if (cuMemSetAccess(va, h.bytes, &acc, 1)) return refuse("access");
    std::vector<uint64_t> vb;
    std::string claim;
    uint64_t adopt_id = 0;
    try { vb = is.adopt(fds[1], h.bytes, claim, &adopt_id); } catch (const std::exception& e) { return refuse(e.what()); }
    close(fds[0]), close(fds[1]);  // the mapping keeps the memory, the issuer's file the pin
    T& t = ts[h.tenant];
    const uint32_t id = ex.add({h.tenant, h.bytes, vb});
    ex.drive(h.tenant, {ns.lba0 + t.lo / ns.lba_bytes, (t.hi - t.lo) / ns.lba_bytes});
    t.mh = mh;
    t.va = va;
    t.vram_bytes = h.bytes;
    t.adopt_id = adopt_id;
    t.r = map_rings(shm_name(h.tenant), true, t.uid);
    rp.ok = int32_t(id) + 1;  // the tenant's extent id + 1
    rp.lo = t.lo / ns.lba_bytes * ns.lba_bytes;
    snprintf(rp.shm, sizeof rp.shm, "%s", shm_name(h.tenant).c_str());
    t.sock = s;
    t.dead = send(s, &rp, sizeof rp, MSG_NOSIGNAL) != sizeof rp;  // gone already: counted in, never served
    fprintf(stderr, "arb_server: tenant %u (uid %u) registered, pin adopted from %s%s\n", h.tenant, unsigned(cr.uid),
            claim.empty() ? "/dev/xmem" : "claim ", claim.c_str());
    return true;
}

// Every tenant id once, by its own user; a user no unregistered tenant names is turned away before anything is read.
static void register_tenants(std::vector<T>& ts, int ls, const xmem::namespace_info& ns, Extents& ex, CpuP2P& is)
{
    for (size_t got = 0; got < ts.size();) {
        const int s = accept(ls, nullptr, nullptr);
        if (s < 0) throw std::runtime_error("accept");
        ucred pc{};
        socklen_t pl = sizeof pc;
        const auto waiting = [&](const T& t) { return t.sock < 0 && t.uid == pc.uid; };
        if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &pc, &pl) || std::none_of(ts.begin(), ts.end(), waiting)) {
            close(s);
            continue;
        }
        const timeval tv{HELLO_SECONDS, 0};  // a client that connects and sends nothing must not hold registration up
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        got += register_one(s, ts, ns, ex, is);
    }
}

// Serves until every tenant is gone or 30 s past the window [m0, m1); per tenant the device time served in the window.
static std::vector<double> serve_tenants(std::vector<T>& ts, std::vector<XRings*>& rings, Wfq& q, Extents& ex, Issuer& is,
                                         CpuP2P& p2p, double m0, double m1, double live_ns, double spin_ns,
                                         std::vector<TenantStats>& st, double& busy, double ratio_ns, size_t classes)
{
    std::vector<double> served0(ts.size()), served1(ts.size());
    std::vector<int> socks;
    for (const T& t : ts) socks.push_back(t.sock);
    bool started = false, ended = false;
    double next_ratio = m0;
    busy = serve_live(rings, socks, ex, q, is, st, live_ns, spin_ns, [&](double now) {
        if (!started && now >= m0) { started = true; for (uint32_t i = 0; i < ts.size(); i++) served0[i] = q.served(i); }
        for (uint32_t i = 0; i < ts.size(); i++) {
            if (!rings[i] && !ts[i].reclaimed && q.inflight(i) == 0) {
                ex.revoke(i);
                const bool unpinned = !ts[i].adopt_id || p2p.unpin_vram(ts[i].adopt_id);
                if (unpinned) {
                    ts[i].adopt_id = 0;
                    if (ts[i].va) {
                        cuMemUnmap(ts[i].va, ts[i].vram_bytes);
                        cuMemAddressFree(ts[i].va, ts[i].vram_bytes);
                        ts[i].va = 0;
                    }
                    if (ts[i].mh) {
                        cuMemRelease(ts[i].mh);
                        ts[i].mh = 0;
                    }
                    printf("reclaim,%u,%.1f,%llu\n", i, (now - m0) / 1e6, (unsigned long long) ts[i].vram_bytes);
                    fflush(stdout);
                } else {
                    fprintf(stderr, "arb_server: tenant %u VRAM kept pinned (peer drive stuck)\n", i);
                }
                ts[i].reclaimed = true;
            }
        }
        if (ratio_ns > 0 && started && !ended && now >= next_ratio) {  // buffered stdout: no system call per line
            next_ratio += ratio_ns;
            printf("ratio,%.0f,%u,%.1f,%.1f", (now - m0) / 1e6, q.inflight(), q.inflight_cost() / 1e3, q.interference() / 1e3);
            for (size_t k = 0; k < classes; k++) printf(",%.3f", q.ratio(k));
            printf("\n");
        }
        if (started && !ended && now >= m1) { ended = true; for (uint32_t i = 0; i < ts.size(); i++) served1[i] = q.served(i); }
        return std::any_of(rings.begin(), rings.end(), [](const XRings* r) { return r != nullptr; }) && now <= m1 + 30e9;
    });
    for (uint32_t i = 0; i < ts.size(); i++) ts[i].dead = !rings[i];
    if (!ended) for (uint32_t i = 0; i < ts.size(); i++) served1[i] = q.served(i);
    std::vector<double> got(ts.size());
    for (uint32_t i = 0; i < ts.size(); i++) got[i] = served1[i] - served0[i];
    return got;
}

static int run(int argc, char** argv)
{
    if (argc < 4) throw std::runtime_error("usage: arb_server CONFIG SECONDS weight:lo_GiB:hi_GiB[:uid] [...]");
    std::ifstream cf(argv[1]);
    if (!cf) throw std::runtime_error("open config");
    Config cfg = parse_config(cf);
    const double secs = xmem::f64_in(argv[2], "SECONDS", 0);
    bool any_uid = false;
    std::vector<T> ts = parse_tenants(argc, argv, 3, any_uid);
    const std::string part = xmem::env_str("ARB_PART"), sockp = xmem::env_str("ARB_SOCK");
    if (part.empty() || sockp.empty()) throw std::runtime_error("set ARB_PART and ARB_SOCK");
    const xmem::namespace_info ns = xmem::probe("/sys", part, xmem::env_str("XMEM_NVME"));
    if (open(("/dev/" + part).c_str(), O_RDONLY | O_EXCL) < 0)  // held to exit: refused while mounted or in use
        throw std::runtime_error("open /dev/" + part + " (O_EXCL): " + strerror(errno));
    if (ns.linux_queues < 0) throw std::runtime_error("cannot count Linux's queues of " + part);
    for (const T& t : ts) if (t.hi > ns.bytes) throw std::runtime_error("an LBA range is past the end of " + part);
    const unsigned qid0 = xmem_first_qid(ns.linux_queues);  // clear of Linux's doorbells
    const unsigned nq = xmem::env_u64("ARB_QUEUES", 6, 1, 0xffff - qid0 + 1), qd = xmem::env_u64("ARB_QDEPTH", 63, 1, xmem::IDS);
    const double warm = xmem::env_f64("ARB_WARM", 2, 0), live_ns = xmem::env_u64("ARB_LIVENESS_MS", 100, 1, 3600000) * 1e6;
    const double spin_ns = xmem::env_f64("ARB_SPIN_US", 0, 0) * 1e3;
    const double ratio_ns = xmem::env_u64("ARB_RATIO_MS", 0, 0, 60000) * 1e6;

    CUdevice cd; CUcontext ctx;
    if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&ctx, cd) || cuCtxSetCurrent(ctx)) throw std::runtime_error("CUDA context");
    Extents ex(ns.lba_bytes, std::min<uint64_t>(ns.max_transfer, 131072));
    CpuP2P is(ns.bdf, ns.pci, uint16_t(qid0), nq, qd, ns.nsid, ns.lba_bytes, ex);  // with ARB_NULL only for the pins
    NullIssuer nul;
    const bool use_null = xmem::env_u64("ARB_NULL", 0, 0, 1);
    Issuer& io = use_null ? static_cast<Issuer&>(nul) : is;
    const bool no_flush = !xmem::env_u64("ARB_FLUSH", 1, 0, 1);
    if (!xmem::env_str("ARB_HOLD_US").empty()) is.hold_for(xmem::env_f64("ARB_HOLD_US", 0, 0) * 1e3);
    if (!xmem::env_str("ARB_HOLD_MIN_QD").empty()) is.hold_min_qd(unsigned(xmem::env_u64("ARB_HOLD_MIN_QD", 0, 0, 1024)));
    const char* timing_only = "arb_server: ARB_FLUSH=0: completions are returned without the GPU write flush; results are "
                              "for timing only, data may not have landed when a tenant sees its completion\n";
    if (no_flush) is.skip_flush_for_timing(), fputs(timing_only, stderr);

    register_tenants(ts, listen_at(sockp.c_str(), any_uid), ns, ex, is);
    cfg.depth = std::min(cfg.depth, nq * qd);
    std::vector<double> w;
    for (const T& t : ts) w.push_back(t.w);
    Wfq q(cfg, w);
    if (!xmem::env_str("ARB_CORE").empty()) cli::pin_to(xmem::env_u64("ARB_CORE", 0, 0, CPU_SETSIZE - 1));
    std::vector<XRings*> rings(ts.size());
    for (uint32_t i = 0; i < ts.size(); i++) {
        const char go = 1;
        ts[i].dead = ts[i].dead || send(ts[i].sock, &go, 1, MSG_NOSIGNAL) != 1;
        rings[i] = ts[i].dead ? nullptr : ts[i].r;
    }

    const double t0 = cli::now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    std::vector<TenantStats> st(ts.size());
    double busy = 0;
    const std::vector<double> got = serve_tenants(ts, rings, q, ex, io, is, m0, m1, live_ns, spin_ns, st, busy, ratio_ns, cfg.classes.size());
    double sum = 0;
    unsigned long long requests = 0;
    for (double g : got) sum += g;
    for (uint32_t i = 0; i < ts.size(); i++) {
        printf("tenant,%u,%.2f,%.4f,%.0f,%llu,%llu,%d\n", i, ts[i].w, sum > 0 ? got[i] / sum : 0.0, got[i], st[i].rejected,
               st[i].lost, ts[i].dead);
        requests += st[i].completed;
    }
    printf("server,%.1f,%u,%llu,%.3f,%.1f\n", secs, io.errors(), requests, busy / 1e9, requests ? busy / requests : 0.0);
    printf("flush,%d,%d,%llu,%.6f\n", is.needs_flush(), no_flush, is.flushes(), is.flush_ns() / 1e9);
    if (no_flush) fputs(timing_only, stdout);
    for (uint32_t i = 0; i < ts.size(); i++) if (ts[i].r) shm_unlink(shm_name(i).c_str());
    unlink(sockp.c_str());
    return io.errors() ? 3 : 0;
}

int main(int argc, char** argv)
{
    signal(SIGPIPE, SIG_IGN);  // a tenant that closes its socket must not end the server
    return xmem::guarded("arb_server", run, argc, argv);  // unwound: the issuer's file closed, queues deleted
}
