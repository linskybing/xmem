// Arbiter server: owns one drive's CPU-issued P2P issuer and the fair queue; tenants are other processes (arb_tenant).
// Each tenant connects to the unix socket and sends Hello with its VRAM export fd and the /dev/xmem fd holding its pin of
// that memory, then the pin's bus addresses. The server checks the peer's user (SO_PEERCRED) and that the second fd is
// /dev/xmem, imports and maps the memory (so it stays allocated if the tenant dies), keeps the xmem fd open (so the pin
// does too), registers the extent and the tenant's LBA range, and answers with the name of the tenant's shared-memory
// ring. The bus addresses are taken on trust (README, Pins and addresses). Once all
// N tenants are in, it sends each a start byte and serves. A tenant whose socket closes is dead: its queued requests are
// dropped, its completions discarded, its extent stays pinned until exit (its in-flight commands may still land there).
// Data SSD <-> VRAM by P2P only. Run as root, outside MPS.
//   arb_server CONFIG SECONDS weight:lba_lo_GiB:lba_hi_GiB[:uid] [...]   one per tenant id 0..N-1; LBAs relative to ARB_PART;
//     uid: the user that may register as that tenant (default: the server's). With a uid given the socket is open to every
//     user and the uid decides; without, only the server's user can connect.
// env: ARB_PART (partition or namespace, not mounted; XMEM_NVME: its controller where sysfs names none), ARB_SOCK (socket path), ARB_QUEUES (6), ARB_QDEPTH (63),
//      ARB_CORE (the CPU the serving thread runs on; unset: not pinned), ARB_WARM (2 s before measuring)
// prints: tenant,id,weight,charged_share,served_cost,rejected,lost_completions,dead  then  server,window_s,issuer_errors
#include <cuda.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

#include "cli.h"
#include "config.h"
#include "cpu_issuer.h"
#include "xproc.h"

using namespace xmem::arbiter;
constexpr time_t HELLO_SECONDS = 2;  // a client's hello must arrive within this

// A tenant: its weight, LBA range (bytes into ARB_PART), the user that may register as it, and its connection.
struct T { double w = 0; uint64_t lo = 0, hi = 0; uid_t uid = 0; int sock = -1; XRings* r = nullptr; bool dead = false; };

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
    if (!bound || listen(ls, 16) || (any_user && chmod(path, 0666))) throw std::runtime_error("listen on " + std::string(path));
    return ls;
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
    const char* part = getenv("ARB_PART");
    const char* sockp = getenv("ARB_SOCK");
    if (!part || !sockp) throw std::runtime_error("set ARB_PART and ARB_SOCK");
    const xmem::namespace_info ns = xmem::probe("/sys", part, getenv("XMEM_NVME") ? getenv("XMEM_NVME") : "");
    if (open(("/dev/" + std::string(part)).c_str(), O_RDONLY | O_EXCL) < 0)  // held to exit: refused while mounted or in use
        throw std::runtime_error(std::string("open /dev/") + part + " (O_EXCL): " + strerror(errno));
    if (ns.linux_queues < 0) throw std::runtime_error(std::string("cannot count Linux's queues of ") + part);
    for (const T& t : ts) if (t.hi > ns.bytes) throw std::runtime_error(std::string("an LBA range is past the end of ") + part);
    const unsigned qid0 = ns.linux_queues + 1;
    const unsigned nq = xmem::env_u64("ARB_QUEUES", 6, 1, 0xffff - qid0 + 1), qd = xmem::env_u64("ARB_QDEPTH", 63, 1, xmem::IDS);
    const double warm = xmem::env_f64("ARB_WARM", 2, 0);

    CUdevice cd; CUcontext ctx;
    if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&ctx, cd) || cuCtxSetCurrent(ctx)) throw std::runtime_error("CUDA context");
    Extents ex(ns.lba_bytes, std::min<uint64_t>(ns.max_transfer, 131072));
    CpuP2P is(ns.bdf, ns.pci, uint16_t(qid0), nq, qd, ns.nsid, ns.lba_bytes, ex);

    // registration: every tenant id once, by its own user, its memory imported and mapped, the file holding its pin kept
    const int ls = listen_at(sockp, any_uid);
    struct stat xs{};
    if (stat("/dev/xmem", &xs)) throw std::runtime_error("stat /dev/xmem");
    for (size_t got = 0; got < ts.size();) {
        const int s = accept(ls, nullptr, nullptr);
        if (s < 0) throw std::runtime_error("accept");
        ucred pc{};
        socklen_t pl = sizeof pc;
        const auto waiting = [&](const T& t) { return t.sock < 0 && t.uid == pc.uid; };
        if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &pc, &pl) || std::none_of(ts.begin(), ts.end(), waiting)) {
            close(s);  // a user no unregistered tenant names is turned away before anything is read
            continue;
        }
        const timeval tv{HELLO_SECONDS, 0};  // a client that connects and sends nothing must not hold registration up
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        Hello h{};
        int fds[MAX_FDS] = {-1, -1, -1, -1};
        const int nf = recv_fds(s, &h, sizeof h, fds);
        Reply rp{0, ns.lba_bytes, {}};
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
        };
        ucred cr{};
        socklen_t cl = sizeof cr;
        struct stat fs{};
        if (nf != 2) { refuse("expected two fds"); continue; }
        if (fstat(fds[1], &fs) || !S_ISCHR(fs.st_mode) || fs.st_rdev != xs.st_rdev) { refuse("the second fd is not /dev/xmem"); continue; }
        if (h.tenant >= ts.size() || ts[h.tenant].sock >= 0) { refuse("unknown or duplicate tenant id"); continue; }
        if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &cr, &cl) || cr.uid != ts[h.tenant].uid) { refuse("not this tenant's user"); continue; }
        if (!h.bytes || h.bytes % GPU_PAGE || h.bytes > (1ull << 30)) { refuse("bad extent size"); continue; }
        if (cuMemImportFromShareableHandle(&mh, (void*) (uintptr_t) fds[0], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) { mh = 0; refuse("import"); continue; }
        if (cuMemAddressReserve(&va, h.bytes, 0, 0, 0)) { va = 0; refuse("reserve"); continue; }
        mapped = !cuMemMap(va, h.bytes, 0, mh, 0);
        if (!mapped) { refuse("map"); continue; }
        CUmemAccessDesc acc{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        if (cuMemSetAccess(va, h.bytes, &acc, 1)) { refuse("access"); continue; }
        std::vector<uint64_t> vb(h.bytes / GPU_PAGE);
        if (recv(s, vb.data(), vb.size() * 8, MSG_WAITALL) != ssize_t(vb.size() * 8)) { refuse("bus addresses"); continue; }
        close(fds[0]);  // the mapping keeps the memory; fds[1] stays open to the end (the pin)
        T& t = ts[h.tenant];
        const uint32_t id = ex.add({h.tenant, h.bytes, vb});
        ex.drive(h.tenant, {ns.lba0 + t.lo / ns.lba_bytes, (t.hi - t.lo) / ns.lba_bytes});
        t.r = map_rings(shm_name(h.tenant), true, t.uid);
        rp.ok = int32_t(id) + 1;  // the tenant's extent id + 1
        snprintf(rp.shm, sizeof rp.shm, "%s", shm_name(h.tenant).c_str());
        t.sock = s;
        t.dead = send(s, &rp, sizeof rp, MSG_NOSIGNAL) != sizeof rp;  // gone already: counted in, never served
        got++;
    }
    cfg.depth = std::min(cfg.depth, nq * qd);
    std::vector<double> w;
    for (const T& t : ts) w.push_back(t.w);
    Wfq q(cfg, w);
    if (getenv("ARB_CORE")) cli::pin_to(xmem::env_u64("ARB_CORE", 0, 0, CPU_SETSIZE - 1));
    std::vector<XRings*> rings(ts.size());
    for (uint32_t i = 0; i < ts.size(); i++) {
        const char go = 1;
        ts[i].dead = ts[i].dead || send(ts[i].sock, &go, 1, MSG_NOSIGNAL) != 1;
        rings[i] = ts[i].dead ? nullptr : ts[i].r;
    }

    const double t0 = cli::now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    std::vector<double> served0(ts.size()), served1(ts.size());
    std::vector<TenantStats> st(ts.size());
    bool started = false, ended = false;
    double last_poll = 0;
    for (;;) {
        const double now = cli::now_ns();
        if (now - last_poll > 1e6) {  // liveness, every 1 ms
            last_poll = now;
            for (uint32_t i = 0; i < ts.size(); i++) {
                if (!rings[i]) continue;
                pollfd pf{ts[i].sock, POLLIN, 0};
                char b;
                if (poll(&pf, 1, 0) > 0 && recv(ts[i].sock, &b, 1, MSG_DONTWAIT) <= 0 && errno != EINTR) {
                    ts[i].dead = true, rings[i] = nullptr;
                    q.drop(i);
                    close(ts[i].sock);
                }
            }
            if (!started && now >= m0) { started = true; for (uint32_t i = 0; i < ts.size(); i++) served0[i] = q.served(i); }
            if (started && !ended && now >= m1) { ended = true; for (uint32_t i = 0; i < ts.size(); i++) served1[i] = q.served(i); }
            bool any = false;
            for (const XRings* r : rings) any = any || r;
            if (!any || now > m1 + 30e9) break;
        }
        serve(rings, ex, q, is, now, st);
    }
    if (!ended) for (uint32_t i = 0; i < ts.size(); i++) served1[i] = q.served(i);
    double sum = 0;
    for (uint32_t i = 0; i < ts.size(); i++) sum += served1[i] - served0[i];
    for (uint32_t i = 0; i < ts.size(); i++)
        printf("tenant,%u,%.2f,%.4f,%.0f,%llu,%llu,%d\n", i, ts[i].w, sum > 0 ? (served1[i] - served0[i]) / sum : 0.0,
               served1[i] - served0[i], st[i].rejected, st[i].lost, ts[i].dead);
    printf("server,%.1f,%u\n", secs, is.errors());
    for (uint32_t i = 0; i < ts.size(); i++) if (ts[i].r) shm_unlink(shm_name(i).c_str());
    unlink(sockp);
    return is.errors() ? 3 : 0;
}

int main(int argc, char** argv)
{
    signal(SIGPIPE, SIG_IGN);  // a tenant that closes its socket must not end the server
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {  // unwound: the issuer closed its /dev/xmem, which deleted its queues
        fprintf(stderr, "arb_server: %s\n", e.what());
        return 1;
    }
}
