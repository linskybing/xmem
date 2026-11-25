// Arbiter server: owns one drive's CPU-issued P2P issuer and the fair queue; tenants are other processes (arb_tenant).
// Each tenant connects to the unix socket, sends Hello, its VRAM export fd and the /dev/xmem fd that holds its pin of that
// memory, then the pin's bus addresses. The server imports and maps the memory (so it stays allocated if the tenant dies),
// keeps the xmem fd open (so the pin does too), registers the extent and the tenant's LBA range, and answers with the name of
// the tenant's shared-memory ring. Once all N tenants are in, it sends each a start byte and serves. A tenant whose
// socket closes is dead: its queued requests are dropped, its completions discarded, its extent stays pinned until exit
// (its in-flight commands may still land there). Data SSD <-> VRAM by P2P only. Run as root, outside MPS.
// Why the tenant pins: nvidia_p2p_get_pages_persistent refuses imported VMM memory (EINVAL, with or without MPS).
//   arb_server CONFIG SECONDS weight:lba_lo_GiB:lba_hi_GiB [...]   (one per tenant id 0..N-1)
// env: ARB_PART, ARB_SOCK (socket path), ARB_QUEUES (6), ARB_QDEPTH (63), ARB_CORE (45), ARB_WARM (2 s before measuring)
// prints: tenant,id,weight,charged_share,served_cost,rejected,lost_completions,dead  then  server,window_s,issuer_errors
#include <cuda.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

#include "config.h"
#include "cpu_issuer.h"
#include "xproc.h"

using namespace xmem::arbiter;
static double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
[[noreturn]] static void die(const std::string& s) { fprintf(stderr, "arb_server: %s\n", s.c_str()); exit(1); }
static uint64_t num(const std::string& p) { uint64_t v; std::ifstream f(p); if (!(f >> v)) die("read " + p); return v; }

int main(int argc, char** argv)
{
    if (argc < 4) die("usage: arb_server CONFIG SECONDS weight:lo:hi [...]");
    std::ifstream cf(argv[1]);
    if (!cf) die("open config");
    Config cfg = parse_config(cf);
    const double secs = atof(argv[2]);
    struct T { double w; uint64_t lo, hi; int sock = -1; XRings* r = nullptr; bool dead = false; unsigned long long rejected = 0, lost = 0; };
    std::vector<T> ts;
    for (int i = 3; i < argc; i++) {
        double w, lo, hi;
        if (sscanf(argv[i], "%lf:%lf:%lf", &w, &lo, &hi) != 3 || !(w > 0) || !(lo < hi)) die(std::string("bad tenant ") + argv[i]);
        ts.push_back({w, uint64_t(lo * (1ull << 30)), uint64_t(hi * (1ull << 30))});
    }
    const char* part = getenv("ARB_PART");
    const char* sockp = getenv("ARB_SOCK");
    if (!part || !sockp) die("set ARB_PART and ARB_SOCK");
    const std::string sys = std::string("/sys/class/block/") + part;
    if (::access((sys + "/partition").c_str(), F_OK) == 0) die("give the whole namespace");
    const uint32_t nsid = num(sys + "/nsid"), lba = num(sys + "/queue/logical_block_size");
    const uint64_t size = num(sys + "/size") * 512;
    for (const T& t : ts) if (t.hi > size) die("an LBA range is past the end of the drive");
    unsigned linux_q = 0;
    if (DIR* m = opendir((sys + "/mq").c_str())) { while (dirent* e = readdir(m)) linux_q += e->d_name[0] != '.'; closedir(m); }
    char pci[PATH_MAX];
    const std::string bdf = realpath((sys + "/device/device").c_str(), pci) ? strrchr(pci, '/') + 1 : "";
    unsigned dom, bus, dv, fn;
    if (sscanf(bdf.c_str(), "%x:%x:%x.%x", &dom, &bus, &dv, &fn) != 4) die("no PCI address");
    const uint32_t dma = dom << 16 | bus << 8 | dv << 3 | fn;
    const unsigned nq = getenv("ARB_QUEUES") ? atoi(getenv("ARB_QUEUES")) : 6, qd = getenv("ARB_QDEPTH") ? atoi(getenv("ARB_QDEPTH")) : 63;
    const double warm = getenv("ARB_WARM") ? atof(getenv("ARB_WARM")) : 2;

    cuInit(0);
    CUdevice cd; CUcontext ctx;
    cuDeviceGet(&cd, 0); cuDevicePrimaryCtxRetain(&ctx, cd); cuCtxSetCurrent(ctx);
    Extents ex(lba, std::min<uint64_t>(num(sys + "/queue/max_hw_sectors_kb") * 1024, 131072));

    // registration: every tenant id once, its memory imported, mapped and pinned for this controller
    unlink(sockp);
    const int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = addr(sockp);
    if (ls < 0 || bind(ls, (sockaddr*) &a, sizeof a) || listen(ls, 16)) die("listen on " + std::string(sockp));
    chmod(sockp, 0666);
    for (size_t got = 0; got < ts.size();) {
        const int s = accept(ls, nullptr, nullptr);
        if (s < 0) die("accept");
        Hello h{};
        int fds[4] = {-1, -1, -1, -1};
        const int nf = recv_fds(s, &h, sizeof h, fds);
        const int vfd = fds[0];  // fds[1]: the tenant's /dev/xmem file, held open on purpose (never closed: the pin)
        Reply rp{0, lba, {}};
        auto refuse = [&](const char* why) {
            fprintf(stderr, "arb_server: refused a tenant: %s\n", why); send(s, &rp, sizeof rp, 0); close(s);
            for (int f : fds) if (f >= 0) close(f);
        };
        if (nf != 2) { refuse("expected two fds"); continue; }
        if (h.tenant >= ts.size() || ts[h.tenant].sock >= 0) { refuse("unknown or duplicate tenant id"); continue; }
        if (!h.bytes || h.bytes % GPU_PAGE || h.bytes > (1ull << 30)) { refuse("bad extent size"); continue; }
        CUmemGenericAllocationHandle mh; CUdeviceptr va;
        if (cuMemImportFromShareableHandle(&mh, (void*) (uintptr_t) vfd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) ||
            cuMemAddressReserve(&va, h.bytes, 0, 0, 0) || cuMemMap(va, h.bytes, 0, mh, 0)) { refuse("import"); continue; }
        CUmemAccessDesc acc{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        if (cuMemSetAccess(va, h.bytes, &acc, 1)) { refuse("access"); continue; }
        std::vector<uint64_t> vb(h.bytes / GPU_PAGE);
        // shortcut: bus addresses as the tenant read them from its pin; tenants are root here. A kernel query of the pins
        // held by xfd (so a tenant cannot name another's memory) once tenants are untrusted.
        if (recv(s, vb.data(), vb.size() * 8, MSG_WAITALL) != ssize_t(vb.size() * 8)) { refuse("bus addresses"); continue; }
        const uint32_t id = ex.add({h.tenant, h.bytes, vb});
        if (id != got) die("extent ids out of step");  // shortcut: one extent per tenant, registered in arrival order
        ex.drive(h.tenant, {ts[h.tenant].lo / lba, (ts[h.tenant].hi - ts[h.tenant].lo) / lba});
        ts[h.tenant].r = map_rings(shm_name(h.tenant), true);
        rp.ok = int32_t(id) + 1;  // the tenant's extent id + 1
        snprintf(rp.shm, sizeof rp.shm, "%s", shm_name(h.tenant).c_str());
        if (send(s, &rp, sizeof rp, 0) != sizeof rp) die("reply");
        ts[h.tenant].sock = s;
        close(vfd);  // the mapping keeps the memory; xfd stays open for the server's lifetime (the pin)
        got++;
    }
    CpuP2P is(bdf, dma, uint16_t(linux_q + 1), nq, qd, nsid, lba, ex);
    cfg.depth = std::min(cfg.depth, nq * qd);
    std::vector<double> w;
    for (const T& t : ts) w.push_back(t.w);
    Wfq q(cfg, w);
    cpu_set_t m; CPU_ZERO(&m); CPU_SET(getenv("ARB_CORE") ? atoi(getenv("ARB_CORE")) : 45, &m);
    pthread_setaffinity_np(pthread_self(), sizeof m, &m);
    for (T& t : ts) { char go = 1; if (send(t.sock, &go, 1, 0) != 1) t.dead = true; }

    const double t0 = now_ns(), m0 = t0 + warm * 1e9, m1 = m0 + secs * 1e9;
    std::vector<double> served0(ts.size()), served1(ts.size());
    bool started = false, ended = false;
    double last_poll = 0;
    Done d[64];
    for (;;) {
        const double now = now_ns();
        if (now - last_poll > 1e6) {  // liveness, every 1 ms
            last_poll = now;
            for (uint32_t i = 0; i < ts.size(); i++) {
                if (ts[i].dead) continue;
                pollfd pf{ts[i].sock, POLLIN, 0};
                char b;
                if (poll(&pf, 1, 0) > 0 && recv(ts[i].sock, &b, 1, MSG_DONTWAIT) <= 0) { ts[i].dead = true; q.drop(i); close(ts[i].sock); }
            }
            if (!started && now >= m0) { started = true; for (uint32_t i = 0; i < ts.size(); i++) served0[i] = q.served(i); }
            if (started && !ended && now >= m1) { ended = true; for (uint32_t i = 0; i < ts.size(); i++) served1[i] = q.served(i); }
            bool any = false;
            for (const T& t : ts) any = any || !t.dead;
            if (!any || now > m1 + 30e9) break;
        }
        for (uint32_t i = 0; i < ts.size(); i++) {
            if (ts[i].dead) continue;
            for (Req r; ts[i].r->req.pop(r);) {
                Cmd c;
                if (ex.command(i, r, c)) q.enqueue(c);
                else { ts[i].rejected++; if (!ts[i].r->cpl.push({r.tag, REJECTED})) ts[i].lost++; }
            }
        }
        for (unsigned n; (n = is.reap(d, 64, now)) > 0;)
            for (unsigned k = 0; k < n; k++) {
                q.done(d[k].c.tenant, d[k].c, d[k].observed_ns);
                T& t = ts[d[k].c.tenant];
                if (!t.dead && !t.r->cpl.push({d[k].c.tag, d[k].status})) t.lost++;  // shortcut: a tenant that overfills its ring loses completions, never stalls the server
            }
        for (Cmd c; q.pick(now, c);)
            if (!is.submit(c, now)) die("issuer full below the arbiter's depth");
    }
    if (!ended) for (uint32_t i = 0; i < ts.size(); i++) served1[i] = q.served(i);
    double sum = 0;
    for (uint32_t i = 0; i < ts.size(); i++) sum += served1[i] - served0[i];
    for (uint32_t i = 0; i < ts.size(); i++)
        printf("tenant,%u,%.2f,%.4f,%.0f,%llu,%llu,%d\n", i, ts[i].w, sum > 0 ? (served1[i] - served0[i]) / sum : 0.0,
               served1[i] - served0[i], ts[i].rejected, ts[i].lost, ts[i].dead);
    printf("server,%.1f,%u\n", secs, is.errors());
    for (const T& t : ts) shm_unlink(shm_name(&t - ts.data()).c_str());
    unlink(sockp);
    return is.errors() ? 3 : 0;
}
