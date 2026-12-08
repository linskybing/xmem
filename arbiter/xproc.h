// Cross-process hand-over between tenant processes and the arbiter server: a unix socket carries a tenant's hello (id,
// extent bytes), its VRAM export fd and the /dev/xmem fd holding its pin of that memory (SCM_RIGHTS); the server moves
// the pin into its own file (XMEM_ADOPT, which also gives the bus addresses) and answers with the name of the tenant's
// shared-memory ring. serve_live() is the server's loop over the tenants' rings.
#pragma once
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "arch.h"
#include "cli.h"
#include "issuer.h"
#include "ring.h"

namespace xmem::arbiter {

constexpr unsigned XRING = 4096;
using XRings = TenantRings<XRING>;

// Hello comes with two fds: the VRAM export (the server maps it, so the memory outlives the tenant) and the tenant's
// /dev/xmem file holding the pin (the server adopts the pin, so it outlives the tenant too).
struct Hello { uint32_t tenant; uint64_t bytes; };
// ok: extent id + 1, or 0 refused; lba: the drive's LBA bytes; lo: the byte in ARB_PART where the tenant's LBA 0 is
struct Reply { int32_t ok; uint32_t lba; char shm[64]; uint64_t lo; };

// Per server (its pid) and tenant, so two servers on one node never share or unlink each other's rings.
inline std::string shm_name(uint32_t t) { return "/xmem-arb-" + std::to_string(getpid()) + "-t" + std::to_string(t); }

// The tenant side and the server map the same object; the server creates it afresh (a stale one, left by a server that
// died with the same pid, or placed there by someone else, is unlinked first: a holder keeps only its old copy), owned
// by the tenant's user.
inline XRings* map_rings(const std::string& name, bool create, uid_t owner = (uid_t) -1)
{
    if (create) shm_unlink(name.c_str());
    const int fd = shm_open(name.c_str(), create ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR, 0600);
    if (fd < 0) throw std::runtime_error("shm_open " + name);
    const bool sized = !create || ((owner == (uid_t) -1 || !fchown(fd, owner, (gid_t) -1)) && !ftruncate(fd, sizeof(XRings)));
    void* p = sized ? mmap(nullptr, sizeof(XRings), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (!sized) throw std::runtime_error("fchown / ftruncate " + name);
    if (p == MAP_FAILED) throw std::runtime_error("mmap " + name);
    return create ? new (p) XRings() : (XRings*) p;
}

inline sockaddr_un addr(const std::string& path)
{
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (path.size() >= sizeof(a.sun_path)) throw std::invalid_argument("socket path too long");
    memcpy(a.sun_path, path.c_str(), path.size());
    return a;
}

constexpr unsigned MAX_FDS = 4;  // fds one message carries

// Data plus up to MAX_FDS fds in one message (SCM_RIGHTS).
inline void send_fds(int sock, const void* data, size_t len, const int* fds, unsigned n)
{
    if (n > MAX_FDS) throw std::invalid_argument("send_fds: too many fds");
    iovec io{const_cast<void*>(data), len};  // sendmsg only reads it
    char ctl[CMSG_SPACE(MAX_FDS * sizeof(int))] = {};
    msghdr m{};
    m.msg_iov = &io, m.msg_iovlen = 1, m.msg_control = ctl, m.msg_controllen = CMSG_SPACE(n * sizeof(int));
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET, c->cmsg_type = SCM_RIGHTS, c->cmsg_len = CMSG_LEN(n * sizeof(int));
    memcpy(CMSG_DATA(c), fds, n * sizeof(int));
    if (sendmsg(sock, &m, MSG_NOSIGNAL) != (ssize_t) len) throw std::runtime_error("sendmsg");
}

// Returns how many fds came (into fds[0 .. MAX_FDS - 1]), or -1.
inline int recv_fds(int sock, void* data, size_t len, int* fds)
{
    iovec io{data, len};
    char ctl[CMSG_SPACE(MAX_FDS * sizeof(int))] = {};
    msghdr m{};
    m.msg_iov = &io, m.msg_iovlen = 1, m.msg_control = ctl, m.msg_controllen = sizeof ctl;
    const ssize_t got = recvmsg(sock, &m, MSG_WAITALL);
    cmsghdr* c = got < 0 ? nullptr : CMSG_FIRSTHDR(&m);
    int n = 0;
    if (c && c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
        n = std::min(int(MAX_FDS), int((c->cmsg_len - CMSG_LEN(0)) / sizeof(int)));
        memcpy(fds, CMSG_DATA(c), n * sizeof(int));
    }
    if (got == (ssize_t) len && n) return n;
    for (int i = 0; i < n; i++) close(fds[i]), fds[i] = -1;  // a short or fd-less message: nothing it brought is kept
    return -1;
}

// Waits up to timeout_ms for the live tenants' sockets with one poll(); a closed one means the tenant died: its ring is
// let go (never read again, its completions discarded), its queued requests dropped, its socket closed; its extent stays
// pinned (commands in flight may still land there). Bytes a tenant sent are read and dropped.
inline void check_tenants(std::vector<XRings*>& rings, const std::vector<int>& socks, Wfq& q, std::vector<pollfd>& pf,
                          int timeout_ms)
{
    pf.resize(socks.size());
    for (uint32_t i = 0; i < pf.size(); i++) pf[i] = {rings[i] ? socks[i] : -1, POLLIN, 0};  // poll skips fd -1
    if (poll(pf.data(), pf.size(), timeout_ms) <= 0) return;
    for (uint32_t i = 0; i < pf.size(); i++) {
        if (!pf[i].revents) continue;
        char b[64];
        const ssize_t n = recv(socks[i], b, sizeof b, MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK))
            rings[i] = nullptr, q.drop(i), close(socks[i]);
    }
}

// The idle path, without a system call while busy (a need-wakeup flag): the server sets every live ring's flag, then
// looks once more for a request it could take, then sleeps in check_tenants() until a byte, a closed socket or
// timeout_ms; a tenant pushes (or reaps from a full completion ring), then calls wake(), which sends one byte only when it
// finds the flag set. The two seq_cst fences make the push or reap either seen by that last look or followed by the byte
// (a byte sent early stays on the socket: poll returns). A request whose completion ring is full is not one it could
// take (nothing is owed while it dozes), so a tenant that stops reaping does not keep it awake.
inline void doze(std::vector<XRings*>& rings, const std::vector<int>& socks, Wfq& q, std::vector<pollfd>& pf, int timeout_ms)
{
    for (XRings* r : rings) if (r) r->sleeping.store(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    bool takeable = false;
    for (XRings* r : rings)
        takeable = takeable || (r && r->req.tail.load(std::memory_order_relaxed) != r->req.head.load(std::memory_order_relaxed) &&
                                r->cpl.tail.load(std::memory_order_relaxed) - r->cpl.head.load(std::memory_order_relaxed) < XRING);
    if (!takeable) check_tenants(rings, socks, q, pf, timeout_ms);
    for (XRings* r : rings) if (r) r->sleeping.store(0, std::memory_order_relaxed);
}
inline void wake(XRings& r, int sock)
{
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (r.sleeping.load(std::memory_order_relaxed) && r.sleeping.exchange(0, std::memory_order_relaxed))
        send(sock, "", 1, MSG_DONTWAIT | MSG_NOSIGNAL);  // a full socket already holds bytes that wake the server
}

// The server's loop: serve() over the tenants' rings (rings[i] null: tenant i is gone) until tick(now) returns false;
// every live_ns check_tenants(). A dead tenant is found within live_ns (at once while the server sleeps); until then at
// most N of its requests run, as its completion ring fills. spin_ns > 0: after that long without work, and with nothing
// queued or in flight, doze() for at most live_ns, which is then also the longest a tenant that never calls wake() waits
// and the longest between two ticks (otherwise every millisecond; a tick follows every sleep, before any serve). Returns
// the busy time: ns in polls that moved anything or took a completion the issuer holds.
template <class Tick>
double serve_live(std::vector<XRings*>& rings, const std::vector<int>& socks, const Extents& ex, Wfq& q, Issuer& is,
                  std::vector<TenantStats>& st, double live_ns, double spin_ns, Tick&& tick)
{
    const auto& clk = arch::FastClock::instance();
    const uint64_t tick_1ms = std::max<uint64_t>(1, clk.ns_to_ticks(1e6));
    const uint64_t tick_live = std::max<uint64_t>(1, clk.ns_to_ticks(live_ns));
    const uint64_t tick_spin = spin_ns > 0 ? clk.ns_to_ticks(spin_ns) : 0;
    std::vector<pollfd> pf;
    uint64_t busy_ticks = 0, last_tick = 0, last_live = 0;
    uint64_t now_t = clk.ticks(), last_work = now_t;
    bool need_tick = true, need_live = true;
    unsigned idle_polls = 0;
    for (;;) {
        if (need_tick || (now_t >= last_tick && now_t - last_tick >= tick_1ms)) {
            need_tick = false;
            last_tick = now_t;
            if (need_live || (now_t >= last_live && now_t - last_live >= tick_live)) {
                need_live = false;
                last_live = now_t;
                check_tenants(rings, socks, q, pf, 0);
            }
            if (!tick(clk.to_ns(now_t))) return clk.ticks_to_ns_delta(busy_ticks);
        }
        const unsigned long long taken = is.taken();
        const unsigned moved = serve(rings, ex, q, is, clk.to_ns(now_t), st);
        uint64_t t = clk.ticks();
        const uint64_t dt = (t >= now_t) ? (t - now_t) : 0;
        if (moved || is.taken() != taken) {
            busy_ticks += dt;
            last_work = t;
            idle_polls = 0;
        } else {
            if (spin_ns > 0 && t >= last_work && (t - last_work) >= tick_spin && !q.inflight()) {
                uint32_t i = 0;
                while (i < rings.size() && !q.queued(i)) i++;
                if (i == rings.size()) {
                    doze(rings, socks, q, pf, int(live_ns / 1e6));
                    t = last_work = clk.ticks();
                    need_tick = true;  // tick at once: the sleep may have found every tenant gone
                    idle_polls = 0;
                }
            } else if (++idle_polls >= 64) {
                arch::cpu_relax();
            }
        }
        now_t = t;
    }
}

}  // namespace xmem::arbiter
