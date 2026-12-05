// Cross-process hand-over between tenant processes and the arbiter server: a unix socket carries a tenant's hello (id,
// extent bytes), its VRAM export fd and the /dev/xmem fd holding its pin of that memory (SCM_RIGHTS); the server moves
// the pin into its own file (XMEM_ADOPT, which also gives the bus addresses) and answers with the name of the tenant's
// shared-memory ring.
#pragma once
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ring.h"

namespace xmem::arbiter {

constexpr unsigned XRING = 4096;
using XRings = TenantRings<XRING>;

// Hello comes with two fds: the VRAM export (the server maps it, so the memory outlives the tenant) and the tenant's
// /dev/xmem file holding the pin (the server adopts the pin, so it outlives the tenant too).
struct Hello { uint32_t tenant; uint64_t bytes; };
struct Reply { int32_t ok; uint32_t lba; char shm[64]; };  // ok: extent id + 1, or 0 refused; lba: the drive's LBA bytes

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

}  // namespace xmem::arbiter
