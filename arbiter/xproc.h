// Cross-process hand-over between tenant processes and the arbiter server: a unix socket carries a tenant's hello (id,
// extent bytes) and its VRAM export fd (SCM_RIGHTS); the server answers with the name of the tenant's shared-memory ring.
#pragma once
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ring.h"

namespace xmem::arbiter {

constexpr unsigned XRING = 4096;
using XRings = TenantRings<XRING>;

struct Hello { uint32_t tenant; uint64_t bytes; };
struct Reply { int32_t ok; uint32_t lba; char shm[64]; };  // ok: extent id + 1, or 0 refused; lba: the drive's LBA bytes

inline std::string shm_name(uint32_t t) { return "/xmem-arb-t" + std::to_string(t); }

// The tenant side and the server map the same object; the server creates it.
inline XRings* map_rings(const std::string& name, bool create)
{
    const int fd = shm_open(name.c_str(), create ? (O_CREAT | O_RDWR | O_TRUNC) : O_RDWR, 0600);
    if (fd < 0) throw std::runtime_error("shm_open " + name);
    if (create && ftruncate(fd, sizeof(XRings))) throw std::runtime_error("ftruncate " + name);
    void* p = mmap(nullptr, sizeof(XRings), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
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

inline void send_fd(int sock, const void* data, size_t len, int fd)
{
    iovec io{(void*) data, len};
    char ctl[CMSG_SPACE(sizeof(int))] = {};
    msghdr m{};
    m.msg_iov = &io, m.msg_iovlen = 1, m.msg_control = ctl, m.msg_controllen = sizeof ctl;
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET, c->cmsg_type = SCM_RIGHTS, c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof(int));
    if (sendmsg(sock, &m, 0) != (ssize_t) len) throw std::runtime_error("sendmsg");
}

inline int recv_fd(int sock, void* data, size_t len)
{
    iovec io{data, len};
    char ctl[CMSG_SPACE(sizeof(int))] = {};
    msghdr m{};
    m.msg_iov = &io, m.msg_iovlen = 1, m.msg_control = ctl, m.msg_controllen = sizeof ctl;
    if (recvmsg(sock, &m, MSG_WAITALL) != (ssize_t) len) return -1;
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    if (!c || c->cmsg_type != SCM_RIGHTS) return -1;
    int fd;
    memcpy(&fd, CMSG_DATA(c), sizeof(int));
    return fd;
}

}  // namespace xmem::arbiter
