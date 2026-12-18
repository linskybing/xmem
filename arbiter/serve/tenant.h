// A tenant's side of the hand-over to arb_server (xproc.h): a VMM extent of VRAM exported as an fd, pinned through
// the tenant's own node for the drive's controller, both fds sent with the hello, the reply's ring mapped, the start
// byte awaited. Needs the GPU's context current.
#pragma once
#include <cuda.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/clock.h"
#include "sched/extent.h"
#include "xmem/nvme/host.h"
#include "serve/xproc.h"

namespace xmem::arbiter {

struct Tenant {
    CUdeviceptr va = 0;  // the extent: VRAM the server reads into
    uint32_t extent = 0;  // its id at the server
    Reply rp{};           // lba: the drive's LBA bytes; lo: where the tenant's LBA 0 is in the partition
    XRings* r = nullptr;
    int sock = -1;        // closing it tells the server this tenant is gone
    double pin_ns = 0, hello_ns = 0;  // opening the node and XMEM_PIN; hello sent to reply received
    xmem::vram_block own;  // the extent, when join allocated it (one extent may serve several joins, one per drive)
};

// Tenant id with extent v pinned through node for controller pci, at socket sockp.
inline Tenant join(uint32_t id, const xmem::vram_block& v, const std::string& sockp, uint32_t pci, const std::string& node)
{
    Tenant t;
    t.va = v.ptr;
    const uint64_t bytes = v.len;
    const xmem::unique_fd vfd_owner = v.export_fd();
    const int vfd = vfd_owner.get();
    const double p0 = cli::now_ns();
    const int xfd = open(node.c_str(), O_RDWR);
    std::vector<uint64_t> vb(bytes / GPU_PAGE);  // the pin's addresses; the server reads its own copy from the kernel
    xmem_pin p{vfd, 0, bytes, (uint64_t) vb.data(), pci, 0, (uint64_t) t.va};
    if (xfd < 0 || ioctl(xfd, XMEM_PIN, &p)) throw std::runtime_error("pin through " + node + ": " + strerror(errno));
    t.pin_ns = cli::now_ns() - p0;

    t.sock = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = addr(sockp);
    constexpr int CONNECT_TRIES = 600, CONNECT_WAIT_US = 100000;  // a server that starts within a minute
    for (int i = 0; connect(t.sock, (sockaddr*) &a, sizeof a); i++) {
        if (i > CONNECT_TRIES) throw std::runtime_error("connect to " + sockp + ": " + strerror(errno));
        usleep(CONNECT_WAIT_US);
    }
    Hello hl{id, bytes};
    const int fds[2] = {vfd, xfd};
    const double h0 = cli::now_ns();
    send_fds(t.sock, &hl, sizeof hl, fds, 2);
    if (recv(t.sock, &t.rp, sizeof t.rp, MSG_WAITALL) != sizeof t.rp || t.rp.ok <= 0 || !t.rp.lba) throw std::runtime_error("refused by the server");
    t.hello_ns = cli::now_ns() - h0;
    t.rp.shm[sizeof t.rp.shm - 1] = 0;
    t.extent = t.rp.ok - 1;
    t.r = map_rings(t.rp.shm, false);
    char go;
    if (recv(t.sock, &go, 1, MSG_WAITALL) != 1) throw std::runtime_error("no start");
    return t;
}

// Tenant id with an extent of its own of at least min_bytes.
inline Tenant join(uint32_t id, uint64_t min_bytes, const std::string& sockp, uint32_t pci, const std::string& node)
{
    xmem::vram_block v = xmem::alloc_p2p_vram(min_bytes);
    Tenant t = join(id, v, sockp, pci, node);
    t.own = std::move(v);
    return t;
}

}  // namespace xmem::arbiter
