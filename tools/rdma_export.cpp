// Exports one region of this host's memory to path "rdma" readers: registers BYTES of zeroed host memory for remote
// read and write on DEV's port, listens on HOST:PORT, and serves each TCP client with its own queue pair until the
// client closes. No authentication: listen only on an address of a trusted fabric. Bind the memory with numactl.
//   rdma_export DEV IB_PORT GID HOST:PORT BYTES        (GID: index for RoCE or routed fabrics, -1 for InfiniBand)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "xmem/paths/rdma_verbs.h"

int main(int argc, char** argv)
{
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s DEV IB_PORT GID HOST:PORT BYTES\n", argv[0]);
        return 2;
    }
    try {
        xmem::config c{{"ib_port", argv[2]}, {"bytes", argv[5]}};
        const uint64_t port = xmem::take_u64(c, "ib_port", 1), bytes = xmem::take_u64(c, "bytes", 0);
        char* end = nullptr;
        const long gid = std::strtol(argv[3], &end, 10);
        if (!port || port > 255 || !bytes || bytes > SIZE_MAX - 4095 || !*argv[3] || *end || gid < -1 || gid > 255)
            throw std::invalid_argument("IB_PORT 1-255, GID -1-255, BYTES > 0");
        xmem::rdma_device dev(argv[1], uint32_t(port), int(gid));
        auto* mem = (uint8_t*) aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
        if (!mem)
            throw std::runtime_error("allocate the region");
        std::fill(mem, mem + bytes, 0);
        ibv_mr* mr = dev.reg(mem, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
        const int lfd = xmem::tcp_socket(argv[4], true);
        std::printf("rdma_export: %llu bytes on %s port %llu, listening on %s\n", (unsigned long long) bytes, argv[1],
                    (unsigned long long) port, argv[4]);
        std::fflush(stdout);
        for (;;) {
            const int fd = accept(lfd, nullptr, nullptr);
            if (fd < 0) {
                if (errno != EINTR)
                    usleep(100000);  // e.g. out of file descriptors: do not spin
                continue;
            }
            const int one = 1;  // a reader host that dies without closing is dropped, its queue pair with it
            setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
            xmem::set_timeout(fd, xmem::RDMA_HANDSHAKE_S), xmem::no_sigpipe(fd);
            std::thread([&dev, mr, fd] {
                try {
                    xmem::rdma_qp qp(dev, 1);  // the reader posts; we only serve
                    xmem::rdma_endpoint me = qp.local();
                    me.addr = uint64_t(uintptr_t(mr->addr)), me.len = mr->length, me.rkey = mr->rkey;
                    qp.connect(xmem::rdma_exchange(fd, me), true);
                    xmem::set_timeout(fd, 0);  // then wait for the reader's close, however long
                    char byte;
                    while (xmem::recv_all(fd, &byte, 1)) {}  // until the reader closes
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "rdma_export: client: %s\n", e.what());
                }
                ::close(fd);
            }).detach();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rdma_export: %s\n", e.what());
        return 1;
    }
}
