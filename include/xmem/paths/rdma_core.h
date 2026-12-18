// The parts of path "rdma" that need no NIC: options, declared uses, the connection message, the TCP exchange of it,
// and the round loop over a queue pair (paths/rdma.h supplies posting and polling).
#pragma once

#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/paths/registry.h"

namespace xmem {

// One side of a reliable connection: its queue pair, address on the fabric, and (from the exporter) the region.
struct rdma_endpoint {
    uint32_t qpn = 0, psn = 0;
    uint16_t lid = 0;
    uint8_t mtu = 0;      // enum ibv_mtu of the port
    uint8_t rd_atom = 0;  // RDMA READs this side serves at once (max_qp_rd_atom)
    uint8_t gid[16] = {};
    uint64_t addr = 0, len = 0;  // the exported region (0, 0 from a reader)
    uint32_t rkey = 0;
};

constexpr size_t RDMA_WIRE = 4 + 4 + 4 + 2 + 1 + 1 + 16 + 8 + 8 + 4;  // magic first; integers big-endian

constexpr uint8_t RDMA_MAGIC[4] = {'X', 'M', 'R', '1'};

inline void rdma_encode(const rdma_endpoint& e, uint8_t* out)
{
    size_t at = 0;
    auto put = [&](uint64_t v, int bytes) {
        for (int i = bytes - 1; i >= 0; i--)
            out[at++] = uint8_t(v >> (8 * i));
    };
    std::memcpy(out, RDMA_MAGIC, 4), at = 4;
    put(e.qpn, 4), put(e.psn, 4), put(e.lid, 2), put(e.mtu, 1), put(e.rd_atom, 1);
    std::memcpy(out + at, e.gid, 16), at += 16;
    put(e.addr, 8), put(e.len, 8), put(e.rkey, 4);
}

// Bytes from the network: refused unless they carry the magic and a queue pair.
inline rdma_endpoint rdma_decode(const uint8_t* in)
{
    if (std::memcmp(in, RDMA_MAGIC, 4) != 0)
        throw std::runtime_error("xmem: rdma: the peer did not send an xmem connection message");
    size_t at = 4;
    auto get = [&](int bytes) {
        uint64_t v = 0;
        for (int i = 0; i < bytes; i++)
            v = v << 8 | in[at++];
        return v;
    };
    rdma_endpoint e;
    e.qpn = get(4), e.psn = get(4), e.lid = get(2), e.mtu = get(1), e.rd_atom = get(1);
    std::memcpy(e.gid, in + at, 16), at += 16;
    e.addr = get(8), e.len = get(8), e.rkey = get(4);
    if (!e.qpn || e.qpn >> 24 || e.psn >> 24 || e.mtu < 1 || e.mtu > 5)
        throw std::runtime_error("xmem: rdma: bad queue pair number, PSN or MTU from the peer");
    return e;
}

#ifdef MSG_NOSIGNAL
constexpr int RDMA_SEND_FLAGS = MSG_NOSIGNAL;  // a vanished peer is an error, not a SIGPIPE
#else
constexpr int RDMA_SEND_FLAGS = 0;  // macOS: SO_NOSIGPIPE on the socket instead (tcp_socket)
#endif

inline void send_all(int fd, const void* p, size_t n)
{
    for (size_t done = 0; done < n;) {
        const ssize_t r = ::send(fd, (const char*) p + done, n - done, RDMA_SEND_FLAGS);
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            throw std::runtime_error(std::string("xmem: rdma: send: ") + std::strerror(errno));
        done += r;
    }
}

// false: the peer closed before the first byte
inline bool recv_all(int fd, void* p, size_t n)
{
    for (size_t done = 0; done < n;) {
        const ssize_t r = ::recv(fd, (char*) p + done, n - done, 0);
        if (r < 0 && errno == EINTR)
            continue;
        if (r == 0 && done == 0)
            return false;
        if (r <= 0)
            throw std::runtime_error("xmem: rdma: connection to the peer lost");
        done += r;
    }
    return true;
}

inline rdma_endpoint rdma_exchange(int fd, const rdma_endpoint& mine)
{
    uint8_t out[RDMA_WIRE], in[RDMA_WIRE];
    rdma_encode(mine, out);
    send_all(fd, out, sizeof out);
    if (!recv_all(fd, in, sizeof in))
        throw std::runtime_error("xmem: rdma: the peer closed the connection");
    return rdma_decode(in);
}

// "host:port" or "[v6 address]:port" -> (host, port)
inline std::pair<std::string, std::string> split_host_port(const std::string& s)
{
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 == s.size())
        throw std::invalid_argument("xmem: rdma: \"" + s + "\" is not host:port");
    std::string host = s.substr(0, colon);
    if (host.front() == '[' && host.back() == ']')
        host = host.substr(1, host.size() - 2);
    return {host, s.substr(colon + 1)};
}

// Send and receive time-outs of a socket (0: none): a handshake with a stalled peer fails instead of hanging.
inline void set_timeout(int fd, int seconds)
{
    timeval t{seconds, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof t);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);  // on Linux also bounds connect()
}

inline void no_sigpipe(int fd)
{
#ifdef SO_NOSIGPIPE
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    (void) fd;
}

constexpr int RDMA_HANDSHAKE_S = 10;  // seconds for connect and the exchange of endpoints

// A TCP socket connected to host:port, or listening there (listen = true; port 0: any, *bound gets it).
inline int tcp_socket(const std::string& host_port, bool listen, uint16_t* bound = nullptr)
{
    const auto hp = split_host_port(host_port);
    addrinfo hints{}, *res = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = listen ? AI_PASSIVE : 0;
    if (int e = getaddrinfo(hp.first.c_str(), hp.second.c_str(), &hints, &res))
        throw std::runtime_error("xmem: rdma: " + host_port + ": " + gai_strerror(e));
    int fd = -1;
    for (addrinfo* a = res; a && fd < 0; a = a->ai_next) {
        fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        const int one = 1;
        if (fd >= 0 && listen)
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (fd >= 0 && !listen)
            set_timeout(fd, RDMA_HANDSHAKE_S), no_sigpipe(fd);
        if (fd >= 0 && (listen ? ::bind(fd, a->ai_addr, a->ai_addrlen) || ::listen(fd, 16) : ::connect(fd, a->ai_addr, a->ai_addrlen)))
            ::close(fd), fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0)
        throw std::runtime_error("xmem: rdma: cannot " + std::string(listen ? "listen on " : "connect to ") + host_port);
    if (bound) {
        sockaddr_storage sa{};
        socklen_t len = sizeof sa;
        getsockname(fd, (sockaddr*) &sa, &len);
        *bound = ntohs(sa.ss_family == AF_INET6 ? ((sockaddr_in6*) &sa)->sin6_port : ((sockaddr_in*) &sa)->sin_port);
    }
    return fd;
}

struct rdma_options {
    std::string dev, peer, gpu;  // gpu: PCI address of the destination GPU (dest gpu)
    uint32_t ib_port = 1;
    int gid = -1;                // GID index for RoCE or routed fabrics; -1: InfiniBand LID
    uint64_t page = 0;
    uint32_t slots = 0, batch = 0, depth = 0;
    xmem::dest dest = xmem::dest::gpu;
    int core = -1;               // CPU of the polling thread; -1: any
};

// Keys: dev, peer (the exporter's host:port), dest (gpu | host), gpu (with dest gpu), ib_port (1), gid (-1), page
// (4096), slots (256), batch (slots), depth (64: work requests in flight), core (-1).
inline rdma_options take_rdma(config& c)
{
    rdma_options o;
    o.dev = take_str(c, "dev", "");
    o.peer = take_str(c, "peer", "");
    o.gpu = take_str(c, "gpu", "");
    const std::string dest = take_str(c, "dest", "gpu");
    const uint64_t port = take_u64(c, "ib_port", 1), slots = take_u64(c, "slots", 256), depth = take_u64(c, "depth", 64);
    const uint64_t batch = take_u64(c, "batch", slots);
    o.page = take_u64(c, "page", 4096);
    const bool has_gid = c.count("gid"), has_core = c.count("core");
    const uint64_t gid = take_u64(c, "gid", 0), core = take_u64(c, "core", 0);
    if (gid > 255 || core > 65535)
        throw std::invalid_argument("xmem: rdma: gid <= 255, core <= 65535");
    o.gid = has_gid ? int(gid) : -1;
    o.core = has_core ? int(core) : -1;
    if (o.dev.empty() || o.peer.empty())
        throw std::invalid_argument("xmem: rdma: dev and peer are required");
    if (dest != "gpu" && dest != "host")
        throw std::invalid_argument("xmem: rdma: dest is gpu or host");
    o.dest = dest == "gpu" ? xmem::dest::gpu : xmem::dest::host;
    if (o.dest == xmem::dest::gpu && o.gpu.empty())
        throw std::invalid_argument("xmem: rdma: dest=gpu needs gpu=<PCI address>");
    if (!o.page || !slots || !batch || !depth || !port || port > 255 || depth > 32768)
        throw std::invalid_argument("xmem: rdma: page, slots, batch, depth and ib_port must be > 0 (ib_port <= 255, depth <= 32768)");
    if (o.page > UINT32_MAX)
        throw std::invalid_argument("xmem: rdma: page must fit 32 bits (one work request per page)");
    if (batch > slots || slots > UINT32_MAX || slots > SIZE_MAX / o.page)
        throw std::invalid_argument("xmem: rdma: batch must not exceed slots, slots * page must fit memory");
    split_host_port(o.peer);
    o.ib_port = port, o.slots = slots, o.batch = batch, o.depth = depth;
    return o;
}

// Into GPU memory: the NIC and the GPU's own link, nothing on this host's DIMM; into host memory: the NIC and the DIMM
// of `node` (a write per byte; DIMM write-to-read interference belongs in the `resources` entry of XMEM_PATHS).
// shortcut: links between the two (root ports, switches, sockets) come with topology.h.
inline std::vector<use> rdma_uses(const std::string& nic, xmem::dest d, const std::string& gpu, int node)
{
    if (d == xmem::dest::gpu)
        return {{"nic:" + nic, 1}, {"pcie/down:" + gpu, 1}};
    return {{"nic:" + nic, 1}, {"dimm:" + std::to_string(node), 1}};
}

// One round of n moves with at most depth in flight on one queue pair. post(first, k) posts moves [first, first + k)
// and returns how many it posted; poll(&failed) returns the completions it took and adds the failed ones. After a
// failure nothing more is posted (the queue pair is in error and flushes what it holds); unposted moves count as failed.
// Returns the failed moves.
template <class Post, class Poll> uint64_t rdma_round(size_t n, uint32_t depth, Post&& post, Poll&& poll)
{
    size_t next = 0, inflight = 0;
    uint64_t failed = 0;
    while (next < n || inflight) {
        if (!failed && next < n && inflight < depth) {
            const size_t k = std::min<size_t>(depth - inflight, n - next), posted = post(next, k);
            next += posted, inflight += posted;
            if (posted < k)
                failed += n - next, next = n;
        }
        if (failed && next < n)
            failed += n - next, next = n;
        uint64_t bad = 0;
        const size_t got = poll(&bad);
        if (got > inflight || bad > got)
            throw std::logic_error("xmem: rdma: more completions than work in flight");
        inflight -= got, failed += bad;
    }
    return failed;
}

}  // namespace xmem
