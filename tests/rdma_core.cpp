// Path "rdma" without a NIC (xmem/paths/rdma_core.h): options, declared uses, the connection message and its TCP
// exchange over loopback, and the round loop against a scripted queue pair.
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <deque>
#include <thread>

#include "check.h"
#include "xmem/paths/rdma_core.h"

template <class E, class F> static bool throws(F&& f)
{
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

// A queue pair that completes work requests in the order posted, a few per poll, failing the ones listed.
struct scripted_qp {
    explicit scripted_qp(uint32_t d) : depth(d) {}
    uint32_t depth;
    size_t per_poll = 3, accept = SIZE_MAX;  // accept: posts beyond this many fail
    std::vector<size_t> fail;                // move indices whose completion fails
    std::deque<size_t> queue;
    std::vector<size_t> posted;
    size_t most = 0;
    bool error = false;  // after a failed completion the queue pair flushes the rest with errors

    size_t post(size_t first, size_t k)
    {
        size_t n = std::min(k, accept > posted.size() ? accept - posted.size() : 0);
        for (size_t i = 0; i < n; i++)
            queue.push_back(first + i), posted.push_back(first + i);
        most = std::max(most, queue.size());
        return n;
    }
    size_t poll(uint64_t* bad)
    {
        size_t got = 0;
        while (got < per_poll && !queue.empty()) {
            const size_t i = queue.front();
            queue.pop_front(), got++;
            error = error || std::find(fail.begin(), fail.end(), i) != fail.end();
            *bad += error;
        }
        return got;
    }
};

static uint64_t run(scripted_qp& q, size_t n)
{
    return xmem::rdma_round(n, q.depth, [&](size_t f, size_t k) { return q.post(f, k); }, [&](uint64_t* b) { return q.poll(b); });
}

static int run()
{
    // the round loop: every move posted once, in order, never more than depth in flight
    scripted_qp ok{8};
    CK(run(ok, 100) == 0 && ok.posted.size() == 100 && ok.most <= 8);
    for (size_t i = 0; i < 100; i++)
        CK(ok.posted[i] == i);
    scripted_qp empty{8};
    CK(run(empty, 0) == 0 && empty.posted.empty());
    // a failed completion: nothing is posted after it is seen; what was in flight and the rest count as failed
    scripted_qp f{8};
    f.fail = {20};
    const uint64_t failed = run(f, 100);
    CK(failed == 100 - 20 && f.posted.size() < 100);
    // a refused post: the moves not posted count as failed
    scripted_qp p{8};
    p.accept = 30;
    CK(run(p, 100) == 70 && p.posted.size() == 30);
    // a queue pair reporting more completions than requests in flight is a bug, not a result
    CK(throws<std::logic_error>([] {
        xmem::rdma_round(4, 4, [](size_t, size_t k) { return k; }, [](uint64_t*) { return size_t(5); });
    }));

    // the connection message: round trip, and refusal of anything else
    xmem::rdma_endpoint e;
    e.qpn = 0x1234, e.psn = 0xabcdef, e.lid = 7, e.mtu = 5, e.rd_atom = 16, e.addr = 0x7f0000001000, e.len = 1ull << 34, e.rkey = 0xdeadbeef;
    for (int i = 0; i < 16; i++)
        e.gid[i] = uint8_t(i * 17);
    uint8_t wire[xmem::RDMA_WIRE];
    xmem::rdma_encode(e, wire);
    const xmem::rdma_endpoint d = xmem::rdma_decode(wire);
    CK(d.qpn == e.qpn && d.psn == e.psn && d.lid == e.lid && d.mtu == e.mtu && d.rd_atom == e.rd_atom &&
           !memcmp(d.gid, e.gid, 16) && d.addr == e.addr && d.len == e.len && d.rkey == e.rkey);
    wire[0] = 'Y';
    CK(throws<std::runtime_error>([&] { xmem::rdma_decode(wire); }));
    xmem::rdma_encode(e, wire);
    wire[4] = 1;  // queue pair numbers have 24 bits
    CK(throws<std::runtime_error>([&] { xmem::rdma_decode(wire); }));

    xmem::rdma_encode(e, wire);
    wire[14] = 9;  // MTU enum values are 1-5
    CK(throws<std::runtime_error>([&] { xmem::rdma_decode(wire); }));

    // a peer that sends half a message and closes, or vanishes: an error, never a hang or a SIGPIPE
    {
        uint16_t port2 = 0;
        const int l2 = xmem::tcp_socket("127.0.0.1:0", true, &port2);
        std::thread half([&] {
            const int fd = accept(l2, nullptr, nullptr);
            xmem::send_all(fd, wire, 10);
            close(fd);
        });
        const int c2 = xmem::tcp_socket("127.0.0.1:" + std::to_string(port2), false);
        half.join();
        CK(throws<std::runtime_error>([&] { xmem::rdma_exchange(c2, e); }));
        CK(throws<std::runtime_error>([&] {
            for (int i = 0; i < 1000; i++)  // the peer is gone: send fails (EPIPE) instead of killing the process
                xmem::send_all(c2, wire, sizeof wire);
        }));
        close(c2), close(l2);
    }

    // the exchange over loopback TCP, as reader and exporter do it
    uint16_t port = 0;
    const int lfd = xmem::tcp_socket("127.0.0.1:0", true, &port);
    xmem::rdma_endpoint server = e, got_by_server;
    server.qpn = 99;
    std::thread t([&] {
        const int fd = accept(lfd, nullptr, nullptr);
        got_by_server = xmem::rdma_exchange(fd, server);
        close(fd);
    });
    xmem::rdma_endpoint client;
    client.qpn = 42, client.mtu = 5;
    const int cfd = xmem::tcp_socket("127.0.0.1:" + std::to_string(port), false);
    const xmem::rdma_endpoint got_by_client = xmem::rdma_exchange(cfd, client);
    t.join();
    close(cfd), close(lfd);
    CK(got_by_client.qpn == 99 && got_by_client.len == e.len && got_by_server.qpn == 42 && got_by_server.len == 0);
    CK(xmem::split_host_port("[::1]:7471") == std::make_pair(std::string("::1"), std::string("7471")));
    for (const char* bad : {"host", ":1", "host:"})
        CK(throws<std::invalid_argument>([&] { xmem::split_host_port(bad); }));

    // options
    xmem::config c{{"dev", "mlx5_0"}, {"peer", "10.0.0.4:7471"}, {"gpu", "0000:86:00.0"}, {"slots", "512"}, {"gid", "3"}};
    const xmem::rdma_options o = xmem::take_rdma(c);
    CK(c.empty() && o.batch == 512 && o.depth == 64 && o.page == 4096 && o.gid == 3 && o.core == -1 && o.dest == xmem::dest::gpu);
    auto bad = [](xmem::config cfg) { return throws<std::invalid_argument>([&] { xmem::take_rdma(cfg); }); };
    CK(bad({{"peer", "h:1"}, {"gpu", "x"}}));                                          // no dev
    CK(bad({{"dev", "d"}, {"peer", "h:1"}}));                                          // dest gpu without gpu
    CK(bad({{"dev", "d"}, {"peer", "h:1"}, {"dest", "disk"}}));
    CK(bad({{"dev", "d"}, {"peer", "h:1"}, {"dest", "host"}, {"slots", "8"}, {"batch", "9"}}));
    CK(bad({{"dev", "d"}, {"peer", "h:1"}, {"dest", "host"}, {"gid", "256"}}));
    CK(bad({{"dev", "d"}, {"peer", "nocolon"}, {"dest", "host"}}));
    xmem::config h{{"dev", "d"}, {"peer", "h:1"}, {"dest", "host"}};
    CK(xmem::take_rdma(h).gid == -1);

    // declared uses: into GPU memory no DIMM of this host; into host memory the DIMM of the node
    const auto g = xmem::rdma_uses("0000:d8:00.0", xmem::dest::gpu, "0000:86:00.0", 1);
    CK(g.size() == 2 && g[0].resource == "nic:0000:d8:00.0" && g[1].resource == "pcie/down:0000:86:00.0");
    const auto hm = xmem::rdma_uses("0000:d8:00.0", xmem::dest::host, "", 1);
    CK(hm.size() == 2 && hm[1].resource == "dimm:1");
    std::puts("rdma_core ok");
    return 0;
}

int main()
{
    try {
        return run();
    } catch (const std::exception& e) {
        fprintf(stderr, "rdma_core: %s\n", e.what());
        return 1;
    }
}
