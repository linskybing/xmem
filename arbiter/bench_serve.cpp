// The arbiter's own cost, without a drive or a GPU: serve_live() (arb_server's loop) over K tenant rings with the null
// issuer; one client thread keeps OUTSTANDING requests on every ring (calling wake() as arb_tenant does) and a socket
// per tenant stands for its connection.
//   bench_serve [SECONDS] [OUTSTANDING]     (1, 32); env ARB_LIVENESS_MS, ARB_SPIN_US as arb_server
// prints per K in 1 4 16: serve,K,outstanding,requests_per_s,ns_per_request,p50_ns,p99_ns,p999_ns,cpu_ns_per_request
//   ns_per_request: the arbiter's busy time per request; cpu_ns_per_request: its thread's CPU time per request;
//   latency: push to pop as the client sees it (its clock is read once per sweep over the rings)
// then: idle,16,arbiter_cpu_s_per_s   (every tenant connected, none sending)
// and with ARB_SPIN_US > 0: wake,1,1,p50_ns,p99_ns,p999_ns   (one request pushed while the server sleeps, to its completion)
#include <sys/socket.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "xproc.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

static double thread_cpu_ns()
{
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

struct Result { double rps, ns_per_req, p50, p99, p999, cpu_ns_per_req, cpu_per_s; };

// wakes > 0: instead of the closed loop, that many single requests, each pushed 200 us after the server announced it sleeps
static Result run_once(unsigned k, unsigned out, double secs, double live_ns, double spin_ns, unsigned wakes = 0)
{
    std::vector<std::unique_ptr<XRings>> own;
    std::vector<XRings*> rings;
    std::vector<int> socks, peers;
    Extents ex(4096, 131072);
    for (uint32_t i = 0; i < k; i++) {
        own.emplace_back(new XRings());
        rings.push_back(own.back().get());
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) throw std::runtime_error("socketpair");
        socks.push_back(sv[0]), peers.push_back(sv[1]);
        ex.add({i, 16 * GPU_PAGE, std::vector<uint64_t>(16, (i + 1ull) << 32)});
        ex.drive(i, {i * 1000000ull, 1000000});
    }
    Config cfg;
    cfg.depth = 1 << 16;  // the null issuer: the arbiter's depth never binds
    cfg.classes = {{0x02, 131072, 100, 0.01}};
    Wfq q(cfg, std::vector<double>(k, 1.0));
    NullIssuer nul;
    std::vector<TenantStats> st(k);
    std::atomic<bool> stop{false};
    double busy = 0, cpu = 0;
    std::thread arb([&] {
        const double c0 = thread_cpu_ns();
        busy = serve_live(rings, socks, ex, q, nul, st, live_ns, spin_ns, [&](double) { return !stop.load(std::memory_order_relaxed); });
        cpu = thread_cpu_ns() - c0;
    });

    std::vector<std::vector<double>> sent(k, std::vector<double>(XRING));
    std::vector<uint64_t> tag(k), got(k);
    std::vector<float> lat;
    lat.reserve(wakes ? wakes : size_t(secs * 3e7));
    unsigned long long done = 0;
    const double t0 = cli::now_ns(), m0 = t0 + 0.2e9, m1 = m0 + secs * 1e9;
    for (unsigned j = 0; j < wakes; j++) {
        XRings& r = *rings[0];
        while (!r.sleeping.load(std::memory_order_relaxed)) {}
        for (const double t = cli::now_ns(); cli::now_ns() < t + 200e3;) {}
        const double t = cli::now_ns();
        r.req.push(Req{j, j % 1000, 0, 0, 4096, 0x02});
        wake(r, peers[0]);
        for (Cpl c; !r.cpl.pop(c);) {}
        lat.push_back(float(cli::now_ns() - t));
    }
    for (double now = t0; !wakes && now < m1; now = cli::now_ns())
        for (uint32_t i = 0; i < k; i++) {
            XRings& r = *rings[i];
            for (Cpl c; r.cpl.pop(c); got[i]++) {
                if (c.status) throw std::runtime_error("a completion with an error");
                if (now >= m0) lat.push_back(float(now - sent[i][c.tag % XRING])), done++;
            }
            const uint64_t tag0 = tag[i];
            for (; tag[i] - got[i] < out; tag[i]++) {
                sent[i][tag[i] % XRING] = now;
                if (!r.req.push(Req{tag[i], tag[i] % 1000, tag[i] % 16 * 4096, i, 4096, 0x02})) break;
            }
            if (tag[i] != tag0) wake(r, peers[i]);
        }
    stop = true;
    arb.join();
    for (int s : peers) close(s);
    for (uint32_t i = 0; i < k; i++) if (rings[i]) close(socks[i]);
    unsigned long long served = 0;
    for (const TenantStats& s : st) {
        if (s.rejected || s.lost) throw std::runtime_error("rejected or lost completions");
        served += s.completed;
    }
    Result res{done / secs, served ? busy / served : 0, 0, 0, 0, served ? cpu / served : 0, cpu / (cli::now_ns() - t0)};
    const auto pct = [&](double p) {
        auto it = lat.begin() + std::min<size_t>(lat.size() - 1, size_t(p * lat.size()));
        std::nth_element(lat.begin(), it, lat.end());
        return double(*it);
    };
    if (!lat.empty()) res.p50 = pct(0.5), res.p99 = pct(0.99), res.p999 = pct(0.999);
    return res;
}

static int run(int argc, char** argv)
{
    const double secs = argc > 1 ? xmem::f64_in(argv[1], "SECONDS", 0.1) : 1;
    const unsigned out = argc > 2 ? xmem::u64_in(argv[2], "OUTSTANDING", 1, XRING - 1) : 32;
    const double live_ns = xmem::env_u64("ARB_LIVENESS_MS", 100, 1, 3600000) * 1e6, spin_ns = xmem::env_f64("ARB_SPIN_US", 0, 0) * 1e3;
    puts("mode,tenants,outstanding,requests_per_s,ns_per_request,p50_ns,p99_ns,p999_ns,cpu_ns_per_request");
    for (unsigned k : {1u, 4u, 16u}) {
        const Result r = run_once(k, out, secs, live_ns, spin_ns);
        printf("serve,%u,%u,%.0f,%.1f,%.0f,%.0f,%.0f,%.1f\n", k, out, r.rps, r.ns_per_req, r.p50, r.p99, r.p999, r.cpu_ns_per_req);
    }
    printf("idle,16,%.3f\n", run_once(16, 0, 0.5, live_ns, spin_ns).cpu_per_s);
    if (spin_ns > 0) {
        const Result r = run_once(1, 1, 0, live_ns, spin_ns, 2000);
        printf("wake,1,1,%.0f,%.0f,%.0f\n", r.p50, r.p99, r.p999);
    }
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("bench_serve", run, argc, argv); }
