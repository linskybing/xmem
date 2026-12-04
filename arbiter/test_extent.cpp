// Tests of the tenant rings, the extent checks and the arbiter <-> issuer loop (ring.h, extent.h, issuer.h), with a fake
// issuer. No GPU, no drive.   c++ -std=c++17 -O2 -Wall arbiter/test_extent.cpp -o /tmp/test_extent && /tmp/test_extent
#include <cstdio>
#include <deque>
#include <memory>
#include "config.h"
#include "extent.h"
#include "issuer.h"

using namespace xmem::arbiter;
static int fails = 0;
static void check(bool ok, const char* what) { printf("  %s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; }

struct FakeIssuer : Issuer {  // completes every command on the next reap
    std::deque<Cmd> q;
    bool submit(const Cmd& c, double) override { q.push_back(c); return true; }
    unsigned reap(Done* out, unsigned max, double) override
    {
        unsigned n = 0;
        for (; n < max && !q.empty(); n++) { out[n] = Done{q.front(), 1000, 0}; q.pop_front(); }
        return n;
    }
    unsigned errors() const override { return 0; }
};

int main()
{
    puts("rings");
    auto ring = std::make_unique<Ring<Req, 4>>();
    Req r{};
    unsigned pushed = 0;
    while (ring->push(r)) pushed++;
    check(pushed == 4, "a ring of 4 takes 4 and refuses the 5th");
    unsigned popped = 0;
    while (ring->pop(r)) popped++;
    check(popped == 4 && !ring->pop(r), "and gives back 4, then none");

    puts("extents");
    Extents ex(4096, 65536);
    const uint32_t a = ex.add({0, 2 * GPU_PAGE, {0x100000000ull, 0x200000000ull}});  // tenant 0: two GPU pages, apart
    const uint32_t b = ex.add({1, GPU_PAGE, {0x300000000ull}});                       // tenant 1
    ex.drive(0, {1000, 100});
    ex.drive(1, {5000, 100});
    Cmd c;
    check(ex.command(0, {7, 3, 4096, a, 16384, 0x02}, c) && c.lba == 1003 && c.tag == 7, "a valid read becomes a command (LBA offset by the tenant's extent)");
    uint64_t p[16];
    const unsigned n = ex.pieces(c, p, 16);
    check(n == 4 && p[0] == 0x100000000ull + 4096 && p[3] == 0x100000000ull + 16384, "its 4 KiB pieces are bus addresses in the extent");
    check(ex.command(0, {8, 0, GPU_PAGE - 8192, a, 16384, 0x02}, c) && ex.pieces(c, p, 16) == 4 && p[1] == 0x100000000ull + GPU_PAGE - 4096 &&
          p[2] == 0x200000000ull, "a command crossing a GPU page boundary follows the extent's second page");
    check(!ex.command(1, {9, 0, 0, a, 4096, 0x02}, c), "a tenant cannot use another tenant's extent");
    check(!ex.command(0, {9, 0, 2 * GPU_PAGE - 4096, a, 8192, 0x02}, c), "a range past the end of the extent is rejected");
    check(!ex.command(0, {9, 0, 100, a, 4096, 0x02}, c), "a misaligned offset is rejected");
    check(!ex.command(0, {9, 99, 0, a, 8192, 0x02}, c), "an LBA range past the tenant's drive extent is rejected");
    check(!ex.command(0, {9, 0, 0, a, 131072, 0x02}, c), "a command over the largest transfer is rejected");
    check(!ex.command(0, {9, 0, 0, 7, 4096, 0x02}, c), "an unknown extent is rejected");
    check(!ex.command(1, {9, 0, 0, b, 4096, 0x00}, c), "an unknown opcode is rejected");

    puts("arbiter <-> issuer loop");
    std::istringstream in("depth 8\nclass read 65536 80000 0.06\ncalibrate 1\n");
    Config cf = parse_config(in);
    Wfq q(cf, {1, 1});
    FakeIssuer is;
    for (int i = 0; i < 20; i++) { Cmd x; ex.command(i % 2, {uint64_t(i), 0, 0, i % 2 ? b : a, 4096, 0x02}, x); q.enqueue(x); }
    unsigned done = 0;
    for (int round = 0; round < 10; round++)
        step(q, is, round * 1e5, [&](const Done&) { done++; });
    check(done == 20 && q.inflight() == 0, "every command is sent and completed, the arbiter's in-flight count returns to 0");
    printf("%s (%d failed)\n", fails ? "FAILED" : "ok", fails);
    return fails != 0;
}
