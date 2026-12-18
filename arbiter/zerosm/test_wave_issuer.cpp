// WaveIssuer (wave_issuer.h) with WaveDone on a scripted device, one thread, no GPU: the test plays the deciding kernel
// (requests, k, then s) and the consumer (used[w]) and completes commands by hand.
//   T1 one wave: issued once, flushed before done, err 0          T2 queues full mid-wave: the rest goes later
//   T3 a request outside its extent, or a write: never issued, the wave fails  T4 a refused header: published at once
//   T5 a deadline: the wave fails, its slot is held until the late completion, the command is reported once
//   T6 completions of later waves first: done in wave order
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "zerosm/wave_issuer.h"

using namespace xmem::arbiter;

namespace {

constexpr uint32_t PAGE = 4096, W = 2, B = 4;

int fails = 0;
void expect(bool ok, const std::string& what)
{
    if (!ok) std::printf("FAIL %s\n", what.c_str()), fails++;
}

// One queue of `ids` command ids; complete() posts a completion that take_each() hands over later.
struct Dev {
    explicit Dev(unsigned ids, const WaveSlot* slots) : sent(ids, -1), slots_(slots) {}
    bool submit(const Cmd&, double now, CmdId& at)
    {
        for (unsigned i = 0; i < sent.size(); i++)
            if (sent[i] < 0) return sent[i] = now, at = {0, i}, submits++, true;
        return false;
    }
    void kick() { kicks++; }
    template <class F> unsigned take_each(unsigned max, double, F&& f)
    {
        unsigned n = 0;
        for (; n < max && !posted.empty(); n++) {
            const unsigned cid = posted.front();
            posted.erase(posted.begin());
            f(CmdId{0, cid}, Done{});
            sent[cid] = -1;
        }
        return n;
    }
    template <class F> void overdue(double before, F&& f) const
    {
        for (unsigned i = 0; i < sent.size(); i++)
            if (sent[i] >= 0 && sent[i] < before) f(CmdId{0, i});
    }
    unsigned flushed(unsigned n)
    {
        if (n) flushes++, done_at_flush = slots_[last_s % W].host.done.load();
        return n;
    }
    std::vector<double> sent;  // per id: submitted at, -1 free
    std::vector<unsigned> posted;
    const WaveSlot* slots_;
    uint64_t last_s = 0, done_at_flush = 0;
    unsigned submits = 0, kicks = 0, flushes = 0;
};

struct Rig {
    explicit Rig(unsigned ids)
        : slot(W), req(size_t{W} * B), ex(PAGE, MAX_TRANSFER, Memory::host), dev(ids, slot.data()),
          wd(slot.data(), W, B, 1, ids), wi(wd, req.data(), B, W, ex, 0, dev, 1000)
    {
        ex.add(Extent{0, size_t{W} * B * PAGE, std::vector<uint64_t>(size_t{W} * B, 0)});
        ex.drive(0, DriveExtent{0, 1u << 20});
    }
    // The deciding kernel's wave s: k requests (bad_at: one outside its extent; write_at: one write), then k, then s.
    void wave(uint64_t s, uint32_t k, uint32_t bad_at = ~0u, uint32_t write_at = ~0u)
    {
        for (uint32_t j = 0; j < k && j < B; j++)
            req[(s % W) * B + j] = Req{j, s * 100 + j, ((s % W) * B + j) * PAGE, 0, j == bad_at ? 1000u : PAGE, uint8_t(j == write_at ? 1 : 2)};
        slot[s % W].gpu.k = k;
        slot[s % W].gpu.s.store(s);
        dev.last_s = s;
    }
    void consumed(uint64_t s) { slot[s % W].gpu.used.store(s); }
    uint64_t done(uint64_t s) const { return slot[s % W].host.done.load(); }
    uint32_t err(uint64_t s) const { return slot[s % W].host.err.load(); }
    void complete_all() { for (unsigned i = 0; i < dev.sent.size(); i++) if (dev.sent[i] >= 0) dev.posted.push_back(i); }

    std::vector<WaveSlot> slot;
    std::vector<Req> req;
    Extents ex;
    Dev dev;
    WaveDone wd;
    WaveIssuer<Dev> wi;
};

void t1()
{
    Rig r(8);
    r.wave(1, 3);
    r.wi.poll(0);
    expect(r.dev.submits == 3 && r.dev.kicks == 1 && r.done(1) == 0, "T1 three commands, one doorbell, not done");
    r.complete_all();
    r.wi.poll(1);
    expect(r.done(1) == 1 && r.err(1) == 0, "T1 done after its completions");
    expect(r.dev.flushes == 1 && r.dev.done_at_flush == 0, "T1 the flush ran before done was written");
}

void t2()
{
    Rig r(2);
    r.wave(1, 4);
    for (int i = 0; i < 6 && r.done(1) != 1; i++) {
        r.wi.poll(i);
        r.complete_all();
    }
    expect(r.dev.submits == 4 && r.done(1) == 1 && r.err(1) == 0, "T2 a wave larger than the free ids completes");
}

void t3()
{
    Rig r(8);
    r.wave(1, 3, 1);
    r.wi.poll(0);
    expect(r.dev.submits == 2 && r.wi.refused() == 1 && r.done(1) == 0, "T3 the bad request is not issued");
    r.complete_all();
    r.wi.poll(1);
    expect(r.done(1) == 1 && r.err(1) == 1, "T3 the wave fails with err 1");
    Rig w(8);
    w.wave(1, 3, ~0u, 2);
    w.wi.poll(0);
    w.complete_all();
    w.wi.poll(1);
    expect(w.dev.submits == 2 && w.wi.refused() == 1 && w.done(1) == 1 && w.err(1) == 1, "T3 a write is refused, the wave fails");
}

void t4()
{
    Rig r(8);
    r.wave(1, B + 2);
    r.wi.poll(0);
    expect(r.dev.submits == 0 && r.done(1) == 1 && r.err(1) == B + 2, "T4 refused header: done at once, err k");
}

void t5()
{
    Rig r(8);
    r.wave(1, 1);
    r.wi.poll(0);
    r.wi.poll(2000);  // past the 1,000 ns deadline
    expect(r.wi.timeouts() == 1 && r.done(1) == 1 && r.err(1) == 1, "T5 the timed-out wave is published failed");
    r.consumed(1);
    r.wave(2, 0);
    r.wi.poll(2500);
    r.consumed(2);
    r.wave(3, 1);  // slot 1 again: held by wave 1's command
    r.wi.poll(5000);
    expect(r.wi.timeouts() == 1, "T5 a timed-out command is reported once");
    expect(r.dev.submits == 1 && r.wd.opened() == 2, "T5 wave 3 waits for the late completion");
    r.complete_all();
    r.wi.poll(6000);  // takes the late completion; the hold ends after its flush
    r.wi.poll(6001);  // opens and issues wave 3
    expect(r.wd.late() == 1 && r.dev.submits == 2 && r.wd.opened() == 3 && r.done(1) == 1, "T5 wave 3 opens after it");
    r.complete_all();
    r.wi.poll(6002);
    expect(r.done(3) == 3 && r.err(3) == 0, "T5 wave 3 completes clean");
}

void t6()
{
    Rig r(8);
    r.wave(1, 1);
    r.wave(2, 1);
    r.wi.poll(0);
    r.dev.posted.push_back(1);  // wave 2's command first
    r.wi.poll(1);
    expect(r.done(1) == 0 && r.done(2) == 0, "T6 wave 2 complete but not published before wave 1");
    r.dev.posted.push_back(0);
    r.wi.poll(2);
    expect(r.done(1) == 1 && r.done(2) == 2, "T6 both published in order");
}

}  // namespace

int main()
{
    try {
        t1(), t2(), t3(), t4(), t5(), t6();
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_wave_issuer: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
