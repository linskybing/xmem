// Software model of the per-wave done word (wave_done.h); no GPU, no drive. Threads play the deciding kernel's
// launches (in bursts, each drained before the next), the host's intake, a drive that completes commands in any order
// across queues and waves, R reapers (one per queue, as the protocol allows; asleep while their queues are empty) and
// one consumer per slot. Payload writes are posted: visible after a flush that began after their completion was taken,
// or by chance later. Some commands fail, some time out and complete late (their DMA lands then), some queues are
// reset, some headers are refused. A broken invariant prints "FAIL <id>: ..." and fails the run: I1 data visible
// before done, I2 done only after the host took all of the wave's completions (and err exact), I3 no slot reused before
// used[w] or a timed-out command's end, I4 every completion taken as the wave and kind of its command (a late one
// counts for no wave), I5 waves opened and done words written in wave order from 1, L progress, X an exception from
// the wave layer. M1: cq_mark_at. R1-R5 and k == 0: the relay arm (WaveIssuer with CqRelay) on a scripted drive and
// stream. tools/wave_mutants.sh checks that each rule, broken, fails here.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xmem/nvme/queue_pair.h"
#include "zerosm/wave_done.h"
#include "zerosm/wave_issuer.h"
#include "zerosm/wave_relay.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

namespace {

struct Cfg {
    const char* name;
    unsigned W, B, Q, D, R;  // wave slots, batch, queues x command ids, reapers
    uint64_t waves;
    double p_timeout, p_fail, p_reset, p_refuse;  // per command (reset: per poll that took completions); per header
    unsigned late_max;                            // drive steps a timed-out command may still take before it completes
    uint32_t seed;
};

constexpr uint16_t MEDIA_ERROR = 0x0281;  // NVMe unrecovered read error (SCT 2, SC 0x81)
constexpr auto STALL = std::chrono::seconds(10);
constexpr auto REAPER_IDLE = std::chrono::microseconds(50);  // a reaper's sleep while its queues are empty

bool coin(std::mt19937& rng, double p) { return std::uniform_real_distribution<double>(0, 1)(rng) < p; }

// Posted peer writes into the destination slots and what the GPU sees of them.
class Fabric {
public:
    struct Cell { uint64_t s = 0; bool visible = true; };
    explicit Fabric(size_t n) : cell_(n) {}
    void write(size_t i, uint64_t s)
    {
        std::lock_guard<std::mutex> lk(mu_);
        cell_[i] = {s, false};
        pending_.push_back(i);
    }
    void flush()
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i : pending_) cell_[i].visible = true;
        pending_.clear();
    }
    void drift(std::mt19937& rng)  // one posted write lands on its own, at a random time
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (pending_.empty() || rng() % 4) return;
        std::swap(pending_[rng() % pending_.size()], pending_.back());
        cell_[pending_.back()].visible = true;
        pending_.pop_back();
    }
    Cell read(size_t i) { std::lock_guard<std::mutex> lk(mu_); return cell_[i]; }

private:
    std::mutex mu_;
    std::vector<Cell> cell_;
    std::vector<size_t> pending_;
};

class Model {
public:
    explicit Model(const Cfg& c)
        : c_(c), slots_(c.W), wave_(slots_.data(), c.W, c.B, c.Q, c.D), fabric_(size_t{c.W} * c.B),
          failed_(size_t{c.W} * c.B), taken_(c.waves + 1), free_(c.Q), cq_(c.Q)
    {
        for (auto& f : free_)
            for (unsigned cid = 0; cid < c.D; cid++) f.push_back(cid);
    }

    bool run()
    {
        std::vector<std::thread> host;
        host.emplace_back(guarded([this] { producer(); }));
        host.emplace_back(guarded([this] { intake(); }));
        for (unsigned w = 0; w < c_.W; w++) host.emplace_back(guarded([this, w] { consumer(w); }));
        std::vector<std::thread> bg;
        bg.emplace_back(guarded([this] { drive(); }));
        for (unsigned r = 0; r < c_.R; r++) bg.emplace_back(guarded([this, r] { reaper(r); }));
        for (auto& t : host) t.join();
        wait([this] { return drive_idle(); }, "the drive to finish its timed-out commands");
        stop_.store(true, std::memory_order_release);
        for (auto& t : bg) t.join();
        if (fail_.empty()) final_checks();
        if (!fail_.empty()) {
            std::fprintf(stderr, "FAIL %s [%s]\n", fail_.c_str(), c_.name);
            return false;
        }
        std::printf("  %s: W %u, B %u, %u x %u ids, %u reapers: %llu waves, %llu commands, %llu failed, %llu timed out"
                    " (%llu late), %llu resets, %llu refused headers\n",
                    c_.name, c_.W, c_.B, c_.Q, c_.D, c_.R, (unsigned long long) c_.waves, issued_, fails_, timeouts_,
                    late_posted_, resets_, refused_);
        return true;
    }

private:
    struct Cmd { unsigned q, cid, w, j; uint64_t s; unsigned countdown; };
    struct Event { unsigned cid; uint16_t status; bool timeout, late; uint64_t s; };  // s, late: what the drive knows

    template <class F> std::function<void()> guarded(F f)
    {
        return [this, f] {
            try {
                f();
            } catch (const std::exception& e) {
                fail(std::string("X ") + e.what());
            }
        };
    }
    void fail(const std::string& what)
    {
        std::lock_guard<std::mutex> lk(fail_mu_);
        if (fail_.empty()) fail_ = what;
        stop_.store(true, std::memory_order_release);
    }
    // Spins until p(); fails (L) when no wave is published for STALL meanwhile.
    template <class P> bool wait(P&& p, const char* what)
    {
        uint64_t seen = wave_.published();
        auto since = std::chrono::steady_clock::now();
        while (!p()) {
            if (stop_.load(std::memory_order_acquire)) return false;
            const auto now = std::chrono::steady_clock::now();
            if (wave_.published() != seen) {
                seen = wave_.published(), since = now;
            } else if (now - since > STALL) {
                fail(std::string("L no wave published while waiting for ") + what + " (published " + std::to_string(seen) + ")");
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }
    size_t at(unsigned w, unsigned j) const { return size_t{w} * c_.B + j; }

    // The deciding kernel's launches; launch s + W is stream-ordered after the consumer of wave s. Each burst is
    // consumed before the next starts, so a wave left unpublished stops the run (L).
    void producer()
    {
        std::mt19937 rng(c_.seed * 7 + 1);
        uint64_t burst_end = 0;
        for (uint64_t s = 1; s <= c_.waves; s++) {
            if (s > burst_end) {
                const uint64_t last = s - 1;
                if (last && !wait([&] { return slots_[last % c_.W].gpu.used.load(std::memory_order_acquire) >= last; }, "a burst's end"))
                    return;
                burst_end = s + rng() % c_.W;  // 1 .. W waves
            }
            WaveSlot& g = slots_[s % c_.W];
            if (!wait([&] { return g.gpu.used.load(std::memory_order_acquire) + c_.W >= s; }, "used[w]")) return;
            const bool refuse = coin(rng, c_.p_refuse);
            refused_ += refuse;
            g.gpu.k = refuse ? c_.B + 1 : static_cast<uint32_t>(rng() % (c_.B + 1));
            g.gpu.s.store(s, std::memory_order_release);
        }
    }

    void intake()
    {
        unsigned next_q = 0;
        for (uint64_t s = 1; s <= c_.waves; s++) {
            int64_t k = -1;
            if (!wait([&] { return (k = wave_.open()) >= 0; }, "a wave to open")) return;
            const unsigned w = s % c_.W;
            if (wave_.opened() != s) return fail("I5 opened wave " + std::to_string(wave_.opened()) + ", expected " + std::to_string(s));
            if (slots_[w].gpu.used.load(std::memory_order_acquire) + c_.W < s)
                return fail("I3 wave " + std::to_string(s) + " opened before the consumer of wave " + std::to_string(s - c_.W) + " finished");
            for (unsigned j = 0; j < static_cast<uint64_t>(k); j++)
                if (!wait([&] { return try_issue(s, w, j, next_q); }, "a free command id")) return;
        }
    }
    bool try_issue(uint64_t s, unsigned w, unsigned j, unsigned& next_q)
    {
        std::lock_guard<std::mutex> lk(dmu_);
        for (unsigned n = 0; n < c_.Q; n++) {
            const unsigned q = next_q++ % c_.Q;
            if (free_[q].empty()) continue;
            const unsigned cid = free_[q].back();
            free_[q].pop_back();
            wave_.issued(q, cid, s);  // before the drive can see the command (its doorbell)
            inflight_.push_back({q, cid, w, j, s, 0});
            issued_++;
            return true;
        }
        return false;
    }

    // One step at a time, under dmu_: timed-out commands whose turn has come land and complete; one command of any
    // queue and any wave completes, fails or times out.
    void drive()
    {
        std::mt19937 rng(c_.seed * 7 + 2);
        while (!stop_.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(dmu_);
                for (size_t i = 0; i < stuck_.size();) {
                    if (stuck_[i].countdown--) {
                        i++;
                        continue;
                    }
                    land(stuck_[i]);  // the DMA of a command the host gave up on, then its own completion
                    cq_[stuck_[i].q].push_back({stuck_[i].cid, 0, false, true, stuck_[i].s});
                    late_posted_++;
                    stuck_[i] = stuck_.back();
                    stuck_.pop_back();
                }
                if (!inflight_.empty()) complete_one(rng);
            }
            fabric_.drift(rng);
            std::this_thread::yield();
        }
    }
    void complete_one(std::mt19937& rng)
    {
        const size_t i = rng() % inflight_.size();
        Cmd c = inflight_[i];
        inflight_[i] = inflight_.back();
        inflight_.pop_back();
        if (coin(rng, c_.p_timeout)) {
            failed_[at(c.w, c.j)].store(c.s, std::memory_order_relaxed);
            c.countdown = static_cast<unsigned>(rng() % c_.late_max);
            stuck_.push_back(c);
            cq_[c.q].push_back({c.cid, 0, true, false, c.s});  // the host's timer for (qid, cid)
            timeouts_++;
        } else if (coin(rng, c_.p_fail)) {
            failed_[at(c.w, c.j)].store(c.s, std::memory_order_relaxed);
            cq_[c.q].push_back({c.cid, MEDIA_ERROR, false, false, c.s});
            fails_++;
        } else {
            land(c);
            cq_[c.q].push_back({c.cid, 0, false, false, c.s});
        }
    }
    void land(const Cmd& c)  // under dmu_
    {
        const uint64_t now = wave_.wave_in(c.w), used = slots_[c.w].gpu.used.load(std::memory_order_acquire);
        if (now != c.s || used + c_.W < c.s)
            return fail("I3 a DMA of wave " + std::to_string(c.s) + " lands in slot " + std::to_string(c.w) + ", now wave " +
                        std::to_string(now) + ", used " + std::to_string(used));
        fabric_.write(at(c.w, c.j), c.s);
    }
    bool drive_idle()
    {
        std::lock_guard<std::mutex> lk(dmu_);
        return inflight_.empty() && stuck_.empty() && std::all_of(cq_.begin(), cq_.end(), [](const auto& q) { return q.empty(); });
    }

    // Reaper r owns queues r, r + R, ...: takes their completions and timeouts, then counts them behind a flush.
    void reaper(unsigned r)
    {
        std::mt19937 rng(c_.seed * 7 + 3 + r);
        std::vector<Taken> batch;
        while (!stop_.load(std::memory_order_acquire)) {
            batch.clear();
            bool took = false;
            {
                std::lock_guard<std::mutex> lk(dmu_);
                for (unsigned q = r; q < c_.Q; q += c_.R) {
                    for (const Event& e : cq_[q]) take(q, e, batch);
                    took |= !cq_[q].empty();
                    cq_[q].clear();
                }
                if (!batch.empty() && coin(rng, c_.p_reset)) reset(r + c_.R * static_cast<unsigned>(rng() % ((c_.Q - 1 - r) / c_.R + 1)), batch);
            }
            wave_.count(batch, [this] { fabric_.flush(); });
            if (!took) std::this_thread::sleep_for(REAPER_IDLE);
        }
    }
    void take(unsigned q, const Event& e, std::vector<Taken>& batch)  // under dmu_
    {
        if (!e.late) taken_[e.s].fetch_add(1, std::memory_order_relaxed);
        if (e.timeout) return wave_.time_out(q, e.cid);
        const Taken t = wave_.take(q, e.cid, e.status);
        const Taken::Kind kind = e.late ? Taken::late : e.status ? Taken::failed : Taken::ok;
        if (t.s != e.s || t.kind != kind)
            return fail("I4 a completion of wave " + std::to_string(e.s) + " (kind " + std::to_string(kind) + ") taken as wave " +
                        std::to_string(t.s) + " (kind " + std::to_string(t.kind) + ")");
        batch.push_back(t);
        free_[q].push_back(e.cid);
    }
    void reset(unsigned q, std::vector<Taken>& batch)  // under dmu_: queue q deleted, its commands gone
    {
        const auto on_q = [q](const Cmd& c) { return c.q == q; };
        for (const Cmd& c : inflight_)
            if (on_q(c)) {
                failed_[at(c.w, c.j)].store(c.s, std::memory_order_relaxed);
                taken_[c.s].fetch_add(1, std::memory_order_relaxed);
            }
        inflight_.erase(std::remove_if(inflight_.begin(), inflight_.end(), on_q), inflight_.end());
        stuck_.erase(std::remove_if(stuck_.begin(), stuck_.end(), on_q), stuck_.end());
        const std::vector<Taken> gone = wave_.reset_queue(q);
        batch.insert(batch.end(), gone.begin(), gone.end());
        free_[q].clear();
        for (unsigned cid = 0; cid < c_.D; cid++) free_[q].push_back(cid);
        resets_++;
    }

    // Slot w's consumer: the application's kernel behind the stream wait done[w] >= s; then used[w] = s.
    void consumer(unsigned w)
    {
        WaveSlot& g = slots_[w];
        for (uint64_t s = w ? w : c_.W; s <= c_.waves; s += c_.W) {
            if (!wait([&] { return g.host.done.load(std::memory_order_acquire) >= s; }, "done[w]")) return;
            check_wave(s, w);
            g.gpu.used.store(s, std::memory_order_release);
        }
    }
    void check_wave(uint64_t s, unsigned w)
    {
        WaveSlot& g = slots_[w];
        const std::string at_s = " (wave " + std::to_string(s) + ", slot " + std::to_string(w) + ")";
        const uint64_t done = g.host.done.load(std::memory_order_acquire);
        if (done != s) return fail("I5 done[w] = " + std::to_string(done) + at_s);
        if (s > 1 && slots_[(s - 1) % c_.W].host.done.load(std::memory_order_acquire) < s - 1)
            return fail("I5 done of wave " + std::to_string(s) + " written before done of wave " + std::to_string(s - 1) + at_s);
        const uint32_t k = g.gpu.k, err = g.host.err.load(std::memory_order_relaxed);
        if (k > c_.B) {
            if (err != k) fail("I2 a refused header with err " + std::to_string(err) + at_s);
            return;
        }
        const uint32_t in = taken_[s].load(std::memory_order_relaxed);
        if (in != k) return fail("I2 done with " + std::to_string(in) + " of " + std::to_string(k) + " completions taken" + at_s);
        uint32_t failed = 0;
        for (unsigned j = 0; j < k; j++) {
            if (failed_[at(w, j)].load(std::memory_order_relaxed) == s) {
                failed++;
                continue;
            }
            const Fabric::Cell cell = fabric_.read(at(w, j));
            if (cell.s != s || !cell.visible)
                return fail("I1 done before request " + std::to_string(j) + "'s data are visible (data of wave " +
                            std::to_string(cell.s) + (cell.visible ? "" : ", not visible") + ")" + at_s);
        }
        if (err != failed) fail("I2 err " + std::to_string(err) + ", " + std::to_string(failed) + " failed" + at_s);
    }

    void final_checks()
    {
        if (wave_.published() != c_.waves) fail("I5 published " + std::to_string(wave_.published()) + " waves");
        else if (wave_.late() != late_posted_)
            fail("I4 " + std::to_string(wave_.late()) + " of " + std::to_string(late_posted_) + " late completions taken as late");
        else if (wave_.stale())
            fail("I4 " + std::to_string(wave_.stale()) + " completions found their slot holding another wave");
    }

    const Cfg c_;
    std::vector<WaveSlot> slots_;
    WaveDone wave_;
    Fabric fabric_;
    std::vector<std::atomic<uint64_t>> failed_;     // per destination: the last wave whose request there failed
    std::vector<std::atomic<uint32_t>> taken_;      // per wave: completions, timeouts and resets the host has taken
    std::mutex dmu_;                                // the drive and its queues
    std::vector<std::vector<unsigned>> free_;
    std::vector<std::deque<Event>> cq_;
    std::vector<Cmd> inflight_, stuck_;
    unsigned long long issued_ = 0, fails_ = 0, timeouts_ = 0, late_posted_ = 0, resets_ = 0, refused_ = 0;
    std::atomic<bool> stop_{false};
    std::mutex fail_mu_;
    std::string fail_;
};

// The stream wait the relay parks for mark m, as CUDA evaluates it (CU_STREAM_WAIT_VALUE_AND, else _NOR).
bool cq_released(const std::vector<uint32_t>& cq, const xmem::cq_mark& m)
{
    const uint32_t dw3 = cq[m.dw3_offset() / sizeof(uint32_t)];
    return m.phase ? (dw3 & m.wait_value()) != 0 : ~(dw3 | m.wait_value()) != 0;
}

// M1: cq_mark_at over several laps, on a CQ whose size the positions divide or not, up to position 2^64 - 3.
bool cq_marks()
{
    struct Row { uint64_t position; uint32_t entries, entry; bool phase; };
    const Row rows[] = {
        {0, 2, 0, true},   {1, 2, 1, true},   {2, 2, 0, false},  {4, 2, 0, true},   {2, 8, 2, true},  {8, 8, 0, false},
        {14, 8, 6, false}, {17, 8, 1, true},  {26, 8, 2, false}, {32, 8, 0, true},  {7, 8, 7, true},  {11, 8, 3, false},
        {23, 8, 7, true},  {31, 8, 7, false}, {19, 16, 3, false}, {34, 16, 2, true}, {UINT64_MAX - 2, 64, 61, false},
    };
    for (const Row& r : rows) {
        const xmem::cq_mark m = xmem::cq_mark_at(r.position, r.entries);
        if (m.entry != r.entry || m.phase != r.phase) {
            std::fprintf(stderr, "FAIL M1 position %llu of %u entries: entry %u, phase %d\n", (unsigned long long) r.position,
                         r.entries, m.entry, int(m.phase));
            return false;
        }
    }
    std::printf("  cq marks: %zu rows\n", std::size(rows));
    return true;
}

// Relay arm (WaveIssuer with CqRelay, wave_relay.h), one thread: the test plays the deciding kernel, the consumer, the
// drive and the relay stream, step by step.
constexpr uint32_t PAGE = 4096;
int relay_fails = 0;
void check(bool ok, const std::string& what)
{
    if (!ok) std::fprintf(stderr, "FAIL %s\n", what.c_str()), relay_fails++;
}

// The relay stream as CUDA runs it: its ops in order, a wait holding the ones behind it until its CQ word matches; and
// the spans per slot, as WaveChannel keeps them, over the CQs at cq (host addresses).
struct FakeStream {
    struct Op { unsigned q; xmem::cq_mark m; bool last; uint64_t s; uint32_t err; };  // s: done[w] = s, err[w] then; 0: a wait
    std::vector<Op> ops;
    size_t ran = 0;
    const std::vector<WaveSlot>* slots = nullptr;
    std::vector<uint64_t> cq;
    uint32_t entries = 0;
    std::vector<CqSpans> headers;  // per slot
    std::vector<CqSpan> spans;     // per slot, one per queue
    void span(uint64_t s, unsigned i, unsigned q, uint64_t first, uint32_t n)
    {
        const size_t w = s % headers.size();
        spans.at(w * cq.size() + i) = {cq[q], entries, uint32_t(first), n};
        headers[w] = {s, i + 1};
    }
    void wait(unsigned q, xmem::cq_mark m, bool last) { ops.push_back({q, m, last, 0, 0}); }
    void done(uint64_t s) { ops.push_back({0, {}, false, s, (*slots)[s % slots->size()].host.err.load()}); }
    template <class Cq> void run(Cq&& cq, std::vector<WaveSlot>& slots)
    {
        for (; ran < ops.size(); ran++) {
            const Op& o = ops[ran];
            if (!o.s && !cq_released(cq(o.q), o.m)) return;
            if (o.s) slots[o.s % slots.size()].host.done.store(o.s, std::memory_order_release);
        }
    }
    std::string text(size_t from) const  // "w<queue>@<entry><phase +/->[L]" per wait, "d<s>" per done
    {
        std::string t;
        for (size_t i = from; i < ops.size(); i++)
            t += (t.empty() ? "" : " ") + (ops[i].s ? "d" + std::to_string(ops[i].s)
                                                    : "w" + std::to_string(ops[i].q) + "@" + std::to_string(ops[i].m.entry) +
                                                          (ops[i].m.phase ? "+" : "-") + (ops[i].last ? "L" : ""));
        return t;
    }
};

// The host's view of a relay CQ through its queue_pair: counts the entries it reads (the relay arm reads none).
struct CountedCq {
    const uint32_t* p;
    unsigned long long* reads;
    uint32_t operator[](size_t i) const { return ++*reads, p[i]; }
};

// The relay arm's device: queues of `ids` command ids, each a queue_pair over an SQ and a CQ of E entries in host memory;
// reach: the queues one command may go to, as it claims them (submit takes the first queue the relay allows). post()
// fills a CQ in arrival order with the lap's phase, random DW0-2 and status bits as given. It records the first broken
// rule in fail: R1 a command id reused while its command is in flight; R2 the CQ head moved past an entry not yet
// posted; R3 a completion that would overflow its CQ; and counts the CQ entries the host reads. prior: completions each
// queue took before.
template <uint32_t E> class RelayDrive {
public:
    RelayDrive(unsigned queues, unsigned ids, uint64_t prior, unsigned reach) : q_(queues), ids_(ids), reach_(reach)
    {
        for (unsigned i = 0; i < queues; i++) {
            Queue& x = q_[i];
            x.cq.assign(4 * E, 0), x.sq.assign(16 * E, 0);
            x.qp.sq = x.sq.data();
            x.db = {this, i};
            x.qp.cq = {x.cq.data(), &reads}, x.qp.cq_db = &x.db;
            for (unsigned c = 0; c < ids; c++) x.free.push_back(c);
            for (uint64_t p = 0; p < prior; p++) post(i, 0, 0), x.qp.release(1);  // no fresh CQ
        }
    }
    RelayDrive(const RelayDrive&) = delete;
    RelayDrive& operator=(const RelayDrive&) = delete;

    template <class Usable> bool submit(const Cmd&, double, CmdId& at, Usable&& usable)
    {
        for (unsigned q = 0; q < q_.size(); q++) {
            Queue& x = q_[q];
            if (x.free.empty() || !usable(q)) continue;
            at = {q, x.free.back()};
            if (std::find(x.sent.begin(), x.sent.end(), at.cid) != x.sent.end())
                note("R1 queue " + std::to_string(q) + ": command id " + std::to_string(at.cid) + " reused in flight");
            x.free.pop_back(), x.sent.push_back(at.cid), x.issued++, submits++;
            x.qp.entry()[0] = at.cid << 16;
            return true;
        }
        return false;
    }
    void kick() {}
    uint64_t cq_head(unsigned q) const { return q_[q].qp.position(); }
    template <class F> void free_ids(unsigned q, unsigned n, F&& f)
    {
        q_[q].qp.oldest(n, [&](unsigned cid) {
            f(CmdId{q, cid});
            q_[q].free.push_back(cid);
        });
    }
    void release(unsigned q, unsigned n) { q_[q].qp.release(n); }
    unsigned queues() const { return unsigned(q_.size()); }
    unsigned depth() const { return ids_; }
    static constexpr uint32_t cq_entries() { return E; }
    unsigned reach() const { return reach_; }
    size_t free_on(unsigned q) const { return q_[q].free.size(); }

    // The drive: every command in flight on q but `keep` completes, in a random order; the fail_at-th one fails.
    void complete(unsigned q, std::mt19937& rng, int fail_at = -1, size_t keep = 0, bool noisy = false)
    {
        std::vector<unsigned>& s = q_[q].sent;
        std::shuffle(s.begin(), s.end(), rng);
        for (int i = 0; s.size() > keep; i++) {
            const uint16_t noise = noisy ? uint16_t(rng() & 0x7fff) : 0;
            post(q, s.back(), i == fail_at ? MEDIA_ERROR : noise, rng());
            s.pop_back();
        }
    }
    const std::vector<uint32_t>& cq(unsigned q) const { return q_[q].cq; }
    void overwrite(unsigned q, uint32_t entry)  // the next lap's phase, status 0, as a completion posted too early
    {
        uint32_t& dw3 = q_[q].cq[entry * 4 + 3];
        dw3 = (dw3 ^ xmem::CQE_PHASE) & 0x1ffff;
    }
    xmem::cq_mark last(unsigned q) const { return q_[q].last; }  // the entry of q's last completion and its phase
    unsigned issued_on(unsigned q) const { return q_[q].issued; }
    unsigned submits = 0;
    unsigned long long reads = 0;  // CQ entries the host read
    std::string fail;

private:
    struct Db {
        RelayDrive* d;
        unsigned q;
        void operator=(uint32_t head) { d->moved(q, head); }
    };
    struct Queue {
        std::vector<uint32_t> cq, sq;
        Db db{};
        xmem::queue_pair<E, Db, CountedCq> qp{};
        std::vector<unsigned> free, sent;  // sent: submitted, not completed
        uint64_t tail = 0, head = 0;       // positions: posted, freed by the host
        unsigned issued = 0;
        xmem::cq_mark last{};
    };
    void post(unsigned q, unsigned cid, uint16_t status, uint32_t noise = 0)
    {
        Queue& x = q_[q];
        if (x.tail - x.head >= E - 1) return note("R3 queue " + std::to_string(q) + ": a completion would overflow its CQ");
        const uint64_t p = x.tail++;
        uint32_t* e = &x.cq[p % E * 4];
        e[0] = e[1] = e[2] = noise;
        e[3] = cid | uint32_t(p / E % 2 == 0) << 16 | uint32_t(status) << 17;
        x.last = {uint32_t(p % E), p / E % 2 == 0};
    }
    void moved(unsigned q, uint32_t head)
    {
        Queue& x = q_[q];
        x.head += (head + E - x.head % E) % E;
        if (x.head > x.tail)
            note("R2 queue " + std::to_string(q) + ": the CQ head moved to " + std::to_string(x.head) + " with " +
                 std::to_string(x.tail) + " entries posted");
    }
    void note(const std::string& what)
    {
        if (fail.empty()) fail = what;
    }
    std::vector<Queue> q_;
    unsigned ids_, reach_;
};

constexpr double DEADLINE = 1e9;

// reach 0: all queues; entries: the CQ size the relay is told, 0: the drive's.
template <uint32_t E> struct RelayRig {
    RelayRig(unsigned w, uint32_t b, unsigned queues, unsigned ids, uint64_t prior = 0, bool start = true,
             unsigned reach = 0, uint32_t entries = 0)
        : W(w), B(b), slot(w), req(size_t{w} * b), ex(PAGE, MAX_TRANSFER, Memory::host),
          drive(queues, ids, prior, reach ? reach : queues), wd(slot.data(), w, b, queues, ids),
          relay(stream, queues, entries ? entries : E), wi(wd, req.data(), b, w, ex, 0, drive, DEADLINE, &relay)
    {
        ex.add(Extent{0, size_t{w} * b * PAGE, std::vector<uint64_t>(size_t{w} * b, 0)});
        ex.drive(0, DriveExtent{0, 1u << 20});
        stream.slots = &slot, stream.entries = E;
        for (unsigned q = 0; q < queues; q++) stream.cq.push_back(reinterpret_cast<uint64_t>(drive.cq(q).data()));
        stream.headers.resize(w), stream.spans.resize(size_t{w} * queues);
        if (start) relay.start([&] { warm_at.push_back(stream.ops.size()); });
    }
    // The consumer's check of wave s as it would run now (WaveView::relay_failed), three threads sharing the entries.
    uint32_t seen(uint64_t s) const
    {
        uint32_t n = 0;
        for (uint32_t t = 0; t < 3; t++) n += cq_failed(stream.headers[s % W], &stream.spans[s % W * stream.cq.size()], s, t, 3);
        return n;
    }
    // The deciding kernel's wave s: k requests (bad_at: one outside its extent), then k, then s.
    void wave(uint64_t s, uint32_t k, uint32_t bad_at = ~0u)
    {
        for (uint32_t j = 0; j < k && j < B; j++)
            req[(s % W) * B + j] = Req{j, s * 100 + j, ((s % W) * B + j) * PAGE, 0, j == bad_at ? 1000u : PAGE, 2};
        slot[s % W].gpu.k = k;
        slot[s % W].gpu.s.store(s);
    }
    void poll() { wi.poll(now++); }
    void gpu() { stream.run([&](unsigned q) -> const std::vector<uint32_t>& { return drive.cq(q); }, slot); }
    void consumed(uint64_t s)  // as relay_report: a non-zero count, then used
    {
        if (const uint32_t n = seen(s)) slot[s % W].gpu.cq_bad.store(n);
        slot[s % W].gpu.used.store(s);
    }
    uint64_t done(uint64_t s) const { return slot[s % W].host.done.load(); }
    uint32_t err(uint64_t s) const { return slot[s % W].host.err.load(); }
    void clean(const char* test)
    {
        check(drive.fail.empty(), std::string(test) + ": " + drive.fail);
        check(!drive.reads, std::string(test) + ": the host read " + std::to_string(drive.reads) + " CQ entries");
    }

    unsigned W;
    uint32_t B;
    std::vector<WaveSlot> slot;
    std::vector<Req> req;
    Extents ex;
    RelayDrive<E> drive;
    WaveDone wd;
    FakeStream stream;
    CqRelay<FakeStream> relay;
    WaveIssuer<RelayDrive<E>, CqRelay<FakeStream>> wi;
    std::vector<size_t> warm_at;  // ops parked when start() ran warm()
    std::mt19937 rng{7};
    double now = 0;
};

// R1, one queue: wave 2 is not issued on the queue before wave 1's done is written, and then only into the CQ's room
// until wave 1's consumer ended. Ids fewer than that room are free at done: wave 2 takes them before that consumer ended.
void relay_one_queue()
{
    RelayRig<4> r(2, 3, 1, 3);
    check(r.wi.sent() == 0, "R1 a wave sent before the first");
    r.wave(1, 2), r.poll();
    check(r.drive.submits == 2 && r.stream.text(0) == "w0@1+L d1", "R1 wave 1: its wait and done parked: " + r.stream.text(0));
    check(r.wi.sent() == 1, "R1 wave 1 issued but not sent");
    r.wave(2, 2), r.poll();
    check(r.drive.submits == 2, "R1 a second wave issued on a queue whose wave is in flight");
    r.drive.complete(0, r.rng), r.gpu(), r.poll();
    check(r.done(1) == 1 && r.drive.submits == 2, "R1 a second wave issued on the queue before its wave's done was seen");
    r.poll();
    check(r.drive.submits == 3, "R1 wave 2 does not follow wave 1's done into the CQ's one free entry");
    check(r.wi.sent() == 1, "R1 wave 2 sent with one of its two commands issued");
    r.consumed(1), r.poll(), r.poll();
    check(r.drive.submits == 4 && r.stream.text(2) == "w0@3+L d2", "R1 wave 2 follows once wave 1 is consumed: " + r.stream.text(2));
    check(r.wi.sent() == 2, "R1 wave 2 issued but not sent");
    r.clean("R1 one queue");
    RelayRig<8> g(2, 2, 1, 2);
    g.wave(1, 2), g.poll(), g.wave(2, 2), g.drive.complete(0, g.rng), g.gpu(), g.poll(), g.poll();
    check(g.drive.submits == 4 && g.done(2) == 0, "R1 wave 2 waits for wave 1's consumer, not its done, for ids");
    g.clean("R1 ids at done");
}

// R1, a wave over three queues: one wait per queue in queue order, then exactly one done write, held by any queue; the
// consumer's check covers the spans of all three.
void relay_queues()
{
    RelayRig<4> r(2, 5, 3, 2);
    r.wave(1, 5), r.poll();
    check(r.stream.text(0) == "w0@1+ w1@1+ w2@0+L d1", "R1 waits then one done write: " + r.stream.text(0));
    r.drive.complete(1, r.rng), r.drive.complete(2, r.rng, 0), r.gpu();
    check(r.done(1) == 0, "R1 done written with queue 0's completions out");
    r.drive.complete(0, r.rng), r.gpu();
    check(r.seen(1) == 1, "R2 the consumer sees " + std::to_string(r.seen(1)) + " failed entries over three queues, not 1");
    r.consumed(1), r.poll();
    check(r.done(1) == 1 && r.wd.published() == 1 && r.err(1) == 1, "R1 done once every queue completed, err from the consumer");
    r.wave(2, 5), r.poll();
    check(r.stream.text(4) == "w0@3+ w1@3+ w2@1+L d2", "R1 wave 2's waits: " + r.stream.text(4));
    r.drive.complete(0, r.rng), r.gpu();
    check(r.done(2) == 0, "R1 done written with queues 1 and 2's completions out");
    r.drive.complete(1, r.rng), r.drive.complete(2, r.rng), r.gpu(), r.consumed(2), r.poll();
    check(r.done(2) == 2 && r.wd.published() == 2, "R1 wave 2 done");
    r.clean("R1 queues");
}

// R2: an error completion flips the phase too, so done is written; the consumer sees it in the wave's entries then,
// and the host takes its count into err[w] once it ended, before the slot takes another wave, which starts from err 0.
// A wave the host published reads no entries, though the slot's spans still describe the failed wave.
void relay_errors()
{
    RelayRig<4> r(1, 3, 1, 3);
    r.wave(1, 3), r.poll();
    r.drive.complete(0, r.rng, 1), r.gpu();
    check(r.done(1) == 1 && r.err(1) == 0, "R2 an error completion did not release the wave");
    check(r.seen(1) == 1, "R2 the consumer does not see the failed entry at done (seen " + std::to_string(r.seen(1)) + ")");
    r.consumed(1), r.wave(2, 0), r.poll();
    check(r.err(1) == 1 && r.wd.published() == 1, "R2 the failed entry did not reach err[w] (err " + std::to_string(r.err(1)) + ")");
    check(r.wd.opened() == 1, "R2 the slot took wave 2 before wave 1's entries were read");
    r.poll();
    check(r.done(2) == 2 && r.err(2) == 0 && r.seen(2) == 0, "R2 an empty wave 2 sees wave 1's err or entries");
    r.consumed(2), r.wave(3, 1), r.poll();
    r.drive.complete(0, r.rng), r.gpu(), r.consumed(3), r.poll();
    check(r.done(3) == 3 && r.err(3) == 0 && r.seen(3) == 0 && r.wd.published() == 3, "R2 wave 3 clean");
    r.clean("R2");
}

// R2: the controller is not trusted: done written with fewer of the wave's entries posted (here by hand): the consumer
// counts the missing one as stale, and the issuer stops before it releases the wave's ids and entries.
void relay_short()
{
    RelayRig<4> r(2, 3, 1, 3);
    r.wave(1, 3), r.poll();
    r.drive.complete(0, r.rng, -1, 1);
    r.slot[1].host.done.store(1);
    r.poll(), r.consumed(1);
    bool refused = false;
    try {
        r.poll();
    } catch (const std::runtime_error&) {
        refused = true;
    }
    check(r.seen(1) == CQ_STALE && refused, "R2 a wave counted with 2 of its 3 entries");
    r.clean("R2 short wave");
}

// R2: an entry of the wave whose status is 0 but whose phase is another lap's (overwritten before the consumer read it)
// counts as stale, so the issuer stops; the wave's other entries count as they are.
void relay_overwritten()
{
    RelayRig<4> r(2, 3, 1, 3);
    r.wave(1, 3), r.poll();
    r.drive.complete(0, r.rng, 2), r.gpu(), r.poll();
    check(r.seen(1) == 1, "R2 wave 1 seen with " + std::to_string(r.seen(1)) + " failed entries, not 1");
    r.drive.overwrite(0, 1);
    check(r.seen(1) == 1 + CQ_STALE, "R2 an entry of status 0 and another lap's phase not counted as stale (seen " +
                                         std::to_string(r.seen(1)) + ")");
    r.consumed(1);
    bool refused = false;
    try {
        r.poll();
    } catch (const std::runtime_error&) {
        refused = true;
    }
    check(refused, "R2 the issuer went on past a wave with an overwritten entry");
    r.clean("R2 overwritten");
}

// R5: the CQ head passes a wave's entries only once its consumer ended, so a queue holds at most entries - 1 commands
// whose entries may still be read: with ids to spare, wave 4 waits for the consumer of wave 1, whose failed entry stays
// in view, and wave 5 for that of wave 2. Wave 5 then fills wave 1's entry, which reads as stale.
void relay_lifetime()
{
    RelayRig<4> r(8, 1, 1, 8);
    for (uint64_t s = 1; s <= 3; s++)
        r.wave(s, 1), r.poll(), r.drive.complete(0, r.rng, s == 1 ? 0 : -1), r.gpu(), r.poll();
    r.wave(4, 1), r.poll(), r.poll();
    check(r.done(3) == 3 && r.drive.submits == 3, "R5 wave 4 issued into the CQ's last entry before wave 1's consumer ended");
    check(r.seen(1) == 1 && r.seen(2) == 0, "R5 waves 1 and 2 seen with " + std::to_string(r.seen(1)) + " and " +
                                                std::to_string(r.seen(2)) + " failed entries");
    r.consumed(1), r.poll(), r.poll();
    check(r.drive.submits == 4 && r.err(1) == 1 && r.stream.text(6) == "w0@3+L d4",
          "R5 wave 4 not issued behind the unread entries once wave 1 was consumed: " + r.stream.text(6));
    r.drive.complete(0, r.rng), r.gpu(), r.wave(5, 1), r.poll(), r.poll();
    check(r.done(4) == 4 && r.drive.submits == 4, "R5 wave 5 issued before wave 2's consumer ended");
    r.consumed(2), r.poll(), r.poll(), r.drive.complete(0, r.rng), r.gpu();
    check(r.stream.text(8) == "w0@0-L d5" && r.done(5) == 5 && r.seen(5) == 0 && r.seen(1) == CQ_STALE,
          "R5 wave 1's entry overwritten by wave 5 (" + r.stream.text(8) + ") seen as " + std::to_string(r.seen(1)));
    r.clean("R5");
}

// R3: the wait is on the entry and lap of the wave's last completion, over laps and waves that end on the last entry
// or wrap, from a used CQ, status bits random; the wait holds until that completion is posted.
template <uint32_t E> void relay_laps(uint64_t prior)
{
    RelayRig<E> r(2, E - 1, 1, E - 1, prior);
    for (uint64_t s = 1; s <= 6 * E; s++) {
        r.wave(s, 1 + uint32_t(r.rng() % (E - 1))), r.poll();
        const std::string at = " (E " + std::to_string(E) + ", wave " + std::to_string(s) + ")";
        r.drive.complete(0, r.rng, -1, 1, true), r.gpu();
        check(r.done(s) < s, "R3 done before the wave's last completion" + at);
        r.drive.complete(0, r.rng, -1, 0, true), r.gpu();
        const FakeStream::Op& w = r.stream.ops[r.stream.ops.size() - 2];
        check(w.m.entry == r.drive.last(0).entry && w.m.phase == r.drive.last(0).phase && r.done(s) == s,
              "R3 the wait is not on the wave's last entry and lap" + at);
        r.consumed(s), r.poll();
    }
    r.clean("R3 laps");
}

// R3: refused at construction: a wave that would lap a queue, whether its ids or its CQ bound it; a wave that fits only
// on queues one command cannot all reach (another drive's); a relay told another CQ size than the device's. More ids than
// entries - 1 spread a wave over queues.
void relay_bound()
{
    const auto refused = [](unsigned queues, unsigned ids, unsigned reach, uint32_t entries) {  // waves of 4, CQs of 4
        try {
            RelayRig<4> r(2, 4, queues, ids, 0, true, reach, entries);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    check(refused(1, 3, 1, 4), "R3 accepted waves of 4 on one queue of 3 ids with a CQ of 4 entries");
    check(refused(1, 8, 1, 4), "R3 accepted waves of 4 on one queue of 8 ids with a CQ of 4 entries");
    check(refused(2, 3, 1, 4), "R3 accepted waves of 4 on two queues of 3 ids, one per command");
    check(refused(2, 3, 2, 8), "R3 accepted a relay of 8-entry CQs on a drive of 4-entry CQs");
    check(!refused(2, 3, 2, 4), "R3 refused waves of 4 on two queues of 3 ids");
    RelayRig<4> r(2, 6, 2, 8);
    r.wave(1, 6), r.poll();
    check(r.drive.issued_on(0) == 3 && r.drive.issued_on(1) == 3, "R3 more than entries - 1 of a wave on one queue");
    r.drive.complete(0, r.rng), r.drive.complete(1, r.rng), r.gpu(), r.consumed(1), r.poll();
    check(r.done(1) == 1 && r.wd.published() == 1, "R3 a wave over two full queues");
    r.clean("R3 bound");
}

// R4: no wait is parked before start(), whose warm() runs once before the first.
void relay_start()
{
    RelayRig<4> r(2, 2, 1, 2, 0, false);
    r.wave(1, 0), r.poll();
    r.wave(2, 1);
    bool refused = false;
    try {
        r.poll();
    } catch (const std::logic_error&) {
        refused = true;
    }
    check(refused && r.stream.ops.empty(), "R4 a wait parked before start()");
    RelayRig<4> g(2, 2, 1, 2);
    g.wave(1, 1), g.poll();
    check(g.warm_at == std::vector<size_t>{0} && g.stream.ops.size() == 2, "R4 warm() ran once, before the first wait");
}

// k == 0 and refused headers: no wait, done from the host in wave order; a request refused at issue is in err[w]
// before the stream writes done.
void relay_empty()
{
    RelayRig<4> r(2, 2, 1, 2);
    r.wave(1, 0), r.poll();
    check(r.done(1) == 1 && r.stream.ops.empty(), "k == 0: a wait parked, or done not published at once");
    r.wave(2, 2), r.poll(), r.consumed(1), r.wave(3, 0), r.poll();
    check(r.done(3) < 3 && r.stream.text(0) == "w0@1+L d2", "k == 0 behind a wave in flight: " + r.stream.text(0));
    r.drive.complete(0, r.rng), r.gpu(), r.consumed(2), r.poll();
    check(r.done(2) == 2 && r.done(3) == 3 && r.stream.ops.size() == 2, "k == 0: done not written by the host after wave 2");
    r.consumed(2), r.consumed(3), r.wave(4, 3), r.poll();
    check(r.done(4) == 4 && r.err(4) == 3 && r.stream.ops.size() == 2, "a refused header: published by the host, err k");
    r.consumed(4), r.wave(5, 2, 0), r.poll();
    check(r.err(5) == 1 && r.done(5) == 3 && r.stream.text(2) == "w0@2+L d5" && r.stream.ops.back().err == 1,
          "a refused request: not in err[w] before done");
    r.drive.complete(0, r.rng), r.gpu(), r.poll();
    check(r.done(5) == 5 && r.err(5) == 1, "a refused request: err after done");
    r.clean("k == 0");
}

// A wave the drive never completes: at its deadline (checked every quarter of one) every consumer is released with err
// UINT32_MAX, and poll throws then and at every later call. Its ids and CQ entries are not given back, as the drive may
// still complete it. A wave done in time, its consumer ended or not, passes its deadline.
void relay_deadline()
{
    RelayRig<4> r(2, 2, 1, 2);
    const auto stopped = [&] {
        try {
            r.poll();
        } catch (const std::runtime_error& e) {
            return std::string(e.what()).find("deadline") != std::string::npos;
        }
        return false;
    };
    r.wave(1, 2), r.poll(), r.drive.complete(0, r.rng), r.gpu(), r.now += 2 * DEADLINE;
    check(!stopped() && r.wi.timeouts() == 0, "deadline: a wave done in time, its consumer running, is lost");
    r.consumed(1), r.poll(), r.wave(2, 2);
    const double parked = r.now;
    r.poll(), r.now = parked + DEADLINE - 1;
    check(!stopped() && r.done(2) < 2, "deadline: wave 2 lost before its deadline");
    r.now = parked + 1.25 * DEADLINE;
    check(stopped() && r.done(2) == WAIT_RELEASE_ALL && r.err(2) == UINT32_MAX && r.wi.timeouts() == 1,
          "deadline: wave 2 not failed at its deadline");
    check(r.done(1) == WAIT_RELEASE_ALL && r.err(1) == UINT32_MAX, "deadline: a later consumer of slot 1 would wait");
    check(stopped() && r.drive.free_on(0) == 0, "deadline: a lost wave's ids given back, or the arm goes on");
    r.consumed(2);
    check(stopped() && r.drive.cq_head(0) == 2, "deadline: the CQ head passed a lost wave's entries");
    r.clean("deadline");
}

// queue_pair::reads, bench_wave's host_cq_reads: every CQ entry the host loads, posted or not, and none by release().
void host_reads()
{
    struct Bell { void operator=(uint32_t) {} } bell;
    const uint32_t cq[16] = {0, 0, 0, xmem::CQE_PHASE, 0, 0, 0, xmem::CQE_PHASE};  // two of four entries posted
    unsigned long long loads = 0;
    xmem::queue_pair<4, Bell, CountedCq> qp;
    qp.cq = {cq, &loads}, qp.cq_db = &bell;
    const auto none = [](unsigned, uint16_t) {};
    check(qp.reap(1, none) == 1 && qp.reads == 1 && loads == 1, "host reads: a full take");
    check(qp.reap(4, none) == 1 && qp.reads == 3 && loads == 3, "host reads: the entry not posted yet");
    qp.release(1);
    check(qp.reads == 3 && loads == 3, "host reads: release() read an entry");
}

bool relay()
{
    using Test = void (*)();
    const Test tests[] = {relay_one_queue, relay_queues, relay_errors, relay_short, relay_overwritten,
                          [] { relay_laps<2>(3); }, [] { relay_laps<5>(7); }, relay_bound, relay_start, relay_lifetime,
                          relay_empty, relay_deadline, host_reads};
    for (const Test t : tests) {
        try {
            t();
        } catch (const std::exception& e) {
            check(false, std::string("X relay: ") + e.what());
        }
    }
    if (!relay_fails)
        std::printf("  relay arm: R1 one queue, three queues; R2 errors, short wave, overwritten entry; R3 laps of 2 and 5 "
                    "entries, bound; R4; R5; k == 0; deadline; host reads\n");
    return !relay_fails;
}

// I3 in a fixed order: wave 1 times out, wave 3 comes to its slot, and open() refuses it until the late completion
// of wave 1's command is counted (the model reaches that order only by chance).
bool hold_after_timeout()
{
    std::vector<WaveSlot> sl(2);
    WaveDone wd(sl.data(), 2, 1, 1, 2);
    const auto header = [&](uint64_t s) { sl[s % 2].gpu.k = 1, sl[s % 2].gpu.s.store(s, std::memory_order_release); };
    header(1);
    bool ok = wd.open() == 1;
    wd.issued(0, 0, 1);
    wd.time_out(0, 0);  // wave 1 fails and is published; its command may still write into slot 1
    header(2);
    ok = ok && wd.open() == 1;
    wd.issued(0, 1, 2);
    wd.count(std::vector<Taken>{wd.take(0, 1, 0)}, [] {});
    sl[1].gpu.used.store(1), sl[0].gpu.used.store(2);  // both consumers are done
    header(3);
    ok = ok && wd.published() == 2 && wd.open() == -1;
    wd.count(std::vector<Taken>{wd.take(0, 0, 0)}, [] {});  // the late completion ends the hold
    ok = ok && wd.late() == 1 && wd.open() == 1;
    if (!ok) std::fprintf(stderr, "FAIL I3 a slot with a timed-out command was given to a later wave\n");
    return ok;
}

int run_test(int, char**)
{
    if (!cq_marks() || !relay() || !hold_after_timeout()) return 1;
    const Cfg cfgs[] = {  // name, W, B, Q, D, R, waves, p_timeout, p_fail, p_reset, p_refuse, late_max, seed
        {"one reaper", 4, 8, 4, 8, 1, 20000, 0.003, 0.01, 0.01, 0.001, 128, 1},
        {"two reapers", 4, 8, 4, 8, 2, 20000, 0.003, 0.01, 0.01, 0.001, 128, 2},
        {"four reapers", 8, 16, 8, 4, 4, 10000, 0.003, 0.01, 0.01, 0.001, 512, 3},
        {"two slots, fewer ids than a wave", 2, 16, 2, 4, 2, 10000, 0.003, 0.01, 0.01, 0.001, 128, 4},
        {"eight reapers, small waves", 8, 2, 8, 8, 8, 40000, 0.003, 0.01, 0.01, 0.001, 64, 5},  // publishers contend
    };
    for (const Cfg& c : cfgs)
        if (!Model(c).run()) return 1;
    std::printf("test_wave_done: PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("test_wave_done", run_test, argc, argv); }
