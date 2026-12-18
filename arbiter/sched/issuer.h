// Who rings the doorbell for the arbiter's commands. Every issuer moves data SSD <-> VRAM by P2P (the PRPs are VRAM bus
// addresses); they differ in what they take from the tenants: CPU cores or SMs.
//   CpuP2P    a pinned host thread per drive writes SQEs (SQ / CQ in host RAM), rings BAR0, polls the CQ: 0 SMs.
//             The queue setup is bench/ssd_cpu.cu's (XMEM_HOST / XMEM_QUEUE on a reserved queue id).
//   Resident  a persistent block on SMs reserved for it (a green context of one TPC), submitting and reaping by itself:
//             0 CPU cores, 2 SMs no tenant can use.
//   Stream    xmem's stream-ordered path (submit kernel, cuStreamWaitValue32 on the CQ, take kernel): the ablation arm,
//             needs a GPU kernel per batch, so it queues behind tenants' kernels.
// Slack rule: CpuP2P while the node has an idle core per ~3 M commands/s; Resident when cores are the bottleneck.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "core/arch.h"
#include "sched/extent.h"
#include "sched/wfq.h"

namespace xmem::arbiter {

struct Done { Cmd c; double observed_ns = 0; uint16_t status = 0; };  // a completion: the command, dispatch -> completion, NVMe status
static_assert(std::is_trivially_copyable_v<Done> && std::is_trivially_destructible_v<Done>, "step() keeps Done in raw storage");
struct CmdId { unsigned queue = 0, cid = 0; };  // where a command was issued: the issuer's queue index and its command id

struct Issuer {
    virtual ~Issuer() = default;
    virtual bool submit(const Cmd& c, double now_ns) = 0;    // false: the queue is full now
    virtual void kick() {}  // sends what submit() queued since the last kick; step() calls it once per batch
    // Completions since the last call, their data visible to the GPU already (CpuP2P flushes peer writes first and may
    // hold some for a later call, so that one flush covers several: FlushHold).
    virtual unsigned reap(Done* out, unsigned max, double now_ns) = 0;
    virtual unsigned errors() const = 0;
    // Completions taken from the device so far, returned or held; serve_live counts a poll that took one as busy.
    virtual unsigned long long taken() const { return 0; }
    // Per drive of a multi-drive issuer (0 drives: not counted): completions taken so far, commands sent and not taken.
    virtual size_t drive_count() const { return 0; }
    virtual unsigned long long drive_taken(size_t) const { return 0; }
    virtual unsigned long long drive_inflight(size_t) const { return 0; }
};

// Completions taken from a drive, held until one GPU write flush covers them all, then returned (CpuP2P on a GPU without
// write ordering, where one flush costs more than the rest of a request). The hold ends when the oldest has waited
// hold_ns (CpuP2P passes one flush's mean time: a completion waits at most about what the flush it shares costs), when
// it is full, or when nothing else is in flight (the last completion of a burst never waits). A completion is returned
// only after a flush that began after it was taken.
class FlushHold {
public:
    // take(d, max): new completions, not flushed; flush_all(n): one flush covering every completion taken so far;
    // in_flight: commands sent and not yet taken, read after take.
    template <class Take, class Flush>
    unsigned reap(Done* out, unsigned max, double now_ns, double hold_ns, const unsigned& in_flight, Take&& take, Flush&& flush_all)
    {
        if (given_ == ready_) {  // nothing flushed is left to return: take more, flush when the hold ends
            const unsigned had = held_;
            held_ += take(d_ + held_, CAP - held_);
            if (!had && held_) since_ = now_ns;
            if (!held_ || (held_ < CAP && in_flight && now_ns - since_ < hold_ns)) return 0;
            flush_all(held_);
            ready_ = held_, given_ = 0;
        }
        const unsigned n = std::min(max, ready_ - given_);
        std::copy_n(d_ + given_, n, out);
        given_ += n;
        if (given_ == ready_) held_ = ready_ = given_ = 0;
        return n;
    }
    static constexpr unsigned CAP = 64;

private:
    Done d_[CAP];
    unsigned held_ = 0, ready_ = 0, given_ = 0;
    double since_ = 0;
};

// Completes every command on the next reap, moving no data: the arbiter's own cost without a drive (tests, ARB_NULL).
struct NullIssuer : Issuer {
    std::vector<Cmd> q;
    size_t head = 0;
    bool submit(const Cmd& c, double) override { q.push_back(c); return true; }
    unsigned reap(Done* out, unsigned max, double) override
    {
        unsigned n = 0;
        for (; n < max && head < q.size(); n++) out[n] = Done{q[head++], 0, 0};
        if (head == q.size()) q.clear(), head = 0;
        return n;
    }
    unsigned errors() const override { return 0; }
};

enum class Kind { CpuP2P, Resident, Stream };

// idle_cores: cores no tenant uses now; rate: commands/s the node needs. shortcut: 3 M/s per core is one host's
// measured CPU issuer rate (41 GB/s at 16 KiB on one thread per drive), recalibrate per platform.
inline Kind choose(double idle_cores, double rate)
{
    return idle_cores * 3e6 >= rate ? Kind::CpuP2P : Kind::Resident;
}

// Moves commands from the arbiter to the issuer and completions back; one call per poll of the issue loop.
// `notify` hands each completion back to its tenant (the tenant ring's completion side).
// Q: a Wfq, or DriveQueues (one Wfq per drive) for an issuer of several drives.
template <class Q, class Notify> void step(Q& q, Issuer& is, double now_ns, Notify&& notify)
{
    // Not initialised: reap writes every entry it returns. `Done d[64]` zeroed 4.6 KiB on every poll, idle ones included.
    union Buf { Buf() {} Done d[64]; } buf;
    Done* const d = buf.d;
    for (unsigned n; (n = is.reap(d, 64, now_ns)) > 0;)
        for (unsigned i = 0; i < n; i++) {
            q.done(d[i].c.tenant, d[i].c, d[i].observed_ns);
            notify(d[i]);
        }
    bool sent = false;
    for (Cmd c; q.pick(now_ns, c); sent = true)
        if (!is.submit(c, now_ns))
            throw std::runtime_error("arbiter: issuer full below the arbiter's depth");  // depth must fit the queues
    if (sent) is.kick();
}

// requests refused; completions a ring could not take because its tenant broke the ring's indices; completions handed
// back (rejections included)
struct TenantStats { unsigned long long rejected = 0, lost = 0, completed = 0; };

// Reorders out-of-order completions back into submission sequence so multi-wave ring waits (d_cpl_tail >= next)
// never observe Wave k+1 before Wave k has landed. Capacity N matches TenantRings<N>.
template <unsigned N> struct CommitRing {
    static_assert(N > 0 && (N & (N - 1)) == 0, "CommitRing capacity must be non-zero power of two");
    std::array<Cpl, N> slot{};
    std::array<uint8_t, N> ready{};
    uint64_t next_seq = 0;
    uint64_t head = 0;

    bool has_room() const { return (next_seq - head) < N; }
    uint64_t assign()
    {
        if (!has_room()) throw std::logic_error("CommitRing: full");
        return next_seq++;
    }

    unsigned commit(uint64_t seq, const Cpl& c, Ring<Cpl, N>& cpl)
    {
        const uint64_t outstanding = next_seq - head;
        const uint64_t off = seq - head;
        if (off >= outstanding) throw std::logic_error("CommitRing: sequence out of range");
        const size_t pos = static_cast<size_t>(seq & (N - 1));
        if (ready[pos]) throw std::logic_error("CommitRing: duplicate sequence commit");
        if (off != 0) {
            slot[pos] = c;
            ready[pos] = 1;
            return 0;
        }

        const uint64_t cpl_head = cpl.head.load(std::memory_order_acquire);
        const uint64_t cpl_tail = cpl.tail.load(std::memory_order_relaxed);
        uint64_t pushed = 0;
        unsigned lost = 0;
        if (cpl_tail - cpl_head < N) {
            cpl.slot[cpl_tail & (N - 1)] = c;
            ++pushed;
        } else {
            ++lost;
        }
        ++head;
        while (head != next_seq) {
            const size_t hpos = static_cast<size_t>(head & (N - 1));
            if (!ready[hpos]) break;
            ready[hpos] = 0;
            if ((cpl_tail + pushed) - cpl_head < N) {
                cpl.slot[(cpl_tail + pushed) & (N - 1)] = slot[hpos];
                ++pushed;
            } else {
                ++lost;
            }
            ++head;
        }
        if (pushed) cpl.tail.store(cpl_tail + pushed, std::memory_order_release);
        return lost;
    }
};

namespace detail {

// owed(i): requests taken from tenant i whose completion is not in its ring yet.
template <unsigned N, class Q, class OwedFn, class AssignFn, class CommitFn, class FlushFn>
unsigned serve_loop(const std::vector<TenantRings<N>*>& t, const Extents& ex, Q& q, Issuer& is, double now_ns,
                    OwedFn&& owed, AssignFn&& assign, CommitFn&& commit, FlushFn&& flush)
{
    unsigned moved = 0;
    Req reqs[64];
    for (uint32_t i = 0; i < t.size(); i++) {
        if (!t[i]) continue;
        const uint64_t unread = t[i]->cpl.tail.load(std::memory_order_relaxed) - t[i]->cpl.head.load(std::memory_order_acquire);
        uint64_t used = unread > N ? N : owed(i) + unread;  // bogus indices (unread > N) read none
        while (used < N) {
            const unsigned want = static_cast<unsigned>(std::min<uint64_t>(64, N - used));
            const unsigned got = t[i]->req.pop_batch(reqs, want);
            if (!got) break;
            used += got;
            moved += got;
            for (unsigned j = 0; j < got; j++) {
                Cmd c;
                const bool valid = ex.command(i, reqs[j], c);
                c.seq = assign(i);
                if (!valid || !q.enqueue(c)) commit(i, c.seq, Cpl{reqs[j].tag, REJECTED}, true);
            }
        }
    }
    step(q, is, now_ns, [&](const Done& d) {
        moved++;
        if (t[d.c.tenant]) commit(d.c.tenant, d.c.seq, Cpl{d.c.tag, d.status}, false);
    });
    flush();
    return moved;
}

template <unsigned N> struct CplStager {
    uint32_t tid[64];
    Cpl cpl[64];
    uint64_t dirty = 0;
    unsigned n = 0;
    bool overflow_tid = false;
    void push(uint32_t i, const Cpl& c, const std::vector<TenantRings<N>*>& t, std::vector<TenantStats>& st)
    {
        tid[n] = i;
        cpl[n] = c;
        if (i < 64) dirty |= (1ull << i);
        else overflow_tid = true;
        if (++n == 64) flush(t, st);
    }
    void flush(const std::vector<TenantRings<N>*>& t, std::vector<TenantStats>& st)
    {
        if (!n) return;
        if (n == 1 || (!overflow_tid && arch::blsr64(dirty) == 0)) {
            const uint32_t i = tid[0];
            st[i].completed += n;
            unsigned fail = 0;
            for (unsigned k = 0; k < n; k++) fail += (cpl[k].status != 0);
            if (fail) t[i]->failed.fetch_add(fail, std::memory_order_relaxed);  // seen before cpl.tail release
            st[i].lost += (n - t[i]->cpl.push_batch(cpl, n));
            n = 0;
            dirty = 0;
            overflow_tid = false;
            return;
        }
        flush_multi(t, st);
    }

private:
    __attribute__((noinline)) void flush_multi(const std::vector<TenantRings<N>*>& t, std::vector<TenantStats>& st)
    {
        if (!overflow_tid) {  // O(n + popcnt) two-pass counting scatter across active tenants
            uint8_t cnt[64];
            uint8_t fail_cnt[64];
            uint8_t off[64];
            uint8_t start[64];
            Cpl tmp[64];
            for (uint64_t m = dirty; m; m = arch::blsr64(m)) {
                const uint32_t i = arch::ctz64(m);
                cnt[i] = 0;
                fail_cnt[i] = 0;
            }
            for (unsigned k = 0; k < n; k++) {
                const uint32_t i = tid[k];
                cnt[i]++;
                fail_cnt[i] += static_cast<uint8_t>(cpl[k].status != 0);
            }
            uint8_t pos = 0;
            for (uint64_t m = dirty; m; m = arch::blsr64(m)) {
                const uint32_t i = arch::ctz64(m);
                start[i] = pos;
                off[i] = pos;
                pos += cnt[i];
            }
            for (unsigned k = 0; k < n; k++) tmp[off[tid[k]]++] = cpl[k];
            for (uint64_t m = dirty; m; m = arch::blsr64(m)) {
                const uint32_t i = arch::ctz64(m);
                const unsigned m_cnt = cnt[i];
                st[i].completed += m_cnt;
                if (fail_cnt[i]) t[i]->failed.fetch_add(fail_cnt[i], std::memory_order_relaxed);
                st[i].lost += (m_cnt - t[i]->cpl.push_batch(&tmp[start[i]], m_cnt));
            }
            n = 0;
            dirty = 0;
            return;
        }
        uint64_t rem = (n == 64) ? ~0ull : ((1ull << n) - 1ull);
        Cpl tmp[64];
        while (rem) {
            const unsigned a = arch::ctz64(rem);
            const uint32_t i = tid[a];
            unsigned m = 0, fail = 0;
            for (uint64_t scan = rem; scan; scan = arch::blsr64(scan)) {
                const unsigned b = arch::ctz64(scan);
                if (tid[b] == i) {
                    rem &= ~(1ull << b);
                    tmp[m++] = cpl[b];
                    fail += (cpl[b].status != 0);
                }
            }
            st[i].completed += m;
            if (fail) t[i]->failed.fetch_add(fail, std::memory_order_relaxed);  // seen before cpl.tail release
            st[i].lost += (m - t[i]->cpl.push_batch(tmp, m));
        }
        n = 0;
        dirty = 0;
        overflow_tid = false;
    }
};

}  // namespace detail

// One poll of the arbiter: tenants' requests become commands (or REJECTED completions), the arbiter schedules them, the
// issuer sends them, completions go back to the tenants' rings. t[i] null: tenant i is gone. A request is taken only
// while the tenant's completion ring has room for its completion besides those still owed, so no completion finds the
// ring full: a tenant that stops reaping stops being read, loses nothing and holds no one else up. At most N requests are
// read from a tenant per poll and fewer than N are owed to it, so one that floods its ring (or writes a bogus tail)
// cannot hold the loop or grow the server's memory. Returns the requests taken plus the completions handed back (0: an
// idle poll).
template <unsigned N, class Q>
unsigned serve(const std::vector<TenantRings<N>*>& t, const Extents& ex, Q& q, Issuer& is, double now_ns, std::vector<TenantStats>& st)
{
    detail::CplStager<N> cs;
    return detail::serve_loop(
        t, ex, q, is, now_ns,
        [&](uint32_t i) { return uint64_t{q.queued(i) + q.inflight(i)}; },  // completions are pushed as they are reaped
        [](uint32_t) { return uint64_t{0}; },
        [&](uint32_t i, uint64_t, const Cpl& c, bool rejected) {
            if (rejected) st[i].rejected++;
            cs.push(i, c, t, st);
        },
        [&]() { if (cs.n) cs.flush(t, st); });
}

// Variant of serve() that commits completions into t[i]->cpl strictly in submission order via CommitRing<N>.
template <unsigned N, class Q>
unsigned serve_ordered(const std::vector<TenantRings<N>*>& t, const Extents& ex, Q& q, Issuer& is, double now_ns,
                       std::vector<TenantStats>& st, std::vector<CommitRing<N>>& cr)
{
    if (cr.size() < t.size()) throw std::invalid_argument("serve_ordered: CommitRing count < tenant count");
    return detail::serve_loop(
        t, ex, q, is, now_ns,
        [&](uint32_t i) { return cr[i].next_seq - cr[i].head; },  // queued, in flight, or held for an earlier one
        [&](uint32_t i) { return cr[i].assign(); },
        [&](uint32_t i, uint64_t seq, const Cpl& c, bool rejected) {
            if (rejected) st[i].rejected++;
            st[i].completed++;
            if (c.status) t[i]->failed.fetch_add(1, std::memory_order_relaxed);
            st[i].lost += cr[i].commit(seq, c, t[i]->cpl);
        },
        []() {});
}

}  // namespace xmem::arbiter
