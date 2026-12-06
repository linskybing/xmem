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
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "extent.h"
#include "wfq.h"

namespace xmem::arbiter {

struct Done { Cmd c; double observed_ns = 0; uint16_t status = 0; };  // a completion: the command, dispatch -> completion, NVMe status

struct Issuer {
    virtual ~Issuer() = default;
    virtual bool submit(const Cmd& c, double now_ns) = 0;    // false: the queue is full now
    virtual void flush_submit() {}                            // push queued submissions (e.g., BAR0 doorbell)
    virtual unsigned reap(Done* out, unsigned max, double now_ns) = 0;  // completions since the last call
    virtual void flush_completions() {}                       // order prior DMA writes before publishing completions
    virtual unsigned errors() const = 0;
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
template <class Notify> void step(Wfq& q, Issuer& is, double now_ns, Notify&& notify)
{
    Done d[64];
    for (unsigned n; (n = is.reap(d, 64, now_ns)) > 0;)
        for (unsigned i = 0; i < n; i++) {
            q.done(d[i].c.tenant, d[i].c, d[i].observed_ns);
            notify(d[i]);
        }
    bool submitted = false;
    for (Cmd c; q.pick(now_ns, c);) {
        if (!is.submit(c, now_ns))
            throw std::runtime_error("arbiter: issuer full below the arbiter's depth");  // depth must fit the queues
        submitted = true;
    }
    if (submitted) is.flush_submit();
}

struct TenantStats { unsigned long long rejected = 0, lost = 0; };  // requests refused; completions a full ring lost

// Reorders out-of-order completions back into submission sequence so multi-wave ring waits (d_cpl_tail >= next)
// never observe Wave k+1 before Wave k has landed. Capacity N matches TenantRings<N>.
// Orders out-of-order completions by sequence number per tenant and supports batched publication to Ring<Cpl, N>.
template <unsigned N> struct CommitRing {
    static_assert(N > 0 && (N & (N - 1)) == 0, "CommitRing capacity must be non-zero power of two");
    uint32_t publish_batch = 1;
    std::array<Cpl, N> slot{};
    std::array<uint8_t, N> ready{};
    uint64_t next_seq = 0;
    uint64_t head = 0;
    uint64_t published = 0;

    bool has_room() const { return (next_seq - published) < N; }
    uint64_t assign()
    {
        if (!has_room()) throw std::logic_error("CommitRing: full");
        return next_seq++;
    }

    uint64_t pending() const { return head - published; }

    bool should_publish() const
    {
        const uint64_t pend = head - published;
        if (pend == 0) return false;
        const uint64_t batch = publish_batch ? publish_batch : 1U;
        return pend >= batch || head == next_seq || (next_seq - published) * 2 >= N;
    }

    void stage(uint64_t seq, const Cpl& c)
    {
        const uint64_t outstanding = next_seq - head;
        const uint64_t off = seq - head;
        if (off >= outstanding) throw std::logic_error("CommitRing: sequence out of range");
        const size_t pos = static_cast<size_t>(seq & (N - 1));
        if (ready[pos]) throw std::logic_error("CommitRing: duplicate sequence commit");
        slot[pos] = c;
        ready[pos] = 1;
        if (off != 0) return;
        while (head != next_seq) {
            const size_t hpos = static_cast<size_t>(head & (N - 1));
            if (!ready[hpos]) break;
            ready[hpos] = 0;
            ++head;
        }
    }

    unsigned publish(Ring<Cpl, N>& cpl)
    {
        if (published == head) return 0;
        const uint64_t cpl_head = cpl.head.load(std::memory_order_acquire);
        const uint64_t cpl_tail = cpl.tail.load(std::memory_order_relaxed);
        uint64_t pushed = 0;
        unsigned lost = 0;
        while (published != head) {
            const size_t ppos = static_cast<size_t>(published & (N - 1));
            if ((cpl_tail + pushed) - cpl_head < N) {
                cpl.slot[(cpl_tail + pushed) & (N - 1)] = slot[ppos];
                ++pushed;
            } else {
                ++lost;
            }
            ++published;
        }
        if (pushed) cpl.tail.store(cpl_tail + pushed, std::memory_order_release);
        return lost;
    }

    unsigned commit(uint64_t seq, const Cpl& c, Ring<Cpl, N>& cpl)
    {
        stage(seq, c);
        return publish(cpl);
    }
};

namespace detail {

struct StagedCpl {
    uint32_t tenant;
    Cpl cpl;
};

template <unsigned N, class HasRoomFn, class AssignFn, class RejectFn, class ReapFn>
void serve_loop(const std::vector<TenantRings<N>*>& t, const Extents& ex, Wfq& q, Issuer& is, double now_ns,
                std::vector<TenantStats>& st, HasRoomFn&& has_room, AssignFn&& assign, RejectFn&& on_reject, ReapFn&& on_reap)
{
    for (uint32_t i = 0; i < t.size(); i++) {
        Req r;
        for (unsigned k = 0; t[i] && k < N && q.queued(i) < N && has_room(i) && t[i]->req.pop(r); k++) {
            const uint64_t seq = assign(i);
            Cmd c;
            if (!ex.command(i, r, c)) {
                st[i].rejected++;
                on_reject(i, seq, Cpl{r.tag, REJECTED}, t[i]->cpl);
                continue;
            }
            c.seq = seq;
            if (!q.enqueue(c)) {
                st[i].rejected++;
                on_reject(i, seq, Cpl{r.tag, REJECTED}, t[i]->cpl);
            }
        }
    }
    step(q, is, now_ns, [&](const Done& d) {
        if (t[d.c.tenant]) on_reap(d);
    });
}

}  // namespace detail

// One poll of the arbiter: tenants' requests become commands (or REJECTED completions), the arbiter schedules them, the
// issuer sends them, completions go back to the tenants' rings. t[i] null: tenant i is gone. Each tenant gets at most N
// requests read per poll and at most N queued, so one that floods its ring (or writes a bogus tail) cannot hold the loop
// or grow the server's memory; a completion its full ring cannot take is lost and counted, never waited for.
template <unsigned N>
void serve(const std::vector<TenantRings<N>*>& t, const Extents& ex, Wfq& q, Issuer& is, double now_ns, std::vector<TenantStats>& st)
{
    thread_local std::vector<detail::StagedCpl> reaped;
    reaped.clear();
    detail::serve_loop(
        t, ex, q, is, now_ns, st,
        [](uint32_t) { return true; },
        [](uint32_t) { return uint64_t{0}; },
        [&](uint32_t i, uint64_t, const Cpl& c, Ring<Cpl, N>& cpl) { st[i].lost += unsigned{!cpl.push(c)}; },
        [&](const Done& d) { reaped.push_back(detail::StagedCpl{d.c.tenant, Cpl{d.c.tag, d.status}}); });
    if (reaped.empty()) return;
    is.flush_completions();
    for (const detail::StagedCpl& sc : reaped) {
        if (TenantRings<N>* r = t[sc.tenant]) st[sc.tenant].lost += unsigned{!r->cpl.push(sc.cpl)};
    }
}

// Variant of serve() that commits completions into t[i]->cpl strictly in submission order via CommitRing<N>.
template <unsigned N>
void serve_ordered(const std::vector<TenantRings<N>*>& t, const Extents& ex, Wfq& q, Issuer& is, double now_ns,
                   std::vector<TenantStats>& st, std::vector<CommitRing<N>>& cr)
{
    if (cr.size() < t.size()) throw std::invalid_argument("serve_ordered: CommitRing count < tenant count");
    detail::serve_loop(
        t, ex, q, is, now_ns, st,
        [&](uint32_t i) { return cr[i].has_room(); },
        [&](uint32_t i) { return cr[i].assign(); },
        [&](uint32_t i, uint64_t seq, const Cpl& c, Ring<Cpl, N>&) { cr[i].stage(seq, c); },
        [&](const Done& d) { cr[d.c.tenant].stage(d.c.seq, Cpl{d.c.tag, d.status}); });
    bool any_ready = false;
    for (uint32_t i = 0; i < t.size(); ++i) {
        if (t[i] && cr[i].should_publish()) {
            any_ready = true;
            break;
        }
    }
    if (!any_ready) return;
    is.flush_completions();
    for (uint32_t i = 0; i < t.size(); ++i) {
        if (t[i] && cr[i].should_publish()) st[i].lost += cr[i].publish(t[i]->cpl);
    }
}

}  // namespace xmem::arbiter
