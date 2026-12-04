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
    virtual unsigned reap(Done* out, unsigned max, double now_ns) = 0;  // completions since the last call
    virtual unsigned errors() const = 0;
};

enum class Kind { CpuP2P, Resident, Stream };

// idle_cores: cores no tenant uses now; rate: commands/s the node needs. shortcut: 3 M/s per core is the H100 box's
// measured CPU issuer rate (EXP-H2: 41 GB/s at 16 KiB on one thread per drive), recalibrate per platform.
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
    for (Cmd c; q.pick(now_ns, c);)
        if (!is.submit(c, now_ns))
            throw std::runtime_error("arbiter: issuer full below the arbiter's depth");  // depth must fit the queues
}

struct TenantStats { unsigned long long rejected = 0, lost = 0; };  // requests refused; completions a full ring lost

// One poll of the arbiter: tenants' requests become commands (or REJECTED completions), the arbiter schedules them, the
// issuer sends them, completions go back to the tenants' rings. t[i] null: tenant i is gone. Each tenant gets at most N
// requests read per poll and at most N queued, so one that floods its ring (or writes a bogus tail) cannot hold the loop
// or grow the server's memory; a completion its full ring cannot take is lost and counted, never waited for.
template <unsigned N>
void serve(const std::vector<TenantRings<N>*>& t, const Extents& ex, Wfq& q, Issuer& is, double now_ns, std::vector<TenantStats>& st)
{
    for (uint32_t i = 0; i < t.size(); i++) {
        Req r;
        for (unsigned k = 0; t[i] && k < N && q.queued(i) < N && t[i]->req.pop(r); k++) {
            Cmd c;
            if (!ex.command(i, r, c) || !q.enqueue(c)) {
                st[i].rejected++;
                st[i].lost += !t[i]->cpl.push({r.tag, REJECTED});
            }
        }
    }
    step(q, is, now_ns, [&](const Done& d) {
        if (TenantRings<N>* r = t[d.c.tenant]) st[d.c.tenant].lost += !r->cpl.push({d.c.tag, d.status});
    });
}

}  // namespace xmem::arbiter
