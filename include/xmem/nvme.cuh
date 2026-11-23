// GPU-built NVMe I/O: any GPU thread submits a command on a queue pair and waits for it.
// SQ: one 4 KiB page of host RAM (the SSD fetches it); CQ: VRAM (the SSD writes it, the GPU
// polls locally); doorbells: NVMe BAR0 mapped into the GPU.
#pragma once
#include <cstdint>

namespace xmem {

constexpr unsigned QD = 64;        // entries per queue: one 4 KiB SQ page
constexpr unsigned IDS = QD - 1;   // command ids; QD - 1 in flight keeps the ring from filling
constexpr unsigned TIMEOUT = ~0u;  // status: no completion in time; the SSD may still run the command
constexpr unsigned NOT_SENT = ~1u; // status: the queue timed out before, so the command was not sent
#ifndef XMEM_TIMEOUT_NS
#define XMEM_TIMEOUT_NS 10'000'000'000ull  // tests set it lower to time commands out quickly
#endif
constexpr uint64_t TIMEOUT_NS = XMEM_TIMEOUT_NS;
enum : uint8_t { NVME_FLUSH = 0x00, NVME_WRITE = 0x01, NVME_READ = 0x02 };

struct nvme_queue {                // in VRAM; zero everything but the pointers
    uint4* sq;                     // QD x 64 B, host RAM mapped into the GPU
    const volatile uint32_t* cq;   // QD x 16 B
    volatile uint32_t* sq_db;
    volatile uint32_t* cq_db;
    unsigned long long ticket;     // next SQ position
    unsigned long long tail;       // next position to publish to the SSD
    unsigned long long ready[QD];  // position + 1 once its entry is written
    unsigned cq_head;              // completions consumed
    int sq_lock, cq_lock;
    unsigned done[IDS];            // completions per id: generation + 1 once done
    unsigned status[IDS];
    unsigned free[IDS];            // generation allowed to use the id next
    int dead;                      // set by a timeout: later commands fail at once (see timed_out)
};

template <class T> __device__ inline T vload(const T& x) { return *(const volatile T*) &x; }

__device__ inline uint64_t now()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Takes every new completion; caller holds cq_lock.
__device__ inline void nvme_reap(nvme_queue& q)
{
    unsigned h = vload(q.cq_head), n = 0;
    for (;; h++, n++) {
        const uint32_t dw3 = q.cq[h % QD * 4 + 3];
        if ((dw3 >> 16 & 1) == (h / QD & 1))  // phase still from the previous pass
            break;
        const unsigned id = dw3 & 0xffff;
        if (id >= IDS) {  // no command of this queue: the controller cannot be trusted, the queue is dead (see timed_out)
            atomicExch(&q.dead, 1);
            break;
        }
        *(volatile unsigned*) &q.status[id] = dw3 >> 17;
        __threadfence();
        *(volatile unsigned*) &q.done[id] = vload(q.done[id]) + 1;
    }
    if (n) {
        *(volatile unsigned*) &q.cq_head = h;
        *q.cq_db = h % QD;  // the entries were read already: no fence needed before freeing them
    }
    __threadfence();
}

// Publishes every contiguously written entry, none once the queue is dead; caller holds sq_lock.
__device__ inline void nvme_publish(nvme_queue& q)
{
    if (vload(q.dead))  // a waiter that gave up on its unpublished entry decided under sq_lock that it is never sent
        return;
    unsigned long long t = vload(q.tail);
    while (vload(q.ready[t % QD]) == t + 1)
        t++;
    if (t != vload(q.tail)) {
        *(volatile unsigned long long*) &q.tail = t;
        __threadfence_system();
        *q.sq_db = t % QD;
    }
    __threadfence();
}

// The queue after a timeout: a command it timed out may still run (the SSD reading or writing its buffer), and its id
// and ring slot are never freed, so nothing else is sent on it (a reset of the controller would be needed). s: what
// the caller returns.
__device__ inline unsigned timed_out(nvme_queue& q, unsigned s = TIMEOUT)
{
    atomicExch(&q.dead, 1);
    __threadfence();  // seen before a caller holding sq_lock releases it
    return s;
}

// First half of a command (nblocks in LBA units, at most 65536): writes its entry and publishes it. Returns its ring
// position for nvme_take, or NO_POS when it was never sent (the queue timed out before, or did before this entry was
// published). A kernel may end between the halves, so nothing has to stay on an SM while the SSD works.
constexpr unsigned long long NO_POS = ~0ull;
__device__ inline unsigned long long nvme_submit(nvme_queue& q, uint32_t nsid, uint8_t op, uint64_t lba, unsigned nblocks,
                                                 uint64_t prp1, uint64_t prp2)
{
    if (vload(q.dead))
        return NO_POS;
    const unsigned long long pos = atomicAdd(&q.ticket, 1ull);
    const unsigned id = pos % IDS, gen = pos / IDS;
    const uint64_t t0 = now();
    while (vload(q.free[id]) != gen)  // the id's previous command has been consumed
        if (now() - t0 > TIMEOUT_NS || vload(q.dead))
            return timed_out(q, 0), NO_POS;  // its ring entry is never written: nothing after it is published

    uint4* e = q.sq + pos % QD * 4;
    e[0] = make_uint4(op | id << 16, nsid, 0, 0);
    e[1] = make_uint4(0, 0, (uint32_t) prp1, prp1 >> 32);
    e[2] = make_uint4((uint32_t) prp2, prp2 >> 32, (uint32_t) lba, lba >> 32);
    e[3] = make_uint4(nblocks - 1, 0, 0, 0);
    __threadfence();  // the publisher's system fence is cumulative: it covers this entry before the doorbell
    atomicExch(&q.ready[pos % QD], pos + 1);
    while ((long long) (vload(q.tail) - pos) <= 0) {
        bool give_up = false;
        if (!vload(q.sq_lock) && atomicCAS(&q.sq_lock, 0, 1) == 0) {  // test, then test-and-set
            nvme_publish(q);
            give_up = (long long) (vload(q.tail) - pos) <= 0 && (vload(q.dead) || now() - t0 > TIMEOUT_NS);
            if (give_up)
                timed_out(q);
            atomicExch(&q.sq_lock, 0);
        } else
            __nanosleep(64);
        if (give_up)  // returning from inside the branch made BFS's warps hang (codegen)
            return NO_POS;
    }
    return pos;
}

// Second half: the NVMe status (0 = success) of the command nvme_submit put at pos, or TIMEOUT (not completed in time).
// It waits only if the completion is not posted yet: after a stream-ordered wait for it (host.h, nvme_wait) it returns
// at once.
__device__ inline unsigned nvme_take(nvme_queue& q, unsigned long long pos)
{
    const unsigned id = pos % IDS, gen = pos / IDS;
    const uint64_t t0 = now();
    while (vload(q.done[id]) != gen + 1) {
        if (!vload(q.cq_lock) && atomicCAS(&q.cq_lock, 0, 1) == 0) {
            nvme_reap(q);
            atomicExch(&q.cq_lock, 0);
        } else
            __nanosleep(128);
        if (now() - t0 > TIMEOUT_NS)
            return timed_out(q);
    }
    const unsigned s = vload(q.status[id]);
    __threadfence();
    atomicExch(&q.free[id], gen + 1);
    return s;
}

// One command, waited for in place; returns the NVMe status, TIMEOUT (sent, not completed in time) or NOT_SENT.
__device__ inline unsigned nvme_io(nvme_queue& q, uint32_t nsid, uint8_t op, uint64_t lba, unsigned nblocks,
                                   uint64_t prp1, uint64_t prp2)
{
    const unsigned long long pos = nvme_submit(q, nsid, op, lba, nblocks, prp1, prp2);
    return pos == NO_POS ? NOT_SENT : nvme_take(q, pos);
}

}  // namespace xmem
