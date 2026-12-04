// GPU-built NVMe I/O: any GPU thread submits a command on a queue pair and waits for it.
// SQ: one 4 KiB page of host RAM (the SSD fetches it); CQ: VRAM (the SSD writes it, the GPU
// polls locally); doorbells: NVMe BAR0 mapped into the GPU.
#pragma once
#include <cstdint>

#include "xmem/cuda_compat.h"

namespace xmem {

constexpr unsigned QD = 64;        // entries per queue: one 4 KiB SQ page
constexpr unsigned IDS = QD - 1;   // command ids; QD - 1 in flight keeps the ring from filling
constexpr unsigned TIMEOUT = ~0u;  // status: no completion in time; the SSD may still run the command
constexpr unsigned IN_FLIGHT = 1, NO_TAKER = 2, DONE = 4;  // done[id]: see nvme_queue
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
    unsigned done[IDS];            // per id: DONE * completions, + IN_FLIGHT while a command is out, + NO_TAKER if it
                                   // is one nobody takes (see nvme_submit, result)
    unsigned status[IDS];
    unsigned free[IDS];            // generation allowed to use the id next
    unsigned* result[IDS];         // per id: where the reaper leaves status + 1 of a NO_TAKER command
    int dead;                      // set by a timeout: later commands fail at once (see timed_out)
};

template <class T> __device__ inline T vload(const T& x) { return *(const volatile T*) &x; }

// Takes the new completions, at most QD - 1 (as many as a controller may post past the head doorbell, so one call ends
// even with a controller that ignores the doorbell); caller holds cq_lock.
__device__ inline void nvme_reap(nvme_queue& q)
{
    unsigned h = vload(q.cq_head), n = 0;
    for (; n < QD - 1; h++, n++) {
        const uint32_t dw3 = q.cq[h % QD * 4 + 3];
        if ((dw3 >> 16 & 1) == (h / QD & 1))  // phase still from the previous pass
            break;
        const unsigned id = dw3 & 0xffff, d = id < IDS ? vload(q.done[id]) : 0;
        // No command of this queue, or none out under that id (never sent, or completed already): the controller
        // cannot be trusted, the queue is dead (see timed_out).
        if (!(d & IN_FLIGHT)) {
            atomicExch(&q.dead, 1);
            break;
        }
        if (d & NO_TAKER)
            *(volatile unsigned*) vload(q.result[id]) = (dw3 >> 17) + 1;
        else
            *(volatile unsigned*) &q.status[id] = dw3 >> 17;
        __threadfence();
        *(volatile unsigned*) &q.done[id] = (d | IN_FLIGHT | NO_TAKER) + 1;
        if (d & NO_TAKER) {  // the id is free at once: its sender takes nothing
            __threadfence();  // the mark above lands before the next command's
            atomicAdd(&q.free[id], 1u);
        }
    }
    if (n) {
        *(volatile unsigned*) &q.cq_head = h;
        *q.cq_db = h % QD;  // the entries were read already: no fence needed before freeing them
    }
    __threadfence();
}

// Takes the new completions unless another thread is doing so; false then. The lock is taken with acquire: cq_head
// and the entries are read after the previous holder's writes.
__device__ inline bool nvme_try_reap(nvme_queue& q)
{
    if (vload(q.cq_lock) || cas_acquire(&q.cq_lock, 0, 1))  // test, then test-and-set
        return false;
    nvme_reap(q);
    atomicExch(&q.cq_lock, 0);
    return true;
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
// and ring slot are never freed, so nothing else is sent on it (a reset of the controller would be needed).
__device__ inline unsigned timed_out(nvme_queue& q)
{
    atomicExch(&q.dead, 1);
    __threadfence();  // seen before a caller holding sq_lock releases it
    return TIMEOUT;
}

// The next command's ring position, once its id is free (the id's previous command consumed); NO_POS when the queue
// timed out before or meanwhile. That command may be one nobody takes (see nvme_submit, result) whose sender computes
// or waits for this thread, so a thread waiting here takes completions: no thread waits for something that only a
// thread waiting for it would free. A step of its own so that callers wait before they work out the command's fields:
// the wait then holds fewer registers (the cache's kernels sit where a few more cost them a block per SM).
constexpr unsigned long long NO_POS = ~0ull;
__device__ inline unsigned long long nvme_claim(nvme_queue& q)
{
    if (vload(q.dead))
        return NO_POS;
    const unsigned long long pos = atomicAdd(&q.ticket, 1ull);
    const unsigned id = pos % IDS, gen = pos / IDS;
    const uint64_t t0 = now();
    while (vload(q.free[id]) != gen) {  // checked again after every reap, before the deadline
        if (now() - t0 > TIMEOUT_NS || vload(q.dead)) {
            timed_out(q);  // its ring entry is never written: nothing after it is published
            return NO_POS;
        }
        nvme_try_reap(q);
    }
    return pos;
}

// First half of a command (nblocks in LBA units, at most 65536) at pos from nvme_claim: writes its entry and publishes
// it. Returns pos for nvme_take, or NO_POS when it was never sent (pos is NO_POS, or the queue timed out before this
// entry was published). A kernel may end between the halves, so nothing has to stay on an SM while the SSD works.
// result: for a command nobody takes (AGILE's rule that an issuer holds no queue resource across its I/O): whoever
// reaps its completion stores status + 1 there (zero it first; see nvme_result) and frees its id.
__device__ inline unsigned long long nvme_submit(nvme_queue& q, unsigned long long pos, uint32_t nsid, uint8_t op,
                                                 uint64_t lba, unsigned nblocks, uint64_t prp1, uint64_t prp2,
                                                 unsigned* result = nullptr)
{
    if (pos == NO_POS)
        return NO_POS;
    const unsigned id = pos % IDS, gen = pos / IDS;
    const uint64_t t0 = now();
    if (result)
        *(unsigned* volatile*) &q.result[id] = result;
    *(volatile unsigned*) &q.done[id] = DONE * gen + IN_FLIGHT + (result ? NO_TAKER : 0);

    uint4* e = q.sq + pos % QD * 4;
    e[0] = make_uint4(op | id << 16, nsid, 0, 0);
    e[1] = make_uint4(0, 0, (uint32_t) prp1, prp1 >> 32);
    e[2] = make_uint4((uint32_t) prp2, prp2 >> 32, (uint32_t) lba, lba >> 32);
    e[3] = make_uint4(nblocks - 1, 0, 0, 0);
    // The publisher's system fence is cumulative: it covers this entry before the doorbell for PTX observers. Whether the
    // SSD's fetch obeys it is a hardware question (accepted: nvme_soft and the real-SSD runs never saw a stale entry; a
    // system fence here would cost every command).
    __threadfence();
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
    while (vload(q.done[id]) != DONE * (gen + 1)) {  // checked again after every reap, before the deadline
        if (now() - t0 > TIMEOUT_NS)
            return timed_out(q);
        if (!nvme_try_reap(q))
            __nanosleep(128);
    }
    __threadfence();  // status after done
    const unsigned s = vload(q.status[id]);
    __threadfence();
    atomicExch(&q.free[id], gen + 1);
    return s;
}

// Second half of a command submitted with result: its status once reaped, or TIMEOUT.
__device__ inline unsigned nvme_result(nvme_queue& q, const unsigned* result)
{
    const uint64_t t0 = now();
    unsigned s;
    while (!(s = vload(*result))) {  // checked again after every reap, before the deadline
        if (now() - t0 > TIMEOUT_NS)
            return timed_out(q);
        if (!nvme_try_reap(q))
            __nanosleep(128);
    }
    return s - 1;
}

// One command, waited for in place; returns the NVMe status, TIMEOUT (sent, not completed in time) or NOT_SENT.
__device__ inline unsigned nvme_io(nvme_queue& q, uint32_t nsid, uint8_t op, uint64_t lba, unsigned nblocks,
                                   uint64_t prp1, uint64_t prp2)
{
    const unsigned long long pos = nvme_submit(q, nvme_claim(q), nsid, op, lba, nblocks, prp1, prp2);
    return pos == NO_POS ? NOT_SENT : nvme_take(q, pos);
}

}  // namespace xmem
