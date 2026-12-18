// An NVMe queue pair driven by a host thread, the read and write commands it posts, and the controller's doorbells mapped
// from BAR0. The GPU builds its commands itself (nvme.cuh: 16-byte stores, which matter over PCIe).
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "xmem/nvme/doorbell.h"
#include "xmem/nvme/opcode.h"

namespace xmem {

// Fills the zeroed SQ entry e: opcode op (read or write) as command id cid, nlb logical blocks from lba, data at the
// PRPs prp1 and prp2.
inline void nvme_rw_entry(uint32_t* e, uint8_t op, unsigned cid, uint32_t nsid, uint64_t prp1, uint64_t prp2, uint64_t lba,
                          uint32_t nlb)
{
    e[0] = uint32_t(op) | cid << 16;
    e[1] = nsid;
    e[6] = uint32_t(prp1), e[7] = uint32_t(prp1 >> 32);
    e[8] = uint32_t(prp2), e[9] = uint32_t(prp2 >> 32);
    e[10] = uint32_t(lba), e[11] = uint32_t(lba >> 32);
    e[12] = nlb - 1;
}

// An SQ of Depth 64-byte entries in host memory and a CQ of Depth 16-byte entries (in host memory unless the thread
// never reaps), doorbells written through Db (BAR0, or a counter in tests), CQ entries read through Cq (a counting view
// in tests). The caller keeps at most Depth - 1 commands outstanding (its command ids), so entries added between two
// kicks never reach one the controller has not fetched, and the tail never comes back to the value last written.
template <unsigned Depth, class Db = volatile uint32_t, class Cq = const volatile uint32_t*> struct queue_pair {
    uint32_t* sq = nullptr;
    Cq cq{};
    Db *sq_db = nullptr, *cq_db = nullptr;
    unsigned tail = 0, rung = 0, head = 0, phase = 1;  // rung: the SQ tail last written to the doorbell
    unsigned freed = 0;            // oldest(): the SQ entry of the oldest command it has not given out
    unsigned long long reads = 0;  // CQ entries reap() loaded, those not posted yet included

    // The next SQ entry, zeroed; the controller fetches it only after kick().
    uint32_t* entry()
    {
        uint32_t* e = sq + 16ul * tail;
        memset(e, 0, 64);
        tail = (tail + 1) % Depth;
        return e;
    }
    // One doorbell write for every entry added since the last kick, after they are all in memory.
    void kick()
    {
        if (tail == rung)
            return;
        std::atomic_thread_fence(std::memory_order_release);
        rung = tail;
        *sq_db = tail;
    }
    // Loads the next CQ entry's DW3; when it is posted, moves the head past it (ack() tells the controller) and
    // returns true. Reads after a true return see the command's data.
    bool next(uint32_t& dw3)
    {
        dw3 = cq[head * 4 + 3];
        if ((dw3 >> 16 & 1) != phase)
            return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (++head == Depth)
            head = 0, phase ^= 1;
        return true;
    }
    // One CQ head doorbell write for the entries next() moved past.
    void ack() { *cq_db = head; }
    // f(command id, status) for each new completion in order, at most max, then one CQ head doorbell write.
    template <class F> unsigned reap(unsigned max, F&& f)
    {
        unsigned got = 0;
        uint32_t dw3 = 0;
        for (; got < max && next(dw3); got++)
            f(dw3 & 0xffff, uint16_t(dw3 >> 17));
        reads += got + (got < max);
        if (got)
            ack();
        return got;
    }
    // f(command id) for each of the n oldest commands not given out before, read from their SQ entries: the relay arm
    // frees a wave's ids by count, its CQ entries unread.
    template <class F> void oldest(unsigned n, F&& f)
    {
        if (n > (tail + Depth - freed) % Depth)
            throw std::logic_error("queue pair: more ids freed than commands added");
        for (; n; n--, freed = (freed + 1) % Depth)
            f(sq[16ul * freed] >> 16);
    }
    // Moves the head past n completions without reading them (the relay arm: its CQ is in GPU memory), then one CQ
    // head doorbell write.
    void release(unsigned n)
    {
        const uint64_t p = (position() + n) % (2 * Depth);
        head = unsigned(p % Depth), phase = p < Depth;
        if (n)
            ack();
    }
    // Ring position of the next completion, modulo two laps (the phase tells which): cq_mark_at's argument.
    uint64_t position() const { return head + (phase ? 0 : Depth); }
};

// Zeroed, page-aligned host memory for the queues and PRP lists a drive writes. mmap'd: freed while xmem.ko still pins
// it (a queue the kernel could not delete), its pages stay with the kernel instead of going back to this process.
class queue_memory {
public:
    queue_memory() = default;
    explicit queue_memory(size_t len) : len_(len)
    {
        if (!len)
            throw std::invalid_argument("xmem: queue memory of 0 bytes");
        void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            throw std::runtime_error("xmem: queue memory (" + std::to_string(len) + " B): " + strerror(errno));
        p_ = static_cast<uint8_t*>(p);
    }
    queue_memory(queue_memory&& o) noexcept : p_(std::exchange(o.p_, nullptr)), len_(std::exchange(o.len_, 0)) {}
    queue_memory& operator=(queue_memory&& o) noexcept
    {
        if (this != &o) {
            reset();
            p_ = std::exchange(o.p_, nullptr), len_ = std::exchange(o.len_, 0);
        }
        return *this;
    }
    queue_memory(const queue_memory&) = delete;
    queue_memory& operator=(const queue_memory&) = delete;
    ~queue_memory() { reset(); }
    uint8_t* get() const { return p_; }
    size_t size() const { return len_; }

private:
    void reset() noexcept
    {
        if (p_ && munmap(p_, len_) != 0)
            perror("xmem: munmap of queue memory");
        p_ = nullptr, len_ = 0;
    }
    uint8_t* p_ = nullptr;
    size_t len_ = 0;
};

// A controller's doorbells mapped from BAR0 (offset XMEM_DB0) for queue ids below end_q; the caller unmaps base.
struct doorbells {
    uint8_t* base = nullptr;
    size_t len = 0;
    uint32_t stride = 0;  // bytes between doorbells (CAP.DSTRD)
    volatile uint32_t* sq(unsigned qid) const { return reinterpret_cast<volatile uint32_t*>(base + 2ul * qid * stride); }
    volatile uint32_t* cq(unsigned qid) const { return reinterpret_cast<volatile uint32_t*>(base + (2ul * qid + 1) * stride); }
};

// resource0: the controller's BAR0 file in sysfs.
inline doorbells map_doorbells(const std::string& resource0, unsigned end_q)
{
    const int r = open(resource0.c_str(), O_RDWR | O_SYNC);
    void* regs = r < 0 ? MAP_FAILED : mmap(nullptr, 4096, PROT_READ, MAP_SHARED, r, 0);
    if (regs == MAP_FAILED) {
        const int e = errno;
        if (r >= 0)
            close(r);
        throw std::runtime_error("xmem: map " + resource0 + ": " + strerror(e));
    }
    doorbells d;
    d.stride = 4u << (((const volatile uint64_t*) regs)[0] >> 32 & 0xf);
    munmap(regs, 4096);
    d.len = ((2ul * end_q + 2) * d.stride + 4095) / 4096 * 4096;
    void* base = mmap(nullptr, d.len, PROT_READ | PROT_WRITE, MAP_SHARED, r, XMEM_DB0);
    const int e = errno;
    close(r);
    if (base == MAP_FAILED)
        throw std::runtime_error("xmem: map the doorbells of " + resource0 + ": " + strerror(e));
    d.base = static_cast<uint8_t*>(base);
    return d;
}

}  // namespace xmem
