// The host side of the Level A ring (xmem/paths/ring.cuh): GPU lanes post (op, page, slot) entries into a ring in pinned
// host memory; the pump drains each published prefix of up to a path's batch as one round, copies pages between the
// path's slots and the cache's, and writes done words. When the path provides at least two batches of slots, a read
// round's host copy and lane wake-ups overlap the next read round on the device. Protocol: tests/tla/ring.tla.
// No CUDA here: copies between slots use ring_copier (xmem/paths/ring.cuh provides the Copy Engine implementation).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xmem/paths/path.h"

namespace xmem {

enum : uint32_t { RING_READ = 1, RING_WRITE = 2 };
constexpr unsigned RING_FAILED = 0x6;            // status of a move whose round failed every try (below NOT_SENT)
constexpr unsigned long long RING_NONE = ~0ull;  // done word before any round

// One entry per ticket % entries, 64 bytes, in pinned host memory the GPU maps.
struct alignas(64) ring_entry {
    unsigned long long seq;   // t: free for ticket t; t + 1: published by ticket t (the GPU writes it)
    unsigned long long done;  // the last ticket whose move finished here (the pump writes it, after status)
    uint64_t page;
    uint32_t slot, op;        // the cache's slot (L1's, then L2's); RING_READ / RING_WRITE
    uint32_t status;          // 0 or RING_FAILED
};
static_assert(sizeof(ring_entry) == 64, "one entry per 64-byte line");

// Where the pump puts a round's read pages and finds its pages to write: path slot k (at p + k * page, in memory
// `at`) to / from the cache's slot slots[k], for k < n; done when the call returns.
class ring_copier {
public:
    virtual ~ring_copier() = default;
    virtual void started() {}  // on the pump's thread, before its first round (e.g. its CUDA device)
    virtual void into_cache(const uint32_t* slots, size_t n, const uint8_t* p, dest at) = 0;
    virtual void from_cache(const uint32_t* slots, size_t n, uint8_t* p, dest at) = 0;
};

class ring_pump {
public:
    static constexpr int ROUND_TRIES = 3;                     // a failed round is repeated whole (path rule 6)
    static constexpr std::chrono::microseconds SPIN{50};      // idle: spin this long, then sleep
    static constexpr std::chrono::microseconds NAP_MAX{200};  // the longest sleep, doubling from 1 us

    // ring: `entries` entries initialised free (seq = index, done = RING_NONE); w: the path's writing side or null.
    ring_pump(path& p, writable* w, ring_entry* ring, uint32_t entries, ring_copier& copier)
        : path_(p), write_(w), ring_(ring), entries_(entries), copier_(copier)
    {
        const caps& c = p.capabilities();
        pipelined_ = c.slots >= 2;
        const uint64_t per_half = pipelined_ ? c.slots / 2 : c.slots;
        batch_ = std::min<uint64_t>({c.batch, per_half, entries});
        if (!ring || !entries || !batch_)
            throw std::invalid_argument("xmem: ring: a ring, entries and a path batch are required");
        for (int b = 0; b < 2; b++)
            moves_[b].resize(batch_), slots_[b].resize(batch_);
        rounds_by_size_ = std::vector<std::atomic<uint64_t>>(batch_ + 1);
        thread_ = std::thread([this] { loop(); });
    }
    ~ring_pump()
    {
        stop_.store(true, std::memory_order_relaxed);
        thread_.join();
    }
    ring_pump(const ring_pump&) = delete;
    ring_pump& operator=(const ring_pump&) = delete;

    uint32_t batch() const { return static_cast<uint32_t>(batch_); }
    // Rounds of each size so far (index = moves in the round): a mode at 1 means the pump drains per move.
    std::vector<uint64_t> rounds_by_size() const
    {
        std::vector<uint64_t> h;
        for (const auto& v : rounds_by_size_)
            h.push_back(v.load(std::memory_order_relaxed));
        return h;
    }
    std::string error() const  // why the pump stopped early, empty while it runs
    {
        return failed_.load(std::memory_order_acquire) ? why_ : std::string();
    }

private:
    struct pending_round {
        size_t n = 0;
        uint32_t op = 0;
        unsigned long long first = 0;
        int buf = 0;
    };

    ring_entry& at(unsigned long long t) const { return ring_[t % entries_]; }
    bool published(unsigned long long t) const { return __atomic_load_n(&at(t).seq, __ATOMIC_ACQUIRE) == t + 1; }
    uint8_t* slot_base(int buf) const
    {
        return path_.slots() + static_cast<size_t>(buf) * batch_ * path_.capabilities().page_bytes;
    }

    pending_round gather(int buf)
    {
        pending_round r{0, 0, head_, buf};
        while (r.n < batch_ && published(head_ + r.n)) {
            const uint32_t o = at(head_ + r.n).op;
            if (r.n && o != r.op)
                break;
            r.op = o, r.n++;
        }
        if (!r.n)
            return r;
        const uint32_t base = static_cast<uint32_t>(static_cast<size_t>(buf) * batch_);
        for (size_t k = 0; k < r.n; k++) {
            const ring_entry& e = at(head_ + k);
            moves_[buf][k] = {e.page, base + static_cast<uint32_t>(k)};
            slots_[buf][k] = e.slot;
        }
        head_ += r.n;
        return r;
    }

    uint64_t run_round(const pending_round& r, bool already_started, bool write)
    {
        if (already_started) {
            uint64_t failed = path_.wait();
            for (int i = 1; i < ROUND_TRIES && failed; i++) {
                path_.read(moves_[r.buf].data(), r.n);
                failed = path_.wait();
            }
            return failed;
        }
        uint64_t failed = 1;
        for (int i = 0; i < ROUND_TRIES && failed; i++) {
            write ? write_->write(moves_[r.buf].data(), r.n) : path_.read(moves_[r.buf].data(), r.n);
            failed = path_.wait();
        }
        return failed;
    }

    void finish_round(const pending_round& r, uint64_t failed)
    {
        const caps& c = path_.capabilities();
        if (r.op != RING_WRITE && !failed)
            copier_.into_cache(slots_[r.buf].data(), r.n, slot_base(r.buf), c.dest);
        for (size_t k = 0; k < r.n; k++) {
            ring_entry& e = at(r.first + k);
            e.status = failed ? RING_FAILED : 0;
            __atomic_store_n(&e.done, r.first + k, __ATOMIC_RELEASE);  // after the page and the status
        }
        rounds_by_size_[r.n].fetch_add(1, std::memory_order_relaxed);
    }

    void loop()
    {
        try {
            copier_.started();
            auto idle = std::chrono::steady_clock::now();
            auto nap = std::chrono::microseconds(1);
            while (!stop_.load(std::memory_order_relaxed)) {
                pending_round cur = gather(0);
                if (!cur.n) {
                    if (std::chrono::steady_clock::now() - idle < SPIN) {
                        std::this_thread::yield();
                    } else {
                        std::this_thread::sleep_for(nap);
                        nap = std::min(NAP_MAX, nap * 2);
                    }
                    continue;
                }
                bool in_flight = false;
                while (cur.n) {
                    idle = std::chrono::steady_clock::now(), nap = std::chrono::microseconds(1);
                    const bool write = cur.op == RING_WRITE;
                    if (write && !write_) {  // fail read-only write cleanly so waiting lanes do not stall
                        finish_round(cur, 1);
                        cur = gather(cur.buf ^ 1);
                        continue;
                    }
                    if (write)
                        copier_.from_cache(slots_[cur.buf].data(), cur.n, slot_base(cur.buf), path_.capabilities().dest);
                    const uint64_t failed = run_round(cur, in_flight, write);
                    in_flight = false;
                    pending_round next{};
                    if (pipelined_ && !write) {
                        next = gather(cur.buf ^ 1);
                        if (next.n && next.op == RING_READ) {
                            path_.read(moves_[next.buf].data(), next.n);
                            in_flight = true;
                        }
                    }
                    try {
                        finish_round(cur, failed);
                    } catch (...) {
                        if (in_flight)
                            (void) path_.wait();
                        throw;
                    }
                    cur = next;
                }
            }
        } catch (const std::exception& e) {  // the lanes then time out; the owner reads error()
            why_ = e.what();
            failed_.store(true, std::memory_order_release);
        }
    }

    path& path_;
    writable* write_;
    ring_entry* ring_;
    uint32_t entries_;
    ring_copier& copier_;
    bool pipelined_ = false;
    uint64_t batch_ = 0;
    unsigned long long head_ = 0;  // the next ticket to finish
    std::vector<move> moves_[2];
    std::vector<uint32_t> slots_[2];
    std::vector<std::atomic<uint64_t>> rounds_by_size_;
    std::atomic<bool> stop_{false}, failed_{false};
    std::string why_;
    std::thread thread_;
};

}  // namespace xmem
