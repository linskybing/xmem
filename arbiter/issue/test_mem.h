// Tests only: an Issuer over host vectors standing in for the drive and GPU memory, and the byte pattern the tests write.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <random>
#include <vector>

#include "sched/extent.h"
#include "sched/issuer.h"

namespace xmem::arbiter::test {

inline uint8_t pattern_byte(uint64_t off, uint64_t seed)
{
    return uint8_t(((off * 1315423911ULL) ^ (off >> 7) ^ (seed * 2654435761ULL)) & 0xffu);
}

struct NoLock {
    void lock() {}
    void unlock() {}
};

// fifo: completions in submit order; lifo: newest first; shuffled: random order (seeded).
enum class Order { fifo, lifo, shuffled };

// Copies each 4 KiB piece at submit; a piece outside either vector completes with status 0x0002 (LBA out of range).
// Lock = std::mutex when several threads submit and reap.
template <class Lock = NoLock>
class MemIssuer : public Issuer {
public:
    static constexpr uint64_t LBA = 4096;

    MemIssuer(std::vector<uint8_t>& ssd, std::vector<uint8_t>& vram, const Extents& ex, Order order = Order::fifo,
              uint64_t seed = 0)
        : ssd_(ssd), vram_(vram), ex_(ex), order_(order), rng_(seed)
    {}

    bool submit(const Cmd& c, double) override
    {
        uint64_t addrs[32]{};
        const unsigned n = ex_.pieces(c, addrs, 32);
        const std::lock_guard<Lock> lk(mu_);
        uint16_t status = 0;
        for (unsigned i = 0; i < n && !status; ++i) {
            const uint64_t v = addrs[i], s = c.lba * LBA + i * LBA;
            if (v + LBA > vram_.size() || s + LBA > ssd_.size()) status = 0x0002;
            else if (c.op == 0x02) std::memcpy(vram_.data() + v, ssd_.data() + s, LBA);
            else std::memcpy(ssd_.data() + s, vram_.data() + v, LBA);
        }
        done_.push_back(Done{c, 100.0, status});
        return true;
    }

    unsigned reap(Done* out, unsigned max, double) override
    {
        const std::lock_guard<Lock> lk(mu_);
        unsigned n = 0;
        if (order_ == Order::fifo) {
            while (n < max && head_ < done_.size()) out[n++] = done_[head_++];
            if (head_ == done_.size()) done_.clear(), head_ = 0;
            return n;
        }
        if (order_ == Order::shuffled && done_.size() > 1) std::shuffle(done_.begin(), done_.end(), rng_);
        while (n < max && !done_.empty()) out[n++] = done_.back(), done_.pop_back();
        return n;
    }

    unsigned errors() const override { return 0; }

private:
    std::vector<uint8_t>& ssd_;
    std::vector<uint8_t>& vram_;
    const Extents& ex_;
    Order order_;
    std::mt19937_64 rng_;
    Lock mu_;
    std::vector<Done> done_;
    size_t head_ = 0;
};

}  // namespace xmem::arbiter::test
