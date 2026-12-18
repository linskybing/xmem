// Path "emu": a source played in host memory, for tests and for applications on machines without the device. A round
// runs on one thread: it waits lat_ns, copies the moves paced to mbps (0: unpaced), fails every fail_every-th move of
// the instance (0: never; the slot or page is left unchanged), and stamps done().
// Keys: pages (1024), page (4096), slots (256), batch (64), lat_ns (0), mbps (0), fail_every (0), uses ("ssd:emu").
// shortcut: slots in host memory only; GPU slots need a CUDA build of this path and of the kit.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xmem/paths/registry.h"

namespace xmem {

class emu_path : public path, public writable {
public:
    explicit emu_path(config& c)
    {
        caps_.pages = take_u64(c, "pages", 1024);
        caps_.page_bytes = take_u64(c, "page", 4096);
        const uint64_t slots = take_u64(c, "slots", 256), batch = take_u64(c, "batch", 64);
        if (slots > UINT32_MAX || batch > UINT32_MAX)
            throw std::invalid_argument("xmem: emu: slots and batch must fit 32 bits");
        caps_.slots = slots, caps_.batch = batch;
        caps_.dest = dest::host;
        caps_.uses = parse_uses(take_str(c, "uses", "ssd:emu"));
        lat_ns_ = take_u64(c, "lat_ns", 0);
        bytes_per_s_ = static_cast<double>(take_u64(c, "mbps", 0)) * 1e6;
        fail_every_ = take_u64(c, "fail_every", 0);
        if (!caps_.pages || !caps_.page_bytes || !caps_.slots || !caps_.batch)
            throw std::invalid_argument("xmem: emu: pages, page, slots and batch must be > 0");
        if (caps_.pages > SIZE_MAX / caps_.page_bytes || caps_.slots > SIZE_MAX / caps_.page_bytes)
            throw std::invalid_argument("xmem: emu: pages or slots times page overflows");
        image_.assign(caps_.pages * caps_.page_bytes, 0);
        slots_.assign(size_t(caps_.slots) * caps_.page_bytes, 0);
        seen_.assign(caps_.slots, 0);
    }
    ~emu_path() override { join(); }
    emu_path(const emu_path&) = delete;
    emu_path& operator=(const emu_path&) = delete;

    const caps& capabilities() const override { return caps_; }
    uint8_t* slots() const override { return slots_.data(); }
    void read(const move* m, size_t n) override { start(m, n, false); }
    void write(const move* m, size_t n) override { start(m, n, true); }
    double done() const override { return done_; }

    uint64_t wait() override { return join() ? failed_ : 0; }

private:
    bool join()
    {
        if (!round_.joinable())
            return false;
        round_.join();
        return true;
    }

    void start(const move* m, size_t n, bool write)
    {
        if (round_.joinable())
            throw std::logic_error("xmem: emu: a round is in flight; wait() first");
        check_round(caps_, m, n, write, seen_);
        moves_.assign(m, m + n);
        failed_ = 0;
        round_ = std::thread([this, write] { run(write); });
    }

    void run(bool write)
    {
        const double start = steady_seconds();
        const size_t page = caps_.page_bytes;
        std::this_thread::sleep_for(std::chrono::nanoseconds(lat_ns_));
        for (size_t i = 0; i < moves_.size(); i++) {
            if (fail_every_ && ++count_ % fail_every_ == 0) {
                failed_++;
                continue;
            }
            uint8_t *disk = image_.data() + moves_[i].page * page, *slot = slots_.data() + size_t(moves_[i].slot) * page;
            std::memcpy(write ? disk : slot, write ? slot : disk, page);
            if (bytes_per_s_ > 0) {  // the round's bytes so far at the configured rate
                const double due = start + static_cast<double>(lat_ns_) * 1e-9 + static_cast<double>((i + 1) * page) / bytes_per_s_;
                std::this_thread::sleep_until(std::chrono::steady_clock::time_point(
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(due))));
            }
        }
        done_ = steady_seconds();
    }

    caps caps_;
    uint64_t lat_ns_ = 0, fail_every_ = 0, count_ = 0;
    double bytes_per_s_ = 0;
    std::vector<uint8_t> image_;
    mutable std::vector<uint8_t> slots_;  // the contract hands out writable slots from a const path
    std::vector<move> moves_;
    std::vector<uint8_t> seen_;
    std::thread round_;
    uint64_t failed_ = 0;
    std::atomic<double> done_{0};
};

XMEM_PATH("emu", emu_path);

}  // namespace xmem
