// Drop-in host client adapters for Arbiter shared rings: blocking read/write (POSIX / cuFileRead style),
// non-blocking batch submit/poll (io_uring / cuFileBatchIO style), and an xmem::path + xmem::writable plugin.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sched/extent.h"
#include "core/arch.h"
#include "core/clock.h"
#include "sched/ring.h"
#include "xmem/core/backend.h"
#include "xmem/paths/path.h"
#include "serve/xproc.h"

namespace xmem::arbiter {

struct IoOp {
    uint64_t file_off = 0;
    uint64_t dev_off = 0;
    uint32_t bytes = 0;
    uint8_t op = xmem::NVME_READ;

    static constexpr IoOp read(uint64_t dev_off_in, uint64_t file_off_in, uint32_t bytes_in) noexcept
    {
        return IoOp{file_off_in, dev_off_in, bytes_in, xmem::NVME_READ};
    }
    static constexpr IoOp write(uint64_t dev_off_in, uint64_t file_off_in, uint32_t bytes_in) noexcept
    {
        return IoOp{file_off_in, dev_off_in, bytes_in, xmem::NVME_WRITE};
    }
};

// Call before submit_batch when the batch's order is free: drives serve small reads faster in address order.
// Stable, so ops at one offset keep the caller's order. Tags follow the sorted order: map results after sorting.
inline void order_by_file_offset(IoOp* ops, uint32_t n)
{
    std::stable_sort(ops, ops + n, [](const IoOp& a, const IoOp& b) { return a.file_off < b.file_off; });
}

struct DriveBinding {
    XRings* rings = nullptr;
    int sock = -1;
    uint32_t extent = 0;
    uint64_t lba_base = 0;
    uint32_t lba_bytes = 4096;
    uint32_t max_transfer = MAX_TRANSFER;
    uint32_t stripe_bytes = 4096;
};

class ArbClient {
public:
    explicit ArbClient(DriveBinding drive) : ArbClient(std::vector<DriveBinding>{drive}) {}

    explicit ArbClient(std::vector<DriveBinding> drives)
    {
        if (drives.empty()) throw std::invalid_argument("ArbClient: at least one drive required");
        nd_ = drives.size();
        nd_pow2_ = is_pow2(nd_);
        nd_mask_ = nd_pow2_ ? (nd_ - 1) : 0;
        const uint32_t s0 = drives[0].stripe_bytes;
        if (nd_ > 1) {
            if (!is_pow2(s0) || s0 < drives[0].lba_bytes)
                throw std::invalid_argument("ArbClient: stripe_bytes must be a power of two >= lba_bytes");
            stripe_bytes_ = s0;
            stripe_shift_ = arch::ctz64(s0);
            stripe_mask_ = uint64_t(s0) - 1;
        }
        drives_.reserve(nd_);
        for (const DriveBinding& b : drives) {
            if (!b.rings) throw std::invalid_argument("ArbClient: null rings");
            if (!is_pow2(b.lba_bytes) || b.lba_bytes < 512)
                throw std::invalid_argument("ArbClient: lba_bytes must be a power of two >= 512");
            if (b.max_transfer < b.lba_bytes || (b.max_transfer % b.lba_bytes) != 0)
                throw std::invalid_argument("ArbClient: max_transfer must be a multiple of lba_bytes");
            if (nd_ > 1 && b.stripe_bytes != s0)
                throw std::invalid_argument("ArbClient: stripe_bytes must match across drives");
            DriveState s;
            s.rings = b.rings;
            s.sock = b.sock;
            s.extent = b.extent;
            s.lba_base = b.lba_base;
            s.lba_bytes = b.lba_bytes;
            s.lba_mask = uint64_t(b.lba_bytes) - 1;
            s.lba_shift = arch::ctz64(b.lba_bytes);
            s.max_transfer = b.max_transfer;
            drives_.push_back(s);
        }
        if (nd_ > 64) touched_.assign(nd_, 0);
    }

    size_t num_drives() const noexcept { return nd_; }
    uint64_t inflight() const noexcept { return total_inflight_; }

    uint64_t route(uint64_t file_off) const noexcept
    {
        if (nd_ == 1) return 0;
        const uint64_t stripe = file_off >> stripe_shift_;
        return nd_pow2_ ? (stripe & nd_mask_) : (stripe % nd_);
    }

    // Replicated drive layout (consistent with apps/vsearch): logical offset file_off >> lba_shift relative to lba_base.
    uint64_t lba_of(size_t drv, uint64_t file_off) const noexcept
    {
        const DriveState& d = drives_[drv];
        return d.lba_base + (file_off >> d.lba_shift);
    }

    void read(uint64_t dev_off, uint64_t file_off, uint64_t bytes) { io(dev_off, file_off, bytes, xmem::NVME_READ); }
    void write(uint64_t dev_off, uint64_t file_off, uint64_t bytes) { io(dev_off, file_off, bytes, xmem::NVME_WRITE); }

    void io(uint64_t dev_off, uint64_t file_off, uint64_t bytes, uint8_t op)
    {
        if (bytes == 0) return;
        if (dev_off + bytes < dev_off || file_off + bytes < file_off)
            throw std::out_of_range("ArbClient::io: offset + bytes overflow");
        if (op != xmem::NVME_WRITE && op != xmem::NVME_READ) throw std::invalid_argument("ArbClient::io: invalid op");

        if (nd_ == 1) {
            const DriveState& d = drives_[0];
            if ((file_off & d.lba_mask) != 0 || (bytes & d.lba_mask) != 0)
                throw std::invalid_argument("ArbClient::io: file_off and bytes must align to lba_bytes");
            uint64_t off = 0;
            while (off < bytes) {
                const uint32_t chunk = uint32_t(std::min<uint64_t>(d.max_transfer, bytes - off));
                const IoOp item{file_off + off, dev_off + off, chunk, op};
                io_single_wait_if_full(item);
                off += chunk;
            }
            wait_all_or_throw();
            return;
        }

        uint64_t off = 0;
        std::vector<IoOp> ops;
        while (off < bytes) {
            const uint64_t cur_file = file_off + off;
            const DriveState& d = drives_[route(cur_file)];
            if ((cur_file & d.lba_mask) != 0)
                throw std::invalid_argument("ArbClient::io: unaligned file_off");
            const uint64_t stripe_rem = stripe_bytes_ - (cur_file & stripe_mask_);
            const uint64_t cap = std::min<uint64_t>(d.max_transfer, stripe_rem);
            const uint32_t chunk = uint32_t(std::min<uint64_t>(cap, bytes - off));
            if ((chunk & d.lba_mask) != 0)
                throw std::invalid_argument("ArbClient::io: chunk bytes unaligned to lba_bytes");
            ops.push_back(IoOp{cur_file, dev_off + off, chunk, op});
            off += chunk;
        }
        io_batch(ops.data(), uint32_t(ops.size()));
    }

    uint32_t submit_batch(const IoOp* ops, uint32_t n)
    {
        if (!n) return 0;
        validate_ops(ops, n);
        if (nd_ == 1) return submit_batch_single(ops, n);
        return submit_batch_multi(ops, n);
    }

    uint32_t poll(Cpl* out, uint32_t max)
    {
        if (!max || !total_inflight_) return 0;
        if (nd_ == 1) {
            const uint32_t got = drives_[0].rings->cpl.pop_batch(out, max);
            if (got) {
                drives_[0].inflight -= got;
                total_inflight_ -= got;
            }
            return got;
        }
        uint32_t got = 0;
        for (size_t r = 0; r < nd_ && got < max; ++r) {
            DriveState& d = drives_[r];
            if (!d.inflight) continue;
            const uint32_t pop = d.rings->cpl.pop_batch(out + got, max - got);
            if (pop) {
                d.inflight -= pop;
                total_inflight_ -= pop;
                got += pop;
            }
        }
        return got;
    }

    uint64_t wait_all(uint64_t timeout_ns = xmem::TIMEOUT_NS)
    {
        if (!total_inflight_) return 0;
        uint64_t failed = 0;
        Cpl tmp[64];
        double last = cli::now_ns();
        unsigned idle_polls = 0;
        while (total_inflight_) {
            const uint32_t got = poll(tmp, 64);
            if (got) {
                for (uint32_t i = 0; i < got; ++i)
                    if (tmp[i].status) ++failed;
                last = cli::now_ns();
                idle_polls = 0;
                continue;
            }
            for (DriveState& d : drives_)
                if (d.inflight) maybe_wake(d);
            if (cli::now_ns() - last > double(timeout_ns))
                throw std::runtime_error("ArbClient::wait_all: timed out waiting for completions");
            if (++idle_polls >= 64) arch::cpu_relax();
        }
        return failed;
    }

    void wait_all_or_throw(uint64_t timeout_ns = xmem::TIMEOUT_NS)
    {
        const uint64_t failed = wait_all(timeout_ns);
        if (failed) throw std::runtime_error("ArbClient: " + std::to_string(failed) + " request(s) failed or rejected");
    }

    void wake_all() noexcept
    {
        for (DriveState& d : drives_) maybe_wake(d);
    }

    void io_batch(const IoOp* ops, uint32_t n)
    {
        if (!n) return;
        validate_ops(ops, n);
        uint32_t done = 0;
        uint64_t failed = 0;
        Cpl tmp[64];
        double last = cli::now_ns();
        unsigned idle_polls = 0;
        while (done < n) {
            const uint32_t s = (nd_ == 1) ? submit_batch_single(ops + done, n - done)
                                          : submit_batch_multi(ops + done, n - done);
            done += s;
            const uint32_t got = poll(tmp, 64);
            for (uint32_t i = 0; i < got; ++i)
                if (tmp[i].status) ++failed;
            if (s || got) {
                last = cli::now_ns();
                idle_polls = 0;
            } else {
                for (DriveState& d : drives_)
                    if (d.inflight) maybe_wake(d);
                if (cli::now_ns() - last > double(timeout_ns_))
                    throw std::runtime_error("ArbClient::io_batch: timed out");
                if (++idle_polls >= 64) arch::cpu_relax();
            }
        }
        failed += wait_all(timeout_ns_);
        if (failed) throw std::runtime_error("ArbClient::io_batch: " + std::to_string(failed) + " request(s) failed");
    }

    // Check and report drive/alignment invariants identically on all submission paths.
    void validate_op(const IoOp& item, size_t& drv_out) const
    {
        if (!item.bytes) throw std::invalid_argument("ArbClient: zero-byte op");
        if (item.op != xmem::NVME_WRITE && item.op != xmem::NVME_READ) throw std::invalid_argument("ArbClient: invalid op");
        if (item.dev_off + item.bytes < item.dev_off || item.file_off + item.bytes < item.file_off)
            throw std::out_of_range("ArbClient: offset overflow");
        drv_out = route(item.file_off);
        const DriveState& d = drives_[drv_out];
        if (item.bytes > d.max_transfer || (item.bytes & d.lba_mask) != 0 || (item.file_off & d.lba_mask) != 0)
            throw std::invalid_argument("ArbClient: op size or alignment invalid");
        if (nd_ > 1 && ((item.file_off & stripe_mask_) + item.bytes) > stripe_bytes_)
            throw std::invalid_argument("ArbClient: op crosses stripe boundary");
    }

    const DriveBinding& binding_info(size_t idx, DriveBinding& out) const noexcept
    {
        const DriveState& d = drives_[idx];
        out = DriveBinding{d.rings, d.sock, d.extent, d.lba_base, d.lba_bytes, d.max_transfer,
                           nd_ > 1 ? stripe_bytes_ : d.lba_bytes};
        return out;
    }

private:
    struct DriveState {
        XRings* rings = nullptr;
        int sock = -1;
        uint32_t extent = 0;
        uint64_t lba_base = 0;
        uint32_t lba_bytes = 4096;
        uint64_t lba_mask = 4095;
        unsigned lba_shift = 12;
        uint32_t max_transfer = MAX_TRANSFER;
        uint64_t inflight = 0;
    };

    static constexpr bool is_pow2(uint64_t x) noexcept { return x != 0 && (x & (x - 1)) == 0; }

    static void maybe_wake(DriveState& d) noexcept
    {
        if (d.sock >= 0) wake(*d.rings, d.sock);
    }

    void validate_ops(const IoOp* ops, uint32_t n) const
    {
        size_t dummy = 0;
        for (uint32_t i = 0; i < n; ++i) validate_op(ops[i], dummy);
    }

    uint32_t submit_batch_single(const IoOp* ops, uint32_t n)
    {
        DriveState& d = drives_[0];
        uint32_t done = 0;
        Req buf[64];
        while (done < n && d.inflight < XRING) {
            const uint32_t room = uint32_t(std::min<uint64_t>(XRING - d.inflight, 64));
            const uint32_t k = std::min(room, n - done);
            for (uint32_t i = 0; i < k; ++i) {
                const IoOp& o = ops[done + i];
                buf[i] = Req{next_tag_++, d.lba_base + (o.file_off >> d.lba_shift), o.dev_off, d.extent, o.bytes, o.op};
            }
            const uint32_t pushed = d.rings->req.push_batch(buf, k);
            d.inflight += pushed;
            total_inflight_ += pushed;
            done += pushed;
            if (pushed < k) break;
        }
        if (done) maybe_wake(d);
        return done;
    }

    uint32_t submit_batch_multi(const IoOp* ops, uint32_t n)
    {
        uint32_t done = 0;
        Req buf[64];
        uint64_t touched_mask = 0;
        if (nd_ > 64) std::fill(touched_.begin(), touched_.end(), 0);
        while (done < n) {
            const size_t drv = route(ops[done].file_off);
            DriveState& d = drives_[drv];
            if (d.inflight >= XRING) break;
            const uint32_t room = uint32_t(std::min<uint64_t>(XRING - d.inflight, 64));
            uint32_t k = 0;
            while (k < room && (done + k) < n) {
                const IoOp& o = ops[done + k];
                if (k && route(o.file_off) != drv) break;
                buf[k++] = Req{next_tag_++, d.lba_base + (o.file_off >> d.lba_shift), o.dev_off, d.extent, o.bytes, o.op};
            }
            const uint32_t pushed = d.rings->req.push_batch(buf, k);
            d.inflight += pushed;
            total_inflight_ += pushed;
            done += pushed;
            if (pushed) {
                if (nd_ <= 64) touched_mask |= (1ull << drv);
                else touched_[drv] = 1;
            }
            if (pushed < k) break;
        }
        if (nd_ <= 64) {
            for (uint64_t m = touched_mask; m; m = arch::blsr64(m)) maybe_wake(drives_[arch::ctz64(m)]);
        } else {
            for (size_t r = 0; r < nd_; ++r)
                if (touched_[r]) maybe_wake(drives_[r]);
        }
        return done;
    }

    void io_single_wait_if_full(const IoOp& item)
    {
        Cpl tmp[64];
        double last = cli::now_ns();
        unsigned idle = 0;
        while (!submit_batch_single(&item, 1)) {
            const uint32_t got = poll(tmp, 64);
            for (uint32_t i = 0; i < got; ++i)
                if (tmp[i].status) throw std::runtime_error("ArbClient::io: request failed");
            if (got) {
                last = cli::now_ns();
                idle = 0;
            } else {
                maybe_wake(drives_[0]);
                if (cli::now_ns() - last > double(timeout_ns_))
                    throw std::runtime_error("ArbClient::io: timed out");
                if (++idle >= 64) arch::cpu_relax();
            }
        }
    }

    std::vector<DriveState> drives_;
    std::vector<uint8_t> touched_;
    size_t nd_ = 1;
    bool nd_pow2_ = true;
    uint64_t nd_mask_ = 0;
    uint32_t stripe_bytes_ = 4096;
    unsigned stripe_shift_ = 12;
    uint64_t stripe_mask_ = 4095;
    uint64_t next_tag_ = 1;
    uint64_t total_inflight_ = 0;
    uint64_t timeout_ns_ = xmem::TIMEOUT_NS;
};

// Drop-in xmem::path + xmem::writable implementation backed by ArbClient.
class ArbPath : public xmem::path, public xmem::writable {
public:
    ArbPath(std::vector<DriveBinding> drives, uint8_t* slot_base, xmem::caps caps)
        : client_(std::move(drives)), slot_base_(slot_base), caps_(std::move(caps)),
          seen_(caps_.slots, 0), ops_(caps_.batch)
    {
        if (!slot_base_) throw std::invalid_argument("ArbPath: null slot_base");
        if (!caps_.page_bytes || !caps_.pages || !caps_.slots || !caps_.batch || caps_.uses.empty())
            throw std::invalid_argument("ArbPath: incomplete caps");
        if (caps_.page_bytes > UINT32_MAX)
            throw std::invalid_argument("ArbPath: page_bytes exceeds 32-bit Req::bytes");
        for (const auto& u : caps_.uses)
            if (u.resource.find(':') == std::string::npos || u.per_byte <= 0)
                throw std::invalid_argument("ArbPath: invalid resource use in caps");
        const size_t nd = client_.num_drives();
        for (size_t i = 0; i < nd; ++i) {
            DriveBinding b{};
            client_.binding_info(i, b);
            if (caps_.page_bytes > b.max_transfer || (caps_.page_bytes % b.lba_bytes) != 0)
                throw std::invalid_argument("ArbPath: page_bytes incompatible with drive max_transfer / lba_bytes");
            if (nd > 1 && (caps_.page_bytes > b.stripe_bytes || (b.stripe_bytes % caps_.page_bytes) != 0))
                throw std::invalid_argument("ArbPath: page_bytes must divide stripe_bytes on multi-drive");
        }
    }

    ~ArbPath() override
    {
        if (active_) {
            try {
                (void) wait();
            } catch (...) {
            }
        }
    }

    const xmem::caps& capabilities() const override { return caps_; }
    uint8_t* slots() const override { return slot_base_; }
    double done() const override { return done_s_; }

    void read(const xmem::move* m, size_t n) override { start_round(m, n, false); }
    void write(const xmem::move* m, size_t n) override { start_round(m, n, true); }

    uint64_t wait() override
    {
        if (!active_) return 0;
        uint64_t failed = 0;
        Cpl tmp[64];
        struct ResetGuard {
            bool& active;
            uint32_t& off;
            uint32_t& end;
            ~ResetGuard()
            {
                active = false;
                off = 0;
                end = 0;
            }
        } reset{active_, pending_off_, pending_end_};

        double last = cli::now_ns();
        unsigned idle = 0;
        while (pending_off_ < pending_end_ || client_.inflight() > 0) {
            uint32_t s = 0;
            if (pending_off_ < pending_end_) {
                s = client_.submit_batch(ops_.data() + pending_off_, pending_end_ - pending_off_);
                pending_off_ += s;
            }
            const uint32_t got = client_.poll(tmp, 64);
            for (uint32_t i = 0; i < got; ++i)
                if (tmp[i].status) ++failed;
            if (s || got) {
                last = cli::now_ns();
                idle = 0;
            } else {
                client_.wake_all();
                if (cli::now_ns() - last > double(xmem::TIMEOUT_NS))
                    throw std::runtime_error("ArbPath::wait: timed out");
                if (++idle >= 64) arch::cpu_relax();
            }
        }
        done_s_ = xmem::steady_seconds();
        return failed;
    }

private:
    void start_round(const xmem::move* m, size_t n, bool is_write)
    {
        if (active_) throw std::logic_error("ArbPath: round already active");
        xmem::check_round(caps_, m, n, is_write, seen_);
        const uint8_t op = is_write ? xmem::NVME_WRITE : xmem::NVME_READ;
        const uint64_t pb = caps_.page_bytes;
        const uint32_t u32_pb = uint32_t(pb);
        for (size_t i = 0; i < n; ++i)
            ops_[i] = IoOp{m[i].page * pb, uint64_t(m[i].slot) * pb, u32_pb, op};
        pending_end_ = uint32_t(n);
        pending_off_ = n ? client_.submit_batch(ops_.data(), uint32_t(n)) : 0u;
        active_ = true;
    }

    ArbClient client_;
    uint8_t* slot_base_ = nullptr;
    xmem::caps caps_;
    std::vector<uint8_t> seen_;
    std::vector<IoOp> ops_;
    uint32_t pending_off_ = 0;
    uint32_t pending_end_ = 0;
    double done_s_ = 0;
    bool active_ = false;
};

}  // namespace xmem::arbiter
