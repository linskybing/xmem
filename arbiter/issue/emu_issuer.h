// Emulated P2P SSD issuer for arbiter and multi-reader validation: enforces controller channel parallelism
// and deterministic service times, coalescing H2D DMA checksum stamps via cuMemcpy2DAsync + WriteValue64.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <vector>

#include "sched/extent.h"
#include "core/cuda_raii.h"
#include "sched/issuer.h"

namespace xmem::arbiter {

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint64_t emu_magic(uint32_t tenant, uint64_t lba, uint64_t tag)
{
    return 0x9e3779b97f4a7c15ULL ^ (tag * 0xbf58476d1ce4e5b9ULL) ^ (lba * 0x94d049bb133111ebULL) ^
           (static_cast<uint64_t>(tenant) << 32);
}

class EmuP2PIssuer : public Issuer {
public:
    struct Config {
        unsigned channels = 32;
        unsigned max_inflight = 1024;
        double base_ns = 0.0;        // simulated controller base latency (ns)
        double ns_per_byte = 0.0;    // linear byte term matching NVMe drive rate
        bool dma_stamp = true;       // true: H2D DMA checksum stamp; false: pure P2P controller timing (no CUDA calls)
        bool dma_payload = false;    // true: DMA full cmd.bytes H2D/D2H; false: coalesced 8-byte checksum stamps
        unsigned drives = 1;         // striped as the real issuer (stripe_global_to_local), `channels` each
        double slow = 1.0;           // service-time factor of the last drive
        CUcontext ctx = nullptr;
    };

    EmuP2PIssuer(Config cfg, const std::vector<CUdeviceptr>& tenant_extents)
        : cfg_(cfg), ext_base_(tenant_extents),
          use_dma_(cfg.dma_stamp || cfg.dma_payload),
          stage_stride_(cfg.dma_payload ? MAX_TRANSFER : 64U),
          channel_free_(cfg.drives), sent_(cfg.drives, 0), taken_(cfg.drives, 0)
    {
        if (!cfg_.channels || !cfg_.max_inflight || !cfg_.drives || !(cfg_.slow >= 1.0))
            throw std::invalid_argument("emu_issuer: channels, max_inflight and drives must be > 0, slow >= 1");
        if (!use_dma_) return;

        if (cfg_.ctx) check_cu(cuCtxSetCurrent(cfg_.ctx), "emu_issuer cuCtxSetCurrent");
        dma_stream_ = StreamGuard(CU_STREAM_NON_BLOCKING, greatest_stream_priority());
        dma_done_ = MappedAtomicU64(0);
        staged_.reserve(256);

        if (cfg_.dma_payload) {
            h_stage_ = PinnedHostGuard<uint8_t>(static_cast<size_t>(cfg_.max_inflight) * stage_stride_,
                                                cudaHostAllocDefault);
            free_slots_.reserve(cfg_.max_inflight);
            for (unsigned i = 0; i < cfg_.max_inflight; ++i) free_slots_.push_back(cfg_.max_inflight - 1 - i);
        } else {
            size_t cap = 4096;
            const size_t min_cap = static_cast<size_t>(cfg_.max_inflight) * 2U;
            while (cap < min_cap) cap *= 2U;
            stamp_cap_ = cap;
            h_stamps_ = PinnedHostGuard<uint64_t>(stamp_cap_, cudaHostAllocDefault);
        }
    }

    ~EmuP2PIssuer() override
    {
        drain_stream_nothrow(dma_stream_.s);
    }

    EmuP2PIssuer(const EmuP2PIssuer&) = delete;
    EmuP2PIssuer& operator=(const EmuP2PIssuer&) = delete;

    bool submit(const Cmd& c, double now_ns) override
    {
        if (c.tenant >= ext_base_.size()) {
            ++errors_;
            return false;
        }
        if (cfg_.dma_payload && c.bytes > stage_stride_) {
            ++errors_;
            return false;
        }

        const size_t d = counted() ? drive_of(c) : 0;
        double svc = cfg_.base_ns + cfg_.ns_per_byte * static_cast<double>(c.bytes);
        if (cfg_.slow != 1.0 && d + 1 == cfg_.drives) svc *= cfg_.slow;
        auto& free_at = channel_free_[d];
        double start_ns = now_ns;
        if (free_at.size() >= cfg_.channels) {
            const double earliest = free_at.top();
            if (earliest > start_ns) start_ns = earliest;
            free_at.pop();
        }
        const double ready_ns = start_ns + svc;
        free_at.push(ready_ns);

        if (!use_dma_) {
            pending_.push(Entry{ready_ns, now_ns, 0, 0, c});
            if (counted()) ++sent_[d];
            return true;
        }

        if ((staged_.size() + pending_.size()) >= cfg_.max_inflight) {
            ++errors_;
            return false;
        }
        staged_.push_back(Staged{ready_ns, now_ns, c});
        if (counted()) ++sent_[d];
        if (staged_.size() >= 128) flush_staged();
        return true;
    }

    void kick() override
    {
        if (use_dma_) flush_staged();
    }

    unsigned reap(Done* out, unsigned max, double now_ns) override
    {
        if (use_dma_ && !staged_.empty()) flush_staged();
        const uint64_t done_seq = use_dma_ ? dma_done_.host()->load(std::memory_order_acquire) : UINT64_MAX;
        unsigned n = __builtin_expect(!failed_.empty(), 0) ? take_failed(out, max, now_ns) : 0;
        while (n < max && !pending_.empty()) {
            const Entry& e = pending_.top();
            if (e.ready_ns > now_ns || done_seq < e.dma_seq) break;
            if (use_dma_) {
                if (cfg_.dma_payload) free_slots_.push_back(e.slot);
                else ++stamp_head_;
            }
            out[n++] = Done{e.cmd, std::max(0.0, now_ns - e.submit_ns), 0};
            if (counted()) ++taken_[drive_of(e.cmd)];
            pending_.pop();
        }
        return n;
    }

    unsigned errors() const override { return errors_; }
    size_t drive_count() const override { return counted() ? cfg_.drives : 0; }
    unsigned long long drive_taken(size_t d) const override { return taken_.at(d); }
    unsigned long long drive_inflight(size_t d) const override { return sent_.at(d) - taken_.at(d); }

private:
    bool counted() const { return cfg_.drives > 1; }  // one drive: no per-drive work per command (main's cost)
    size_t drive_of(const Cmd& c) const { return stripe_global_to_local(c.lba, STRIPE_4K, cfg_.drives).drive; }

    struct Staged {
        double ready_ns = 0.0;
        double submit_ns = 0.0;
        Cmd cmd{};
    };
    struct Entry {
        double ready_ns = 0.0;
        double submit_ns = 0.0;
        uint64_t dma_seq = 0;
        unsigned slot = 0;
        Cmd cmd{};
        bool operator>(const Entry& o) const { return ready_ns > o.ready_ns; }
    };

    // NVMe Internal Error (SCT 0, SC 0x06): the status of a command the emulator could not move.
    static constexpr uint16_t INTERNAL_ERROR = 0x0006;

    // A command that could not be moved completes at the next reap with INTERNAL_ERROR, so it never stays in flight.
    void fail(const Staged& s)
    {
        ++errors_;
        failed_.push_back(s);
    }
    __attribute__((noinline)) unsigned take_failed(Done* out, unsigned max, double now_ns)
    {
        const unsigned n = static_cast<unsigned>(std::min<size_t>(max, failed_.size()));
        for (unsigned k = 0; k < n; ++k) {
            const Staged& s = failed_[k];
            out[k] = Done{s.cmd, std::max(0.0, now_ns - s.submit_ns), INTERNAL_ERROR};
            if (counted()) ++taken_[drive_of(s.cmd)];
        }
        failed_.erase(failed_.begin(), failed_.begin() + n);
        return n;
    }

    void flush_staged()
    {
        if (staged_.empty()) return;
        const uint64_t seq = ++dma_seq_;
        if (cfg_.dma_payload)
            flush_payloads(seq);
        else
            flush_stamps(seq);
        check_cu(cuStreamWriteValue64(dma_stream_.s, dma_done_.dev(), seq, CU_STREAM_WRITE_VALUE_DEFAULT),
                 "emu_issuer dma_done write");
        staged_.clear();
    }

    // Payload mode: each command's whole transfer through its own staging slot, stamped at both ends.
    void flush_payloads(uint64_t seq)
    {
        for (const Staged& s : staged_) {
            if (free_slots_.empty()) {
                fail(s);
                continue;
            }
            const unsigned slot = free_slots_.back();
            free_slots_.pop_back();
            uint8_t* src = h_stage_.ptr + static_cast<size_t>(slot) * stage_stride_;
            const uint64_t stamp = emu_magic(s.cmd.tenant, s.cmd.lba, s.cmd.tag);
            std::memcpy(src, &stamp, sizeof(stamp));
            const size_t xfer = s.cmd.bytes;
            if (xfer >= 2 * sizeof(stamp)) std::memcpy(src + xfer - sizeof(stamp), &stamp, sizeof(stamp));
            const CUdeviceptr dst = ext_base_[s.cmd.tenant] + s.cmd.offset;
            const CUresult mc = (s.cmd.op == xmem::NVME_READ)
                ? cuMemcpyHtoDAsync(dst, src, xfer, dma_stream_.s)
                : cuMemcpyDtoHAsync(src, dst, xfer, dma_stream_.s);
            if (mc != CUDA_SUCCESS) {
                free_slots_.push_back(slot);
                fail(s);
                continue;
            }
            pending_.push(Entry{s.ready_ns, s.submit_ns, seq, slot, s.cmd});
        }
    }

    // Stamp mode: one stamp word per command; reads of one tenant at a fixed stride go as one 2D copy.
    void flush_stamps(uint64_t seq)
    {
        std::stable_sort(staged_.begin(), staged_.end(), [](const Staged& a, const Staged& b) {
            if (a.cmd.tenant != b.cmd.tenant) return a.cmd.tenant < b.cmd.tenant;
            if (a.cmd.op != b.cmd.op) return a.cmd.op < b.cmd.op;
            return a.cmd.offset < b.cmd.offset;
        });
        for (size_t i = 0; i < staged_.size();) {
            if ((stamp_tail_ - stamp_head_) >= stamp_cap_) {
                fail(staged_[i++]);
                continue;
            }
            const size_t run = stamp_run(i);
            if (run > 1)
                copy_stamp_run(i, run, seq);
            else
                copy_stamp(staged_[i], seq);
            i += run;
        }
    }

    // How many staged reads from i on are one tenant's at a fixed stride (8 B .. 1 MiB) and fit the stamp ring unwrapped.
    size_t stamp_run(size_t i) const
    {
        const Staged& first = staged_[i];
        if (first.cmd.op != xmem::NVME_READ || i + 1 >= staged_.size()) return 1;
        const size_t pos = static_cast<size_t>(stamp_tail_ & (stamp_cap_ - 1));
        const Staged& second = staged_[i + 1];
        const uint64_t stride = (second.cmd.offset > first.cmd.offset) ? (second.cmd.offset - first.cmd.offset) : 0;
        if (second.cmd.tenant != first.cmd.tenant || second.cmd.op != xmem::NVME_READ || stride < sizeof(uint64_t) ||
            stride > (1ULL << 20))
            return 1;
        size_t run = 1;
        while (i + run < staged_.size() && (pos + run) < stamp_cap_ && (stamp_tail_ - stamp_head_) + run < stamp_cap_) {
            const Staged& cur = staged_[i + run];
            const Staged& prev = staged_[i + run - 1];
            if (cur.cmd.tenant != first.cmd.tenant || cur.cmd.op != xmem::NVME_READ || cur.cmd.offset != prev.cmd.offset + stride)
                break;
            ++run;
        }
        return run;
    }

    void copy_stamp_run(size_t i, size_t run, uint64_t seq)
    {
        const size_t pos = static_cast<size_t>(stamp_tail_ & (stamp_cap_ - 1));
        const Staged& first = staged_[i];
        for (size_t k = 0; k < run; ++k) {
            const Cmd& c = staged_[i + k].cmd;
            h_stamps_.ptr[pos + k] = emu_magic(c.tenant, c.lba, c.tag);
        }
        CUDA_MEMCPY2D cp{};
        cp.srcMemoryType = CU_MEMORYTYPE_HOST;
        cp.srcHost = h_stamps_.ptr + pos;
        cp.srcPitch = sizeof(uint64_t);
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.dstDevice = ext_base_[first.cmd.tenant] + first.cmd.offset;
        cp.dstPitch = static_cast<size_t>(staged_[i + 1].cmd.offset - first.cmd.offset);
        cp.WidthInBytes = sizeof(uint64_t);
        cp.Height = run;
        const bool ok = cuMemcpy2DAsync(&cp, dma_stream_.s) == CUDA_SUCCESS;
        if (ok) stamp_tail_ += run;
        for (size_t k = 0; k < run; ++k) {
            const Staged& st = staged_[i + k];
            if (ok)
                pending_.push(Entry{st.ready_ns, st.submit_ns, seq, 0, st.cmd});
            else
                fail(st);
        }
    }

    void copy_stamp(const Staged& s, uint64_t seq)
    {
        const size_t pos = static_cast<size_t>(stamp_tail_ & (stamp_cap_ - 1));
        h_stamps_.ptr[pos] = emu_magic(s.cmd.tenant, s.cmd.lba, s.cmd.tag);
        const CUdeviceptr dev = ext_base_[s.cmd.tenant] + s.cmd.offset;
        const CUresult mc = (s.cmd.op == xmem::NVME_READ)
            ? cuMemcpyHtoDAsync(dev, h_stamps_.ptr + pos, sizeof(uint64_t), dma_stream_.s)
            : cuMemcpyDtoHAsync(h_stamps_.ptr + pos, dev, sizeof(uint64_t), dma_stream_.s);
        if (mc != CUDA_SUCCESS) {
            fail(s);
            return;
        }
        ++stamp_tail_;
        pending_.push(Entry{s.ready_ns, s.submit_ns, seq, 0, s.cmd});
    }

    Config cfg_;
    std::vector<CUdeviceptr> ext_base_;
    bool use_dma_ = true;
    size_t stage_stride_ = 0;
    // Member order ensures dma_stream_ drains before staging buffers or dma_done_ are destroyed.
    PinnedHostGuard<uint8_t> h_stage_;
    PinnedHostGuard<uint64_t> h_stamps_;
    MappedAtomicU64 dma_done_;
    StreamGuard dma_stream_;
    size_t stamp_cap_ = 0;
    uint64_t stamp_head_ = 0;
    uint64_t stamp_tail_ = 0;
    uint64_t dma_seq_ = 0;
    std::vector<unsigned> free_slots_;
    std::vector<Staged> staged_, failed_;  // failed_: commands the emulator could not move, completed at the next reap
    std::vector<std::priority_queue<double, std::vector<double>, std::greater<double>>> channel_free_;  // per drive
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pending_;
    std::vector<unsigned long long> sent_, taken_;  // per drive
    unsigned errors_ = 0;
};

}  // namespace xmem::arbiter
