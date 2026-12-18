// The staged arms' half after the drive: pages land in pinned host RAM (slot j for the plan's page j), and each chunk of
// slots goes to VRAM as soon as all its pages are in, so the copies overlap the reads. Copied whole (place::pages), or
// only the vectors the batch needs, one record per distinct id (place::records: GustANN's selected-record rule,
// re-implemented as a rule only). host_bytes counts payload written into or read from host RAM: the drive's pages,
// the copy's reads and, for records, the gather's reads and writes. landed() may be called from several threads (the
// count per chunk is atomic, so the thread that lands a chunk's last page copies it).
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "allocation_diagnostics.h"
#include "pages.h"

namespace vsearch {

class host_staging {
public:
    // slots: batches the VRAM side holds (the host side holds one: one read at a time)
    host_staging(size_t pages, uint32_t chunk, place how, const layout& l, unsigned slots = 1)
        : l_(l), how_(how), chunk_(chunk), slot_bytes_((how == place::records ? l.record : PAGE) * pages), slots_(slots),
          host_(allocate_host(pages * PAGE), &free), vram_(device_buffer<char>("device staging allocation", slot_bytes_ * slots)),
          stream_(CU_STREAM_NON_BLOCKING)
    {
        if (!chunk || !slots || (how != place::pages && how != place::records)) throw std::invalid_argument("host staging: a chunk of pages, pages or records");
        reg_ = allocation_stage("CUDA host memory registration", pages * PAGE, true,
                                [&] { return xmem::arbiter::HostRegGuard(host_.get(), pages * PAGE, 0); });
        if (how == place::records)
            records_ = allocation_stage("pinned record host staging allocation", pages * l.record, true,
                                        [&] { return xmem::arbiter::PinnedHostGuard<char>(pages * l.record); });
    }
    char* host() const { return host_.get(); }
    place where() const { return how_; }
    const char* vram() const { return vram_.ptr; }
    char* destination(unsigned slot) const
    {
        if (slot >= slots_) throw std::out_of_range("host staging: no such slot");
        return vram_.ptr + slot * slot_bytes_;
    }

    void begin(const plan& p) { begin(p, vram_.ptr); }
    void begin(const plan& p, char* destination)
    {
        p_ = &p;
        destination_ = destination;
        chunks_ = (p.page.size() + chunk_ - 1) / chunk_;
        if (chunks_ > room_) {
            left_.reset(new std::atomic<uint32_t>[chunks_]);
            room_ = chunks_;
        }
        for (size_t c = 0; c < chunks_; c++) left_[c] = uint32_t(std::min<size_t>(chunk_, p.page.size() - c * chunk_));
        if (how_ == place::records) chunk_firsts(p, chunk_, first_);
    }
    // Slot j's page is in host RAM.
    void landed(uint64_t j)
    {
        const size_t c = j / chunk_;
        if (j >= p_->page.size()) throw std::logic_error("host staging: a page landed outside the plan");
        const uint32_t was = left_[c].fetch_sub(1, std::memory_order_acq_rel);  // acq_rel: the chunk's other pages are seen
        if (!was) throw std::logic_error("host staging: a page landed twice");
        if (was > 1) return;
        if (how_ == place::pages) {
            copy(destination_ + c * chunk_ * PAGE, host_.get() + c * chunk_ * PAGE, std::min<size_t>(chunk_, p_->page.size() - c * chunk_) * PAGE);
            return;
        }
        for (uint32_t k = first_[c]; k < first_[c + 1]; k++)
            memcpy(records_.ptr + uint64_t(k) * l_.record, host_.get() + in_slots(*p_, l_, k), l_.record);
        copy(destination_ + uint64_t(first_[c]) * l_.record, records_.ptr + uint64_t(first_[c]) * l_.record, uint64_t(first_[c + 1] - first_[c]) * l_.record);
    }
    // Every page landed: waits for the copies; returns the payload bytes through host RAM.
    uint64_t finish()
    {
        for (size_t c = 0; c < chunks_; c++) if (left_[c]) throw std::logic_error("host staging: pages missing at the end of a read");
        xmem::arbiter::check_cu(cuStreamSynchronize(stream_.s), "staged copy to VRAM");
        const uint64_t pages = p_->page.size() * PAGE, records = p_->id.size() * uint64_t(l_.record);
        return how_ == place::pages ? 2 * pages : pages + 3 * records;
    }

    void drain_on_error() noexcept
    {
        xmem::arbiter::log_cu_err(cuStreamSynchronize(stream_.s), "drain staged copies after read failure");
    }

    // A fatal ring error can leave submission state indeterminate. Keep its registered
    // landing addresses valid until process exit if CQEs could not be drained.
    void retain_landing_until_exit() noexcept
    {
        host_.release();
        reg_.ptr = nullptr;
    }

private:
    static char* allocate_host(size_t bytes)
    {
        auto* p = static_cast<char*>(aligned_alloc(PAGE, bytes));
        if (!p) {
            const int error = errno;
            throw std::runtime_error("host staging allocation requested_bytes=" + std::to_string(bytes) + ": " + strerror(error));
        }
        return p;
    }

    void copy(char* to, const char* from, size_t n)
    {
        if (n) xmem::arbiter::check_rt(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_.s)), "staged copy to VRAM");
    }
    layout l_;
    place how_;
    uint32_t chunk_;
    size_t slot_bytes_;  // VRAM per slot
    unsigned slots_;
    const plan* p_ = nullptr;
    char* destination_ = nullptr;
    std::unique_ptr<char, decltype(&free)> host_;
    xmem::arbiter::HostRegGuard reg_;
    xmem::arbiter::PinnedHostGuard<char> records_;
    xmem::arbiter::RtDeviceMem<char> vram_;
    xmem::arbiter::StreamGuard stream_;
    std::unique_ptr<std::atomic<uint32_t>[]> left_;  // pages still out, per chunk of this batch
    size_t chunks_ = 0, room_ = 0;
    std::vector<uint32_t> first_;
};

}  // namespace vsearch
