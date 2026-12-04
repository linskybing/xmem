// xmem::store: `pages` pages of XMEM_PAGE bytes cached in VRAM (L1) and host RAM (L2) over an SSD, which holds only
// what L2 cannot. The SSD comes from the environment: XMEM_PART, raw partitions of real SSDs (xmem::device); XMEM_EMU=1,
// one played by the GPU over a host-RAM image (xmem/emu.cuh; one fixed SSD shape, EMU_*); neither, no SSD (every page
// must fit in L2). Sizes in pages, AUTO by default: L2 = every page if MemAvailable less HOST_RESERVE allows, else what it
// allows (less the emulator's image); L1 = free VRAM at open() less VRAM_RESERVE and the cache's state.
//
// Order: store(pages); put()/commit() for data made before the cache (into L2 slots while they last; onto the SSD only if
// not every page fits, and only where it differs from what is there); the app's own VRAM allocations; open(); CUDA graph
// capture; start(); kernels on get(); stop(). Whatever the app allocates after open() must fit in the VRAM reserve.
// With the emulator its kernel never ends: every kernel launched while started must be loaded before start()
// (cudaFuncGetAttributes) or CUDA_MODULE_LOADING=EAGER, else it hangs.
#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#include "xmem/cache.cuh"
#include "xmem/emu.cuh"
#include "xmem/host.h"

namespace xmem {

class store {
public:
    static constexpr uint64_t AUTO = ~0ull;
    struct sizes {
        uint64_t l1 = AUTO, l2 = AUTO;  // pages; l2 = 0: no host tier
    };

    explicit store(uint64_t pages) : store(pages, sizes()) {}
    store(uint64_t pages, sizes s) : pages_(pages), l1_(s.l1), written_((pages + 7) / 8)
    {
        c_.shift = page_shift();
        page_ = page_bytes(c_);
        const bool part = !env_list("XMEM_PART").empty();
        const bool emu = env_u64("XMEM_EMU", 0) != 0;
        if (part && emu)
            fail("set XMEM_PART (a real SSD) or XMEM_EMU=1 (an emulated one), not both");
        kind_ = part ? REAL : emu ? EMU : NONE;
        l2_ = s.l2 == AUTO ? auto_l2() : s.l2;
        fit_ = l2_ >= pages;
        if (kind_ == NONE && !fit_)
            fail("no SSD (set XMEM_PART or XMEM_EMU=1) and L2 holds " + std::to_string(l2_) + " of " +
                 std::to_string(pages) + " pages");
        if (l2_) {  // CUDA packs small pinned allocations 2 KiB apart: one MPS more, the start rounded up
            if (cudaHostAlloc(&l2_base_, pieces(c_, l2_) * MPS + MPS, cudaHostAllocMapped))
                fail("L2: cudaHostAlloc");
            l2_host_ = l2_base_ + (-(uintptr_t) l2_base_ & (MPS - 1));
            ck(cudaHostGetDevicePointer(&l2_dev_, l2_host_, 0), "L2 device pointer");
        }
        if (kind_ == EMU && !fit_) {
            if (cudaHostAlloc(&image_, pages * page_, cudaHostAllocMapped))
                fail("emulator image: cudaHostAlloc");
            ck(cudaHostGetDevicePointer(&image_dev_, image_, 0), "image device pointer");
        }
        for (const std::string& name : kind_ == REAL && !fit_ ? parts() : std::vector<std::string>()) {
            const std::string dev = "/dev/" + name;
            fds_.push_back(::open(dev.c_str(), O_RDWR | O_DIRECT | O_EXCL));  // refused while mounted
            if (fds_.back() < 0)
                fail("open " + dev);
        }
        for (int fd : fds_) {
            const off_t size = lseek(fd, 0, SEEK_END);
            if (size < 0 || (uint64_t) size < (pages + fds_.size() - 1) / fds_.size() * page_)
                fail("a partition of XMEM_PART is smaller than its share of the pages");
        }
    }

    // Before open(): the device pointer where a kernel is to write pages [first, first + n); commit() after it. One put
    // at a time, each page once.
    uint8_t* put(uint64_t first, uint32_t n)
    {
        if (opened_ || put_n_)
            fail(opened_ ? "put after open()" : "put before the previous commit()");
        if (first + n > pages_ || !n)
            fail("put outside the pages");
        for (uint64_t p = first; p < first + n; p++) {
            if (written_[p / 8] >> (p % 8) & 1)
                fail("page " + std::to_string(p) + " put twice");
            written_[p / 8] |= 1 << (p % 8);
        }
        put_first_ = first, put_n_ = n, put_slot_ = slot_page_.size();
        if (kind_ == REAL && !fit_ && stage_n_ < n) {  // staging, then the SSD's copy: sized by the largest put
            cudaFreeHost(stage_);
            if (cudaHostAlloc(&stage_, 2 * static_cast<size_t>(n) * page_, cudaHostAllocMapped))
                fail("staging: cudaHostAlloc");
            ck(cudaHostGetDevicePointer(&stage_dev_, stage_, 0), "staging device pointer");
            stage_n_ = n;
        }
        if (put_slot_ + n <= l2_) {
            for (uint32_t i = 0; i < n; i++)
                slot_page_.push_back(first + i);
            return l2_dev_ + put_slot_ * page_;
        }
        put_slot_ = NO_SLOT;
        return kind_ == EMU ? image_dev_ + first * page_ : stage_dev_;
    }

    // After the kernel that filled put()'s pointer (on stream s): unless every page fits in L2, the pages reach the SSD.
    void commit(cudaStream_t s)
    {
        if (!put_n_)
            fail("commit without put");
        ck(cudaStreamSynchronize(s), "commit: the put's kernel");
        const uint64_t first = put_first_;
        const uint32_t n = put_n_;
        const size_t bytes = n * page_;
        uint8_t* l2 = put_slot_ == NO_SLOT ? nullptr : l2_host_ + put_slot_ * page_;
        put_n_ = 0;
        if (fit_)
            return;
        if (kind_ == EMU) {
            if (l2)
                memcpy(image_ + first * page_, l2, bytes);
            return;
        }
        uint8_t *src = l2 ? l2 : stage_, *old = stage_ + stage_n_ * page_;
        if (io(false, old, first, n) && !memcmp(old, src, bytes))
            return;  // the SSDs hold these bytes already: no write
        if (!io(true, src, first, n))
            fail("write to the SSD");
    }

    // The cache: L1 from the free VRAM (AUTO) or as given, L2 with the put pages, the SSD's queues or the emulator.
    void open()
    {
        if (opened_ || put_n_)
            fail(opened_ ? "open() twice" : "open() before the last commit()");
        ck(cudaDeviceSynchronize(), "open: pending work");
        close_parts();
        cudaFreeHost(stage_), stage_ = stage_dev_ = nullptr, stage_n_ = 0;
        if (l1_ == AUTO)
            l1_ = auto_l1();
        if (kind_ == REAL) {
            ssd_ = std::make_unique<device>((uint32_t) l1_, (uint32_t) l2_, pages_, l2_ ? l2_host_ : nullptr);
            c_ = ssd_->get();
        } else {  // with no SSD, every page fits: the controller is never started and its "image" never touched
            emu_ = std::make_unique<emu_device>((uint32_t) l1_, (uint32_t) l2_, 8, pages_, true,
                                                image_ ? image_dev_ : l2_dev_, l2_ ? l2_dev_ : nullptr);
            c_ = emu_->c;
        }
        ck(adopt_l2(c_, slot_page_.data(), (uint32_t) slot_page_.size(), fit_), "adopt L2");
        slot_page_ = std::vector<uint64_t>();
        opened_ = true;
        std::string ssd = kind_ == EMU ? "emulated SSD" : kind_ == NONE ? "no SSD" : "";
        for (const std::string& name : kind_ == REAL ? parts() : std::vector<std::string>())
            ssd += (ssd.empty() ? "" : ",") + name;
        printf("xmem::store: %s, %llu pages of %zu B: L1 %llu, L2 %llu%s\n", ssd.c_str(), (unsigned long long) pages_,
               page_, (unsigned long long) l1_, (unsigned long long) l2_, fit_ ? " (every page in L2: no SSD I/O)" : "");
    }

    const cache& get() const
    {
        if (!opened_)
            fail("get() before open()");
        return c_;
    }

    // The emulator's controller, once (it keeps its queue positions in registers); nothing for a real SSD or none.
    void start()
    {
        get();
        if (started_)
            fail("start() twice");
        started_ = true;
        if (kind_ == EMU)
            emu_->start(EMU_LAT_NS, EMU_IOPS, EMU_MBPS * 1000000);
    }
    void stop()
    {
        if (started_ && kind_ == EMU)
            emu_->stop_controller();
        started_ = false;
    }

    // L1 hits, L2 hits, SSD reads, SSD writes so far.
    void counters(unsigned long long n[4]) const { ck(xmem::counters(get(), n), "counters"); }
    unsigned error() const { return xmem::error(get()); }  // see xmem::error
    bool fits() const { return fit_; }
    uint64_t l1() const { return l1_; }
    uint64_t l2() const { return l2_; }

    ~store()
    {
        stop();
        ssd_.reset();  // its queues go before the memory they use
        emu_.reset();
        close_parts();
        cudaFreeHost(stage_);
        cudaFreeHost(image_);
        cudaFreeHost(l2_base_);
    }
    store(const store&) = delete;
    store& operator=(const store&) = delete;

private:
    enum { NONE, REAL, EMU };
    static constexpr uint64_t NO_SLOT = ~0ull;

    [[noreturn]] static void fail(const std::string& what) { throw std::runtime_error("xmem::store: " + what); }
    static void ck(cudaError_t e, const char* what)
    {
        if (e)
            fail(std::string(what) + ": " + cudaGetErrorString(e));
    }
    // Fixed, not knobs: no run varies them. Reserves leave the OS and the caller's own buffers room; the emulated SSD is one
    // fixed shape that paces tests.
    static constexpr uint64_t HOST_RESERVE = 4ull << 30, VRAM_RESERVE = 512ull << 20;
    static constexpr uint64_t EMU_LAT_NS = 70000, EMU_IOPS = 330000, EMU_MBPS = 680;

    uint64_t auto_l2() const
    {
        uint64_t avail = 0;
        FILE* f = fopen("/proc/meminfo", "r");
        char line[256];
        while (f && fgets(line, sizeof line, f))
            if (strncmp(line, "MemAvailable:", 13) == 0) {
                if (!(std::istringstream(line + 13) >> avail))  // kB
                    avail = 0;
                break;
            }
        if (f)
            fclose(f);
        avail *= 1024;
        const uint64_t reserve = HOST_RESERVE, all = pages_ * page_;
        avail = avail > reserve ? avail - reserve : 0;
        if (avail >= all)
            return pages_;
        const uint64_t image = kind_ == EMU ? all : 0;
        return avail > image ? (avail - image) / page_ : 0;
    }

    uint64_t auto_l1() const
    {
        size_t free = 0, total = 0;
        ck(cudaMemGetInfo(&free, &total), "free VRAM");
        const size_t nd = kind_ == REAL ? parts().size() : 1;
        const auto room = [&](uint64_t n1) { return VRAM_RESERVE + n1 * page_ + state_bytes(pages_, n1, l2_, nd) <= free; };
        uint64_t lo = std::min<uint64_t>(64, pages_), hi = pages_;  // the most L1 slots that fit, beside their state
        if (!room(lo))
            fail("not enough free VRAM for L1");
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo + 1) / 2;
            room(mid) ? lo = mid : hi = mid - 1;
        }
        return lo;
    }

    void close_parts()
    {
        for (int fd : fds_)
            close(fd);
        fds_.clear();
    }

    // Pages [first, first + n) at buf read from or written to the partitions, striped as the cache does (page p is
    // page p / drives of drive p % drives); false on an error.
    bool io(bool write, uint8_t* buf, uint64_t first, uint32_t n)
    {
        const size_t nd = fds_.size();
        // shortcut: a striped put moves one page per system call; one pwritev per drive if puts get slow
        for (uint64_t p = first, run; p < first + n; p += run, buf += run * page_) {
            run = nd == 1 ? first + n - p : 1;
            for (size_t done = 0; done < run * page_;) {
                const auto off = static_cast<off_t>(p / nd * page_ + done);
                const ssize_t r = write ? pwrite(fds_[p % nd], buf + done, run * page_ - done, off)
                                        : pread(fds_[p % nd], buf + done, run * page_ - done, off);
                if (r < 0 && errno == EINTR)
                    continue;
                if (r <= 0)
                    return false;
                done += r;
            }
        }
        return true;
    }

    uint64_t pages_, l1_, l2_ = 0;
    size_t page_ = 0;
    int kind_ = NONE;
    std::vector<int> fds_;              // the partitions, for puts that do not fit in L2
    bool fit_ = false, opened_ = false, started_ = false;
    cache c_{};
    std::vector<uint8_t> written_;      // a bit per page: put once
    std::vector<uint64_t> slot_page_;  // the page each L2 slot holds, until open()
    uint8_t *l2_base_ = nullptr, *l2_host_ = nullptr, *l2_dev_ = nullptr;
    uint8_t *image_ = nullptr, *image_dev_ = nullptr;  // the emulator's, when not every page fits
    uint8_t *stage_ = nullptr, *stage_dev_ = nullptr;  // a real SSD's: a put's pages, then the SSD's copy of them
    uint64_t stage_n_ = 0, put_first_ = 0, put_slot_ = 0;
    uint32_t put_n_ = 0;
    std::unique_ptr<device> ssd_;
    std::unique_ptr<emu_device> emu_;
};

}  // namespace xmem
