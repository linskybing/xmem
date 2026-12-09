// Multi-drive kernel-bypass NVMe P2P issuer and VMM extent helper for arbiter benchmarks.
// Uses xmem/drives.h probe + xmem::p2p_vram + CpuP2P (zero Linux block layer or host bounce buffer).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpu_issuer.h"
#include "cuda_raii.h"
#include "extent.h"
#include "issuer.h"
#include "xmem/doorbell.h"
#include "xmem/drives.h"
#include "xmem/host.h"
#include "xmem/options.h"

namespace xmem::arbiter {

// Exportable GPUDirect-capable VMM VRAM allocation for direct NVMe P2P DMA.
struct P2pVramExtent {
    size_t len = 0;
    CUdeviceptr ptr = 0;
    CUmemGenericAllocationHandle handle = 0;
    bool mapped = false;

    P2pVramExtent() = default;
    P2pVramExtent(CUdevice dev, size_t req_bytes)
    {
        const CUmemAllocationProp prop = xmem::p2p_vram(dev);
        size_t gran = 0;
        check_cu(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "alloc gran");
        len = ((req_bytes + gran - 1) / gran) * gran;
        try {
            check_cu(cuMemCreate(&handle, len, &prop, 0), "cuMemCreate");
            check_cu(cuMemAddressReserve(&ptr, len, 0, 0, 0), "cuMemAddressReserve");
            check_cu(cuMemMap(ptr, len, 0, handle, 0), "cuMemMap");
            mapped = true;
            CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
            check_cu(cuMemSetAccess(ptr, len, &access, 1), "cuMemSetAccess");
            check_cu(cuMemsetD8(ptr, 0, len), "cuMemsetD8 p2p extent");
        } catch (...) {
            release();
            throw;
        }
    }
    ~P2pVramExtent() { release(); }
    P2pVramExtent(const P2pVramExtent&) = delete;
    P2pVramExtent& operator=(const P2pVramExtent&) = delete;

    FdGuard export_fd() const
    {
        int vfd = -1;
        check_cu(cuMemExportToShareableHandle(&vfd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
                 "cuMemExportToShareableHandle");
        return FdGuard(vfd);
    }

    void release() noexcept
    {
        if (mapped) log_cu_err(cuMemUnmap(ptr, len), "cuMemUnmap");
        if (ptr) log_cu_err(cuMemAddressFree(ptr, len), "cuMemAddressFree");
        if (handle) log_cu_err(cuMemRelease(handle), "cuMemRelease");
        mapped = false;
        ptr = 0;
        handle = 0;
        len = 0;
    }
};

// Writes lba_magic(global_blk_idx) across the first seed_bytes of raw unmounted partition `/dev/<part>` via O_DIRECT.
inline void seed_nvme_pattern(const std::string& part, uint64_t seed_bytes, size_t drive_idx = 0, size_t num_drives = 1)
{
    xmem::checked_parts({part});
    const std::string path = "/dev/" + part;
    FdGuard fd(open(path.c_str(), O_RDWR | O_DIRECT | O_EXCL));
    if (fd.get() < 0)
        throw std::runtime_error("seed_nvme_pattern: open " + path + " (O_RDWR|O_DIRECT|O_EXCL): " + std::strerror(errno));

    constexpr size_t CHUNK = 1ULL << 20;
    constexpr size_t BLK = 4096;
    struct AlignedDeleter { void operator()(uint8_t* p) const { std::free(p); } };
    std::unique_ptr<uint8_t, AlignedDeleter> buf(static_cast<uint8_t*>(aligned_alloc(BLK, CHUNK)));
    if (!buf) throw std::runtime_error("seed_nvme_pattern: aligned_alloc");

    for (uint64_t off = 0; off < seed_bytes; off += CHUNK) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(CHUNK, seed_bytes - off));
        std::memset(buf.get(), 0, n);
        for (size_t b = 0; b < n; b += BLK) {
            const uint64_t blk_idx = stripe_local_to_global_4k((off + b) / BLK, drive_idx, num_drives);
            const uint64_t val = lba_magic(blk_idx);
            std::memcpy(buf.get() + b, &val, sizeof(val));
        }
        size_t wrote = 0;
        while (wrote < n) {
            const ssize_t rc = pwrite(fd.get(), buf.get() + wrote, n - wrote, static_cast<off_t>(off + wrote));
            if (rc <= 0) throw std::runtime_error("seed_nvme_pattern: pwrite: " + std::string(std::strerror(errno)));
            wrote += static_cast<size_t>(rc);
        }
    }
    if (fsync(fd.get()) != 0)
        throw std::runtime_error("seed_nvme_pattern: fsync: " + std::string(std::strerror(errno)));
}

// The partitions, held O_EXCL (refused while mounted or in use) for as long as the issuers on them run: made once, before
// every MultiDriveCpuP2P on them, so several queue sets of one process can share the drives.
class HeldParts {
public:
    explicit HeldParts(const std::vector<std::string>& parts) : parts_(parts)
    {
        if (parts.empty() || parts.size() > xmem::DRIVES)
            throw std::invalid_argument("nvme_p2p: 1..DRIVES partitions required");
        for (const std::string& p : parts) {
            fds_.emplace_back(open(("/dev/" + p).c_str(), O_RDONLY | O_EXCL));
            if (fds_.back().get() < 0)
                throw std::runtime_error("nvme_p2p: open /dev/" + p + " (O_EXCL): " + std::strerror(errno));
        }
    }
    const std::vector<std::string>& parts() const { return parts_; }

private:
    std::vector<std::string> parts_;
    std::vector<FdGuard> fds_;
};

// Striped multi-drive CpuP2P issuer over 1..DRIVES NVMe partitions bound to reserved GPU/arbiter queue ids: queues
// first_queue .. first_queue + nq - 1 past the first isolated id of each drive, so several issuers (one per arbiter thread,
// as SPDK's one queue pair per thread) drive the same drives on disjoint queues. Drives may differ in LBA size: commands
// count in the largest one.
class MultiDriveCpuP2P : public Issuer {
public:
    MultiDriveCpuP2P(const HeldParts& held, const std::string& nvme_given, unsigned nq, unsigned qd, unsigned first_queue = 0)
        : min_drive_qd_(nq * qd)
    {
        const std::vector<std::string>& parts = held.parts();
        drives_.resize(parts.size());
        min_part_bytes_ = UINT64_MAX;
        for (size_t d = 0; d < parts.size(); ++d) {
            Drive& dr = drives_[d];
            dr.ns = xmem::probe("/sys", parts[d], nvme_given);
            if (dr.ns.linux_queues < 0)
                throw std::runtime_error("nvme_p2p: cannot count Linux queues of " + parts[d]);
            if (!dr.ns.lba_bytes || xmem::arbiter::NVME_PAGE % dr.ns.lba_bytes != 0)
                throw std::runtime_error("nvme_p2p: LBA size must divide 4096B (" + parts[d] + ")");
            const unsigned qid0 = xmem_first_qid(static_cast<uint32_t>(dr.ns.linux_queues)) + first_queue;
            if (qid0 + nq - 1U > 0xffffU)
                throw std::runtime_error("nvme_p2p: queue ids exceed 65535 on " + parts[d]);
            min_part_bytes_ = std::min(min_part_bytes_, dr.ns.bytes);
            max_xfer_ = std::min(max_xfer_, static_cast<uint32_t>(std::min<uint64_t>(dr.ns.max_transfer, MAX_TRANSFER)));
            lba_bytes_ = std::max(lba_bytes_, dr.ns.lba_bytes);
            dr.ex = std::make_unique<Extents>(dr.ns.lba_bytes, max_xfer_);
            dr.issuer = std::make_unique<CpuP2P>(dr.ns.bdf, dr.ns.pci, static_cast<uint16_t>(qid0), nq, qd,
                                                 dr.ns.nsid, dr.ns.lba_bytes, *dr.ex);
            total_qd_ += nq * qd;
        }
        stripe_lbas_ = STRIPE_4K * (NVME_PAGE / lba_bytes_);
        for (Drive& dr : drives_) dr.scale = lba_bytes_ / dr.ns.lba_bytes;
    }

    MultiDriveCpuP2P(const MultiDriveCpuP2P&) = delete;
    MultiDriveCpuP2P& operator=(const MultiDriveCpuP2P&) = delete;

    void add_tenant_extent(uint32_t tenant, const P2pVramExtent& ext, uint64_t max_lbas_per_drive)
    {
        for (Drive& dr : drives_) {
            const FdGuard vfd = ext.export_fd();
            dr.ex->add(Extent{tenant, ext.len, dr.issuer->pin(vfd.get(), static_cast<uint64_t>(ext.ptr), ext.len)});
            dr.ex->drive(tenant, DriveExtent{dr.ns.lba0, max_lbas_per_drive * dr.scale});
        }
    }

    bool submit(const Cmd& c, double now_ns) override
    {
        const size_t nd = drives_.size();
        if (nd == 1) {
            Cmd dc = c;
            dc.lba += drives_[0].ns.lba0;
            return drives_[0].issuer->submit(dc, now_ns);
        }
        if ((c.lba % stripe_lbas_) + (c.bytes / lba_bytes()) > stripe_lbas_)
            throw std::invalid_argument("nvme_p2p: request crosses stripe boundary");
        const StripeAddr sa = stripe_global_to_local(c.lba, stripe_lbas_, nd);
        const Drive& dr = drives_[sa.drive];
        Cmd dc = c;
        dc.lba = dr.ns.lba0 + sa.lba * dr.scale;
        return drives_[sa.drive].issuer->submit(dc, now_ns);
    }

    void kick() override
    {
        for (Drive& dr : drives_) dr.issuer->kick();
    }

    unsigned reap(Done* out, unsigned max, double now_ns) override
    {
        unsigned total = 0;
        const size_t nd = drives_.size();
        for (size_t k = 0, d = reap_next_; k < nd && total < max; ++k, d = d + 1 == nd ? 0 : d + 1)
            total += drives_[d].issuer->take_unflushed(out + total, max - total, now_ns);
        if (++reap_next_ == nd) reap_next_ = 0;
        return drives_[0].issuer->flushed(total);  // one flush for all drives: they all write into the current context's GPU
    }

    unsigned errors() const override
    {
        unsigned errs = 0;
        for (const Drive& dr : drives_) errs += dr.issuer->errors();
        return errs;
    }

    uint64_t min_part_lbas() const { return min_part_bytes_ / lba_bytes_; }
    uint32_t lba_bytes() const { return lba_bytes_; }
    uint32_t max_transfer() const { return max_xfer_; }
    unsigned total_qd() const { return total_qd_; }
    unsigned min_drive_qd() const { return min_drive_qd_; }
    size_t num_drives() const { return drives_.size(); }
    const xmem::namespace_info& drive_ns(size_t i) const { return drives_.at(i).ns; }
    unsigned long long drive_taken(size_t i) const { return drives_.at(i).issuer->taken(); }

private:
    struct Drive {
        xmem::namespace_info ns{};
        uint64_t scale = 1;  // drive LBAs per command LBA (the largest LBA size of the drives)
        std::unique_ptr<Extents> ex;
        std::unique_ptr<CpuP2P> issuer;
    };

    uint64_t stripe_lbas_ = 64;
    uint64_t min_part_bytes_ = 0;
    uint32_t max_xfer_ = MAX_TRANSFER;
    uint32_t lba_bytes_ = 0;
    unsigned total_qd_ = 0;
    unsigned min_drive_qd_ = 0;
    size_t reap_next_ = 0;
    std::vector<Drive> drives_;
};

}  // namespace xmem::arbiter
