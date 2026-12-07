// Tenants' registered VRAM extents and drive extents, and the checks every request passes before it becomes a command.
// A VRAM extent is memory the arbiter imported from the tenant and pinned through xmem.ko;
// `bus` holds its bus address per 64 KiB GPU page. The arbiter builds every PRP
// from (extent, offset), so a tenant never passes a bus address. Extents of Memory::host are pinned host RAM, 4 KiB
// pages (a CPU-issued queue into host memory, no P2P).
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "ring.h"
#include "wfq.h"

namespace xmem::arbiter {

constexpr uint64_t GPU_PAGE = 64 << 10, NVME_PAGE = 4096, STRIPE_4K = 64;

struct StripeAddr { size_t drive; uint64_t lba; };

inline constexpr StripeAddr stripe_global_to_local(uint64_t global_lba, uint64_t stripe_lbas, size_t num_drives)
{
    if (num_drives <= 1) return {0, global_lba};
    const uint64_t stripe = global_lba / stripe_lbas;
    return {static_cast<size_t>(stripe % num_drives), (stripe / num_drives) * stripe_lbas + (global_lba % stripe_lbas)};
}

inline constexpr uint64_t stripe_local_to_global_4k(uint64_t local_4k, size_t drive_idx, size_t num_drives)
{
    if (num_drives <= 1) return local_4k;
    return ((local_4k / STRIPE_4K) * num_drives + drive_idx) * STRIPE_4K + (local_4k % STRIPE_4K);
}

struct Extent {
    uint32_t tenant = 0;
    uint64_t len = 0;              // bytes, a multiple of the extents' page
    std::vector<uint64_t> bus;  // per page: GPU_PAGE for VRAM, NVME_PAGE for pinned host memory
};

struct DriveExtent { uint64_t lba0, lbas; };  // the tenant's LBA range on the drive

enum class Memory { vram, host };

class Extents {
public:
    Extents(uint32_t lba_bytes, uint32_t max_bytes, Memory m = Memory::vram)
        : lba_bytes_(lba_bytes), max_bytes_(max_bytes), page_(m == Memory::vram ? GPU_PAGE : NVME_PAGE)
    {
        if (!lba_bytes || NVME_PAGE % lba_bytes || !max_bytes || max_bytes % NVME_PAGE)
            throw std::invalid_argument("extents: LBA size must divide 4 KiB, max transfer a multiple of it");
    }
    bool vram() const { return page_ == GPU_PAGE; }
    uint32_t add(Extent e)
    {
        if (e.len == 0 || e.len % page_ || e.bus.size() != e.len / page_)
            throw std::invalid_argument("extents: length and bus addresses do not match");
        vram_.push_back(std::move(e));
        return uint32_t(vram_.size() - 1);
    }
    void drive(uint32_t tenant, DriveExtent d)
    {
        if (drives_.size() <= tenant) drives_.resize(tenant + 1, {0, 0});
        drives_[tenant] = d;
    }
    // A request becomes a command only if the tenant owns the extent, the range fits it and the drive extent, and the
    // sizes are whole NVMe pages; otherwise nothing is sent (the caller answers REJECTED).
    bool command(uint32_t tenant, const Req& r, Cmd& out) const
    {
        if (r.extent >= vram_.size() || vram_[r.extent].tenant != tenant || tenant >= drives_.size())
            return false;
        const Extent& e = vram_[r.extent];
        const DriveExtent& d = drives_[tenant];
        if ((r.op != 0x01 && r.op != 0x02) || !r.bytes || r.bytes % NVME_PAGE || r.bytes > max_bytes_ ||
            r.offset % NVME_PAGE || r.offset > e.len || r.bytes > e.len - r.offset)
            return false;
        const uint64_t n = r.bytes / lba_bytes_;
        if (r.lba > d.lbas || n > d.lbas - r.lba)
            return false;
        out = Cmd{tenant, r.op, d.lba0 + r.lba, r.bytes, r.extent, r.offset, r.tag};
        return true;
    }
    // The bus address of every 4 KiB piece of a command (PRP1, then PRP2 or the PRP list entries).
    unsigned pieces(const Cmd& c, uint64_t* out, unsigned max) const
    {
        const Extent& e = vram_.at(c.extent);
        unsigned n = 0;
        for (uint64_t o = c.offset; o < c.offset + c.bytes && n < max; o += NVME_PAGE)
            out[n++] = bus_of(e, o);
        return n;
    }

private:
    uint64_t bus_of(const Extent& e, uint64_t off) const { return e.bus[off / page_] + off % page_; }
    uint32_t lba_bytes_, max_bytes_;
    uint64_t page_;
    std::vector<Extent> vram_;
    std::vector<DriveExtent> drives_;
};

}  // namespace xmem::arbiter
