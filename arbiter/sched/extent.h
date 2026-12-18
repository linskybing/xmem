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
#include "xmem/core/pages.h"
#include "sched/ring.h"
#include "sched/wfq.h"

namespace xmem::arbiter {

using xmem::GPU_PAGE;
using xmem::NVME_PAGE;
constexpr uint64_t STRIPE_4K = 64;
// Largest command the arbiter issues; a drive with a smaller MDTS lowers it (nvme_p2p_issuer).
constexpr uint32_t MAX_TRANSFER = 128 << 10;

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

// lba moved into the nearest stripe of drive d among the whole stripes of [base, base + span), offset in the stripe kept:
// a reader bound to one drive. Needs at least 2 x num_drives whole stripes in the span.
inline constexpr uint64_t bind_to_drive(uint64_t lba, uint64_t base, uint64_t span, uint64_t stripe_lbas, size_t num_drives, size_t d)
{
    if (num_drives <= 1) return lba;
    const uint64_t g = base + lba, s = g / stripe_lbas, n = num_drives;
    const uint64_t first = (base + stripe_lbas - 1) / stripe_lbas, last = (base + span) / stripe_lbas;
    if (last < first + 2 * n || d >= n) throw std::invalid_argument("bind_to_drive: span too small or drive out of range");
    uint64_t t = s + (d + n - s % n) % n;
    if (t < first) t += n;
    if (t >= last) t -= n;
    return t * stripe_lbas + g % stripe_lbas - base;
}

struct DriveMap { uint64_t lba0, scale; uint32_t lba_bytes; };  // partition start (drive LBAs), drive LBAs per command LBA, LBA size
struct DriveLba { size_t drive; uint64_t lba; };

// The drive and the LBA on it (its own LBA size) that a command LBA (the largest LBA size) reads: one drive unstriped,
// several in stripes of d.stripe_lbas(); d.drive_map(i) gives drive i's DriveMap. MultiDriveCpuP2P::submit and the content check.
template <class Drives>
inline DriveLba drive_lba(uint64_t lba, const Drives& d)
{
    if (d.num_drives() <= 1) return {0, d.drive_map(0).lba0 + lba};
    const StripeAddr sa = stripe_global_to_local(lba, d.stripe_lbas(), d.num_drives());
    const DriveMap m = d.drive_map(sa.drive);
    return {sa.drive, m.lba0 + sa.lba * m.scale};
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
        : lba_bytes_(lba_bytes), max_bytes_(max_bytes), page_(m == Memory::vram ? GPU_PAGE : NVME_PAGE),
          page_mask_(page_ - 1), lba_shift_(ctz(lba_bytes_)), page_shift_(ctz(page_))
    {
        if (!lba_bytes || NVME_PAGE % lba_bytes || !max_bytes || max_bytes % NVME_PAGE)
            throw std::invalid_argument("extents: LBA size must divide 4 KiB, max transfer a multiple of it");
    }
    bool vram() const { return page_ == GPU_PAGE; }
    unsigned lba_shift() const { return lba_shift_; }
    uint64_t bus_addr(uint32_t extent, uint64_t off) const { return bus_of(bus_.at(extent), off); }
    uint32_t add(Extent e)
    {
        if (e.len == 0 || (e.len & page_mask_) || e.bus.size() != (e.len >> page_shift_))
            throw std::invalid_argument("extents: length and bus addresses do not match");
        meta_.push_back(ExtentMeta{e.tenant, 0u, e.len});
        bus_.push_back(std::move(e.bus));
        return uint32_t(meta_.size() - 1);
    }
    void drive(uint32_t tenant, DriveExtent d)
    {
        if (drives_.size() <= tenant) drives_.resize(tenant + 1, {0, 0});
        drives_[tenant] = d;
    }
    void revoke(uint32_t tenant)
    {
        if (tenant < drives_.size()) drives_[tenant] = {0, 0};
        for (size_t i = 0; i < meta_.size(); i++)
            if (meta_[i].tenant == tenant) meta_[i].len = 0, bus_[i].clear();
    }
    // A request becomes a command only if the tenant owns the extent, the range fits it and the drive extent, and the
    // sizes are whole NVMe pages; otherwise nothing is sent (the caller answers REJECTED).
    bool command(uint32_t tenant, const Req& r, Cmd& out) const
    {
        if (__builtin_expect(r.extent >= meta_.size() || tenant >= drives_.size(), 0))
            return false;
        const ExtentMeta& m = meta_[r.extent];
        const DriveExtent& d = drives_[tenant];
        const uint64_t bad_bits = (m.tenant ^ tenant) | ((r.op - 1u) & ~1u) | ((r.bytes | r.offset) & NVME_MASK);
        const uint64_t end_off = r.offset + r.bytes;
        const uint64_t n = r.bytes >> lba_shift_;
        const uint64_t end_lba = r.lba + n;
        const bool invalid = (bad_bits != 0) | (r.bytes == 0) | (r.bytes > max_bytes_) | (end_off < r.offset) |
                             (end_off > m.len) | (end_lba < r.lba) | (end_lba > d.lbas);
        if (__builtin_expect(invalid, 0))
            return false;
        out = Cmd{tenant, r.op, d.lba0 + r.lba, r.bytes, r.extent, r.offset, r.tag};
        return true;
    }
    // The bus address of every 4 KiB piece of a command (PRP1, then PRP2 or the PRP list entries).
    unsigned pieces(const Cmd& c, uint64_t* out, unsigned max) const
    {
        const auto& b = bus_.at(c.extent);
        unsigned n = 0;
        for (uint64_t o = c.offset; o < c.offset + c.bytes && n < max; o += NVME_PAGE)
            out[n++] = bus_of(b, o);
        return n;
    }

private:
    static constexpr uint64_t NVME_MASK = NVME_PAGE - 1;
    struct ExtentMeta { uint32_t tenant = 0; uint32_t pad = 0; uint64_t len = 0; };
    static unsigned ctz(uint64_t v)
    {
        unsigned s = 0;
        if (v) while ((v & 1ull) == 0) v >>= 1, s++;
        return s;
    }
    uint64_t bus_of(const std::vector<uint64_t>& b, uint64_t off) const { return b[off >> page_shift_] + (off & page_mask_); }
    uint32_t lba_bytes_, max_bytes_;
    uint64_t page_, page_mask_;
    unsigned lba_shift_, page_shift_;
    std::vector<ExtentMeta> meta_;
    std::vector<std::vector<uint64_t>> bus_;
    std::vector<DriveExtent> drives_;
};

}  // namespace xmem::arbiter
