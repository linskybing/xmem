// Host setup of xmem::cache on NVMe SSDs that Linux keeps: pins VRAM (completion queues + L1)
// and host RAM (submission queues + L2) through /dev/xmem, creates GPU queues on reserved queue
// IDs (0001 patch, nvme.reserved_queues) and maps the controllers' doorbells into the GPU.
// The drives come from a drive_options (options.h: XMEM_PART, the partition or whole namespace that holds the array,
// e.g. nvme0n1p3, not mounted, or several on different SSDs to stripe the array over them by page; XMEM_QUEUES, GPU
// queues per SSD; XMEM_PAGE, page bytes). The rest comes from sysfs: start LBA, LBA size, largest transfer, namespace,
// controller PCI address and the first queue ID clear of Linux's doorbells (doorbell.h); XMEM_NVME (PCI address) and
// XMEM_QID override the last two where sysfs lacks them (multipath namespace nodes), as lists in XMEM_PART's order.
// XMEM_DEV, a claim's node (/dev/xmem-<uid>), replaces /dev/xmem, the partition's block device and the controller's
// sysfs resource0: the claim names the drive, the first queue ID and the doorbell stride, and maps its own doorbells.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/cq_mark.h"
#include "xmem/default_cache.cuh"
#include "xmem/doorbell.h"
#include "xmem/options.h"

namespace xmem {

// Makes stream s wait, on no SM and no CPU, until a queue that has completed `done` commands has posted n more: the
// controller posts in ring order, so the phase bit of the last one's entry (DW3 bit 16) flips last. cq: the queue's
// completion ring in VRAM. Kernels launched on s after this find their completions posted (nvme_take does not wait).
// Odd passes of the ring wait with CU_STREAM_WAIT_VALUE_NOR, an optional device feature
// (CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR): without it they return an error.
// shortcut: no timeout, a controller that never answers stalls s; a watchdog that flips the slot is needed before
// this runs unattended.
inline CUresult nvme_wait(CUstream s, CUdeviceptr cq, uint64_t done, unsigned n)
{
    if (!n)
        return CUDA_SUCCESS;
    const cq_mark m = cq_mark_at(done + n - 1, QD);
    return cuStreamWaitValue32(s, cq + m.dw3_offset(), m.wait_value(),
                               m.phase ? CU_STREAM_WAIT_VALUE_AND : CU_STREAM_WAIT_VALUE_NOR);
}

struct xmem_pin { int32_t fd; uint32_t entries; uint64_t len, out; uint32_t pci, pad; uint64_t va; };  // pci: DMA device; va: for a stock nvidia.ko
struct xmem_host { uint64_t va, len, out; uint32_t pci, pad; };
struct xmem_queue { uint32_t pci; uint16_t qid, depth; uint64_t sq, cq; };
struct xmem_adopt { int32_t fd; uint32_t pci; uint64_t len, out; char uid[64]; uint64_t adopt_id; };  // another /dev/xmem file's VRAM pins move to this one; uid: its claim; adopt_id: for XMEM_UNPIN_VRAM
// A claim: pins for drive pci only, queues on ids [qid0, qid0 + nq) only, doorbells stride bytes apart; its node lists
// only itself (XMEM_CLAIM_LIST, room for n at out).
struct xmem_claim { char uid[64]; uint32_t pci, stride; uint16_t qid0, nq; uint32_t stuck; uint64_t vram, host, vram_used, host_used; };
struct xmem_claims { uint32_t n, pad; uint64_t out; };

// VMM properties for VRAM an SSD reads into by P2P: exportable as a POSIX fd (the pin takes it), and RDMA-capable where
// the device supports it (stock nvidia_p2p_get_pages_persistent requires the flag; GeForce refuses it).
inline CUmemAllocationProp p2p_vram(CUdevice d)
{
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = d;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    int rdma_vmm = 0;
    if (cuDeviceGetAttribute(&rdma_vmm, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, d) == CUDA_SUCCESS && rdma_vmm)
        prop.allocFlags.gpuDirectRDMACapable = 1;
    return prop;
}
#define XMEM_PIN _IOWR('x', 1, xmem::xmem_pin)
#define XMEM_HOST _IOW('x', 3, xmem::xmem_host)
#define XMEM_QUEUE _IOW('x', 4, xmem::xmem_queue)
#define XMEM_ADOPT _IOWR('x', 5, xmem::xmem_adopt)
#define XMEM_CLAIM_LIST _IOWR('x', 8, xmem::xmem_claims)
#define XMEM_UNPIN_VRAM _IOW('x', 9, uint64_t)

namespace detail {

struct unique_fd {
    int fd = -1;
    unique_fd() = default;
    ~unique_fd() { reset(-1); }
    unique_fd(const unique_fd&) = delete;
    unique_fd& operator=(const unique_fd&) = delete;
    int reset(int next) { if (fd >= 0 && fd != next) close(fd); return fd = next; }
    operator int() const { return fd; }
};

struct aligned_free {
    void operator()(uint8_t* p) const { std::free(p); }
};

// Exportable, P2P-capable VMM VRAM allocation freed cleanly on destruction.
struct vram_block {
    size_t len = 0;
    CUdeviceptr ptr = 0;
    CUmemGenericAllocationHandle handle = 0;
    bool mapped = false;

    vram_block() = default;
    vram_block(vram_block&& o) noexcept : len(o.len), ptr(o.ptr), handle(o.handle), mapped(o.mapped)
    {
        o.len = 0, o.ptr = 0, o.handle = 0, o.mapped = false;
    }
    vram_block& operator=(vram_block&& o) noexcept
    {
        if (this != &o) {
            release();
            len = o.len, ptr = o.ptr, handle = o.handle, mapped = o.mapped;
            o.len = 0, o.ptr = 0, o.handle = 0, o.mapped = false;
        }
        return *this;
    }
    vram_block(const vram_block&) = delete;
    vram_block& operator=(const vram_block&) = delete;
    ~vram_block() { release(); }

    void release() noexcept
    {
        bool fail = mapped && cuMemUnmap(ptr, len) != CUDA_SUCCESS;
        if (ptr && cuMemAddressFree(ptr, len) != CUDA_SUCCESS)
            fail = true;
        if (fail)
            fprintf(stderr, "xmem: unmapping pinned VRAM failed\n");
        if (handle && cuMemRelease(handle) != CUDA_SUCCESS)
            fprintf(stderr, "xmem: releasing pinned VRAM failed\n");
        ptr = 0, handle = 0, len = 0, mapped = false;
    }
};

inline vram_block alloc_p2p_vram(size_t min_bytes)
{
    if (!min_bytes)
        throw std::invalid_argument("xmem: P2P VRAM size must be > 0");
    CUdevice cudev = 0;
    if (const CUresult e = cuCtxGetDevice(&cudev))
        throw std::runtime_error("xmem: cuCtxGetDevice: CUresult " + std::to_string(e));
    const CUmemAllocationProp prop = p2p_vram(cudev);
    size_t gran = 0;
    if (const CUresult e = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM))
        throw std::runtime_error("xmem: granularity: CUresult " + std::to_string(e));
    vram_block b;
    b.len = (min_bytes + gran - 1) / gran * gran;
    CUresult e = cuMemCreate(&b.handle, b.len, &prop, 0);
    if (!e)
        e = cuMemAddressReserve(&b.ptr, b.len, 0, 0, 0);
    if (!e) {
        e = cuMemMap(b.ptr, b.len, 0, b.handle, 0);
        b.mapped = (e == CUDA_SUCCESS);
    }
    CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, cudev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    if (!e)
        e = cuMemSetAccess(b.ptr, b.len, &access, 1);
    if (e)
        throw std::runtime_error("xmem: allocate P2P VRAM: CUresult " + std::to_string(e));
    return b;
}

}  // namespace detail

class device {
public:
    // A cache of n1 VRAM and n2 host-RAM pages over pages logical pages of the SSDs, optionally reserving extra_pages
    // after the cache's pages for streams and creating host-polled stream queues per drive (o.stream_queues).
    // l2: caller-provided L2 memory (adopt_l2), else newly allocated.
    device(uint32_t n1, uint32_t n2, uint64_t pages, uint8_t* l2, const drive_options& o, uint64_t extra_pages = 0)
    {
        try {
            setup(n1, n2, pages, l2, o, extra_pages);
        } catch (...) {
            release();
            throw;
        }
    }

    ~device() { release(); }
    device(const device&) = delete;
    device& operator=(const device&) = delete;

    const cache& get() const { return c_; }

    struct stream_queue_info {
        uint32_t* sq = nullptr;
        volatile uint32_t* cq = nullptr;
        volatile uint32_t* sq_db = nullptr;
        volatile uint32_t* cq_db = nullptr;
        uint64_t* prp_host[IDS] = {};
        uint64_t prp_bus[IDS] = {};
    };

    // Drive d's controller: PCI address (as XMEM_NVME), the id the pins and queues are mapped for, doorbell stride and
    // first queue id; ids from qid0 + get().nq on are left to the caller (or host stream queues up to stream_queue_count()).
    struct controller { std::string bdf; uint32_t pci = 0, stride = 0; uint16_t qid0 = 0; };
    controller ctrl(uint32_t d) const { const drive& r = drives_.at(d); return {r.bdf, r.pci, r.stride, r.qid0}; }

    uint32_t drive_count() const { return c_.dev.nd; }
    uint32_t stream_queue_count() const { return stream_nq_; }
    const stream_queue_info& stream_queue(uint32_t d, uint32_t q) const
    {
        if (d >= c_.dev.nd || q >= stream_nq_)
            fail("stream queue index out of range");
        return stream_queues_[static_cast<size_t>(d) * stream_nq_ + q];
    }
    uint32_t drive_nsid(uint32_t d) const { if (d >= c_.dev.nd) fail("drive index out of range"); return c_.dev.nsid[d]; }
    uint32_t drive_lbas() const { return c_.dev.lbas; }
    uint64_t drive_lba0(uint32_t d) const { if (d >= c_.dev.nd) fail("drive index out of range"); return c_.dev.lba0[d]; }
    lba_extent drive_extent(uint32_t d) const
    {
        if (d >= c_.dev.nd) fail("drive index out of range");
        return {c_.dev.lba0[d], c_.dev.pages[d], c_.dev.lbas};
    }
    uint64_t stream_lba_base(uint32_t d) const
    {
        return stream_extent(d).lba0;
    }
    lba_extent stream_extent(uint32_t d) const
    {
        const lba_extent full = drive_extent(d);
        const uint64_t skip = (cache_pages_ + c_.dev.nd - 1) / c_.dev.nd;
        const uint64_t rem = full.pages > skip ? full.pages - skip : 0;
        return {full.lba(skip), rem, full.lbas};
    }
    bool needs_p2p_flush() const { return needs_p2p_flush_; }

    // Pins an additional VMM VRAM allocation [ptr, ptr + len) through this device's /dev/xmem file for every drive,
    // returning per-drive arrays of 64 KiB bus addresses.
    std::vector<std::vector<uint64_t>> pin_vram(CUdeviceptr ptr, CUmemGenericAllocationHandle handle, size_t len) const
    {
        if (!len || (len & 0xffff))
            fail("pin_vram length must be a positive multiple of 64 KiB");
        int vfd = -1;
        cuck(cuMemExportToShareableHandle(&vfd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0), "export VRAM");
        detail::unique_fd vfd_owner;
        vfd_owner.reset(vfd);
        std::vector<std::vector<uint64_t>> bus(c_.dev.nd, std::vector<uint64_t>(len >> 16));
        for (uint32_t d = 0; d < c_.dev.nd; d++) {
            xmem_pin pin{vfd, 0, len, reinterpret_cast<uint64_t>(bus[d].data()), drives_[d].pci, 0, static_cast<uint64_t>(ptr)};
            if (ioctl(fd_, XMEM_PIN, &pin))
                fail_sys("pin VRAM", errno, "patched nvidia.ko loaded? BAR1 large enough?");
        }
        return bus;
    }

private:
    void setup(uint32_t n1, uint32_t n2, uint64_t pages, uint8_t* l2, const drive_options& o, uint64_t extra_pages)
    {
        const std::vector<std::string> part = checked_parts(o.parts);
        nvme_backend::state& drv = c_.dev;
        drv.nd = part.size();
        c_.shift = page_shift_of(o.page);
        const size_t page = page_bytes(c_);
        cache_pages_ = pages;
        const bool cache_used = pages > 0 || n1 > 0 || n2 > 0;
        drv.nq = cache_used ? checked_queues(o.queues, drv.nd) : 0;
        stream_nq_ = checked_stream_queues(o.stream_queues, drv.nq);
        c_.n1 = n1, c_.n2 = n2;
        for (const auto& [name, v] : {std::pair{"XMEM_NVME", &o.nvme}, std::pair{"XMEM_QID", &o.qid}})
            if (v->size() > drv.nd)  // a value for an SSD that is not there is a mistake
                fail(std::string(name) + " has more than " + std::to_string(drv.nd) + " items");
        const std::string node = o.dev.empty() ? "/dev/xmem" : o.dev;
        if (!o.dev.empty() && drv.nd != 1)
            fail("XMEM_DEV is a claim on one SSD: XMEM_PART must name one partition");
        if (fd_.reset(open(node.c_str(), O_RDWR)) < 0)
            fail("open " + node);
        if (!o.dev.empty()) {
            xmem_claim c{};
            xmem_claims list{1, 0, reinterpret_cast<uint64_t>(&c)};
            if (ioctl(fd_, XMEM_CLAIM_LIST, &list) || list.n != 1)
                fail(node + " is not the node of one claim");
            claim_ = c;
        }
        drives_ = std::vector<drive>(drv.nd);
        for (uint32_t d = 0; d < drv.nd; d++)
            find(d, part[d], pages, extra_pages, d < o.nvme.size() ? o.nvme[d] : "", d < o.qid.size() ? o.qid[d] : "");

        auto pin_host = [&](uint8_t* p, size_t len, uint32_t pci) {
            std::vector<uint64_t> bus(len / MPS);
            xmem_host hp{reinterpret_cast<uint64_t>(p), len, reinterpret_cast<uint64_t>(bus.data()), pci, 0};
            if (ioctl(fd_, XMEM_HOST, &hp))
                fail_sys("pin host RAM", errno);
            return bus;
        };

        if (cache_used) {
            // VRAM: the completion queues, then L1; pinned through BAR1 in 64 KiB pages, once for each drive that will DMA there.
            constexpr uint64_t CQS = uint64_t{QUEUES} * MPS;
            static_assert(CQS % (64 << 10) == 0, "L1 starts on a VRAM page");
            vram_ = detail::alloc_p2p_vram(CQS + static_cast<size_t>(n1) * page);
            std::vector<std::vector<uint64_t>> vbus = pin_vram(vram_.ptr, vram_.handle, vram_.len);
            const auto vram_bus = [&](uint32_t d, uint64_t off) { return vbus[d][off >> 16] + (off & 0xffff); };
            cuck(cuMemsetD8(vram_.ptr, 0, CQS), "clear completion queues");

            // Host RAM: one submission queue page per GPU queue, then L2 (unless the caller gave it), then the PRP lists.
            const uint32_t queues = drv.nd * drv.nq;
            std::vector<std::vector<uint64_t>> hbus(drv.nd), l2bus(drv.nd);
            uint8_t *host = nullptr, *host_dev = nullptr;
            const size_t lists_len = prp_list_bytes(c_.shift, drv.nd, size_t{n1} + n2);
            const size_t l2_len = pieces(c_.shift, n2) * MPS, l2_at = static_cast<size_t>(queues) * MPS,
                         lists_at = l2_at + (l2 ? 0 : l2_len), host_len = lists_at + lists_len, list_pieces = lists_len / MPS;
            ck(cudaHostAlloc(&host, host_len + MPS, cudaHostAllocMapped), "host RAM");
            host_ = host;
            ck(cudaHostGetDevicePointer(&host_dev, host, 0), "host device pointer");
            const size_t skew = -reinterpret_cast<uintptr_t>(host) & (MPS - 1);  // CUDA packs small pinned allocations 2 KiB apart
            host += skew, host_dev += skew;
            if (l2 && reinterpret_cast<uintptr_t>(l2) % MPS)
                fail("the L2 memory is not 4 KiB aligned");

            // Per drive: its addresses of the memory, its queues on the controller and their GPU side.
            const size_t p1 = pieces(c_.shift, n1), p2 = pieces(c_.shift, n2);
            std::vector<nvme_queue> q(queues);
            std::vector<uint64_t> piece(drv.nd * (p1 + p2)), lists_bus(drv.nd * list_pieces);
            for (uint32_t d = 0; d < drv.nd; d++) {
                const drive& dr = drives_[d];
                hbus[d] = pin_host(host, host_len, dr.pci);
                if (l2)
                    l2bus[d] = pin_host(l2, l2_len, dr.pci);
                for (uint32_t k = 0; k < drv.nq; k++) {
                    const uint16_t qid = dr.qid0 + k;
                    const size_t n = size_t{d} * drv.nq + k;
                    xmem_queue x{dr.pci, qid, QD, hbus[d][n], vram_bus(d, n * MPS)};  // NVMe: queue bases page-aligned
                    if (ioctl(fd_, XMEM_QUEUE, &x)) {
                        const int e = errno;
                        fail_sys("create queue " + std::to_string(qid), e, queue_hint(e));
                    }
                    memset(&q[n], 0, sizeof(q[n]));
                    q[n].sq = reinterpret_cast<uint4*>(host_dev + n * MPS);
                    q[n].cq = reinterpret_cast<const uint32_t*>(vram_.ptr + n * MPS);
                    q[n].sq_db = reinterpret_cast<uint32_t*>(dr.bar_dev + dr.db(qid));
                    q[n].cq_db = reinterpret_cast<uint32_t*>(dr.bar_dev + dr.db(qid) + dr.stride);
                }
                uint64_t* mine = piece.data() + d * (p1 + p2);
                for (size_t k = 0; k < p1; k++)
                    mine[k] = vram_bus(d, CQS + k * MPS);
                if (l2)
                    std::copy(l2bus[d].begin(), l2bus[d].end(), mine + p1);
                else
                    std::copy(hbus[d].data() + l2_at / MPS, hbus[d].data() + lists_at / MPS, mine + p1);
                std::copy(hbus[d].data() + lists_at / MPS, hbus[d].data() + host_len / MPS, lists_bus.data() + d * list_pieces);
            }
            ck(set_slots(drv, c_.shift, n1, n2, piece, reinterpret_cast<uint64_t*>(host + lists_at), lists_bus.data()), "slot addresses");
            ck(cudaMalloc(&drv.q, queues * sizeof(nvme_queue)), "queues");
            ck(cudaMemcpy(drv.q, q.data(), queues * sizeof(nvme_queue), cudaMemcpyHostToDevice), "queues");
            c_.l1 = reinterpret_cast<uint8_t*>(vram_.ptr + CQS);
            if (l2)
                ck(cudaHostGetDevicePointer(&c_.l2, l2, 0), "L2 device pointer");
            else
                c_.l2 = host_dev + l2_at;
            ck(alloc_state(c_, pages), "cache state");
            warn_write_ordering();
        }

        if (stream_nq_ > 0) {
            const size_t prp_pages = page > 2 * MPS ? IDS : 0;
            const size_t per_q_pages = 2 + prp_pages;
            const size_t hlen = per_q_pages * MPS;
            stream_queues_.resize(static_cast<size_t>(drv.nd) * stream_nq_);
            for (uint32_t d = 0; d < drv.nd; d++) {
                const drive& dr = drives_[d];
                for (uint32_t k = 0; k < stream_nq_; k++) {
                    uint8_t* h = static_cast<uint8_t*>(std::aligned_alloc(MPS, hlen));
                    if (!h)
                        fail("host RAM for stream queue");
                    std::memset(h, 0, hlen);
                    stream_host_mem_.emplace_back(h);
                    const std::vector<uint64_t> hbus = pin_host(h, hlen, dr.pci);
                    const uint16_t qid = static_cast<uint16_t>(dr.qid0 + drv.nq + k);
                    xmem_queue x{dr.pci, qid, QD, hbus[0], hbus[1]};
                    if (ioctl(fd_, XMEM_QUEUE, &x)) {
                        const int e = errno;
                        fail_sys("create stream queue " + std::to_string(qid), e, queue_hint(e));
                    }
                    stream_queue_info& qi = stream_queues_[static_cast<size_t>(d) * stream_nq_ + k];
                    qi.sq = reinterpret_cast<uint32_t*>(h);
                    qi.cq = reinterpret_cast<volatile uint32_t*>(h + MPS);
                    uint8_t* const bar = static_cast<uint8_t*>(dr.bar);
                    qi.sq_db = reinterpret_cast<volatile uint32_t*>(bar + dr.db(qid));
                    qi.cq_db = reinterpret_cast<volatile uint32_t*>(bar + dr.db(qid) + dr.stride);
                    for (unsigned id = 0; prp_pages && id < IDS; id++) {
                        qi.prp_host[id] = reinterpret_cast<uint64_t*>(h + (2 + id) * MPS);
                        qi.prp_bus[id] = hbus[2 + id];
                    }
                }
            }
        }

        int dev = 0, order = 0, flush_opts = 0;
        ck(cudaGetDevice(&dev), "current device");
        ck(cudaDeviceGetAttribute(&order, cudaDevAttrGPUDirectRDMAWritesOrdering, dev), "GPUDirect RDMA write ordering");
        needs_p2p_flush_ = order < cudaGPUDirectRDMAWritesOrderingOwner;
        if (needs_p2p_flush_ && stream_nq_ > 0) {
            ck(cudaDeviceGetAttribute(&flush_opts, cudaDevAttrGPUDirectRDMAFlushWritesOptions, dev), "GPUDirect RDMA flush options");
            if (!(flush_opts & cudaFlushGPUDirectRDMAWritesOptionHost))
                fail("GPU lacks GPUDirect RDMA write ordering and host flush");
        }
    }

    struct drive {
        detail::unique_fd blk;    // the partition, held O_EXCL
        void* bar = nullptr;      // the controller's doorbells, from BAR0 offset bar_at
        uint8_t* bar_dev = nullptr;
        size_t bar_len = 0, bar_at = 0;
        std::string bdf;          // the controller's PCI address
        uint32_t pci = 0, stride = 0;  // the controller: addresses are mapped for it; bytes between doorbells
        uint16_t qid0 = 0;        // first queue ID, clear of Linux's doorbells
        size_t db(uint32_t qid) const { return XMEM_DB0 + 2ul * qid * stride - bar_at; }  // queue qid's SQ doorbell in bar
    };

    // Drive d on partition part: checked against the array, opened (refused while mounted), its place and
    // namespace put in c_, its controller found (given: its PCI address, qid: its first queue id; "": from sysfs) and its
    // doorbells mapped into the GPU.
    void find(uint32_t d, const std::string& part, uint64_t pages, uint64_t extra_pages, const std::string& given,
              const std::string& qid)
    {
        drive& dr = drives_[d];
        const namespace_info n = probe("/sys", part, given);  // never sends the partition's LBAs to another controller
        const size_t page = page_bytes(c_);
        const uint64_t drive_pages = (pages + c_.dev.nd - 1) / c_.dev.nd + (extra_pages + c_.dev.nd - 1) / c_.dev.nd;
        if (drive_pages * page > n.bytes)
            fail(part + " is smaller than its share of the array");
        if (page < n.lba_bytes)
            fail("XMEM_PAGE is smaller than a logical block of " + part);
        if (d && page / n.lba_bytes != c_.dev.lbas)
            fail("the logical block of " + part + " differs from the first drive's");
        if (page > n.max_transfer)
            fail("XMEM_PAGE is larger than the largest transfer of " + part);
        if (!claim_ && dr.blk.reset(open(("/dev/" + part).c_str(), O_RDONLY | O_EXCL)) < 0)  // a claim holds the drive area
            fail("open /dev/" + part + " (O_EXCL): " + strerror(errno));
        dr.pci = n.pci;
        if (claim_ && claim_->pci != dr.pci)
            fail(part + " is not on the SSD of claim " + claim_->uid);
        for (uint32_t o = 0; o < d; o++)
            if (drives_[o].pci == dr.pci)  // their queue IDs would collide, and one SSD gains nothing from a stripe
                fail(part + " is on the same SSD as another partition of XMEM_PART");
        dr.bdf = n.bdf;
        uint64_t first = 0;
        const uint32_t total_q = c_.dev.nq + stream_nq_;
        if (qid.empty() && claim_) {
            first = claim_->qid0;
        } else if (qid.empty()) {
            if (n.linux_queues < 0)
                fail("cannot count Linux's queues of " + part + "; set XMEM_QID (docs/configuration.md)");
            first = xmem_first_qid(n.linux_queues);
        } else if (!to_u64(qid, first))
            fail("XMEM_QID " + qid + " is not an unsigned number");
        if (total_q > 0 && (first == 0 || first > 0xffff || first + total_q - 1 > 0xffff))
            fail("XMEM_QID: queue IDs " + std::to_string(first) + " and the next " + std::to_string(total_q - 1) +
                 " must lie in 1..65535");
        dr.qid0 = static_cast<uint16_t>(first);
        c_.dev.lba0[d] = n.lba0, c_.dev.pages[d] = n.bytes / page, c_.dev.lbas = page / n.lba_bytes, c_.dev.nsid[d] = n.nsid;

        // Doorbells of BAR0 mapped into the GPU; the registers below XMEM_DB0 (CC, AQA, ...) stay out of its reach. A
        // claim's node maps only the pages of its own doorbells (BAR0 offsets, as resource0) and knows the stride.
        const std::string res = claim_ ? "the node of claim " + std::string(claim_->uid) : "/sys/bus/pci/devices/" + n.bdf + "/resource0";
        const uint32_t end_q = dr.qid0 + std::max<uint32_t>(total_q, 1);  // one past the last queue
        int r = fd_;
        if (claim_) {
            dr.stride = claim_->stride;
            dr.bar_at = (XMEM_DB0 + 2ul * dr.qid0 * dr.stride) / 4096 * 4096;
            dr.bar_len = (XMEM_DB0 + (2ul * end_q - 1) * dr.stride + 4 - dr.bar_at + 4095) / 4096 * 4096;
        } else {
            r = open(res.c_str(), O_RDWR | O_SYNC);
            void* regs = r < 0 ? MAP_FAILED : mmap(nullptr, 4096, PROT_READ, MAP_SHARED, r, 0);
            if (regs == MAP_FAILED) {
                if (r >= 0) close(r);
                fail("map " + res);
            }
            dr.stride = 4u << (((const volatile uint64_t*) regs)[0] >> 32 & 0xf);  // CAP.DSTRD
            munmap(regs, 4096);
            dr.bar_at = XMEM_DB0;
            dr.bar_len = ((2ul * end_q + 2) * dr.stride + 4095) / 4096 * 4096;
        }
        void* bar = mmap(nullptr, dr.bar_len, PROT_READ | PROT_WRITE, MAP_SHARED, r, dr.bar_at);
        const int map_errno = errno;
        if (!claim_)
            close(r);
        if (bar == MAP_FAILED)
            fail_sys("map the doorbells of " + res, map_errno);
        const cudaError_t reg = cudaHostRegister(bar, dr.bar_len, cudaHostRegisterIoMemory | cudaHostRegisterMapped);
        if (reg != cudaSuccess)
            munmap(bar, dr.bar_len);  // release() unregisters only what dr.bar names, so a mapping CUDA refused goes here
        ck(reg, "register BAR0");
        dr.bar = bar;
        ck(cudaHostGetDevicePointer(&dr.bar_dev, dr.bar, 0), "BAR0 device pointer");
    }

    [[noreturn]] static void fail(const std::string& what) { throw std::runtime_error("xmem: " + what); }
    // A call the module (or mmap) refused with error e; hint only where a claim's limit (EACCES, EDQUOT) did not refuse it.
    [[noreturn]] static void fail_sys(const std::string& what, int e, const char* hint = nullptr)
    {
        fail(what + ": " + strerror(e) + (hint && e != EACCES && e != EDQUOT ? std::string(" (") + hint + ")" : ""));
    }
    // Why the module refused a queue with error e (ERANGE: the doorbell rule, against the queues Linux may use).
    static const char* queue_hint(int e)
    {
        return e == ERANGE ? "its doorbells share a block with Linux's (doorbell.h); set XMEM_QID higher"
                           : "nvme reserved_queues too few to reach this id?";
    }
    static void ck(cudaError_t e, const char* what) { if (e) fail(std::string(what) + ": " + cudaGetErrorString(e)); }
    static void cuck(CUresult e, const char* what) { if (e) fail(std::string(what) + ": CUresult " + std::to_string(e)); }

    // Kernels still using the cache end; closing /dev/xmem deletes the queues before the memory they use is unpinned
    // (and before O_EXCL on the block devices goes; a claim's node, whose doorbell mapping holds it open, when that is
    // unmapped); then the memory is freed. Also after a constructor that failed.
    void release()
    {
        freed(cudaDeviceSynchronize(), "(waiting for the cache's kernels)");
        fd_.reset(-1);
        for (drive& dr : drives_) {
            dr.blk.reset(-1);
            if (dr.bar) {
                freed(cudaHostUnregister(dr.bar), "a doorbell mapping");
                if (munmap(dr.bar, dr.bar_len) != 0)
                    perror("xmem: munmap of a doorbell page");
                dr.bar = nullptr;
            }
        }
        stream_queues_.clear();
        stream_host_mem_.clear();
        freed(free_state(c_), "the page table");
        freed(free_slots(c_.dev), "the slot table");
        freed(cudaFree(c_.dev.q), "the queues");
        freed(cudaFreeHost(host_), "the host tier");
        vram_.release();
        c_.dev.q = nullptr, host_ = nullptr;
    }

    cache c_{};
    std::vector<drive> drives_;
    detail::unique_fd fd_;  // /dev/xmem; declared after the drives, so it closes before their O_EXCL block fds
    std::optional<xmem_claim> claim_;  // when fd_ is a claim's node (XMEM_DEV)
    detail::vram_block vram_;
    uint8_t* host_ = nullptr;  // queues, PRP lists and (unless given) L2, as allocated
    std::vector<std::unique_ptr<uint8_t, detail::aligned_free>> stream_host_mem_;
    std::vector<stream_queue_info> stream_queues_;
    uint64_t cache_pages_ = 0;
    uint32_t stream_nq_ = 0;
    bool needs_p2p_flush_ = false;
};

}  // namespace xmem
