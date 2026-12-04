// Host setup of xmem::cache on NVMe SSDs that Linux keeps: pins VRAM (completion queues + L1)
// and host RAM (submission queues + L2) through /dev/xmem, creates GPU queues on reserved queue
// IDs (0001 patch, nvme.reserved_queues) and maps the controllers' doorbells into the GPU.
// Environment: XMEM_PART, the partition or whole namespace that holds the array (e.g. nvme0n1p3; must not be mounted),
// or several on different SSDs, comma-separated, to stripe the array over them by page; XMEM_QUEUES, GPU queues per
// SSD (default 8), and XMEM_PAGE, page bytes (default 4096, see page_shift).
// The rest comes from sysfs: start LBA, LBA size, largest transfer, namespace, controller PCI address
// and the first queue ID above Linux's own; XMEM_NVME (PCI address) and XMEM_QID override the last two
// where sysfs lacks them (multipath namespace nodes), as lists in XMEM_PART's order. A caller may pass the same in a
// drive_options instead of setting the variables.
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
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/cache.cuh"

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
    const uint64_t last = done + n - 1;
    const bool one = !(last / QD & 1);  // the phase a new entry carries on this pass of the ring
    return cuStreamWaitValue32(s, cq + last % QD * 16 + 12, one ? 1u << 16 : ~(1u << 16),
                               one ? CU_STREAM_WAIT_VALUE_AND : CU_STREAM_WAIT_VALUE_NOR);
}

struct xmem_pin { int32_t fd; uint32_t entries; uint64_t len, out; uint32_t pci, pad; uint64_t va; };  // pci: DMA device; va: for a stock nvidia.ko
struct xmem_host { uint64_t va, len, out; uint32_t pci, pad; };
struct xmem_queue { uint32_t pci; uint16_t qid, depth; uint64_t sq, cq; };
#define XMEM_PIN _IOWR('x', 1, xmem::xmem_pin)
#define XMEM_HOST _IOW('x', 3, xmem::xmem_host)
#define XMEM_QUEUE _IOW('x', 4, xmem::xmem_queue)

class device {
public:
    // A cache of n1 VRAM and n2 host-RAM pages over pages logical pages of the SSDs. l2: the L2 pages in the caller's
    // cudaHostAlloc'ed mapped memory (4 KiB aligned, pieces(n2) * MPS bytes; e.g. filled before the cache existed, see
    // adopt_l2), used instead of new memory. o: the drives (drive_options), by default from the environment.
    device(uint32_t n1, uint32_t n2, uint64_t pages, uint8_t* l2 = nullptr, const drive_options& o = drive_options::from_env())
    {
        try {
            setup(n1, n2, pages, l2, o);
        } catch (...) {
            release();
            throw;
        }
    }

    ~device() { release(); }
    device(const device&) = delete;
    device& operator=(const device&) = delete;

    const cache& get() const { return c_; }

    // Drive d's controller: PCI address (as XMEM_NVME), the id the pins and queues are mapped for, doorbell stride and
    // first queue id; ids from qid0 + get().nq on are left to the caller (up to nvme.reserved_queues).
    struct controller { std::string bdf; uint32_t pci = 0, stride = 0; uint16_t qid0 = 0; };
    controller ctrl(uint32_t d) const { const drive& r = drives_.at(d); return {r.bdf, r.pci, r.stride, r.qid0}; }

private:
    void setup(uint32_t n1, uint32_t n2, uint64_t pages, uint8_t* l2, const drive_options& o)
    {
        const std::vector<std::string> part = checked_parts(o.parts);
        c_.nd = part.size();
        c_.shift = page_shift_of(o.page);
        const size_t page = page_bytes(c_);
        c_.nq = checked_queues(o.queues, c_.nd), c_.n1 = n1, c_.n2 = n2;
        for (const auto& [name, v] : {std::pair{"XMEM_NVME", &o.nvme}, std::pair{"XMEM_QID", &o.qid}})
            if (v->size() > c_.nd)  // a value for an SSD that is not there is a mistake
                fail(std::string(name) + " has more than " + std::to_string(c_.nd) + " items");
        const uint32_t queues = c_.nd * c_.nq;
        if (fd_.reset(open("/dev/xmem", O_RDWR)) < 0)
            fail("open /dev/xmem");
        drives_ = std::vector<drive>(c_.nd);
        for (uint32_t d = 0; d < c_.nd; d++)
            find(d, part[d], pages, d < o.nvme.size() ? o.nvme[d] : "", d < o.qid.size() ? o.qid[d] : "");

        // VRAM: 64 KiB of completion queues, then L1; pinned through BAR1, once for each drive that will DMA there.
        CUdevice cudev = 0;
        int rdma_vmm = 0;
        cuck(cuCtxGetDevice(&cudev), "cuCtxGetDevice");
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cudev;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        if (cuDeviceGetAttribute(&rdma_vmm, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, cudev) == CUDA_SUCCESS && rdma_vmm)
            prop.allocFlags.gpuDirectRDMACapable = 1;  // required by stock nvidia_p2p_get_pages_persistent; unsupported on GeForce
        size_t gran;
        cuck(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
        vram_len_ = ((64 << 10) + (size_t) n1 * page + gran - 1) / gran * gran;
        int vfd;
        cuck(cuMemCreate(&vram_h_, vram_len_, &prop, 0), "cuMemCreate");
        cuck(cuMemAddressReserve(&vram_, vram_len_, 0, 0, 0), "reserve VA");
        cuck(cuMemMap(vram_, vram_len_, 0, vram_h_, 0), "map VRAM");
        CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, cudev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        cuck(cuMemSetAccess(vram_, vram_len_, &access, 1), "VRAM access");
        cuck(cuMemExportToShareableHandle(&vfd, vram_h_, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0), "export VRAM");
        unique_fd vfd_owner;
        vfd_owner.reset(vfd);
        std::vector<std::vector<uint64_t>> vbus(c_.nd, std::vector<uint64_t>(vram_len_ >> 16)), hbus(c_.nd), l2bus(c_.nd);
        for (uint32_t d = 0; d < c_.nd; d++) {
            xmem_pin pin{vfd, 0, vram_len_, (uint64_t) vbus[d].data(), drives_[d].pci, 0, (uint64_t) vram_};
            if (ioctl(fd_, XMEM_PIN, &pin))
                fail("pin VRAM (patched nvidia.ko loaded? BAR1 large enough?)");
        }
        vfd_owner.reset(-1);
        cuck(cuMemsetD8(vram_, 0, 64 << 10), "clear completion queues");

        // Host RAM: one submission queue page per queue, then L2 (unless the caller gave it), then the PRP lists.
        auto pin_host = [&](uint8_t* p, size_t len, uint32_t pci) {
            std::vector<uint64_t> bus(len / MPS);
            xmem_host hp{(uint64_t) p, len, (uint64_t) bus.data(), pci, 0};
            if (ioctl(fd_, XMEM_HOST, &hp))
                fail("pin host RAM");
            return bus;
        };
        uint8_t *host, *host_dev;
        const size_t l2_len = pieces(c_, n2) * MPS, l2_at = (size_t) queues * MPS, lists_at = l2_at + (l2 ? 0 : l2_len),
                     host_len = lists_at + prp_list_bytes(c_), list_pieces = prp_list_bytes(c_) / MPS;
        ck(cudaHostAlloc(&host, host_len + MPS, cudaHostAllocMapped), "host RAM");
        host_ = host;
        ck(cudaHostGetDevicePointer(&host_dev, host, 0), "host device pointer");
        const size_t skew = -(uintptr_t) host & (MPS - 1);  // CUDA packs small pinned allocations 2 KiB apart
        host += skew, host_dev += skew;
        if (l2 && (uintptr_t) l2 % MPS)
            fail("the L2 memory is not 4 KiB aligned");

        // Per drive: its addresses of the memory, its queues on the controller and their GPU side.
        const size_t p1 = pieces(c_, n1), p2 = pieces(c_, n2);
        std::vector<nvme_queue> q(queues);
        std::vector<uint64_t> piece(c_.nd * (p1 + p2)), lists_bus(c_.nd * list_pieces);
        for (uint32_t d = 0; d < c_.nd; d++) {
            const drive& dr = drives_[d];
            hbus[d] = pin_host(host, host_len, dr.pci);
            if (l2)
                l2bus[d] = pin_host(l2, l2_len, dr.pci);
            for (uint32_t k = 0; k < c_.nq; k++) {
                const uint16_t qid = dr.qid0 + k;
                const uint32_t n = d * c_.nq + k;
                xmem_queue x{dr.pci, qid, QD, hbus[d][n], vbus[d][0] + n * MPS};  // NVMe: queue bases page-aligned
                if (ioctl(fd_, XMEM_QUEUE, &x))
                    fail("create queue " + std::to_string(qid) + " (nvme loaded with reserved_queues >= XMEM_QUEUES?)");
                memset(&q[n], 0, sizeof(q[n]));
                q[n].sq = (uint4*) (host_dev + (size_t) n * MPS);
                q[n].cq = (const uint32_t*) (vram_ + n * MPS);
                q[n].sq_db = (uint32_t*) (dr.bar_dev + 2 * qid * dr.stride);
                q[n].cq_db = (uint32_t*) (dr.bar_dev + (2 * qid + 1) * dr.stride);
            }
            uint64_t* mine = piece.data() + d * (p1 + p2);
            for (size_t k = 0; k < p1; k++) {
                const uint64_t off = (64 << 10) + k * MPS;
                mine[k] = vbus[d][off >> 16] + (off & 0xffff);
            }
            if (l2)
                std::copy(l2bus[d].begin(), l2bus[d].end(), mine + p1);
            else
                std::copy(hbus[d].data() + l2_at / MPS, hbus[d].data() + lists_at / MPS, mine + p1);
            std::copy(hbus[d].data() + lists_at / MPS, hbus[d].data() + host_len / MPS, lists_bus.data() + d * list_pieces);
        }
        ck(set_slots(c_, piece, (uint64_t*) (host + lists_at), lists_bus.data()), "slot addresses");
        ck(cudaMalloc(&c_.q, queues * sizeof(nvme_queue)), "queues");
        ck(cudaMemcpy(c_.q, q.data(), queues * sizeof(nvme_queue), cudaMemcpyHostToDevice), "queues");
        c_.l1 = (uint8_t*) (vram_ + (64 << 10));
        if (l2)
            ck(cudaHostGetDevicePointer(&c_.l2, l2, 0), "L2 device pointer");
        else
            c_.l2 = host_dev + l2_at;
        ck(alloc_state(c_, pages), "cache state");
        log_write_ordering();
    }

    struct unique_fd {
        int fd = -1;
        unique_fd() = default;
        ~unique_fd() { reset(-1); }
        unique_fd(const unique_fd&) = delete;
        unique_fd& operator=(const unique_fd&) = delete;
        int reset(int next) { if (fd >= 0 && fd != next) close(fd); return fd = next; }
        operator int() const { return fd; }
    };
    struct drive {
        unique_fd blk;            // the partition, held O_EXCL
        void* bar = nullptr;      // the controller's doorbells
        uint8_t* bar_dev = nullptr;
        size_t bar_len = 0;
        std::string bdf;          // the controller's PCI address
        uint32_t pci = 0, stride = 0;  // the controller: addresses are mapped for it; bytes between doorbells
        uint16_t qid0 = 0;        // first queue ID above Linux's own
    };

    // Drive d on partition part: checked against the array, opened (refused while mounted), its place and
    // namespace put in c_, its controller found (given: its PCI address, qid: its first queue id; "": from sysfs) and its
    // doorbells mapped into the GPU.
    void find(uint32_t d, const std::string& part, uint64_t pages, const std::string& given, const std::string& qid)
    {
        drive& dr = drives_[d];
        const std::string sys = "/sys/class/block/" + part;
        const bool whole = ::access((sys + "/partition").c_str(), F_OK) != 0;  // XMEM_PART names the namespace itself
        const std::string disk = whole ? sys : sys + "/..";
        const uint64_t lba_bytes = num(disk + "/queue/logical_block_size");
        const size_t page = page_bytes(c_);
        if ((pages + c_.nd - 1) / c_.nd * page > num(sys + "/size") * 512)
            fail(part + " is smaller than its share of the array");
        if (page < lba_bytes)
            fail("XMEM_PAGE is smaller than a logical block of " + part);
        if (d && page / lba_bytes != c_.lbas)
            fail("the logical block of " + part + " differs from the first drive's");
        if (page > num(disk + "/queue/max_hw_sectors_kb") * 1024)
            fail("XMEM_PAGE is larger than the largest transfer of " + part);
        if (dr.blk.reset(open(("/dev/" + part).c_str(), O_RDONLY | O_EXCL)) < 0)
            fail("open /dev/" + part + " (O_EXCL): " + strerror(errno));
        char pci[PATH_MAX];
        const std::string found = realpath((disk + "/device/device").c_str(), pci) ? strrchr(pci, '/') + 1 : "",
                          bdf = given.empty() ? found : given;
        if (!found.empty() && bdf != found)  // never send the partition's LBAs to another controller
            fail("XMEM_NVME " + bdf + " is not the controller of " + part + " (" + found + ")");
        if (!pci_id(bdf, dr.pci))
            fail("no PCI address for " + disk + "; set XMEM_NVME, e.g. 0000:01:00.0");
        for (uint32_t o = 0; o < d; o++)
            if (drives_[o].pci == dr.pci)  // their queue IDs would collide, and one SSD gains nothing from a stripe
                fail(part + " is on the same SSD as another partition of XMEM_PART");
        dr.bdf = bdf;
        uint64_t first;
        if (qid.empty())
            first = entries(disk + "/mq") + 1;  // Linux: 1..N
        else if (!to_u64(qid, first))
            fail("XMEM_QID " + qid + " is not an unsigned number");
        if (first == 0 || first + c_.nq - 1 > 0xffff)  // the last of the drive's queues too
            fail("XMEM_QID: queue IDs " + std::to_string(first) + " and the next " + std::to_string(c_.nq - 1) +
                 " must lie in 1..65535");
        dr.qid0 = first;
        c_.lba0[d] = whole ? 0 : num(sys + "/start") * 512 / lba_bytes, c_.lbas = page / lba_bytes, c_.nsid[d] = num(disk + "/nsid");

        // Doorbells of BAR0 mapped into the GPU; the registers below 0x1000 (CC, AQA, ...) stay out of its reach.
        const std::string res = "/sys/bus/pci/devices/" + bdf + "/resource0";
        const int r = open(res.c_str(), O_RDWR | O_SYNC);
        void* regs = r < 0 ? MAP_FAILED : mmap(nullptr, 4096, PROT_READ, MAP_SHARED, r, 0);
        if (regs == MAP_FAILED)
            fail("map " + res);
        dr.stride = 4u << (((const volatile uint64_t*) regs)[0] >> 32 & 0xf);  // CAP.DSTRD
        munmap(regs, 4096);
        dr.bar_len = ((2 * (dr.qid0 + c_.nq) + 2) * dr.stride + 4095) / 4096 * 4096;
        void* bar = mmap(nullptr, dr.bar_len, PROT_READ | PROT_WRITE, MAP_SHARED, r, 0x1000);
        close(r);
        if (bar == MAP_FAILED)
            fail("map the doorbells of " + res);
        dr.bar = bar;
        ck(cudaHostRegister(dr.bar, dr.bar_len, cudaHostRegisterIoMemory | cudaHostRegisterMapped), "register BAR0");
        ck(cudaHostGetDevicePointer(&dr.bar_dev, dr.bar, 0), "BAR0 device pointer");
    }

    static uint64_t num(const std::string& path)
    {
        uint64_t v;
        if (!(std::ifstream(path) >> v))
            fail("read " + path);
        return v;
    }
    static unsigned entries(const std::string& dir)
    {
        DIR* d = opendir(dir.c_str());
        unsigned n = 0;
        if (!d)
            fail("read " + dir + "; set XMEM_QID to Linux's I/O queue count + 1");
        while (dirent* e = readdir(d))
            n += e->d_name[0] != '.';
        closedir(d);
        return n;
    }
    [[noreturn]] static void fail(const std::string& what) { throw std::runtime_error("xmem: " + what); }
    static void ck(cudaError_t e, const char* what) { if (e) fail(std::string(what) + ": " + cudaGetErrorString(e)); }
    static void cuck(CUresult e, const char* what) { if (e) fail(std::string(what) + ": CUresult " + std::to_string(e)); }

    // Kernels still using the cache end; closing /dev/xmem deletes the queues before the memory they use is unpinned
    // (and before O_EXCL on the block devices goes); then the memory is freed. Also after a constructor that failed.
    void release()
    {
        cudaDeviceSynchronize();
        fd_.reset(-1);
        for (drive& dr : drives_) {
            dr.blk.reset(-1);
            if (dr.bar) {
                cudaHostUnregister(dr.bar);
                munmap(dr.bar, dr.bar_len);
                dr.bar = nullptr;
            }
        }
        free_state(c_);
        cudaFree(c_.q);
        cudaFreeHost(host_);
        if (vram_)
            cuMemUnmap(vram_, vram_len_), cuMemAddressFree(vram_, vram_len_);
        if (vram_h_)
            cuMemRelease(vram_h_);
        c_.q = nullptr, host_ = nullptr, vram_ = 0, vram_h_ = 0;
    }

    cache c_{};
    std::vector<drive> drives_;
    unique_fd fd_;  // /dev/xmem; declared after the drives, so it closes before their O_EXCL block fds
    size_t vram_len_ = 0;
    CUdeviceptr vram_ = 0;
    CUmemGenericAllocationHandle vram_h_ = 0;
    uint8_t* host_ = nullptr;  // queues, PRP lists and (unless given) L2, as allocated
};

}  // namespace xmem
