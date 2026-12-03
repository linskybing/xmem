// Host setup of xmem::cache on an NVMe SSD that Linux keeps: pins VRAM (completion queues + L1)
// and host RAM (submission queues + L2) through /dev/xmem, creates GPU queues on reserved queue
// IDs (0001 patch, nvme.reserved_queues) and maps the controller's doorbells into the GPU.
// Environment: XMEM_PART, the partition or whole namespace that holds the array (e.g. nvme0n1p3; must not be mounted),
// XMEM_QUEUES, GPU queues (default 8), and XMEM_PAGE, page bytes (default 4096, see page_shift).
// The rest comes from sysfs: start LBA, LBA size, largest transfer, namespace, controller PCI address
// and the first queue ID above Linux's own; XMEM_NVME (PCI address) and XMEM_QID override the last two
// where sysfs lacks them (multipath namespace nodes).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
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
    // A cache of n1 VRAM and n2 host-RAM pages over pages logical pages of the SSD. l2: the L2 pages in the caller's
    // cudaHostAlloc'ed mapped memory (4 KiB aligned, pieces(n2) * MPS bytes; e.g. filled before the cache existed, see
    // adopt_l2), used instead of new memory.
    device(uint32_t n1, uint32_t n2, uint64_t pages, uint8_t* l2 = nullptr)
    {
        const char* part = getenv("XMEM_PART");
        if (!part)
            fail("set XMEM_PART to the partition that holds the array, e.g. nvme0n1p3");
        const std::string sys = std::string("/sys/class/block/") + part;
        const bool whole = ::access((sys + "/partition").c_str(), F_OK) != 0;  // XMEM_PART names the namespace itself
        const std::string disk = whole ? sys : sys + "/..";
        const uint64_t lba_bytes = num(disk + "/queue/logical_block_size");
        c_.shift = page_shift();
        const size_t page = page_bytes(c_);
        if (pages * page > num(sys + "/size") * 512)
            fail(std::string("the array is larger than ") + part);
        if (page < lba_bytes)
            fail("XMEM_PAGE is smaller than a logical block of " + std::string(part));
        if (page > num(disk + "/queue/max_hw_sectors_kb") * 1024)
            fail("XMEM_PAGE is larger than the controller's largest transfer");
        if ((blk_.reset(open((std::string("/dev/") + part).c_str(), O_RDONLY | O_EXCL))) < 0)
            fail(std::string("open /dev/") + part + " (O_EXCL): " + strerror(errno));
        char pci[PATH_MAX];
        const std::string found = realpath((disk + "/device/device").c_str(), pci) ? strrchr(pci, '/') + 1 : "",
                          bdf = getenv("XMEM_NVME") ? getenv("XMEM_NVME") : found;
        if (!found.empty() && bdf != found)  // never send the partition's LBAs to another controller
            fail("XMEM_NVME " + bdf + " is not the controller of " + std::string(part) + " (" + found + ")");
        unsigned dom, bus, dev, fn;
        if (sscanf(bdf.c_str(), "%x:%x:%x.%x", &dom, &bus, &dev, &fn) != 4)
            fail("no PCI address for " + disk + "; set XMEM_NVME, e.g. 0000:01:00.0");
        const uint32_t dma_dev = dom << 16 | bus << 8 | dev << 3 | fn;  // addresses are mapped for the controller
        const uint64_t first = getenv("XMEM_QID") ? env("XMEM_QID", 0) : entries(disk + "/mq") + 1;  // Linux: 1..N
        if (first == 0 || first > 0xffff)
            fail("XMEM_QID out of 1..65535");
        const uint16_t qid0 = first;
        c_.lba0 = whole ? 0 : num(sys + "/start") * 512 / lba_bytes, c_.lbas = page / lba_bytes, c_.nsid = num(disk + "/nsid");
        c_.nq = env("XMEM_QUEUES", 8), c_.n1 = n1, c_.n2 = n2;
        if (c_.nq == 0 || c_.nq > 16)
            fail("XMEM_QUEUES: 1 to 16 queues (one 64 KiB VRAM page of page-aligned completion queues)");
        if (fd_.reset(open("/dev/xmem", O_RDWR)) < 0)
            fail("open /dev/xmem");

        // Doorbells of BAR0 mapped into the GPU; the registers below 0x1000 (CC, AQA, ...) stay out of its reach.
        const std::string res = std::string("/sys/bus/pci/devices/") + bdf + "/resource0";
        const int r = open(res.c_str(), O_RDWR | O_SYNC);
        void* regs = r < 0 ? MAP_FAILED : mmap(nullptr, 4096, PROT_READ, MAP_SHARED, r, 0);
        if (regs == MAP_FAILED)
            fail("map " + res);
        const uint32_t stride = 4u << (((const volatile uint64_t*) regs)[0] >> 32 & 0xf);  // CAP.DSTRD
        munmap(regs, 4096);
        bar_len_ = ((2 * (qid0 + c_.nq) + 2) * stride + 4095) / 4096 * 4096;
        if ((bar_ = mmap(nullptr, bar_len_, PROT_READ | PROT_WRITE, MAP_SHARED, r, 0x1000)) == MAP_FAILED)
            fail("map the doorbells of " + res);
        close(r);
        uint8_t* bar_dev;
        ck(cudaHostRegister(bar_, bar_len_, cudaHostRegisterIoMemory | cudaHostRegisterMapped), "register BAR0");
        ck(cudaHostGetDevicePointer(&bar_dev, bar_, 0), "BAR0 device pointer");

        // VRAM: 64 KiB of completion queues, then L1; pinned through BAR1.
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
        CUmemGenericAllocationHandle h;
        int vfd;
        cuck(cuMemCreate(&h, vram_len_, &prop, 0), "cuMemCreate");
        cuck(cuMemAddressReserve(&vram_, vram_len_, 0, 0, 0), "reserve VA");
        cuck(cuMemMap(vram_, vram_len_, 0, h, 0), "map VRAM");
        CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, cudev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        cuck(cuMemSetAccess(vram_, vram_len_, &access, 1), "VRAM access");
        cuck(cuMemExportToShareableHandle(&vfd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0), "export VRAM");
        std::vector<uint64_t> vbus(vram_len_ >> 16);
        xmem_pin pin{vfd, 0, vram_len_, (uint64_t) vbus.data(), dma_dev, 0, (uint64_t) vram_};
        if (ioctl(fd_, XMEM_PIN, &pin))
            fail("pin VRAM (patched nvidia.ko loaded? BAR1 large enough?)");
        close(vfd);
        cuck(cuMemsetD8(vram_, 0, 64 << 10), "clear completion queues");

        // Host RAM: one submission queue page per queue, then L2 (unless the caller gave it), then the PRP lists.
        auto pin_host = [&](uint8_t* p, size_t len) {
            std::vector<uint64_t> addrs(len / MPS);
            xmem_host hp{(uint64_t) p, len, (uint64_t) addrs.data(), dma_dev, 0};
            if (ioctl(fd_, XMEM_HOST, &hp))
                fail("pin host RAM");
            return addrs;
        };
        uint8_t *host, *host_dev;
        const size_t l2_len = pieces(c_, n2) * MPS, l2_at = (size_t) c_.nq * MPS, lists_at = l2_at + (l2 ? 0 : l2_len),
                     host_len = lists_at + prp_list_bytes(c_);
        ck(cudaHostAlloc(&host, host_len + MPS, cudaHostAllocMapped), "host RAM");
        ck(cudaHostGetDevicePointer(&host_dev, host, 0), "host device pointer");
        const size_t skew = -(uintptr_t) host & (MPS - 1);  // CUDA packs small pinned allocations 2 KiB apart
        host += skew, host_dev += skew;
        const std::vector<uint64_t> hbus = pin_host(host, host_len);
        if (l2 && (uintptr_t) l2 % MPS)
            fail("the L2 memory is not 4 KiB aligned");
        const std::vector<uint64_t> l2bus = l2 ? pin_host(l2, l2_len) : std::vector<uint64_t>();

        // Queues on the controller, then their GPU side.
        std::vector<nvme_queue> q(c_.nq);
        for (uint32_t k = 0; k < c_.nq; k++) {
            const uint16_t qid = qid0 + k;
            xmem_queue x{dma_dev, qid, QD, hbus[k], vbus[0] + k * MPS};  // NVMe: queue bases page-aligned
            if (ioctl(fd_, XMEM_QUEUE, &x))
                fail("create queue " + std::to_string(qid) + " (nvme loaded with reserved_queues >= XMEM_QUEUES?)");
            memset(&q[k], 0, sizeof(q[k]));
            q[k].sq = (uint4*) (host_dev + (size_t) k * MPS);
            q[k].cq = (const uint32_t*) (vram_ + k * MPS);
            q[k].sq_db = (uint32_t*) (bar_dev + 2 * qid * stride);
            q[k].cq_db = (uint32_t*) (bar_dev + (2 * qid + 1) * stride);
        }
        const size_t p1 = pieces(c_, n1);
        std::vector<uint64_t> piece(p1 + pieces(c_, n2));
        for (size_t k = 0; k < p1; k++) {
            const uint64_t off = (64 << 10) + k * MPS;
            piece[k] = vbus[off >> 16] + (off & 0xffff);
        }
        if (l2)
            std::copy(l2bus.begin(), l2bus.end(), piece.begin() + p1);
        else
            std::copy(hbus.data() + l2_at / MPS, hbus.data() + lists_at / MPS, piece.data() + p1);
        ck(set_slots(c_, piece, (uint64_t*) (host + lists_at), hbus.data() + lists_at / MPS), "slot addresses");
        ck(cudaMalloc(&c_.q, c_.nq * sizeof(nvme_queue)), "queues");
        ck(cudaMemcpy(c_.q, q.data(), c_.nq * sizeof(nvme_queue), cudaMemcpyHostToDevice), "queues");
        c_.l1 = (uint8_t*) (vram_ + (64 << 10));
        if (l2)
            ck(cudaHostGetDevicePointer(&c_.l2, l2, 0), "L2 device pointer");
        else
            c_.l2 = host_dev + l2_at;
        ck(alloc_state(c_, pages), "cache state");
        log_write_ordering();
    }

    // Closing /dev/xmem deletes the queues before the memory they use is unpinned; kernels still using them end first.
    ~device()
    {
        cudaDeviceSynchronize();
        fd_.reset(-1);   // delete queues and unpin before releasing O_EXCL on the block device
        blk_.reset(-1);
        if (bar_) {
            cudaHostUnregister(bar_);
            munmap(bar_, bar_len_);
        }
    }
    device(const device&) = delete;
    device& operator=(const device&) = delete;

    const cache& get() const { return c_; }

private:
    struct unique_fd {
        int fd = -1;
        unique_fd() = default;
        ~unique_fd() { reset(-1); }
        unique_fd(const unique_fd&) = delete;
        unique_fd& operator=(const unique_fd&) = delete;
        int reset(int next) { if (fd >= 0 && fd != next) close(fd); return fd = next; }
        operator int() const { return fd; }
    };
    static uint64_t env(const char* name, uint64_t def)  // decimal or 0x, as XMEM_PATHS numbers
    {
        const char* v = getenv(name);
        if (!v)
            return def;
        char* end = nullptr;
        errno = 0;
        const uint64_t x = isdigit((unsigned char) *v) ? strtoull(v, &end, v[0] == '0' && (v[1] == 'x' || v[1] == 'X') ? 16 : 10) : 0;
        if (!end || *end || errno == ERANGE)
            fail(std::string(name) + " is not an unsigned number: " + v);
        return x;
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

    cache c_{};
    unique_fd blk_, fd_;  // destroyed in reverse order: /dev/xmem closes before O_EXCL block fd
    void* bar_ = nullptr;
    size_t bar_len_ = 0, vram_len_ = 0;
    CUdeviceptr vram_ = 0;
};

}  // namespace xmem
