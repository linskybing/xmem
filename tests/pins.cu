// /dev/xmem pins: VRAM from cuMemCreate, exported as a POSIX fd, has BAR1 bus addresses; a write
// to them (standing in for an NVMe DMA) must appear in CUDA's view and CUDA's writes must be
// readable there. Host pages pinned the same way report their physical addresses. Refused:
// fds that are not exported VRAM, ranges past the allocation, queue rings outside pinned memory,
// queues on a device that is not an NVMe controller. Adopting moves one file's pins to another (addresses from the
// kernel); refused: a file that is not /dev/xmem, the wrong size or device. With an NVMe controller's PCI address, also
// a claim's pin adopted from its node. Run as root. Usage: pins [MiB [dddd:bb:dd.f]]
#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "check.h"
#include "xmem/main.h"

struct xmem_pin { int32_t fd; uint32_t entries; uint64_t len, out; uint32_t pci, pad; uint64_t va; };  // pci 0: physical; va: STOCK=1
struct xmem_host { uint64_t va, len, out; uint32_t pci, pad; };
struct xmem_queue { uint32_t pci; uint16_t qid, depth; uint64_t sq, cq; };
struct xmem_rw { uint64_t pa, val; uint32_t write; };
struct xmem_adopt { int32_t fd; uint32_t pci; uint64_t len, out; char uid[64]; };
struct xmem_claim { char uid[64]; uint32_t pci, stride; uint16_t qid0, nq; uint32_t stuck; uint64_t vram, host, vram_used, host_used; };
struct xmem_claims { uint32_t n, pad; uint64_t out; };
#define XMEM_PIN _IOWR('x', 1, xmem_pin)
#define XMEM_RW _IOWR('x', 2, xmem_rw)
#define XMEM_HOST _IOW('x', 3, xmem_host)
#define XMEM_QUEUE _IOW('x', 4, xmem_queue)
#define XMEM_ADOPT _IOWR('x', 5, xmem_adopt)
#define XMEM_CLAIM_CREATE _IOW('x', 6, xmem_claim)
#define XMEM_CLAIM_DESTROY _IOW('x', 7, char[64])
#define XMEM_CLAIM_LIST _IOWR('x', 8, xmem_claims)

static constexpr uint64_t HOST_BYTES = 4ull * 4096;
static const uint64_t PAGE = 64 << 10, WORDS = PAGE / 8;  // one probed word per 64 KiB P2P page

__global__ void check(const uint64_t* d, uint64_t pages, unsigned long long* bad)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pages; i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        if (d[i * WORDS + i % WORDS] != (0xC0DE000000000000ULL | i))
            atomicAdd(bad, 1ULL);
}

__global__ void fill(uint64_t* d, uint64_t pages)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pages; i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        d[i * WORDS + (i + 1) % WORDS] = 0xF00D000000000000ULL | i;
}

static int run(int argc, char** argv)
{
    const size_t size = static_cast<size_t>(xmem::arg_u64(argc, argv, 1, 64, 1)) << 20, pages = size / PAGE;

    CUdevice dev;
    CUcontext ctx;
    CK(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&dev, 0) == CUDA_SUCCESS && cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS &&
       cuCtxSetCurrent(ctx) == CUDA_SUCCESS);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    int rdma_vmm = 0;
    if (cuDeviceGetAttribute(&rdma_vmm, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, dev) == CUDA_SUCCESS && rdma_vmm)
        prop.allocFlags.gpuDirectRDMACapable = 1;
    CUmemGenericAllocationHandle h;
    CUdeviceptr va;
    CK(cuMemCreate(&h, size, &prop, 0) == CUDA_SUCCESS);
    CK(cuMemAddressReserve(&va, size, 0, 0, 0) == CUDA_SUCCESS && cuMemMap(va, size, 0, h, 0) == CUDA_SUCCESS);
    CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    CK(cuMemSetAccess(va, size, &access, 1) == CUDA_SUCCESS);
    int fd;
    CK(cuMemExportToShareableHandle(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) == CUDA_SUCCESS);

    int x = open("/dev/xmem", O_RDWR);
    CK(x >= 0);
    std::vector<uint64_t> pa(pages + 16);
    xmem_pin not_vram{open("/dev/null", O_RDONLY), 0, size, (uint64_t) pa.data(), 0, 0, 0};
    xmem_pin too_long{fd, 0, size + PAGE, (uint64_t) pa.data(), 0, 0, (uint64_t) va};
    CK(ioctl(x, XMEM_PIN, &not_vram) != 0 && ioctl(x, XMEM_PIN, &too_long) != 0);
    xmem_pin pin{fd, 0, size, (uint64_t) pa.data(), 0, 0, (uint64_t) va};
    CK(ioctl(x, XMEM_PIN, &pin) == 0 && pin.entries == pages);
    size_t runs = 1;
    for (size_t i = 1; i < pages; i++)
        runs += pa[i] != pa[i - 1] + PAGE;
    printf("%zu MiB of cuMemCreate VRAM pinned by fd: bus 0x%llx.., %zu contiguous run(s)\n", size >> 20,
           (unsigned long long) pa[0], runs);

    // 1. peer write at the bus address -> visible to CUDA kernels
    for (size_t i = 0; i < pages; i++) {
        xmem_rw w{pa[i] + 8 * (i % WORDS), 0xC0DE000000000000ULL | i, 1};
        CK(ioctl(x, XMEM_RW, &w) == 0);
    }
    CUdeviceptr bad;
    unsigned long long h_bad = 0;
    CK(cuMemAlloc(&bad, sizeof(h_bad)) == CUDA_SUCCESS && cuMemsetD8(bad, 0, sizeof(h_bad)) == CUDA_SUCCESS);
    check<<<64, 256>>>((const uint64_t*) va, pages, (unsigned long long*) bad);
    CK(cuMemcpyDtoH(&h_bad, bad, sizeof(h_bad)) == CUDA_SUCCESS);
    printf("bus-address writes seen by CUDA: %llu of %zu pages wrong\n", h_bad, pages);

    // 2. CUDA writes -> readable at the bus address
    fill<<<64, 256>>>((uint64_t*) va, pages);
    CK(cuCtxSynchronize() == CUDA_SUCCESS);
    size_t wrong = 0;
    for (size_t i = 0; i < pages; i++) {
        xmem_rw r{pa[i] + 8 * ((i + 1) % WORDS), 0, 0};
        CK(ioctl(x, XMEM_RW, &r) == 0);
        wrong += r.val != (0xF00D000000000000ULL | i);
    }
    printf("CUDA writes read at the bus address: %zu of %zu pages wrong\n", wrong, pages);

    // 3. host pages: the bus addresses are the pages' physical addresses (IOMMU off or passthrough)
    uint64_t *host, hpa[4];
    CK(cudaHostAlloc(&host, HOST_BYTES, cudaHostAllocMapped) == cudaSuccess);
    xmem_host hp{(uint64_t) host, HOST_BYTES, (uint64_t) hpa};
    CK(ioctl(x, XMEM_HOST, &hp) == 0);
    const int pm = open("/proc/self/pagemap", O_RDONLY);
    size_t hwrong = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t e = 0;
        CK(pread(pm, &e, 8, ((uint64_t) host / 4096 + i) * 8) == 8);
        hwrong += (e & ((1ULL << 55) - 1)) * 4096 != hpa[i];
    }
    printf("host pages pinned: %zu of 4 addresses differ from pagemap\n", hwrong);

    // 4. queue requests the module must refuse before reaching any controller
    char id[32];
    uint32_t gpu = 0;
    CK(cuDeviceGetPCIBusId(id, sizeof(id), dev) == CUDA_SUCCESS && xmem::pci_id(id, gpu));
    xmem_queue unpinned{gpu, 100, 64, 0, pa[0]};
    const bool unpinned_refused = ioctl(x, XMEM_QUEUE, &unpinned) != 0 && errno == EINVAL;
    // 5. the same memory mapped for a DMA device (the GPU's own PCI function stands in for the SSD); a device that
    //    is not there is refused. Without an IOMMU the mapped addresses are bus addresses: writes through them
    //    must reach CUDA, and host pages map to their physical addresses. With an IOMMU they are IOVAs.
    const size_t part = std::min<size_t>(size, 2 << 20), parts = part / PAGE;  // BAR1 holds the first pin already
    std::vector<uint64_t> dpa(parts + 16), dhpa(4), back(part / 8);
    xmem_pin dpin{fd, 0, part, (uint64_t) dpa.data(), gpu, 0, (uint64_t) va};
    xmem_host dhp{(uint64_t) host, HOST_BYTES, (uint64_t) dhpa.data(), gpu, 0};
    const bool mapped = ioctl(x, XMEM_PIN, &dpin) == 0 && ioctl(x, XMEM_HOST, &dhp) == 0;
    xmem_queue not_nvme{gpu, 100, 64, dhpa[0], dpa[0]};  // rings mapped for that device, which is no controller
    const bool refused = unpinned_refused && mapped && ioctl(x, XMEM_QUEUE, &not_nvme) != 0 && errno == ENODEV;
    printf("queue refused: rings outside pinned memory, device not an NVMe controller: %s\n", refused ? "yes" : "NO");
    DIR* groups = opendir("/sys/kernel/iommu_groups");
    unsigned n_groups = 0;
    while (groups && readdir(groups))
        n_groups++;
    const bool iommu = n_groups > 2;  // . and ..
    size_t mwrong = 0;
    if (mapped && !iommu) {
        for (size_t i = 0; i < parts; i++) {
            xmem_rw w{dpa[i] + 8 * ((i + 2) % WORDS), 0xD0D0000000000000ULL | i, 1};
            CK(ioctl(x, XMEM_RW, &w) == 0);
        }
        CK(cuMemcpyDtoH(back.data(), va, part) == CUDA_SUCCESS);
        for (size_t i = 0; i < parts; i++)
            mwrong += back[i * WORDS + (i + 2) % WORDS] != (0xD0D0000000000000ULL | i);
        for (int i = 0; i < 4; i++)
            mwrong += dhpa[i] != hpa[i];
    }
    if (groups)
        closedir(groups);
    xmem_host absent{(uint64_t) host, 4096, (uint64_t) dhpa.data(), 0xffff0000u, 0};
    const bool absent_refused = ioctl(x, XMEM_HOST, &absent) != 0 && errno == ENODEV;
    printf("mapped for %s: %s (%s), %zu of %zu checks wrong; absent device refused: %s\n", id, mapped ? "yes" : "NO",
           iommu ? "IOMMU: IOVAs, not checked by MMIO" : "no IOMMU", mwrong, iommu ? 0 : parts + 4,
           absent_refused ? "yes" : "NO");
    // 6. adopt: a pin made in file a moves to file b with its addresses; refused for a non-xmem fd, another size or
    //    device; after a closes, the pin works through b (an MMIO write through it reaches CUDA)
    const int a = open("/dev/xmem", O_RDWR), b = open("/dev/xmem", O_RDWR), null_fd = open("/dev/null", O_RDONLY);
    std::vector<uint64_t> apa(parts + 16), bpa(parts + 16);
    xmem_pin apin{fd, 0, part, (uint64_t) apa.data(), 0, 0, (uint64_t) va};
    CK(a >= 0 && b >= 0 && null_fd >= 0 && ioctl(a, XMEM_PIN, &apin) == 0);
    xmem_adopt not_xmem{null_fd, 0, part, (uint64_t) bpa.data()}, longer{a, 0, part + PAGE, (uint64_t) bpa.data()},
        other_dev{a, gpu, part, (uint64_t) bpa.data()}, self{b, 0, part, (uint64_t) bpa.data()}, good{a, 0, part, (uint64_t) bpa.data()};
    const bool adopt_refused = ioctl(b, XMEM_ADOPT, &not_xmem) != 0 && errno == EINVAL && ioctl(b, XMEM_ADOPT, &longer) != 0 &&
                               errno == EINVAL && ioctl(b, XMEM_ADOPT, &other_dev) != 0 && ioctl(b, XMEM_ADOPT, &self) != 0;
    good.uid[0] = 'x';
    const bool adopted = ioctl(b, XMEM_ADOPT, &good) == 0 && std::equal(apa.data(), apa.data() + parts, bpa.data()) &&
                         !good.uid[0] && ioctl(b, XMEM_ADOPT, &good) != 0;  // a is no claim's; nothing left in a
    close(a), close(null_fd);
    size_t awrong = !adopted;
    for (size_t i = 0; adopted && i < parts; i++) {
        xmem_rw w{bpa[i] + 8 * ((i + 5) % WORDS), 0xADD0000000000000ULL | i, 1};
        awrong += ioctl(b, XMEM_RW, &w) != 0;
    }
    if (adopted) {
        CK(cuMemcpyDtoH(back.data(), va, part) == CUDA_SUCCESS);
        for (size_t i = 0; i < parts; i++)
            awrong += back[i * WORDS + (i + 5) % WORDS] != (0xADD0000000000000ULL | i);
    }
    close(b);
    printf("adopt: refused for a non-xmem fd, another size, device or itself: %s; moved with its addresses, %zu of %zu "
           "writes through it wrong after the first file closed\n", adopt_refused ? "yes" : "NO", awrong, parts);
    // 7. a claim (argument 2: its NVMe controller): a tenant file of its node pins VRAM for the drive; a /dev/xmem file
    //    adopts the pin and gets the claim's uid; destroy is refused while the adopter holds it, also after the tenant
    //    file closed; once the adopter closes nothing is charged and destroy succeeds
    bool claimed = true;
    if (argc > 2) {
        uint32_t nvme = 0;
        CK(xmem::pci_id(argv[2], nvme));
        xmem_claim c{};
        snprintf(c.uid, sizeof(c.uid), "pins-test");
        c.pci = nvme, c.vram = part;
        (void) ioctl(x, XMEM_CLAIM_DESTROY, c.uid);  // left by a run that failed
        const auto charged = [&]() -> uint64_t {
            xmem_claim all[16]{};
            xmem_claims list{16, 0, (uint64_t) all};
            if (ioctl(x, XMEM_CLAIM_LIST, &list))
                return UINT64_MAX;
            for (uint32_t i = 0; i < list.n && i < 16; i++)
                if (!strcmp(all[i].uid, c.uid))
                    return all[i].vram_used + all[i].host_used;
            return UINT64_MAX;
        };
        CK(ioctl(x, XMEM_CLAIM_CREATE, &c) == 0);  // from here no CK: both files close and destroy runs on every path
        const int tenant = open("/dev/xmem-pins-test", O_RDWR), adopter = open("/dev/xmem", O_RDWR);
        std::vector<uint64_t> tpa(parts + 16), cpa(parts + 16);
        xmem_pin tpin{fd, 0, part, (uint64_t) tpa.data(), nvme, 0, (uint64_t) va};
        xmem_adopt take{tenant, nvme, part, (uint64_t) cpa.data(), {}};
        claimed = tenant >= 0 && adopter >= 0 && ioctl(tenant, XMEM_PIN, &tpin) == 0 && ioctl(adopter, XMEM_ADOPT, &take) == 0 &&
                  !strcmp(take.uid, c.uid) && std::equal(tpa.data(), tpa.data() + parts, cpa.data()) &&
                  ioctl(x, XMEM_CLAIM_DESTROY, c.uid) != 0 && errno == EBUSY;
        close(tenant);
        claimed = claimed && charged() == part && ioctl(x, XMEM_CLAIM_DESTROY, c.uid) != 0 && errno == EBUSY;
        close(adopter);
        claimed = claimed && charged() == 0;
        claimed = ioctl(x, XMEM_CLAIM_DESTROY, c.uid) == 0 && claimed;
        printf("claim: adopter got its uid, destroy refused while the adopter holds the pin (also with the tenant closed), "
               "nothing charged and destroyed after: %s\n", claimed ? "yes" : "NO");
    }
    bool ok = h_bad == 0 && wrong == 0 && hwrong == 0 && refused && mapped && !mwrong && absent_refused && adopt_refused && !awrong &&
              claimed;
    printf("%s\n", ok ? "PINS OK" : "PINS FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) { return xmem::guarded("pins", run, argc, argv); }
