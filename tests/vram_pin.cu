// VRAM from cuMemCreate, exported as a POSIX fd and pinned through /dev/xmem, has BAR1 bus
// addresses. A write to those addresses (standing in for an NVMe DMA) must appear in CUDA's
// view, and CUDA's writes must be readable there; fds that are not exported VRAM and ranges
// past the allocation must be refused. Run as root. Usage: vram_pin [MiB]
#include <cuda.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct xmem_pin { int32_t fd; uint32_t entries; uint64_t len, out; };
struct xmem_rw { uint64_t pa, val; uint32_t write; };
#define XMEM_PIN _IOWR('x', 1, xmem_pin)
#define XMEM_RW _IOWR('x', 2, xmem_rw)
#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

static const uint64_t PAGE = 64 << 10, WORDS = PAGE / 8;  // one probed word per 64 KiB P2P page

__global__ void check(const uint64_t* d, uint64_t pages, unsigned long long* bad)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pages; i += gridDim.x * blockDim.x)
        if (d[i * WORDS + i % WORDS] != (0xC0DE000000000000ULL | i))
            atomicAdd(bad, 1ULL);
}

__global__ void fill(uint64_t* d, uint64_t pages)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pages; i += gridDim.x * blockDim.x)
        d[i * WORDS + (i + 1) % WORDS] = 0xF00D000000000000ULL | i;
}

int main(int argc, char** argv)
{
    const size_t size = (size_t) (argc > 1 ? atoi(argv[1]) : 64) << 20, pages = size / PAGE;

    CUdevice dev;
    CUcontext ctx;
    CK(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&dev, 0) == CUDA_SUCCESS && cuCtxCreate(&ctx, 0, dev) == CUDA_SUCCESS);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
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
    xmem_pin not_vram{open("/dev/null", O_RDONLY), 0, size, (uint64_t) pa.data()};
    xmem_pin too_long{fd, 0, size + PAGE, (uint64_t) pa.data()};
    CK(ioctl(x, XMEM_PIN, &not_vram) != 0 && ioctl(x, XMEM_PIN, &too_long) != 0);
    xmem_pin pin{fd, 0, size, (uint64_t) pa.data()};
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
    bool ok = h_bad == 0 && wrong == 0;
    printf("%s\n", ok ? "VRAM PIN OK" : "VRAM PIN FAILED");
    return ok ? 0 : 1;
}
