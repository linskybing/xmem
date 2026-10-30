// VRAM allocated through Vulkan in the device-local + host-visible heap (GPU BAR1) is
// shared with CUDA; /dev/xmem gives its bus addresses. A write to those addresses
// (standing in for an NVMe DMA) must appear in CUDA's view, and CUDA's writes must be
// readable there. Run as root. Usage: vram_bar [MiB]
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct xmem_xlate { uint64_t va, len, out; };
struct xmem_rw { uint64_t pa, val; uint32_t write; };
#define XMEM_XLATE _IOW('x', 1, xmem_xlate)
#define XMEM_RW _IOWR('x', 2, xmem_rw)
#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

static const uint64_t WORDS = 4096 / 8;  // one probed word per 4 KiB page, at a different offset each page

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
    const size_t size = (size_t) (argc > 1 ? atoi(argv[1]) : 64) << 20, pages = size / 4096;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    CK(vkCreateInstance(&ici, nullptr, &inst) == VK_SUCCESS);
    uint32_t n = 1;
    VkPhysicalDevice pd;
    vkEnumeratePhysicalDevices(inst, &n, &pd);
    CK(n == 1);
    float prio = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* ext = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = &ext;
    VkDevice dev;
    CK(vkCreateDevice(pd, &dci, nullptr, &dev) == VK_SUCCESS);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++)
        if ((mp.memoryTypes[i].propertyFlags & want) == want)
            type = i;
    CK(type != UINT32_MAX);
    VkExportMemoryAllocateInfo exi{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exi, size, type};
    VkDeviceMemory mem;
    CK(vkAllocateMemory(dev, &ai, nullptr, &mem) == VK_SUCCESS);
    void* host;
    CK(vkMapMemory(dev, mem, 0, size, 0, &host) == VK_SUCCESS);
    auto get_fd = (PFN_vkGetMemoryFdKHR) vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR");
    VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, nullptr, mem, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
    int fd;
    CK(get_fd(dev, &gfi, &fd) == VK_SUCCESS);

    cudaExternalMemoryHandleDesc hd{};
    hd.type = cudaExternalMemoryHandleTypeOpaqueFd;
    hd.handle.fd = fd;
    hd.size = size;
    cudaExternalMemory_t em;
    CK(cudaImportExternalMemory(&em, &hd) == cudaSuccess);
    cudaExternalMemoryBufferDesc bd{};
    bd.size = size;
    uint64_t* d;
    CK(cudaExternalMemoryGetMappedBuffer((void**) &d, em, &bd) == cudaSuccess);

    int x = open("/dev/xmem", O_RDWR);
    CK(x >= 0);
    std::vector<uint64_t> pa(pages);
    xmem_xlate xl{(uint64_t) host, size, (uint64_t) pa.data()};
    CK(ioctl(x, XMEM_XLATE, &xl) == 0);
    size_t runs = 1;
    for (size_t i = 1; i < pages; i++)
        runs += pa[i] != pa[i - 1] + 4096;
    printf("%zu MiB from a %llu MiB host-visible VRAM heap: bus 0x%llx..0x%llx, %zu contiguous run(s)\n", size >> 20,
           (unsigned long long) (mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size >> 20),
           (unsigned long long) pa[0], (unsigned long long) pa[pages - 1] + 4095, runs);

    // 1. peer write at the bus address -> visible to CUDA kernels
    for (size_t i = 0; i < pages; i++) {
        xmem_rw w{pa[i] + 8 * (i % WORDS), 0xC0DE000000000000ULL | i, 1};
        CK(ioctl(x, XMEM_RW, &w) == 0);
    }
    unsigned long long *bad, h_bad = 0;
    CK(cudaMalloc(&bad, sizeof(*bad)) == cudaSuccess);
    cudaMemset(bad, 0, sizeof(*bad));
    check<<<64, 256>>>(d, pages, bad);
    CK(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(&h_bad, bad, sizeof(h_bad), cudaMemcpyDeviceToHost);
    printf("bus-address writes seen by CUDA: %zu of %zu pages wrong\n", (size_t) h_bad, pages);

    // 2. CUDA writes -> readable at the bus address
    fill<<<64, 256>>>(d, pages);
    CK(cudaDeviceSynchronize() == cudaSuccess);
    size_t wrong = 0;
    for (size_t i = 0; i < pages; i++) {
        xmem_rw r{pa[i] + 8 * ((i + 1) % WORDS), 0, 0};
        CK(ioctl(x, XMEM_RW, &r) == 0);
        wrong += r.val != (0xF00D000000000000ULL | i);
    }
    printf("CUDA writes read at the bus address: %zu of %zu pages wrong\n", wrong, pages);
    bool ok = h_bad == 0 && wrong == 0;
    printf("%s\n", ok ? "VRAM BUS ADDRESSES OK" : "VRAM BUS ADDRESSES FAILED");
    return ok ? 0 : 1;
}
