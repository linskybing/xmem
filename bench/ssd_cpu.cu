// CPU-issued P2P reads: a host thread drives one NVMe queue whose data land in pinned VRAM, as xmem's GPU path does,
// but submits, rings the doorbell and polls completions itself (SQ and CQ in pinned host RAM). It separates what P2P
// gives (no DRAM traffic for the data) from what GPU initiation gives. Reads only. Run as root; environment as
// include/xmem/host.h: XMEM_PART (partition or namespace), XMEM_NVME / XMEM_QID where sysfs lacks them.
//   ssd_cpu BYTES DEPTH SECONDS FIRST LEN    random BYTES-sized reads (4 KiB..64 KiB, a power of two) at DEPTH in
//                                           flight (<= 63) from [FIRST, FIRST + LEN) bytes of the device; prints CSV:
//                                           bytes,depth,seconds,reads,iops,gbps,errors,check
// "check" compares 8 reads landed in VRAM with pread(O_DIRECT) of the same bytes (mismatching reads; 0 = all equal).
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "xmem/host.h"

using namespace xmem;
[[noreturn]] static void die(const std::string& s) { fprintf(stderr, "ssd_cpu: %s\n", s.c_str()); exit(1); }
static uint64_t num(const std::string& p) { uint64_t v; if (!(std::ifstream(p) >> v)) die("read " + p); return v; }

int main(int argc, char** argv)
{
    if (argc != 6)
        die("usage: ssd_cpu BYTES DEPTH SECONDS FIRST LEN");
    const uint64_t bytes = strtoull(argv[1], 0, 0), first = strtoull(argv[4], 0, 0), len = strtoull(argv[5], 0, 0);
    const unsigned depth = atoi(argv[2]);
    const double seconds = atof(argv[3]);
    if (bytes < 4096 || bytes > 65536 || (bytes & (bytes - 1)) || depth < 1 || depth > IDS || len < bytes || first % bytes)
        die("BYTES 4096..65536 (power of two), DEPTH 1..63, FIRST a multiple of BYTES, LEN >= BYTES");
    const char* part = getenv("XMEM_PART");
    if (!part)
        die("set XMEM_PART");
    const std::string sys = std::string("/sys/class/block/") + part;
    const bool whole = ::access((sys + "/partition").c_str(), F_OK) != 0;
    const std::string disk = whole ? sys : sys + "/..";
    const uint64_t lba = num(disk + "/queue/logical_block_size"), lba0 = whole ? 0 : num(sys + "/start") * 512 / lba;
    if (first + len > num(sys + "/size") * 512 || bytes % lba)
        die("range past the end of the device, or BYTES not a multiple of its LBA size");
    char pci[PATH_MAX];
    const std::string bdf = getenv("XMEM_NVME") ? getenv("XMEM_NVME")
                          : realpath((disk + "/device/device").c_str(), pci) ? strrchr(pci, '/') + 1 : "";
    unsigned dom, bus, dev, fn;
    if (sscanf(bdf.c_str(), "%x:%x:%x.%x", &dom, &bus, &dev, &fn) != 4)
        die("no PCI address for " + disk + "; set XMEM_NVME");
    const uint32_t dma_dev = dom << 16 | bus << 8 | dev << 3 | fn;
    const uint16_t qid = getenv("XMEM_QID") ? atoi(getenv("XMEM_QID")) : 0;
    if (!qid)
        die("set XMEM_QID to a reserved queue id (above Linux's own)");
    const uint32_t nsid = num(disk + "/nsid");
    const int xm = open("/dev/xmem", O_RDWR);
    if (xm < 0)
        die("open /dev/xmem");

    // VRAM: DEPTH read buffers of BYTES, exported and pinned as host.h does (works with the fd and the stock kernel paths).
    cuInit(0);
    CUdevice cd; CUcontext ctx;
    cuDeviceGet(&cd, 0); cuDevicePrimaryCtxRetain(&ctx, cd); cuCtxSetCurrent(ctx);  // cuCtxCreate changed its arguments in CUDA 13
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    int rdma_vmm = 0;  // as host.h: the stock pin refuses VMM memory without the flag (EINVAL); GeForce refuses the flag
    if (cuDeviceGetAttribute(&rdma_vmm, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, cd) == CUDA_SUCCESS && rdma_vmm)
        prop.allocFlags.gpuDirectRDMACapable = 1;
    size_t gran;
    cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    const size_t vlen = (depth * bytes + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle h; CUdeviceptr vram; int vfd;
    if (cuMemCreate(&h, vlen, &prop, 0) || cuMemAddressReserve(&vram, vlen, 0, 0, 0) || cuMemMap(vram, vlen, 0, h, 0))
        die("VRAM allocation");
    CUmemAccessDesc access_desc{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    if (cuMemSetAccess(vram, vlen, &access_desc, 1) || cuMemExportToShareableHandle(&vfd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0))
        die("VRAM access / export");
    std::vector<uint64_t> vbus(vlen >> 16);
    xmem_pin pin{vfd, 0, vlen, (uint64_t) vbus.data(), dma_dev, 0, (uint64_t) vram};
    if (ioctl(xm, XMEM_PIN, &pin))
        die("pin VRAM");
    auto vaddr = [&](uint64_t off) { return vbus[off >> 16] + (off & 0xffff); };

    // Host RAM: SQ page, CQ page, one PRP list page per buffer.
    const size_t hpages = 2 + depth, hlen = hpages * 4096;
    uint8_t* host = (uint8_t*) aligned_alloc(4096, hlen);
    memset(host, 0, hlen);
    std::vector<uint64_t> hbus(hpages);
    xmem_host hp{(uint64_t) host, hlen, (uint64_t) hbus.data(), dma_dev, 0};
    if (ioctl(xm, XMEM_HOST, &hp))
        die("pin host RAM");
    uint32_t* sq = (uint32_t*) host;
    const volatile uint32_t* cq = (const uint32_t*) (host + 4096);
    const unsigned pieces = bytes / 4096;
    std::vector<uint64_t> prp2(depth);
    for (unsigned b = 0; b < depth; b++) {
        uint64_t* list = (uint64_t*) (host + (2 + b) * 4096);
        for (unsigned k = 1; k < pieces; k++)
            list[k - 1] = vaddr((uint64_t) b * bytes + k * 4096);
        prp2[b] = pieces == 1 ? 0 : pieces == 2 ? list[0] : hbus[2 + b];
    }

    // Doorbells: BAR0 from the host (uncached MMIO); the queue pair on the reserved id, CQ in host RAM, no interrupts.
    const std::string res = "/sys/bus/pci/devices/" + bdf + "/resource0";
    const int r = open(res.c_str(), O_RDWR | O_SYNC);
    if (r < 0)
        die("open " + res);
    void* regs = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, r, 0);
    if (regs == MAP_FAILED)
        die("map " + res);
    const uint32_t stride = 4u << (((const volatile uint64_t*) regs)[0] >> 32 & 0xf);
    munmap(regs, 4096);
    const size_t dlen = ((2 * qid + 2) * stride + 4095) / 4096 * 4096;
    uint8_t* db = (uint8_t*) mmap(nullptr, dlen, PROT_READ | PROT_WRITE, MAP_SHARED, r, 0x1000);
    if (db == MAP_FAILED)
        die("map doorbells");
    volatile uint32_t* sq_db = (uint32_t*) (db + 2 * qid * stride);
    volatile uint32_t* cq_db = (uint32_t*) (db + (2 * qid + 1) * stride);
    xmem_queue x{dma_dev, qid, (uint16_t) QD, hbus[0], hbus[1]};
    if (ioctl(xm, XMEM_QUEUE, &x))
        die("create queue " + std::to_string(qid) + " (reserved_queues large enough?)");

    std::mt19937_64 rng(1);
    const uint64_t slots = len / bytes;
    std::vector<uint64_t> at(depth);
    unsigned tail = 0, head = 0, phase = 1;
    unsigned long long reads = 0, errors = 0;
    auto submit = [&](unsigned b) {  // buffer b doubles as the command id
        at[b] = first + rng() % slots * bytes;
        uint32_t* e = sq + tail * 16;
        memset(e, 0, 64);
        e[0] = NVME_READ | b << 16;
        e[1] = nsid;
        const uint64_t p1 = vaddr((uint64_t) b * bytes);
        e[6] = (uint32_t) p1, e[7] = p1 >> 32, e[8] = (uint32_t) prp2[b], e[9] = prp2[b] >> 32;
        const uint64_t l = lba0 + at[b] / lba;
        e[10] = (uint32_t) l, e[11] = l >> 32, e[12] = bytes / lba - 1;
        tail = (tail + 1) % QD;
    };
    auto run = [&](double secs, bool count) {
        for (unsigned b = 0; b < depth; b++)
            submit(b);
        std::atomic_thread_fence(std::memory_order_release);
        *sq_db = tail;
        unsigned inflight = depth;
        const auto t0 = std::chrono::steady_clock::now();
        bool stop = false;
        while (inflight) {
            unsigned n = 0;
            for (;; n++) {
                const uint32_t dw3 = cq[head * 4 + 3];
                if ((dw3 >> 16 & 1) != phase)
                    break;
                const unsigned b = dw3 & 0xffff;
                errors += (dw3 >> 17) != 0 || b >= depth;
                reads += count;
                if (++head == QD)
                    head = 0, phase ^= 1;
                if (!stop && b < depth)
                    submit(b);
                else
                    inflight--;
            }
            if (n) {
                *cq_db = head;
                std::atomic_thread_fence(std::memory_order_release);
                if (!stop)
                    *sq_db = tail;
                stop = stop || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= secs;
            }
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    run(0.5, false);  // warm-up
    const double t = run(seconds, true);

    // Check: the last reads' bytes in VRAM against the device read through Linux.
    unsigned check = 0;
    std::vector<uint8_t> a(bytes), d(bytes);
    const int dfd = open((std::string("/dev/") + part).c_str(), O_RDONLY | O_DIRECT);
    void* al = aligned_alloc(4096, bytes);
    for (unsigned b = 0; b < std::min(depth, 8u); b++) {
        cuMemcpyDtoH(a.data(), vram + (uint64_t) b * bytes, bytes);
        check += dfd < 0 || pread(dfd, al, bytes, at[b]) != (ssize_t) bytes || memcmp(al, a.data(), bytes) != 0;
    }
    printf("%llu,%u,%.2f,%llu,%.0f,%.3f,%llu,%u\n", (unsigned long long) bytes, depth, t, reads, reads / t,
           reads * bytes / t / 1e9, errors, check);
    close(xm);  // deletes the queue before the memory it uses is unpinned
    return errors || check;
}
