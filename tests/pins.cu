// /dev/xmem pins: VRAM from cuMemCreate, exported as a POSIX fd, has BAR1 bus addresses; a write
// to them (standing in for an NVMe DMA) must appear in CUDA's view and CUDA's writes must be
// readable there. Host pages pinned the same way report their physical addresses. Refused:
// fds that are not exported VRAM, ranges past the allocation, queue rings outside pinned memory,
// queues on a device that is not an NVMe controller. Adopting moves one file's pins to another (addresses from the
// kernel); refused: a file that is not /dev/xmem, the wrong size or device. With an NVMe controller's PCI address, also
// a claim's pin adopted from its node, and (run through sudo) one pinned by that user without privileges. Run as root.
// Usage: pins [MiB [dddd:bb:dd.f]]
#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../arbiter/xproc.h"  // send_fds, recv_fds: the mediated hand-over's fd passing
#include "check.h"
#include "xmem/main.h"

struct xmem_pin { int32_t fd; uint32_t entries; uint64_t len, out; uint32_t pci, pad; uint64_t va; };  // pci 0: physical; va: STOCK=1
struct xmem_host { uint64_t va, len, out; uint32_t pci, pad; };
struct xmem_queue { uint32_t pci; uint16_t qid, depth; uint64_t sq, cq; };
struct xmem_rw { uint64_t pa, val; uint32_t write; };
struct xmem_adopt { int32_t fd; uint32_t pci; uint64_t len, out; char uid[64]; uint64_t adopt_id; };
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

// GPU 0's primary context, current on this thread
static CUresult context(CUdevice& dev)
{
    CUcontext ctx;
    CUresult r = cuInit(0);
    if (r == CUDA_SUCCESS) r = cuDeviceGet(&dev, 0);
    if (r == CUDA_SUCCESS) r = cuDevicePrimaryCtxRetain(&ctx, dev);
    if (r == CUDA_SUCCESS) r = cuCtxSetCurrent(ctx);
    return r;
}

// size bytes of VRAM a peer can DMA into, mapped at va and exported as the POSIX fd fd
static CUresult vram(CUdevice dev, size_t size, CUdeviceptr& va, int& fd)
{
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    int rdma_vmm = 0;
    if (cuDeviceGetAttribute(&rdma_vmm, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, dev) == CUDA_SUCCESS && rdma_vmm)
        prop.allocFlags.gpuDirectRDMACapable = 1;
    CUmemGenericAllocationHandle h;
    CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    CUresult r = cuMemCreate(&h, size, &prop, 0);
    if (r == CUDA_SUCCESS) r = cuMemAddressReserve(&va, size, 0, 0, 0);
    if (r == CUDA_SUCCESS) r = cuMemMap(va, size, 0, h, 0);
    if (r == CUDA_SUCCESS) r = cuMemSetAccess(va, size, &access, 1);
    if (r == CUDA_SUCCESS) r = cuMemExportToShareableHandle(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    return r;
}

// Bytes charged to claim uid; UINT64_MAX when it is not listed
static uint64_t charged(int x, const char* uid)
{
    xmem_claim all[16]{};
    xmem_claims list{16, 0, (uint64_t) all};
    if (ioctl(x, XMEM_CLAIM_LIST, &list))
        return UINT64_MAX;
    for (uint32_t i = 0; i < list.n && i < 16; i++)
        if (!strcmp(all[i].uid, uid))
            return all[i].vram_used + all[i].host_used;
    return UINT64_MAX;
}

// 8. a tenant without privileges (argument 2, run through sudo): root makes a claim without queues (the mediated kind)
//    and gives its node to the user who ran sudo; a child that keeps nothing of root's but stdio, with that user's ids and
//    no capabilities, opens the node, pins VRAM of its own for the drive and sends the node's file over a socket; a
//    /dev/xmem file adopts the pin and gets the claim's uid and the child's addresses. Destroy runs on every path.
static constexpr size_t TENANT_BYTES = 2 << 20;
struct Answer { char why[160]; uint64_t bus[TENANT_BYTES / PAGE]; };  // why: the tenant's failure, "" when pinned

static bool no_caps()  // permitted, effective and ambient capability sets all empty
{
    std::ifstream f("/proc/self/status");
    int empty = 0;
    for (std::string l; std::getline(f, l);)
        for (const char* k : {"CapPrm:", "CapEff:", "CapAmb:"})
            empty += !l.rfind(k, 0) && std::strtoull(l.c_str() + strlen(k), nullptr, 16) == 0;
    return empty == 3;
}

[[noreturn]] static void tenant(int sock, int parent_end, uid_t uid, gid_t gid, const char* node, uint32_t nvme)
{
    Answer m{};
    int n = -1, fd = -1;
    CUdevice dev = 0;
    CUdeviceptr va = 0;
    CUresult r = CUDA_SUCCESS;
    close(parent_end);  // else, as a stdio number, it would survive and the child never see the parent's end close
    const bool moved = sock == 3 || dup2(sock, 3) == 3;  // the socket becomes fd 3, every other inherited fd above closes
    if (moved)
        sock = 3;
    if (!moved || close_range(4, ~0U, 0))
        snprintf(m.why, sizeof m.why, "closing inherited files: %s", strerror(errno));
    else if (setgroups(0, nullptr) || setresgid(gid, gid, gid) || setresuid(uid, uid, uid) ||
             prctl(PR_SET_DUMPABLE, 1))  // as a user's own process: changing ids made it undumpable, /proc root's
        snprintf(m.why, sizeof m.why, "dropping privileges: %s", strerror(errno));
    else if (!setresuid(0, 0, 0) || !setresgid(0, 0, 0) || getgroups(0, nullptr) != 0 || !no_caps())
        snprintf(m.why, sizeof m.why, "privileges left after dropping them");
    else if ((n = open(node, O_RDWR)) < 0)
        snprintf(m.why, sizeof m.why, "open %s: %s (errno %d)", node, strerror(errno), errno);
    else if ((r = context(dev)) != CUDA_SUCCESS || (r = vram(dev, TENANT_BYTES, va, fd)) != CUDA_SUCCESS) {
        const char* name = "?";
        cuGetErrorName(r, &name);
        snprintf(m.why, sizeof m.why, "CUDA: %s", name);
    } else {
        xmem_pin p{fd, 0, TENANT_BYTES, (uint64_t) m.bus, nvme, 0, (uint64_t) va};
        if (ioctl(n, XMEM_PIN, &p))
            snprintf(m.why, sizeof m.why, "XMEM_PIN through %s refused: %s (errno %d)", node, strerror(errno), errno);
    }
    try {
        if (m.why[0])
            send(sock, &m, sizeof m, MSG_NOSIGNAL);
        else
            xmem::arbiter::send_fds(sock, &m, sizeof m, &n, 1);
        char end;
        (void) recv(sock, &end, 1, 0);  // until the parent closes its end: the VRAM stays allocated while it adopts
    } catch (...) {
    }
    close(n);  // a pin left in the node goes before the VRAM it holds
    _exit(m.why[0] ? 1 : 0);  // never the parent's exit path
}

// Before this process starts CUDA: a child forked after that could not use it.
static bool unprivileged(const char* bdf)
{
    const uid_t uid = uid_t(xmem::env_u64("SUDO_UID", 0, 0, uid_t(-2)));
    const gid_t gid = gid_t(xmem::env_u64("SUDO_GID", 0, 0, gid_t(-2)));
    if (!uid || !gid) {
        puts("unprivileged tenant: not run (needs sudo from a user other than root)");
        return true;
    }
    uint32_t nvme = 0;
    CK(xmem::pci_id(bdf, nvme));
    const int x = open("/dev/xmem", O_RDWR);
    CK(x >= 0);
    xmem_claim c{};
    snprintf(c.uid, sizeof(c.uid), "pins-user");
    c.pci = nvme, c.vram = TENANT_BYTES;  // nq 0: no queues, no doorbells
    (void) ioctl(x, XMEM_CLAIM_DESTROY, c.uid);  // left by a run that failed
    CK(ioctl(x, XMEM_CLAIM_CREATE, &c) == 0);  // from here no CK: destroy runs on every path
    const std::string node = std::string("/dev/xmem-") + c.uid;
    Answer m{};
    char why[224] = "";
    int sv[2] = {-1, -1}, fds[xmem::arbiter::MAX_FDS] = {-1, -1, -1, -1};
    const timeval tv{60, 0};  // a tenant that hangs must not keep the claim
    pid_t child = -1;
    fflush(stdout), fflush(stderr);  // nothing buffered for the child to print again
    if (chown(node.c_str(), uid, gid) || socketpair(AF_UNIX, SOCK_STREAM, 0, sv) ||
        setsockopt(sv[0], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) || (child = fork()) < 0)
        snprintf(why, sizeof why, "setup: %s", strerror(errno));
    if (child == 0)
        tenant(sv[1], sv[0], uid, gid, node.c_str(), nvme);
    close(sv[1]);
    const bool got = child > 0 && xmem::arbiter::recv_fds(sv[0], &m, sizeof m, fds) == 1;
    m.why[sizeof m.why - 1] = 0;
    if (child > 0 && !got)
        snprintf(why, sizeof why, "%s", m.why[0] ? m.why : "the tenant ended or hung without an answer");
    std::vector<uint64_t> apa(TENANT_BYTES / PAGE);
    xmem_adopt take{fds[0], nvme, TENANT_BYTES, (uint64_t) apa.data(), {}};
    const int adopter = got ? open("/dev/xmem", O_RDWR) : -1;
    if (got && (adopter < 0 || ioctl(adopter, XMEM_ADOPT, &take)))
        snprintf(why, sizeof why, "XMEM_ADOPT: %s (errno %d)", strerror(errno), errno);
    else if (got && (strcmp(take.uid, c.uid) || !std::equal(apa.begin(), apa.end(), m.bus)))
        snprintf(why, sizeof why, "adopted with claim uid \"%.63s\", addresses %s", take.uid,
                 std::equal(apa.begin(), apa.end(), m.bus) ? "equal" : "differ");
    if (adopter >= 0)
        close(adopter);  // unpins while the tenant still holds its VRAM
    for (int f : fds)
        if (f >= 0)
            close(f);
    close(sv[0]);
    if (child > 0) {  // also a tenant that hangs: nothing of it is needed past here
        kill(child, SIGKILL);
        waitpid(child, nullptr, 0);
    }
    const uint64_t left = charged(x, c.uid);
    const bool destroyed = ioctl(x, XMEM_CLAIM_DESTROY, c.uid) == 0;
    if (!why[0] && (left || !destroyed))
        snprintf(why, sizeof why, "%llu bytes charged after, destroy %s", (unsigned long long) left,
                 destroyed ? "ok" : strerror(errno));
    close(x);
    const bool ok = !why[0];
    printf("unprivileged tenant: uid %u gid %u without capabilities pins %zu KiB through %s (claim without queues); "
           "/dev/xmem adopts it with the claim's uid and the same addresses; nothing charged and destroyed after: %s%s\n",
           uid, gid, TENANT_BYTES >> 10, node.c_str(), ok ? "yes" : "NO: ", why);
    return ok;
}

static int run(int argc, char** argv)
{
    const size_t size = static_cast<size_t>(xmem::arg_u64(argc, argv, 1, 64, 1)) << 20, pages = size / PAGE;
    const bool unprivileged_ok = argc <= 2 || unprivileged(argv[2]);  // first: before CUDA starts in this process

    CUdevice dev;
    CK(context(dev) == CUDA_SUCCESS);
    CUdeviceptr va;
    int fd;
    CK(vram(dev, size, va, fd) == CUDA_SUCCESS);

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
        CK(ioctl(x, XMEM_CLAIM_CREATE, &c) == 0);  // from here no CK: both files close and destroy runs on every path
        const int tenant = open("/dev/xmem-pins-test", O_RDWR), adopter = open("/dev/xmem", O_RDWR);
        std::vector<uint64_t> tpa(parts + 16), cpa(parts + 16);
        xmem_pin tpin{fd, 0, part, (uint64_t) tpa.data(), nvme, 0, (uint64_t) va};
        xmem_adopt take{tenant, nvme, part, (uint64_t) cpa.data(), {}};
        claimed = tenant >= 0 && adopter >= 0 && ioctl(tenant, XMEM_PIN, &tpin) == 0 && ioctl(adopter, XMEM_ADOPT, &take) == 0 &&
                  !strcmp(take.uid, c.uid) && std::equal(tpa.data(), tpa.data() + parts, cpa.data()) &&
                  ioctl(x, XMEM_CLAIM_DESTROY, c.uid) != 0 && errno == EBUSY;
        close(tenant);
        claimed = claimed && charged(x, c.uid) == part && ioctl(x, XMEM_CLAIM_DESTROY, c.uid) != 0 && errno == EBUSY;
        close(adopter);
        claimed = claimed && charged(x, c.uid) == 0;
        claimed = ioctl(x, XMEM_CLAIM_DESTROY, c.uid) == 0 && claimed;
        printf("claim: adopter got its uid, destroy refused while the adopter holds the pin (also with the tenant closed), "
               "nothing charged and destroyed after: %s\n", claimed ? "yes" : "NO");
    }
    bool ok = h_bad == 0 && wrong == 0 && hwrong == 0 && refused && mapped && !mwrong && absent_refused && adopt_refused && !awrong &&
              claimed && unprivileged_ok;
    printf("%s\n", ok ? "PINS OK" : "PINS FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) { return xmem::guarded("pins", run, argc, argv); }
