// Claims of xmem.ko: create, list and destroy on /dev/xmem and their refusals; a claim's node pins host pages for its
// drive only and within its budget, refuses VRAM over its budget, queues outside its ids and calls of /dev/xmem, maps
// only its doorbell pages, and the claim holds a module reference. Claims and queues on ids whose doorbells share a
// block with Linux's are refused. Asks no controller for a queue and moves no data.
// Run as root with xmem.ko loaded. Usage: claim_node dddd:bb:dd.f (an NVMe controller the patched nvme drives, with
// fewer than 96 I/O queues for Linux, doorbell stride 4 bytes)
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "check.h"
#include "xmem/main.h"

struct xmem_pin { int32_t fd; uint32_t entries; uint64_t len, out; uint32_t pci, pad; uint64_t va; };
struct xmem_host { uint64_t va, len, out; uint32_t pci, pad; };
struct xmem_queue { uint32_t pci; uint16_t qid, depth; uint64_t sq, cq; };
struct xmem_adopt { int32_t fd; uint32_t pci; uint64_t len, out; char uid[64]; uint64_t adopt_id; };
struct xmem_claim { char uid[64]; uint32_t pci, stride; uint16_t qid0, nq; uint32_t stuck; uint64_t vram, host, vram_used, host_used; };
struct xmem_claims { uint32_t n, pad; uint64_t out; };
#define XMEM_PIN _IOWR('x', 1, xmem_pin)
#define XMEM_HOST _IOW('x', 3, xmem_host)
#define XMEM_QUEUE _IOW('x', 4, xmem_queue)
#define XMEM_ADOPT _IOWR('x', 5, xmem_adopt)
#define XMEM_CLAIM_CREATE _IOW('x', 6, xmem_claim)
#define XMEM_CLAIM_DESTROY _IOW('x', 7, char[64])
#define XMEM_CLAIM_LIST _IOWR('x', 8, xmem_claims)

static const uint64_t PAGE = 4096;

template <class T> static int err(int fd, unsigned long cmd, T* arg) { return ioctl(fd, cmd, arg) ? errno : 0; }  // 0: done

static xmem_claim claim(const char* uid, uint32_t pci, uint16_t qid0, uint16_t nq, uint64_t vram, uint64_t host)
{
    xmem_claim c{};
    snprintf(c.uid, sizeof(c.uid), "%s", uid);
    c.pci = pci, c.qid0 = qid0, c.nq = nq, c.vram = vram, c.host = host;
    return c;
}

static int ctl = -1, node = -1;  // /dev/xmem, the test claim's node
static xmem_claim a, b;

static void destroy_claims()  // also when a check fails (CK exits): a test claim left behind would block rmmod
{
    close(node);
    (void) err(ctl, XMEM_CLAIM_DESTROY, a.uid), (void) err(ctl, XMEM_CLAIM_DESTROY, b.uid);
}

static long refcnt()
{
    long n = -1;
    std::ifstream("/sys/module/xmem/refcnt") >> n;
    return n;
}

static int run(int argc, char** argv)
{
    uint32_t pci = 0;
    if (argc != 2 || !xmem::pci_id(argv[1], pci)) {
        fprintf(stderr, "usage: claim_node dddd:bb:dd.f (an NVMe controller)\n");
        return 2;
    }
    const int x = ctl = open("/dev/xmem", O_RDWR);
    CK(x >= 0);
    a = claim("claim-node-test-a", pci, 100, 4, 128 << 10, 2 * PAGE), b = claim("claim-node-test-b", pci, 104, 4, 0, 0);
    destroy_claims();  // left by a run that was killed
    atexit(destroy_claims);
    const long ref0 = refcnt();

    // create: refused for a bad uid or queue range, a device that is not there, a uid in use, another claim's queue ids
    xmem_claim bad_uid = claim("a/b", pci, 200, 1, 0, 0), admin = claim("claim-node-test-c", pci, 0, 1, 0, 0),
               absent = claim("claim-node-test-c", 0xffff0000u, 200, 1, 0, 0), overlap = claim("claim-node-test-c", pci, 103, 2, 0, 0),
               beside_linux = claim("claim-node-test-c", pci, 1, 1, 0, 0);
    CK(err(x, XMEM_CLAIM_CREATE, &bad_uid) == EINVAL && err(x, XMEM_CLAIM_CREATE, &admin) == EINVAL &&
       err(x, XMEM_CLAIM_CREATE, &absent) == ENODEV && err(x, XMEM_CLAIM_CREATE, &beside_linux) == ERANGE);
    CK(err(x, XMEM_CLAIM_CREATE, &a) == 0 && err(x, XMEM_CLAIM_CREATE, &a) == EEXIST && refcnt() == ref0 + 1);
    CK(err(x, XMEM_CLAIM_CREATE, &overlap) == EBUSY && err(x, XMEM_CLAIM_CREATE, &b) == 0);
    CK(err(x, XMEM_CLAIM_DESTROY, b.uid) == 0 && err(x, XMEM_CLAIM_DESTROY, b.uid) == ENOENT);

    // its node: host pages for the drive within 2 pages; VRAM within 128 KiB, and a pin that fails gives its bytes back
    const int n = node = open("/dev/xmem-claim-node-test-a", O_RDWR), null_fd = open("/dev/null", O_RDONLY);
    void* mem = aligned_alloc(PAGE, 4 * PAGE);
    CK(n >= 0 && null_fd >= 0 && mem);
    memset(mem, 0, 4 * PAGE);
    uint64_t bus[4], vbus[3];
    xmem_host one{(uint64_t) mem, PAGE, (uint64_t) bus, pci, 0}, physical{(uint64_t) mem, PAGE, (uint64_t) bus, 0, 0},
        two{(uint64_t) mem + PAGE, 2 * PAGE, (uint64_t) bus, pci, 0};
    CK(err(n, XMEM_HOST, &physical) == EACCES && err(n, XMEM_HOST, &one) == 0 && err(n, XMEM_HOST, &two) == EDQUOT &&
       err(n, XMEM_HOST, &one) == 0 && err(n, XMEM_HOST, &one) == EDQUOT);
    xmem_pin over{null_fd, 0, 192 << 10, (uint64_t) vbus, pci, 0, 0}, other{null_fd, 0, 64 << 10, (uint64_t) vbus, 0, 0, 0},
        not_vram{null_fd, 0, 64 << 10, (uint64_t) vbus, pci, 0, 0};
    CK(err(n, XMEM_PIN, &over) == EDQUOT && err(n, XMEM_PIN, &other) == EACCES && err(n, XMEM_PIN, &not_vram) != 0);
    xmem_claim mine{};
    xmem_claims one_claim{1, 0, (uint64_t) &mine};
    CK(err(n, XMEM_CLAIM_LIST, &one_claim) == 0 && one_claim.n == 1 && !strcmp(mine.uid, a.uid) && mine.qid0 == 100 &&
       mine.nq == 4 && mine.stride >= 4 && !mine.stuck && mine.host_used == 2 * PAGE && mine.vram_used == 0);

    // queues on its ids only, refused before a controller is asked (id 100 passes and fails on its unpinned rings)
    xmem_queue below{pci, 99, 2, 0, 0}, above{pci, 104, 2, 0, 0}, unpinned{pci, 100, 2, 0, 0};
    CK(err(n, XMEM_QUEUE, &below) == EACCES && err(n, XMEM_QUEUE, &above) == EACCES && err(n, XMEM_QUEUE, &unpinned) == EINVAL);
    // /dev/xmem: a queue on id 1 (in the block of the admin queue's doorbells) is refused with its rings pinned
    uint64_t rbus[1];
    xmem_host ring{(uint64_t) mem + 3 * PAGE, PAGE, (uint64_t) rbus, pci, 0};
    CK(err(x, XMEM_HOST, &ring) == 0);
    xmem_queue linux_block{pci, 1, 2, rbus[0], rbus[0]};
    CK(err(x, XMEM_QUEUE, &linux_block) == ERANGE);
    xmem_adopt adopt{x, pci, 64 << 10, (uint64_t) vbus, {}};
    CK(err(n, XMEM_ADOPT, &adopt) == ENOTTY && err(n, XMEM_CLAIM_CREATE, &b) == ENOTTY && err(n, XMEM_CLAIM_DESTROY, a.uid) == ENOTTY);

    // doorbells: shared mappings of the pages of queues 100..103 only, never the registers; /dev/xmem maps nothing
    const uint64_t at = (0x1000 + 200 * mine.stride) / PAGE * PAGE, end = (0x1000 + 207 * mine.stride + 4 + PAGE - 1) / PAGE * PAGE;
    void* db = mmap(nullptr, end - at, PROT_READ | PROT_WRITE, MAP_SHARED, n, at);
    CK(db != MAP_FAILED && munmap(db, end - at) == 0);
    CK(mmap(nullptr, PAGE, PROT_READ, MAP_PRIVATE, n, at) == MAP_FAILED && errno == EINVAL);
    CK(mmap(nullptr, PAGE, PROT_READ, MAP_SHARED, n, 0) == MAP_FAILED && errno == EACCES);
    CK(mmap(nullptr, PAGE, PROT_READ, MAP_SHARED, n, end) == MAP_FAILED && errno == EACCES);
    CK(mmap(nullptr, PAGE, PROT_READ, MAP_SHARED, x, at) == MAP_FAILED && errno == ENODEV);

    // /dev/xmem lists it; it is destroyed only after its node is closed, which gives its bytes back
    xmem_claim all[16];
    xmem_claims every{16, 0, (uint64_t) all};
    CK(err(x, XMEM_CLAIM_LIST, &every) == 0);
    bool listed = false;
    for (uint32_t i = 0; i < every.n && i < 16; i++)
        listed = listed || !strcmp(all[i].uid, a.uid);
    CK(listed && err(x, XMEM_CLAIM_DESTROY, a.uid) == EBUSY);
    close(n), node = -1;
    CK(err(x, XMEM_CLAIM_DESTROY, a.uid) == 0 && refcnt() == ref0 && open("/dev/xmem-claim-node-test-a", O_RDWR) < 0);
    close(null_fd), close(x), free(mem);
    puts("CLAIMS OK");
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("claim_node", run, argc, argv); }
