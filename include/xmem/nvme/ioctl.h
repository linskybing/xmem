// The /dev/xmem ioctl interface, shared by xmem.ko (kernel/xmem.c) and user space.
#pragma once
#include <linux/ioctl.h>
#include <linux/types.h>

// pci: domain << 16 | bus << 8 | devfn of the device that will DMA (0: physical addresses); va: for a stock nvidia.ko
struct xmem_pin { __s32 fd; __u32 entries; __u64 len, out; __u32 pci, pad; __u64 va; };  // out: len / 64 KiB addresses
struct xmem_host { __u64 va, len, out; __u32 pci, pad; };                                 // out: len / 4 KiB addresses
struct xmem_queue { __u32 pci; __u16 qid, depth; __u64 sq, cq; };                         // pci: the controller
struct xmem_rw { __u64 pa, val; __u32 write; };  // one MMIO access to the file's own pinned memory (tests)
// fd: another /dev/xmem file whose VRAM pins move to this one; out: len / 64 KiB addresses; uid: returns the claim of
// that file ("": none); adopt_id: unique id for XMEM_UNPIN_VRAM
struct xmem_adopt { __s32 fd; __u32 pci; __u64 len, out; char uid[64]; __u64 adopt_id; };
// Claim uid: pins only for drive pci, queues only on ids [qid0, qid0 + nq) (nq 0: none, and no doorbells), at most vram
// and host bytes pinned. Listing fills stride (doorbell bytes), stuck (a queue of the drive could not be deleted) and
// the bytes used.
struct xmem_claim { char uid[64]; __u32 pci, stride; __u16 qid0, nq; __u32 stuck; __u64 vram, host, vram_used, host_used; };
struct xmem_claims { __u32 n, pad; __u64 out; };  // room for n claims at out; n returns how many there are

#define XMEM_PIN _IOWR('x', 1, struct xmem_pin)
#define XMEM_RW _IOWR('x', 2, struct xmem_rw)
#define XMEM_HOST _IOW('x', 3, struct xmem_host)
#define XMEM_QUEUE _IOW('x', 4, struct xmem_queue)
#define XMEM_ADOPT _IOWR('x', 5, struct xmem_adopt)
#define XMEM_CLAIM_CREATE _IOW('x', 6, struct xmem_claim)
#define XMEM_CLAIM_DESTROY _IOW('x', 7, char[64])          // the uid
#define XMEM_CLAIM_LIST _IOWR('x', 8, struct xmem_claims)  // a claim's node lists only its claim
#define XMEM_UNPIN_VRAM _IOW('x', 9, __u64)                // unpin all VRAM extents from one XMEM_ADOPT by adopt_id (after DMA drain)
