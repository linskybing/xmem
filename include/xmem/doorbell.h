// NVMe doorbell layout shared by xmem.ko (kernel/claim.h) and the library: the queue ids whose doorbells a GPU or a
// user process may write. Plain C, so the kernel includes it too.
#pragma once
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdint.h>
#endif

#define XMEM_DB0 0x1000  // BAR0 offset of the doorbells; the registers lie below

// BAR0 bytes around our doorbells that hold none of Linux's: one GPU L2 line, the most a single warp store request
// covers. Linux's queue ran stale commands when lanes of one warp wrote the doorbells of the two queues after it, in
// its 32-byte sector; a write widened up to its whole line still stays inside our own block.
#define XMEM_DB_BLOCK 128
// Queue ids per block at the smallest doorbell stride (4 bytes, 8 per queue); a larger stride puts fewer in a block, so
// ids in different groups never share one.
#define XMEM_DB_GROUP (XMEM_DB_BLOCK / 8)

// The first queue id whose doorbells share no block with those of the admin queue and Linux's I/O queues 1..io_queues.
static inline uint32_t xmem_first_qid(uint32_t io_queues)
{
	return (io_queues + XMEM_DB_GROUP) / XMEM_DB_GROUP * XMEM_DB_GROUP;
}
