// A claim's limits as plain arithmetic, shared by xmem.c and tests/kernel/claim.cpp.
#pragma once
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#endif
#include "../include/xmem/nvme/doorbell.h"

// uid ends in a NUL within size and is 1 or more of [0-9A-Za-z-]: it names the node /dev/xmem-<uid>.
static inline bool claim_uid_ok(const char *uid, size_t size)
{
	size_t i;

	for (i = 0; i < size && uid[i]; i++) {
		const char c = uid[i];  // ranges, not isalnum: the kernel's takes Latin-1 letters too

		if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-'))
			return false;
	}
	return i > 0 && i < size;
}

// Queue ids [qid0, qid0 + nq): none, or within 1..65535 (0 is the admin queue).
static inline bool claim_qids_ok(uint16_t qid0, uint16_t nq)
{
	return !nq || (qid0 && qid0 + (uint32_t)nq <= 0x10000);
}

static inline bool claim_has_qid(uint16_t qid0, uint16_t nq, uint16_t qid)
{
	return qid >= qid0 && (uint32_t)(qid - qid0) < nq;
}

// Queue ids [qid0, qid0 + nq) keep their doorbells clear of Linux's on a controller where Linux may use I/O queues
// 1..io_queues (doorbell.h).
static inline bool claim_qids_isolated(uint32_t io_queues, uint16_t qid0, uint16_t nq)
{
	return !nq || qid0 >= xmem_first_qid(io_queues);
}

static inline bool claim_qids_overlap(uint16_t a0, uint16_t an, uint16_t b0, uint16_t bn)
{
	return an && bn && a0 < (uint32_t)b0 + bn && b0 < (uint32_t)a0 + an;
}

// len more bytes fit a budget of max of which used (<= max) is taken.
static inline bool claim_fits(uint64_t used, uint64_t max, uint64_t len)
{
	return len <= max - used;
}

// BAR0 pages [pgoff, pgoff + n), of page bytes each, are among those holding the doorbells of queues [qid0, qid0 + nq)
// (stride bytes apart) and hold none of the registers.
static inline bool claim_db_ok(uint16_t qid0, uint16_t nq, uint64_t stride, uint64_t pgoff, uint64_t n, uint64_t page)
{
	const uint64_t lo = (XMEM_DB0 + 2 * qid0 * stride) / page;
	const uint64_t hi = (XMEM_DB0 + (2 * ((uint64_t)qid0 + nq) - 1) * stride + 4 + page - 1) / page;

	return nq && lo * page >= XMEM_DB0 && pgoff >= lo && pgoff <= hi && n && n <= hi - pgoff;
}
