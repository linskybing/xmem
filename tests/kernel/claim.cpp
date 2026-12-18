// The limits xmem.ko checks for a claim (kernel/claim.h): its uid, queue ids, byte budgets and the BAR0 pages its node
// may map, and the first queue id clear of Linux's doorbells (xmem/nvme/doorbell.h); no device.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#include "../../kernel/claim.h"
#include "../check.h"
#include "xmem/main.h"

// Do queues a and b have doorbells in one XMEM_DB_BLOCK at doorbell stride s? Queue q's are the 4-byte words 2q·s and
// (2q + 1)·s past XMEM_DB0.
static bool share_block(uint64_t a, uint64_t b, uint64_t s)
{
    for (uint64_t x : {2 * a * s, (2 * a + 1) * s})
        for (uint64_t y : {2 * b * s, (2 * b + 1) * s})
            if ((XMEM_DB0 + x) / XMEM_DB_BLOCK == (XMEM_DB0 + y) / XMEM_DB_BLOCK)
                return true;
    return false;
}

static int run()
{
    CK(claim_uid_ok("0d1e9c4a-5b7f-4c3e-9a51-2f6b8e0c7d12", 64) && claim_uid_ok("A", 2));
    for (const char* bad : {"", "a/b", "a.b", "a b", "../x", "a\n", "caf\xc3\xa9", "\xc3"})  // no Latin-1 letters
        CK(!claim_uid_ok(bad, 64));
    CK(!claim_uid_ok("abc", 3));  // no NUL within the size

    CK(claim_qids_ok(0, 0) && claim_qids_ok(1, 0xffff) && claim_qids_ok(0xffff, 1) && claim_qids_ok(7, 0));
    CK(!claim_qids_ok(0, 1) && !claim_qids_ok(2, 0xffff) && !claim_qids_ok(0xffff, 2));  // admin queue; past 65535
    CK(claim_has_qid(100, 4, 100) && claim_has_qid(100, 4, 103) && claim_has_qid(0xffff, 1, 0xffff));
    CK(!claim_has_qid(100, 4, 99) && !claim_has_qid(100, 4, 104) && !claim_has_qid(5, 0, 5));  // nq 0: no queue at all
    // first id clear of the admin queue's and Linux's I/O queues' doorbells (1..n)
    CK(xmem_first_qid(0) == 16 && xmem_first_qid(1) == 16 && xmem_first_qid(15) == 16 && xmem_first_qid(16) == 32);
    CK(xmem_first_qid(17) == 32 && xmem_first_qid(31) == 32 && xmem_first_qid(32) == 48 && xmem_first_qid(65535) == 65536);
    CK(XMEM_DB0 % XMEM_DB_BLOCK == 0 && XMEM_DB_BLOCK % 8 == 0);
    for (uint32_t n = 0; n <= 200; n++) {
        const uint32_t first = xmem_first_qid(n);
        for (uint64_t s : {4, 8, 16, 32, 64, 128, 4096})  // any stride: no id from first on shares a block with Linux's
            for (uint32_t q = first; q < first + 40; q++)
                for (uint32_t o = 0; o <= n; o++)
                    CK(!share_block(q, o, s));
        CK(first - 1 <= n || share_block(first - 1, n, 4));  // the smallest such id at the smallest stride
    }
    // refused: ids among Linux's, ids beside Linux's in one block; nq 0 holds no doorbells
    CK(claim_qids_isolated(16, 32, 8) && claim_qids_isolated(15, 16, 1) && claim_qids_isolated(16, 1, 0) &&
       claim_qids_isolated(16, 40, 1));
    CK(!claim_qids_isolated(16, 1, 1) && !claim_qids_isolated(16, 16, 1) && !claim_qids_isolated(16, 17, 8) &&
       !claim_qids_isolated(16, 31, 1) && !claim_qids_isolated(16, 0, 1) && !claim_qids_isolated(65535, 0xffff, 1));
    CK(claim_qids_overlap(100, 4, 103, 1) && claim_qids_overlap(103, 1, 100, 4) && claim_qids_overlap(0xfff0, 16, 0xfff8, 8));
    CK(!claim_qids_overlap(100, 4, 104, 4) && !claim_qids_overlap(104, 4, 100, 4) && !claim_qids_overlap(100, 0, 100, 4));

    const uint64_t max = UINT64_MAX;
    CK(claim_fits(0, 8192, 8192) && claim_fits(8192, 8192, 0) && claim_fits(1, max, max - 1));
    CK(!claim_fits(4096, 8192, 8192) && !claim_fits(0, 0, 1) && !claim_fits(1, max, max));  // no wrap-around

    // stride 4: queues 100..103 have their doorbells at BAR0 0x1320..0x133f, all in page 1
    CK(claim_db_ok(100, 4, 4, 1, 1, 4096));
    CK(!claim_db_ok(100, 4, 4, 0, 1, 4096) && !claim_db_ok(100, 4, 4, 0, 2, 4096) && !claim_db_ok(100, 4, 4, 1, 2, 4096) &&
       !claim_db_ok(100, 4, 4, 2, 1, 4096) && !claim_db_ok(100, 4, 4, 1, 0, 4096));
    // stride 4096: queue q's SQ doorbell is page 1 + 2q, its CQ doorbell the next page; queues 9..16 hold pages 19..34
    CK(claim_db_ok(9, 8, 4096, 19, 16, 4096) && claim_db_ok(9, 8, 4096, 34, 1, 4096) && claim_db_ok(9, 8, 4096, 20, 3, 4096));
    CK(!claim_db_ok(9, 8, 4096, 18, 1, 4096) && !claim_db_ok(9, 8, 4096, 19, 17, 4096) && !claim_db_ok(9, 8, 4096, 35, 1, 4096));
    CK(!claim_db_ok(9, 0, 4096, 19, 1, 4096));  // no queues, no doorbells
    CK(!claim_db_ok(1, 1, 4, 0, 1, 65536));     // a 64 KiB page would hold the registers too
    CK(!claim_db_ok(100, 4, 4, max, 1, 4096) && !claim_db_ok(100, 4, 4, 1, max, 4096));
    CK(claim_db_ok(0xffff, 1, 131072, (0x1000 + 2ull * 0xffff * 131072) / 4096, 1, 4096));  // the largest stride and id
    puts("claim ok");
    return 0;
}

int main() { return xmem::guarded("claim", run); }
