// Visibility at completion time: a one-block persistent kernel owns a tenant's completion ring (host shared memory,
// registered for the GPU). For each new completion it reads every word of the read's slot at once and compares it with
// pattern.h: a zero word means the data were not visible yet (late; slots are zeroed after each check, the pattern is never
// zero), another wrong value means wrong data (bad). Then it zeroes the slot and hands the ring entry back (cpl.head).
// The host only issues: request tag t reads into slot t % slots, its LBA in lba[slot] (host memory the GPU reads).
#pragma once
#include <cstdint>

#include "check/pattern.h"
#include "sched/ring.h"

namespace xmem::arbiter {

struct NowCounts {
    unsigned long long checked, late, bad, failed;
};

// cpl: the ring's slots / head / tail as the GPU sees them; ext: the VRAM extent; stop: set by the host once every request
// it issued has been handed back.
template <unsigned N>
__global__ void verify_now(const volatile Cpl* slot, volatile uint64_t* head, const volatile uint64_t* tail, uint64_t* ext,
                           const volatile uint64_t* lba, uint64_t slots, uint32_t words, uint64_t lba_bytes, uint64_t lo,
                           const volatile int* stop, NowCounts* out)
{
    __shared__ uint64_t s_tail, s_lba;
    __shared__ int s_status, s_late, s_bad;
    __shared__ uint64_t s_tag;
    uint64_t h = *head;
    for (;;) {
        if (threadIdx.x == 0) {
            uint64_t t;
            while ((t = *tail) == h && !*stop) {}
            s_tail = t;
        }
        __syncthreads();
        const uint64_t t = s_tail;
        if (t == h) break;  // stopped with nothing new
        for (; h < t; h++) {
            if (threadIdx.x == 0) {
                __threadfence_system();  // the entry after the tail that published it
                s_tag = slot[h % N].tag, s_status = slot[h % N].status, s_late = 0, s_bad = 0;
                s_lba = lba[s_tag % slots];
            }
            __syncthreads();
            uint64_t* p = ext + (s_tag % slots) * words;
            for (uint32_t w = threadIdx.x; w < words; w += blockDim.x) {
                const uint64_t v = const_cast<volatile uint64_t*>(p)[w];  // at once: no cache between completion and read
                if (!s_status) {
                    if (v == 0) s_late = 1;
                    else if (v != pattern_word(lo + s_lba * lba_bytes + w * 8ull)) s_bad = 1;
                }
                p[w] = 0;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                if (s_status) out->failed++;
                else out->checked++, out->late += s_late, out->bad += s_bad;
                __threadfence_system();
                *head = h + 1;  // the entry is free again
            }
            __syncthreads();
        }
    }
}

}  // namespace xmem::arbiter
