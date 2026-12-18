// Kernels of bench_wave: the deciding kernel (each wave's size and addresses, computed on the GPU), the consumer that
// checks every payload word of its wave, and the ping that maps the GPU clock to the host's.
// A payload word is ok (the reference copy of its block, read through Linux before the run), stale (the poison of the
// slot's previous wave: the drive's write had not landed when the consumer read it) or wrong (neither).
#pragma once
#include <cuda/atomic>

#include <cstdint>

#include "check/pattern.h"
#include "sched/ring.h"
#include "zerosm/zerosm_channel.h"

namespace xmem::arbiter::wave_check {

constexpr uint32_t PAGE = 4096, WORDS = PAGE / 8;
enum Count : unsigned { OK, STALE, WRONG, AMBIGUOUS, EARLY, HEADER, FAILED, REQ, CQ_STATUS, CQ_PHASE, NCOUNT };

__host__ __device__ inline uint32_t wave_k(uint64_t s, uint32_t batch)  // the GPU's wave size, batch/2 .. batch
{
    return batch / 2 + uint32_t(pattern_word(~s) % (batch - batch / 2 + 1));
}
__host__ __device__ inline uint64_t poison(uint64_t s, uint64_t word)  // left in slot word `word` by the consumer of wave s
{
    return pattern_word(s << 32 ^ word ^ 0x5bd1e995ull);
}

__device__ inline unsigned long long gtime()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Words first .. first + n - 1 get wave s's poison: wave 0's in every slot before the first wave (the stale value of the
// first waves); in the sensitivity arms wave s's again once its data landed (WaveChannel::retire), over a late DMA.
__global__ void poison_words(uint64_t* words, uint64_t first, uint64_t n, uint64_t s)
{
    for (uint64_t i = first + blockIdx.x * uint64_t{blockDim.x} + threadIdx.x; i < first + n; i += uint64_t{gridDim.x} * blockDim.x)
        words[i] = poison(s, i);
}

// Wave s: k = wave_k(s) reads of blocks drawn from the reference set (block b at LBA b x stride), into slot s % slots.
__global__ void decide(WaveWriter wv, uint32_t blocks, uint64_t stride, uint32_t slots)
{
    const uint32_t k = wave_k(wv.s, wv.batch);
    const uint64_t page0 = (wv.s % slots) * wv.batch;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) {
        const uint32_t j = wv.claim(), b = uint32_t(pattern_word(wv.s * 0x9e3779b97f4a7c15ull + i) % blocks);
        if (j < wv.batch) wv.req[j] = Req{b, b * stride, (page0 + j) * PAGE, 0, PAGE, 2};
    }
    wv.close();
}

__device__ inline void add(unsigned long long* cnt, Count c, unsigned v)
{
    v = __reduce_add_sync(~0u, v);
    if (v && threadIdx.x % 32 == 0) atomicAdd(&cnt[c], v);
}

// The consumer of wave s (every warp a share of the slot's batch positions): header, err, requests and every payload
// word of its k requests; then the poison of wave s into every word of the slot. Relay arm: first its CQ entries, in
// every CTA; one with an error status or another lap's phase fails the wave, whose payload is then not read.
// stamp >= 0: its start in start_at[stamp].
// payload false: the header, err and CQ entries only, so a run beside another job carries the path's cost and not this check's.
__global__ void consume(WaveView v, const uint64_t* ref, uint64_t* slot_words, uint32_t batch, uint32_t slots,
                        uint32_t blocks, uint64_t stride, unsigned long long* cnt, unsigned long long* start_at, int64_t stamp, bool payload)
{
    __shared__ uint32_t k, err, cq;  // read once per CTA from mapped host memory, not once per warp; cq: relay_failed's sum
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0 && stamp >= 0) start_at[stamp] = gtime();
        const bool ready = v.ready();
        k = v.count(), err = v.failed(), cq = 0;
        if (blockIdx.x == 0) {
            if (!ready) atomicAdd(&cnt[EARLY], 1ull);
            if (k != wave_k(v.s, batch)) atomicAdd(&cnt[HEADER], 1ull);
            if (err) atomicAdd(&cnt[FAILED], 1ull);
        }
    }
    if (v.spans) {
        __syncthreads();
        if (const uint32_t n = v.relay_failed(threadIdx.x, blockDim.x)) atomicAdd(&cq, n);
        __syncthreads();
        if (threadIdx.x == 0 && cq) {
            v.relay_report(cq);
            if (blockIdx.x == 0) atomicAdd(&cnt[CQ_STATUS], 1ull * (cq % CQ_STALE)), atomicAdd(&cnt[CQ_PHASE], 1ull * (cq / CQ_STALE));
        }
    }
    if (!payload) return;
    __syncthreads();
    const uint32_t w = uint32_t(v.s % slots), lane = threadIdx.x % 32, warps = gridDim.x * blockDim.x / 32;
    const uint64_t prev = v.s > slots ? v.s - slots : 0;
    unsigned ok = 0, stale = 0, wrong = 0, amb = 0, bad = 0;
    for (uint32_t j = (blockIdx.x * blockDim.x + threadIdx.x) / 32; j < batch; j += warps) {
        const uint64_t word0 = (uint64_t{w} * batch + j) * WORDS;
        uint64_t* p = slot_words + word0;
        if (j < k && k <= batch && !err && !cq) {
            const Req r = v.req[j];
            const bool good = r.tag < blocks && r.lba == r.tag * stride && r.offset == word0 * 8 && r.bytes == PAGE;
            bad += !good && lane == 0;
            for (uint32_t t = lane; good && t < WORDS; t += 32) {
                const uint64_t got = p[t], want = ref[r.tag * WORDS + t], old = poison(prev, word0 + t);
                ok += got == want, amb += got == want && want == old;
                stale += got != want && got == old, wrong += got != want && got != old;
            }
        }
        for (uint32_t t = lane; t < WORDS; t += 32) p[t] = poison(v.s, word0 + t);
    }
    add(cnt, OK, ok), add(cnt, STALE, stale), add(cnt, WRONG, wrong), add(cnt, AMBIGUOUS, amb), add(cnt, REQ, bad);
}

// One thread answers `rounds` host pings: for round i it waits for *flag >= i, stores the GPU clock in at[i], then i
// in at[0]. *flag = ~0 ends it early.
__global__ void clock_ping(uint64_t* flag, uint64_t* at, uint32_t rounds)
{
    for (uint32_t i = 1; i <= rounds; i++) {
        uint64_t f;
        while ((f = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*flag).load(cuda::memory_order_acquire)) < i) {}
        if (f == ~0ull) return;
        at[i] = gtime();
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(at[0]).store(i, cuda::memory_order_release);
    }
}

}  // namespace xmem::arbiter::wave_check
