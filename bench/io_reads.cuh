// The kernel of `ssd io` and its optional data check (ssd.cu: XMEM_IO_VERIFY). VERIFY is a template argument: the
// kernel without it carries no check. With it a lane fills its buffer with POISON before each read and, at the
// completion, compares the buffer's digest with the page's reference; the time both take is outside the latency.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "verify.h"
#include "xmem/default_cache.cuh"

namespace xmem::bench {

struct mismatch { uint32_t lane, queue; uint64_t lba, expected, got; };

// What the checking kernel takes; n: VERIFIED, MISMATCHES, UNWRITTEN, CHECK_NS.
struct verify_state {
    enum : unsigned { VERIFIED, MISMATCHES, UNWRITTEN, CHECK_NS, COUNTS };
    static constexpr unsigned KEPT = 8;  // mismatches reported verbatim
    const uint64_t* ref = nullptr;       // the digest of each page of the span
    unsigned long long* n = nullptr;
    mismatch* first = nullptr;           // the first KEPT
    uint64_t poison = 0;                 // the digest of a buffer no read wrote
};

// The reference on the GPU and the counts of one run.
class io_verify {
public:
    struct result { uint64_t verified, mismatches, unwritten, check_ns; std::vector<mismatch> first; };

    io_verify(const std::vector<uint64_t>& ref, size_t page)
    {
        const std::vector<uint64_t> unwritten(page / 8, POISON);
        s_.poison = digest(unwritten.data(), unwritten.size());
        if (std::find(ref.begin(), ref.end(), s_.poison) != ref.end())  // an unwritten read of that page would pass
            throw std::runtime_error("verify: a reference page holds the poison pattern, so its reads cannot be checked");
        cudaError_t e = cudaMalloc(&ref_, ref.size() * sizeof(uint64_t));
        e = e ? e : cudaMallocManaged(&s_.n, verify_state::COUNTS * sizeof(*s_.n));
        e = e ? e : cudaMallocManaged(&s_.first, verify_state::KEPT * sizeof(mismatch));
        e = e ? e : cudaMemcpy(ref_, ref.data(), ref.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
        if (e) {
            release();
            throw std::runtime_error("verify: GPU memory for " + std::to_string(ref.size()) + " page digests: " + cudaGetErrorString(e));
        }
        s_.ref = ref_;
        for (unsigned k = 0; k < verify_state::COUNTS; k++)
            s_.n[k] = 0;
    }
    ~io_verify() { release(); }
    io_verify(const io_verify&) = delete;
    io_verify& operator=(const io_verify&) = delete;

    const verify_state& state() const { return s_; }
    result read() const  // after the kernel
    {
        const unsigned long long* n = s_.n;
        const uint64_t kept = n[verify_state::MISMATCHES] < verify_state::KEPT ? n[verify_state::MISMATCHES] : verify_state::KEPT;
        return {n[verify_state::VERIFIED], n[verify_state::MISMATCHES], n[verify_state::UNWRITTEN], n[verify_state::CHECK_NS],
                std::vector<mismatch>(s_.first, s_.first + kept)};
    }

private:
    void release() const { cudaFree(ref_), cudaFree(s_.n), cudaFree(s_.first); }

    uint64_t* ref_ = nullptr;
    verify_state s_;
};

__device__ inline void poison(volatile uint64_t* buf, unsigned words)
{
    for (unsigned w = 0; w < words; w++)
        buf[w] = POISON;
}

// A completed read of the span's page r into buf.
__device__ inline void check_slot(const verify_state& v, const volatile uint64_t* buf, unsigned words, uint64_t r,
                                  const mismatch& where)
{
    const uint64_t got = digest(buf, words);
    atomicAdd(v.n + verify_state::VERIFIED, 1ull);
    if (got == v.ref[r])
        return;
    if (got == v.poison)
        atomicAdd(v.n + verify_state::UNWRITTEN, 1ull);
    const unsigned long long k = atomicAdd(v.n + verify_state::MISMATCHES, 1ull);
    if (k < verify_state::KEPT)
        v.first[k] = {where.lane, where.queue, where.lba, v.ref[r], got};
}

// One clock origin for all threads (the first to start sets it); completions at [origin + warm, + run) are counted.
// The threads share the queues in whole warps (xmem::warp_queue). LOCKSTEP: a warp sends its commands together and
// waits for all of them before the next round, so one lane usually publishes the whole batch. VERIFY: every
// completed read is checked against v, the warm-up's too.
template <bool LOCKSTEP, bool VERIFY>
__global__ void io_reads(xmem::cache c, unsigned depth, uint64_t page0, uint64_t span, uint64_t warm_ns, uint64_t run_ns,
                         unsigned long long* origin, float* lat, unsigned long long room, unsigned long long* done,
                         unsigned long long* failed, [[maybe_unused]] verify_state v)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned rank = 0;
    xmem::nvme_queue* q = xmem::warp_queue(c.dev, depth, i, rank);
    const unsigned warp = LOCKSTEP ? __ballot_sync(~0u, q != nullptr) : 0;  // the lanes that read
    if (!q)
        return;
    const unsigned long long t = xmem::now(), o = atomicCAS(origin, 0ull, t);
    const uint64_t m0 = (o ? o : t) + warm_ns, m1 = m0 + run_ns;
    uint64_t x = i * 0x9E3779B97F4A7C15ull + 1;
    [[maybe_unused]] volatile uint64_t* buf = reinterpret_cast<volatile uint64_t*>(c.l1 + (static_cast<size_t>(i) << c.shift));  // slot i
    [[maybe_unused]] const unsigned words = static_cast<unsigned>(xmem::page_bytes(c) / 8);
    for (uint64_t t1 = t; t1 < m1;) {
        [[maybe_unused]] unsigned long long check_ns = 0;
        if constexpr (VERIFY) {  // before the sync: the warp still sends together
            check_ns = xmem::now();
            poison(buf, words);
            check_ns = xmem::now() - check_ns;
        }
        if (LOCKSTEP)
            __syncwarp(warp);
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t page = page0 + (x >> 8) % span, t0 = xmem::now();
        const unsigned st = xmem::nvme_io(*q, c.dev.nsid[0], xmem::NVME_READ, c.dev.lba0[0] + page * c.dev.lbas, c.dev.lbas,
                                          c.dev.bus[i], c.dev.bus[c.dev.slots + i]);
        t1 = xmem::now();
        if (st) {
            atomicAdd(failed, 1ull);
            if (!LOCKSTEP)
                return;
        } else if (t1 >= m0 && t1 < m1) {
            const unsigned long long k = atomicAdd(done, 1ull);
            if (k < room)
                lat[k] = (t1 - t0) * 1e-3f;
        }
        if constexpr (VERIFY) {
            if (!st) {
                check_slot(v, buf, words, page - page0, {i, static_cast<uint32_t>(q - c.dev.q), c.dev.lba0[0] + page * c.dev.lbas, 0, 0});
                atomicAdd(v.n + verify_state::CHECK_NS, check_ns + xmem::now() - t1);
            }
        }
        if (LOCKSTEP && __any_sync(warp, st || t1 >= m1))  // the warp stops as one: no lane left waiting at the sync
            break;
    }
}

}  // namespace xmem::bench
