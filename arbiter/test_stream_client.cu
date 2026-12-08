// ArbStreamClient ordering test: what the client owns is ORDER (a request published only after the application's prior
// work when strict, downstream kernels released only by the completion count, ring space handed back by the GPU). A
// fake drive per ring (a host thread, no CUDA call, so the sanitizers cannot serialise against it) pops requests, waits
// a random time and writes pattern.h words into a pinned host extent the GPU reads (zero-copy); a consumer kernel on the
// application's stream checks every word of every read, then zeroes it. Batches are derived from a seed on both sides.
//   T1 one drive, the application syncs before reusing a region      3000 batches, 1..1024 reads    -> 0 bad
//   T2 strict_prior_order, no host sync, 2 regions behind a slow kernel                               -> 0 bad
//   T2-neg the same without strict: the next batch overwrites a region still being read            -> bad > 0
//   T3 four drives striped by 4 KiB (routing: each drive marks its words)                             -> 0 bad
//   T4-neg a drive that posts the completion before the data                                         -> bad > 0
// prints PASS / FAIL per test and the bad-word counts; exit 1 on any FAIL. Run under compute-sanitizer as well.
#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <random>
#include <thread>
#include <vector>

#include "pattern.h"
#include "stream_client.h"
#include "xmem/main.h"

using namespace xmem::arbiter;

namespace {

constexpr uint32_t PAGE = 4096, WORDS = PAGE / 8, MAXN = 1024;
constexpr uint64_t SPAN_PAGES = 1u << 20;  // file offsets within 4 GiB

__host__ __device__ inline uint64_t mix(uint64_t x) { return pattern_word(x * 0x2545f4914f6cdd1dull); }
__host__ __device__ inline uint64_t file_page(uint64_t seed, uint32_t i) { return mix(seed * 1315423911ull + i) % SPAN_PAGES; }
__host__ __device__ inline uint64_t word_of(uint64_t drive, uint64_t lba, uint32_t w) { return pattern_word((lba * PAGE + w * 8ull) ^ (drive << 48)); }

__global__ void consume(uint64_t* buf, uint64_t region_page, uint32_t n, uint64_t seed, uint32_t nd, unsigned long long* bad)
{
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < uint64_t(n) * WORDS; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t op = uint32_t(i / WORDS), w = uint32_t(i % WORDS);
        const uint64_t page = file_page(seed, op);
        uint64_t* p = buf + (region_page + op) * WORDS + w;
        if (*p != word_of(page % nd, page, w)) atomicAdd(bad, 1ull);
        *p = 0;
    }
}

__global__ void spin(long long cycles)
{
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

// One fake drive: serves one ring until stop; early: completion pushed BEFORE the data (negative control).
struct FakeDrive {
    XRings* r = nullptr;
    uint64_t id = 0;
    uint8_t* extent = nullptr;
    unsigned max_delay_us = 0;
    bool early = false;
    std::atomic<bool> stop{false};
    std::thread th;

    void start()
    {
        th = std::thread([this] {
            std::mt19937_64 rng(id + 7);
            Req q;
            while (!stop.load(std::memory_order_acquire)) {
                if (!r->req.pop(q)) continue;
                if (early) push(Cpl{q.tag, 0}), sleep_us(200);
                else if (max_delay_us) sleep_us(rng() % (max_delay_us + 1));
                auto* w = reinterpret_cast<uint64_t*>(extent + q.offset);
                for (uint32_t k = 0; k < q.bytes / 8; k++) w[k] = word_of(id, q.lba + k / WORDS, k % WORDS);
                if (!early) push(Cpl{q.tag, 0});
            }
        });
    }
    void push(const Cpl& c)
    {
        while (!r->cpl.push(c))
            if (stop.load(std::memory_order_acquire)) return;
    }
    static void sleep_us(unsigned us)
    {
        const double end = cli::now_ns() + us * 1e3;
        while (cli::now_ns() < end) {}
    }
    void join() { stop.store(true, std::memory_order_release); th.join(); }
};

XRings* new_rings()
{
    void* p = aligned_alloc(4096, (sizeof(XRings) + 4095) / 4096 * 4096);
    if (!p) throw std::bad_alloc();
    return new (p) XRings();
}

// One test: nd drives, regions of MAXN pages, batches; sync: the host waits for the consumer of the batch that last
// used a region before reusing it; slow: a spin kernel before each consumer. Returns bad words.
unsigned long long run(const char* name, unsigned nd, unsigned regions, unsigned batches, bool strict, bool sync, bool slow,
                       bool early, unsigned max_delay_us)
{
    std::vector<XRings*> rings(nd);
    std::vector<std::unique_ptr<FakeDrive>> drv(nd);
    void* host = nullptr;
    const size_t bytes = size_t(regions) * MAXN * PAGE;
    check_cu(cuMemHostAlloc(&host, bytes, CU_MEMHOSTALLOC_DEVICEMAP), "extent");
    memset(host, 0, bytes);
    CUdeviceptr dbuf = 0;
    check_cu(cuMemHostGetDevicePointer(&dbuf, host, 0), "extent device pointer");
    std::vector<DriveBinding> b;
    for (unsigned d = 0; d < nd; d++) {
        rings[d] = new_rings();
        drv[d] = std::make_unique<FakeDrive>();
        drv[d]->r = rings[d], drv[d]->id = d, drv[d]->extent = static_cast<uint8_t*>(host);
        drv[d]->max_delay_us = max_delay_us, drv[d]->early = early;
        drv[d]->start();
        b.push_back(DriveBinding{rings[d], -1, 0, 0, PAGE, 131072, PAGE});
    }
    CuDevicePtrGuard dbad(8);  // device memory: atomics on mapped host memory are not guaranteed everywhere
    check_cu(cuMemsetD8(dbad.ptr, 0, 8), "bad counter");

    unsigned long long reads = 0;
    {
        ArbStreamClient cli(b);
        StreamGuard user(CU_STREAM_NON_BLOCKING);
        std::vector<EventGuard> used;
        for (unsigned r = 0; r < regions; r++) used.emplace_back(CU_EVENT_DISABLE_TIMING);
        std::vector<bool> has(regions, false);
        std::mt19937_64 rng(nd * 1000 + regions);
        std::vector<IoOp> ops(MAXN);
        for (unsigned bt = 0; bt < batches; bt++) {
            const unsigned reg = bt % regions;
            const uint32_t n = uint32_t(rng() % MAXN + 1);
            const uint64_t seed = bt + 1;
            if (sync && has[reg]) check_cu(cuEventSynchronize(used[reg].e), "region free");
            for (uint32_t i = 0; i < n; i++)
                ops[i] = IoOp::read((uint64_t(reg) * MAXN + i) * PAGE, file_page(seed, i) * PAGE, PAGE);
            cli.io_batch_async(ops.data(), n, user.s, strict);
            if (slow) spin<<<1, 1, 0, (cudaStream_t)user.s>>>(200000);  // ~0.15 ms at 1.4 GHz
            consume<<<120, 256, 0, (cudaStream_t)user.s>>>((uint64_t*)dbuf, uint64_t(reg) * MAXN, n, seed, nd, (unsigned long long*)dbad.ptr);
            check_cu(cudaGetLastError() == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED, "launch");
            check_cu(cuEventRecord(used[reg].e, user.s), "region event");
            has[reg] = true;
            reads += n;
        }
        cli.flush_heads(user.s);
        check_cu(cuStreamSynchronize(user.s), "final sync");
        if (cli.check_failures()) throw std::runtime_error("failed completions");
    }
    for (auto& d : drv) d->join();
    unsigned long long out = 0;
    check_cu(cuMemcpyDtoH(&out, dbad.ptr, 8), "bad count");
    for (XRings* r : rings) r->~XRings(), free(r);
    cuMemFreeHost(host);
    std::printf("  %s: %llu reads, %llu bad words\n", name, reads, out);
    return out;
}

int entry(int argc, char** argv)
{
    const unsigned scale = argc > 1 ? unsigned(atoi(argv[1])) : 1;  // --scale under the sanitizers: fewer batches
    CUdevice d; CUcontext c;
    check_cu(cuInit(0), "cuInit");
    check_cu(cuDeviceGet(&d, 0), "device");
    check_cu(cuDevicePrimaryCtxRetain(&c, d), "context");
    check_cu(cuCtxSetCurrent(c), "set context");
    int fails = 0;
    const auto expect = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; };
    const unsigned nb = 3000 / scale;
    expect(run("T1", 1, 4, nb, false, true, false, false, 20) == 0, "T1 one drive, application-synced regions, every word correct");
    expect(run("T2", 1, 2, nb / 3, true, false, true, false, 0) == 0, "T2 strict_prior_order keeps the next batch off a region still read");
    expect(run("T2-neg", 1, 2, nb / 3, false, false, true, false, 0) > 0, "T2-neg without strict the overwrite is seen (test sensitivity)");
    expect(run("T3", 4, 4, nb, false, true, false, false, 20) == 0, "T3 four striped drives, each read from its drive");
    expect(run("T4-neg", 1, 4, 20, false, true, false, true, 0) > 0, "T4-neg completion before data is seen (test sensitivity)");
    std::printf("%s (%d failed)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("test_stream_client", entry, argc, argv); }
