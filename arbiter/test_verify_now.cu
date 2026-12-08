// verify_now against a fake drive (a host thread acting as the server: it copies pattern.h data into the VRAM slot and
// posts the completion). Expected: data before completion -> late 0, bad 0; completion first and data 50 us later -> late
// > 0 (the kernel reads early enough to see a late write); data of the wrong LBA -> bad > 0. Exit 1 on any mismatch.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

#include "cli.h"
#include "cuda_raii.h"
#include "verify_now.cuh"
#include "xmem/main.h"
#include "xproc.h"

using namespace xmem::arbiter;

namespace {

constexpr uint32_t PAGE = 4096, WORDS = PAGE / 8;
constexpr uint64_t SLOTS = 256, LBAS = 1u << 20;
enum class Mode { ok, late, wrong };

NowCounts run(Mode m, unsigned n)
{
    void* rp = aligned_alloc(4096, (sizeof(XRings) + 4095) / 4096 * 4096);
    if (!rp) throw std::bad_alloc();
    XRings* r = new (rp) XRings();
    HostRegGuard reg(r, sizeof(XRings), CU_MEMHOSTREGISTER_DEVICEMAP);
    CUdeviceptr rd = 0;
    check_cu(cuMemHostGetDevicePointer(&rd, r, 0), "rings");
    PinnedHostGuard<uint64_t> lba(SLOTS, cudaHostAllocMapped), data(WORDS);
    PinnedHostGuard<int> stop(1, cudaHostAllocMapped);
    stop.ptr[0] = 0;
    CUdeviceptr lba_d = 0, stop_d = 0;
    check_cu(cuMemHostGetDevicePointer(&lba_d, lba.ptr, 0), "lba"), check_cu(cuMemHostGetDevicePointer(&stop_d, stop.ptr, 0), "stop");
    CuDevicePtrGuard ext(SLOTS * PAGE), cnt(sizeof(NowCounts));
    check_cu(cuMemsetD8(ext.ptr, 0, SLOTS * PAGE), "zero"), check_cu(cuMemsetD8(cnt.ptr, 0, sizeof(NowCounts)), "zero counts");
    StreamGuard ks(CU_STREAM_NON_BLOCKING), cs(CU_STREAM_NON_BLOCKING);
    using CR = Ring<Cpl, XRING>;
    verify_now<XRING><<<1, 256, 0, (cudaStream_t)ks.s>>>(
        (const volatile Cpl*)(rd + offsetof(XRings, cpl) + offsetof(CR, slot)), (volatile uint64_t*)(rd + offsetof(XRings, cpl) + offsetof(CR, head)),
        (const volatile uint64_t*)(rd + offsetof(XRings, cpl) + offsetof(CR, tail)), (uint64_t*)ext.ptr, (const volatile uint64_t*)lba_d, SLOTS,
        WORDS, PAGE, 0, (const volatile int*)stop_d, (NowCounts*)cnt.ptr);
    check_cu(cudaGetLastError() == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED, "launch");
    std::mt19937_64 rng(int(m) + 1);
    const double end = cli::now_ns() + 60e9;
    for (uint64_t t = 0; t < n; t++) {
        while (t - r->cpl.head.load(std::memory_order_acquire) >= SLOTS)
            if (cli::now_ns() > end) throw std::runtime_error("verify_now did not hand entries back");
        const uint64_t s = t % SLOTS, l = rng() % LBAS;
        lba.ptr[s] = l;
        for (uint32_t w = 0; w < WORDS; w++) data.ptr[w] = pattern_word((l + (m == Mode::wrong)) * PAGE + w * 8ull);
        const auto copy = [&] {
            check_cu(cuMemcpyHtoDAsync(ext.ptr + s * PAGE, data.ptr, PAGE, cs.s), "data"), check_cu(cuStreamSynchronize(cs.s), "data sync");
        };
        if (m != Mode::late) copy();
        r->cpl.push(Cpl{t, 0});
        if (m == Mode::late) {
            const double d = cli::now_ns() + 50e3;
            while (cli::now_ns() < d) {}
            copy();
        }
    }
    while (r->cpl.head.load(std::memory_order_acquire) < n)
        if (cli::now_ns() > end) throw std::runtime_error("verify_now did not finish");
    stop.ptr[0] = 1;
    check_cu(cuStreamSynchronize(ks.s), "kernel");
    NowCounts c{};
    check_cu(cuMemcpyDtoH(&c, cnt.ptr, sizeof c), "counts");
    r->~XRings();
    free(rp);
    return c;
}

int entry(int, char**)
{
    CUdevice d; CUcontext c;
    check_cu(cuInit(0), "init"), check_cu(cuDeviceGet(&d, 0), "device"), check_cu(cuDevicePrimaryCtxRetain(&c, d), "ctx"), check_cu(cuCtxSetCurrent(c), "set");
    int fails = 0;
    const auto show = [&](const char* name, const NowCounts& k, bool ok) {
        std::printf("%s %s: checked %llu late %llu bad %llu failed %llu\n", ok ? "PASS" : "FAIL", name, k.checked, k.late, k.bad, k.failed);
        fails += !ok;
    };
    const NowCounts a = run(Mode::ok, 20000), b = run(Mode::late, 2000), w = run(Mode::wrong, 2000);
    show("data before completion", a, a.checked == 20000 && !a.late && !a.bad);
    show("completion 50 us before data (must be seen late)", b, b.late > 0);
    show("data of the wrong LBA (must be seen bad)", w, w.bad > 0 && !w.late);
    std::printf("%s (%d failed)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("test_verify_now", entry, argc, argv); }
