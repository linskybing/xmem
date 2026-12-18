// bench_multireader's co-scheduled FP16 GEMM (--co_gemm) and the mps_gemm mode.
#pragma once
#include "zerosm/multireader/context.cuh"

namespace xmem::arbiter::multireader {
namespace {  // internal linkage: one program (bench_multireader.cu) includes the parts

inline void check_cublas(cublasStatus_t st, const char* what)
{
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cublasStatus " + std::to_string(static_cast<int>(st)));
}

struct CublasGuard {
    cublasHandle_t h = nullptr;
    CublasGuard() { check_cublas(cublasCreate(&h), "cublasCreate"); }
    ~CublasGuard()
    {
        if (h) {
            const cublasStatus_t st = cublasDestroy(h);
            if (st != CUBLAS_STATUS_SUCCESS)
                std::fprintf(stderr, "xmem::arbiter: cublasDestroy failed: %d\n", static_cast<int>(st));
        }
    }
    CublasGuard(const CublasGuard&) = delete;
    CublasGuard& operator=(const CublasGuard&) = delete;
};

struct GemmState {
    int n;
    __half alpha;
    __half beta;
    RtDeviceMem<__half> a;
    RtDeviceMem<__half> b;
    RtDeviceMem<__half> c;
    StreamGuard stream;
    EventGuard ev[2];
    CublasGuard cublas;

    explicit GemmState(int gemm_n)
        : n(gemm_n), alpha(__float2half(1.0f)), beta(__float2half(0.0f)),
          a(static_cast<size_t>(gemm_n) * gemm_n),
          b(static_cast<size_t>(gemm_n) * gemm_n),
          c(static_cast<size_t>(gemm_n) * gemm_n),
          stream(CU_STREAM_NON_BLOCKING),
          ev{EventGuard(CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING),
             EventGuard(CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING)}
    {
        check_cublas(cublasSetStream(cublas.h, reinterpret_cast<cudaStream_t>(stream.s)), "cublasSetStream");
        check_cublas(cublasSetMathMode(cublas.h, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode");
        const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(__half);
        check_rt(cudaMemset(a.ptr, 0x3c, bytes), "memset gemm A");
        check_rt(cudaMemset(b.ptr, 0x3c, bytes), "memset gemm B");
        check_rt(cudaMemset(c.ptr, 0, bytes), "memset gemm C");
    }
    ~GemmState() { drain_stream_nothrow(stream.s); }
    GemmState(const GemmState&) = delete;
    GemmState& operator=(const GemmState&) = delete;

    void step(int iters)
    {
        for (int i = 0; i < iters; ++i) {
            check_cublas(cublasGemmEx(cublas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                      &alpha, a.ptr, CUDA_R_16F, n, b.ptr, CUDA_R_16F, n,
                                      &beta, c.ptr, CUDA_R_16F, n, CUBLAS_COMPUTE_16F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "cublasGemmEx");
        }
    }

    void record(int slot) { check_cu(cuEventRecord(ev[slot & 1].e, stream.s), "gemm event record"); }
    void wait(int slot) { check_cu(cuEventSynchronize(ev[slot & 1].e), "gemm event sync"); }
    void sync()
    {
        record(0);
        wait(0);
    }
};

double measure_solo_gemm(int n, uint64_t dur_ms)
{
    GemmState gs(n);
    gs.step(20);
    gs.sync();

    const int batch = 4;
    int total = 0;
    int slot = 0;
    const uint64_t t0 = mono_ns();
    gs.step(batch);
    gs.record(slot);
    while ((mono_ns() - t0) < dur_ms * 1000000ULL) {
        gs.step(batch);
        gs.record(slot + 1);
        gs.wait(slot);
        total += batch;
        ++slot;
    }
    gs.wait(slot);
    total += batch;
    const double wall_s = (mono_ns() - t0) / 1e9;
    return (2.0 * n * n * n * total / wall_s) / 1e12;
}

int run_mps_gemm(int n, uint64_t dur_ms, const std::string& out_path)
{
    check_rt(cudaFree(nullptr), "cudaFree(0)");
    const double tflops = measure_solo_gemm(n, dur_ms);
    FILE* raw = out_path.empty() ? stdout : fopen(out_path.c_str(), "w");
    if (!raw) throw std::runtime_error("open out_path failed");
    FileCloser fc{raw, !out_path.empty()};
    fprintf(fc.f, "{\"mode\":\"mps_gemm\",\"n\":%d,\"dur_ms\":%llu,\"tflops\":%.3f}\n",
            n, static_cast<unsigned long long>(dur_ms), tflops);
    return 0;
}

struct CoGemmRunner {
    CUcontext cu_ctx = nullptr;
    int n = 4096;
    std::atomic<bool> ready{false};
    std::atomic<bool> measure{false};
    std::atomic<bool> stop{false};
    std::atomic<bool> error{false};
    double tflops = 0.0;
    std::thread th;

    CoGemmRunner(CUcontext ctx, int gemm_n, bool enable) : cu_ctx(ctx), n(gemm_n)
    {
        if (!enable) return;
        th = std::thread([this]() {
            try {
                check_cu(cuCtxSetCurrent(cu_ctx), "co_gemm set ctx");
                GemmState gs(n);
                gs.step(16);
                gs.sync();
                ready.store(true, std::memory_order_release);

                bool was_meas = false;
                uint64_t m0 = 0;
                uint64_t iters = 0;
                const int batch = 4;
                int slot = 0;
                gs.step(batch);
                gs.record(slot);
                while (!stop.load(std::memory_order_acquire)) {
                    const bool m = measure.load(std::memory_order_acquire);
                    if (m && !was_meas) {
                        gs.wait(slot);
                        m0 = mono_ns();
                        was_meas = true;
                        iters = 0;
                        gs.step(batch);
                        gs.record(slot);
                    } else if (!m && was_meas) {
                        gs.wait(slot);
                        iters += batch;
                        const double wall_s = (mono_ns() - m0) / 1e9;
                        if (wall_s > 0.0) tflops = (2.0 * n * n * n * iters / wall_s) / 1e12;
                        was_meas = false;
                        gs.step(batch);
                        gs.record(slot);
                    } else {
                        gs.step(batch);
                        gs.record(slot + 1);
                        gs.wait(slot);
                        ++slot;
                        if (was_meas) iters += batch;
                    }
                }
                gs.wait(slot);
                if (was_meas) {
                    iters += batch;
                    const double wall_s = (mono_ns() - m0) / 1e9;
                    if (wall_s > 0.0) tflops = (2.0 * n * n * n * iters / wall_s) / 1e12;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xmem::arbiter: co_gemm failed: %s\n", e.what());
                error.store(true, std::memory_order_release);
                ready.store(true, std::memory_order_release);
            } catch (...) {
                std::fprintf(stderr, "xmem::arbiter: co_gemm failed: unknown exception\n");
                error.store(true, std::memory_order_release);
                ready.store(true, std::memory_order_release);
            }
        });
        while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
        if (error.load(std::memory_order_acquire)) {
            finish();
            throw std::runtime_error("co_gemm initialization failed");
        }
    }
    ~CoGemmRunner() { finish(); }
    void finish()
    {
        stop.store(true, std::memory_order_release);
        if (th.joinable()) th.join();
    }
    CoGemmRunner(const CoGemmRunner&) = delete;
    CoGemmRunner& operator=(const CoGemmRunner&) = delete;
};

}  // namespace
}  // namespace xmem::arbiter::multireader
