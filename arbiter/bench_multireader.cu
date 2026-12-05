// Multi-reader zero-SM arbiter benchmark with payload checksum verification.
// Uses xmem::arbiter Wfq, Extents, TenantRings, serve(), and EmuP2PIssuer.
//   --mode mps_gemm --n 4096 --dur_ms 2500 --out FILE
//   --mode readers --method <zerosm|persistent_2sm|copilot_split|stream_submit|cpu_sync>
//       --readers K --batch B --depth D --delay_us U --dma_payload 0|1 --consumer none|kernel
//       --workload scale|qos --req_bytes BYTES --dur_ms M --out FILE
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli.h"
#include "cuda_raii.h"
#include "emu_issuer.h"
#include "extent.h"
#include "ring.h"
#include "xmem/main.h"
#include "xmem/options.h"
#include "zerosm_channel.h"

namespace {

using namespace xmem::arbiter;

constexpr unsigned RING_CAP = 8192;
using TRings = TenantRings<RING_CAP>;
using ReqRing = Ring<Req, RING_CAP>;
using CplRing = Ring<Cpl, RING_CAP>;
constexpr uint64_t EXTENT_BYTES = 16ULL << 20;  // 16 MiB floor per reader
constexpr uint64_t LBA_BYTES = 4096;
constexpr uint64_t LBA_SPAN_PER_READER = 1ULL << 20;  // 4 GiB LBA span per reader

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

struct FileCloser {
    FILE* f = nullptr;
    bool owned = false;
    FileCloser(FILE* fp, bool own) : f(fp), owned(own) {}
    ~FileCloser()
    {
        if (owned && f && fclose(f) != 0)
            std::fprintf(stderr, "xmem::arbiter: fclose(out_path) failed\n");
    }
    FileCloser(const FileCloser&) = delete;
    FileCloser& operator=(const FileCloser&) = delete;
};

inline uint64_t mono_ns()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// Consumer kernel verifying DMA'd checksum stamps for batch B slots and updating tags/LBAs in-place.
__global__ void consumer_verify_kernel(
    uint32_t tenant, uint64_t lba_base, uint64_t max_lbas, uint64_t tag_stride,
    volatile uint64_t* ext_words, Req* reqs, uint32_t batch, uint64_t* err_cnt, uint64_t* verified_cnt)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    Req r = reqs[b];
    const uint64_t exp = emu_magic(tenant, lba_base + r.lba, r.tag);
    const uint64_t got = ext_words[r.offset >> 3];
    if (got != exp) atomicAdd(reinterpret_cast<unsigned long long*>(err_cnt), 1ULL);
    ext_words[r.offset >> 3] = 0;
    atomicAdd(reinterpret_cast<unsigned long long*>(verified_cnt), 1ULL);
    r.tag += tag_stride;
    r.lba = (r.tag * (r.bytes / LBA_BYTES)) % max_lbas;
    reqs[b] = r;
}

// Non-persistent 1-block submission kernel baseline: writes B requests and sets req.tail.
__global__ void stream_submit_kernel(
    Req* d_reqs, uint32_t batch, Req* h_req_slots, volatile uint64_t* h_req_tail, uint64_t next_tail)
{
    if (batch == 0) return;
    const uint32_t b = threadIdx.x;
    if (b < batch) {
        const uint64_t pos = (next_tail - batch) + b;
        h_req_slots[pos & (RING_CAP - 1)] = d_reqs[b];
    }
    __syncthreads();
    if (b == 0) {
        __threadfence_system();
        *h_req_tail = next_tail;
        __threadfence_system();
    }
}

struct DevRingPtrs {
    Req* h_req_slot;
    volatile uint64_t* h_req_tail;
    const volatile Cpl* h_cpl_slot;
    const volatile uint64_t* h_cpl_tail;
    volatile uint64_t* h_cpl_head;
    volatile uint64_t* d_ext_words;
    volatile uint64_t* d_barrier;
    uint64_t lba_base;
    uint64_t max_lbas;
    uint32_t batch;
    uint32_t depth;
    uint32_t req_bytes;
    uint32_t verify;
};

// Persistent 2-SM multi-reader worker: covers persistent_2sm (copilot_mode=0) and copilot_split (copilot_mode=1).
// Warps 0..15 across 2 blocks serve readers round-robin with pipelined slots (B requests per wave).
__global__ void persistent_2sm_multireader_kernel(
    DevRingPtrs* readers, uint32_t num_readers, int copilot_mode,
    volatile uint32_t* stop_flag, uint64_t max_cycles,
    volatile uint64_t* per_reader_done, uint64_t* err_cnt, uint64_t* verified_cnt)
{
    if (num_readers == 0) return;
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t num_warps = (gridDim.x * blockDim.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t t0 = clock64();

    uint64_t sent[16] = {};
    uint64_t done[16] = {};
    const uint32_t slots_cap = 16;
    while (true) {
        const uint32_t st = *stop_flag;
        if (st != 0 || (clock64() - t0) > max_cycles) break;

        for (uint32_t r = warp_id; r < num_readers; r += num_warps) {
            DevRingPtrs& rp = readers[r];
            const uint32_t b_cnt = rp.batch;
            const uint32_t d_cnt = rp.depth < slots_cap ? rp.depth : slots_cap;

            while ((sent[r / num_warps] - done[r / num_warps]) < static_cast<uint64_t>(d_cnt) * b_cnt) {
                const uint64_t cur = sent[r / num_warps];
                const uint64_t wave = cur / b_cnt;
                const uint32_t slot = static_cast<uint32_t>(wave % d_cnt);
                for (uint32_t i = lane; i < b_cnt; i += 32) {
                    const uint64_t tag = cur + i;
                    const uint64_t lba = (tag * (rp.req_bytes / LBA_BYTES)) % rp.max_lbas;
                    const uint64_t off = (static_cast<uint64_t>(slot) * b_cnt + i) * rp.req_bytes;
                    const uint64_t pos = (cur + i) & (RING_CAP - 1);
                    rp.h_req_slot[pos] = Req{tag, lba, off, r, rp.req_bytes, 0x02};
                }
                __syncwarp();
                if (lane == 0) {
                    __threadfence_system();
                    *rp.h_req_tail = cur + b_cnt;
                    __threadfence_system();
                }
                sent[r / num_warps] = cur + b_cnt;
                if (d_cnt == 1) break;
            }

            const uint64_t cur_done = done[r / num_warps];
            const uint64_t target = cur_done + b_cnt;
            if (cur_done < sent[r / num_warps]) {
                uint64_t c_tail = 0;
                if (lane == 0) c_tail = copilot_mode ? *rp.d_barrier : *rp.h_cpl_tail;
                c_tail = __shfl_sync(0xffffffffu, c_tail, 0);
                if (c_tail >= target) {
                    const uint64_t wave = cur_done / b_cnt;
                    const uint32_t slot = static_cast<uint32_t>(wave % d_cnt);
                    if (rp.verify) {
                        for (uint32_t i = lane; i < b_cnt; i += 32) {
                            const uint64_t tag = cur_done + i;
                            const uint64_t lba = (tag * (rp.req_bytes / LBA_BYTES)) % rp.max_lbas;
                            const uint64_t off = (static_cast<uint64_t>(slot) * b_cnt + i) * rp.req_bytes;
                            const uint64_t exp = emu_magic(r, rp.lba_base + lba, tag);
                            if (rp.d_ext_words[off >> 3] != exp)
                                atomicAdd(reinterpret_cast<unsigned long long*>(err_cnt), 1ULL);
                            rp.d_ext_words[off >> 3] = 0;
                            atomicAdd(reinterpret_cast<unsigned long long*>(verified_cnt), 1ULL);
                        }
                    }
                    __syncwarp();
                    if (lane == 0) {
                        *rp.h_cpl_head = target;
                        per_reader_done[r] = target;
                        __threadfence_system();
                    }
                    done[r / num_warps] = target;
                }
            }
        }
        if (lane == 0) __nanosleep(200);
    }
}

// Host-pinned, device-mapped ring region with RAII lifetime (no persistent /dev/shm files).
struct MappedRings {
    PinnedHostGuard<uint8_t> buf;
    TRings* ptr = nullptr;
    CUdeviceptr dptr = 0;

    explicit MappedRings(bool map_dev) : buf(sizeof(TRings), cudaHostAllocMapped)
    {
        if (reinterpret_cast<uintptr_t>(buf.ptr) % alignof(TRings) != 0)
            throw std::runtime_error("PinnedHostGuard misaligned for TenantRings");
        ptr = new (buf.ptr) TRings();
        if (map_dev) check_cu(cuMemHostGetDevicePointer(&dptr, ptr, 0), "cuMemHostGetDevicePointer rings");
    }
    ~MappedRings()
    {
        if (ptr) {
            ptr->~TRings();
            ptr = nullptr;
        }
    }
    MappedRings(const MappedRings&) = delete;
    MappedRings& operator=(const MappedRings&) = delete;
};

struct VramExtent {
    CuDevicePtrGuard dev;
    explicit VramExtent(size_t bytes) : dev(bytes)
    {
        check_cu(cuMemsetD8(dev.ptr, 0, bytes), "cuMemsetD8 extent");
    }
};

int run_mps_gemm(int n, uint64_t dur_ms, const std::string& out_path)
{
    check_rt(cudaFree(nullptr), "cudaFree(0)");
    StreamGuard stream(CU_STREAM_NON_BLOCKING);
    cudaStream_t rt_s = reinterpret_cast<cudaStream_t>(stream.s);
    CublasGuard cublas;
    check_cublas(cublasSetStream(cublas.h, rt_s), "cublasSetStream");
    check_cublas(cublasSetMathMode(cublas.h, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode");

    const size_t elems = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t bytes = elems * sizeof(__half);
    RtDeviceMem<__half> A(elems), B(elems), C(elems);
    check_rt(cudaMemset(A.ptr, 0x3c, bytes), "memset A");
    check_rt(cudaMemset(B.ptr, 0x3c, bytes), "memset B");
    check_rt(cudaMemset(C.ptr, 0, bytes), "memset C");

    const __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
    auto step = [&](int iters) {
        for (int i = 0; i < iters; ++i) {
            check_cublas(cublasGemmEx(cublas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                      &alpha, A.ptr, CUDA_R_16F, n, B.ptr, CUDA_R_16F, n,
                                      &beta, C.ptr, CUDA_R_16F, n, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "cublasGemmEx");
        }
    };
    step(20);
    drain_stream_nonblocking(stream.s);

    const int batch = 8;
    int total = 0;
    const uint64_t t0 = mono_ns();
    while ((mono_ns() - t0) < dur_ms * 1000000ULL) {
        step(batch);
        drain_stream_nonblocking(stream.s);
        total += batch;
    }
    const double wall_s = (mono_ns() - t0) / 1e9;
    const double tflops = (2.0 * n * n * n * total / wall_s) / 1e12;

    FILE* raw = out_path.empty() ? stdout : fopen(out_path.c_str(), "w");
    if (!raw) throw std::runtime_error("open out_path failed");
    FileCloser fc{raw, !out_path.empty()};
    fprintf(fc.f, "{\"mode\":\"mps_gemm\",\"n\":%d,\"dur_ms\":%llu,\"iters\":%d,\"tflops\":%.3f}\n",
            n, static_cast<unsigned long long>(dur_ms), total, tflops);
    return 0;
}

struct Options {
    std::string mode = "readers";
    std::string method = "zerosm";
    std::string workload = "scale";
    std::string consumer = "none";
    std::string out_path;
    int gemm_n = 4096;
    uint32_t readers = 4;
    uint32_t batch = 4;
    uint32_t depth = 4;
    uint32_t req_bytes = 4096;
    uint64_t delay_us = 0;
    uint64_t dur_ms = 2500;
    uint32_t warm_ms = 300;
    bool dma_payload = false;
    unsigned arb_cpu = 0;
};

struct BenchCtx {
    const Options& opt;
    CUcontext cu_ctx = nullptr;
    uint32_t K = 0;
    bool is_qos = false;
    bool verify_k = false;
    std::vector<TRings*> ring_ptrs;
    std::vector<CUdeviceptr> ring_dptrs;
    std::vector<CUdeviceptr> ext_bases;
    std::vector<uint32_t> r_bytes;
    std::vector<uint32_t> r_batch;
    std::vector<uint32_t> r_depth;
    uint64_t* d_err = nullptr;
    uint64_t* d_ver = nullptr;
    std::atomic<bool>* arb_error = nullptr;
    std::vector<uint64_t> comp_waves;
    std::vector<uint64_t> comp_reqs;
    std::vector<std::vector<double>> lats_us;
};

template <class Fn>
double run_deadline(uint32_t warm_ms, uint64_t duration_ms, Fn&& fn)
{
    const uint64_t t0 = mono_ns();
    const uint64_t warm_end = t0 + static_cast<uint64_t>(warm_ms) * 1000000ULL;
    const uint64_t end_ns = warm_end + duration_ms * 1000000ULL;
    fn(t0, warm_end, end_ns);
    return (mono_ns() - warm_end) / 1e9;
}

inline dim3 grid_threads(uint32_t n) { return dim3(std::max<uint32_t>(32U, ((n + 31U) / 32U) * 32U)); }

std::vector<Req> build_init_reqs(uint32_t r, uint32_t s, uint32_t batch, uint32_t bytes)
{
    const uint64_t pages_per_req = bytes / LBA_BYTES;
    std::vector<Req> batch_reqs(batch);
    for (uint32_t b = 0; b < batch; ++b) {
        const uint64_t tag = static_cast<uint64_t>(s) * batch + b;
        const uint64_t lba = (tag * pages_per_req) % LBA_SPAN_PER_READER;
        const uint64_t off = (static_cast<uint64_t>(s) * batch + b) * bytes;
        batch_reqs[b] = Req{tag, lba, off, r, bytes, 0x02};
    }
    return batch_reqs;
}

double run_zerosm(BenchCtx& b)
{
    std::vector<std::unique_ptr<ZeroSmChannel<RING_CAP>>> chans;
    for (uint32_t r = 0; r < b.K; ++r) {
        chans.push_back(std::make_unique<ZeroSmChannel<RING_CAP>>(b.ring_ptrs[r], b.r_batch[r], b.r_depth[r], false, !b.verify_k));
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            const auto init_batch = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r]);
            chans.back()->stage_host_reqs(s, init_batch.data());
        }
        chans.back()->sync_all();
    }

    struct SlotState { bool active = false; bool warm = false; uint64_t t_start = 0; };
    std::vector<std::vector<SlotState>> slots(b.K);
    std::vector<uint32_t> next_slot(b.K, 0);
    for (uint32_t r = 0; r < b.K; ++r) slots[r].resize(b.r_depth[r]);

    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            for (uint32_t r = 0; r < b.K; ++r) {
                auto& ch = *chans[r];
                for (uint32_t d = 0; d < b.r_depth[r]; ++d) {
                    const uint32_t s = next_slot[r];
                    SlotState& st = slots[r][s];
                    if (st.active && !ch.slot_available(s)) break;
                    const uint64_t now = mono_ns();
                    if (st.active) {
                        if (st.warm && now >= warm_end) {
                            b.comp_waves[r]++;
                            b.comp_reqs[r] += b.r_batch[r];
                            if (r == 0 || b.is_qos) b.lats_us[r].push_back((now - st.t_start) / 1e3);
                        }
                        st.active = false;
                    }
                    if (now >= end_ns) break;
                    ch.enqueue_io_wave(s);
                    if (b.verify_k) {
                        ch.begin_compute(s);
                        const uint64_t lba_base = r * LBA_SPAN_PER_READER;
                        const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                        Req* sptr = reinterpret_cast<Req*>(ch.slot_dev_ptr(s));
                        consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(ch.comp_stream())>>>(
                            r, lba_base, LBA_SPAN_PER_READER, stride,
                            reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]), sptr, b.r_batch[r], b.d_err, b.d_ver);
                        check_rt(cudaGetLastError(), "consumer_verify_kernel launch");
                        ch.end_compute(s);
                    }
                    st.active = true;
                    st.warm = (now >= warm_end);
                    st.t_start = now;
                    next_slot[r] = (s + 1) % b.r_depth[r];
                }
            }
        }
        for (uint32_t r = 0; r < b.K; ++r) {
            chans[r]->sync_all();
            for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
                if (slots[r][s].active && slots[r][s].warm) {
                    b.comp_waves[r]++;
                    b.comp_reqs[r] += b.r_batch[r];
                }
            }
        }
    });
}

double run_stream_submit(BenchCtx& b)
{
    std::vector<StreamGuard> ios, comps;
    std::vector<std::vector<EventGuard>> io_ev(b.K), slot_ev(b.K);
    std::vector<CuDevicePtrGuard> d_reqs(b.K);
    std::vector<uint64_t> sub(b.K, 0);
    for (uint32_t r = 0; r < b.K; ++r) {
        ios.emplace_back(CU_STREAM_NON_BLOCKING);
        comps.emplace_back(CU_STREAM_NON_BLOCKING);
        d_reqs[r] = CuDevicePtrGuard(static_cast<size_t>(b.r_depth[r]) * b.r_batch[r] * sizeof(Req));
        PinnedHostGuard<Req> h_stage(b.r_batch[r]);
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            io_ev[r].emplace_back(CU_EVENT_DISABLE_TIMING);
            slot_ev[r].emplace_back(CU_EVENT_DISABLE_TIMING);
            const auto init_batch = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r]);
            std::memcpy(h_stage.ptr, init_batch.data(), b.r_batch[r] * sizeof(Req));
            check_cu(cuMemcpyHtoDAsync(d_reqs[r].ptr + static_cast<size_t>(s) * b.r_batch[r] * sizeof(Req),
                                       h_stage.ptr, b.r_batch[r] * sizeof(Req), ios[r].s),
                     "init copy");
            drain_stream_nonblocking(ios[r].s);
            check_cu(cuEventRecord(slot_ev[r][s].e, comps[r].s), "init ev");
        }
    }
    struct SlotState { bool active = false; bool warm = false; uint64_t t_start = 0; };
    std::vector<std::vector<SlotState>> slots(b.K);
    std::vector<uint32_t> next_slot(b.K, 0);
    for (uint32_t r = 0; r < b.K; ++r) slots[r].resize(b.r_depth[r]);
    struct StreamUnblocker {
        BenchCtx& b;
        std::vector<StreamGuard>& ios;
        std::vector<StreamGuard>& comps;
        ~StreamUnblocker()
        {
            for (uint32_t r = 0; r < b.K; ++r) {
                if (!drain_stream_nothrow(ios[r].s)) {
                    b.ring_ptrs[r]->cpl.tail.store(UINT64_MAX, std::memory_order_release);
                    drain_stream_nothrow(ios[r].s, 1000);
                }
                drain_stream_nothrow(comps[r].s);
            }
        }
    } stream_unblocker{b, ios, comps};

    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            for (uint32_t r = 0; r < b.K; ++r) {
                for (uint32_t d = 0; d < b.r_depth[r]; ++d) {
                    const uint32_t s = next_slot[r];
                    SlotState& st = slots[r][s];
                    if (st.active) {
                        const CUresult qr = cuEventQuery(slot_ev[r][s].e);
                        if (qr == CUDA_ERROR_NOT_READY) break;
                        check_cu(qr, "stream_submit slot_ev query");
                    }
                    const uint64_t now = mono_ns();
                    if (st.active) {
                        if (st.warm && now >= warm_end) {
                            b.comp_waves[r]++;
                            b.comp_reqs[r] += b.r_batch[r];
                            if (r == 0 || b.is_qos) b.lats_us[r].push_back((now - st.t_start) / 1e3);
                        }
                        st.active = false;
                    }
                    if (now >= end_ns) break;
                    const uint64_t next = sub[r] + b.r_batch[r];
                    Req* sptr = reinterpret_cast<Req*>(d_reqs[r].ptr + static_cast<size_t>(s) * b.r_batch[r] * sizeof(Req));
                    Req* hr_slot = reinterpret_cast<Req*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, slot));
                    auto* hr_tail = reinterpret_cast<volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, tail));
                    stream_submit_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(ios[r].s)>>>(
                        sptr, b.r_batch[r], hr_slot, hr_tail, next);
                    check_rt(cudaGetLastError(), "stream_submit_kernel launch");
                    const CUdeviceptr d_ct = b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, tail);
                    const CUdeviceptr d_ch = b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, head);
                    check_cu(cuStreamWaitValue64(ios[r].s, d_ct, next, CU_STREAM_WAIT_VALUE_GEQ), "wait cpl");
                    check_cu(cuStreamWriteValue64(ios[r].s, d_ch, next, CU_STREAM_WRITE_VALUE_DEFAULT), "write head");
                    check_cu(cuEventRecord(io_ev[r][s].e, ios[r].s), "io_ev");
                    if (b.verify_k) {
                        check_cu(cuStreamWaitEvent(comps[r].s, io_ev[r][s].e, 0), "wait io_ev");
                        const uint64_t lba_base = r * LBA_SPAN_PER_READER;
                        const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                        consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(comps[r].s)>>>(
                            r, lba_base, LBA_SPAN_PER_READER, stride,
                            reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]), sptr, b.r_batch[r], b.d_err, b.d_ver);
                        check_rt(cudaGetLastError(), "consumer_verify_kernel launch");
                        check_cu(cuEventRecord(slot_ev[r][s].e, comps[r].s), "slot_ev");
                    } else {
                        check_cu(cuEventRecord(slot_ev[r][s].e, ios[r].s), "slot_ev_io");
                    }
                    sub[r] = next;
                    st.active = true;
                    st.warm = (now >= warm_end);
                    st.t_start = now;
                    next_slot[r] = (s + 1) % b.r_depth[r];
                }
            }
        }
        for (uint32_t r = 0; r < b.K; ++r) {
            drain_stream_nonblocking(ios[r].s);
            drain_stream_nonblocking(comps[r].s);
            for (uint32_t s = 0; s < b.r_depth[r]; ++s)
                if (slots[r][s].active && slots[r][s].warm) { b.comp_waves[r]++; b.comp_reqs[r] += b.r_batch[r]; }
        }
    });
}

// GPU-driven CPU-synchronous baseline: copies each batch's GPU-resident Reqs D2H + syncs, pushes on CPU,
// synchronously drains completions, and launches downstream consumer_verify_kernel + sync.
double run_cpu_sync(BenchCtx& b)
{
    std::vector<StreamGuard> comps;
    std::vector<uint64_t> sent(b.K, 0), got(b.K, 0), verified_got(b.K, 0);
    std::vector<CuDevicePtrGuard> d_reqs(b.K);
    std::vector<PinnedHostGuard<Req>> h_stages(b.K);
    std::vector<std::vector<uint64_t>> t_wave(b.K);
    for (uint32_t r = 0; r < b.K; ++r) {
        comps.emplace_back(CU_STREAM_NON_BLOCKING);
        t_wave[r].assign(b.r_depth[r], 0);
        const size_t n_reqs = static_cast<size_t>(b.r_depth[r]) * b.r_batch[r];
        d_reqs[r] = CuDevicePtrGuard(n_reqs * sizeof(Req));
        h_stages[r] = PinnedHostGuard<Req>(b.r_batch[r]);
        PinnedHostGuard<Req> h_init(n_reqs);
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            const auto init_batch = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r]);
            std::memcpy(h_init.ptr + static_cast<size_t>(s) * b.r_batch[r], init_batch.data(), b.r_batch[r] * sizeof(Req));
        }
        check_cu(cuMemcpyHtoDAsync(d_reqs[r].ptr, h_init.ptr, n_reqs * sizeof(Req), comps[r].s), "init cpu reqs");
        drain_stream_nonblocking(comps[r].s);
    }
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            for (uint32_t r = 0; r < b.K; ++r) {
                const uint32_t cap = b.r_depth[r] * b.r_batch[r];
                while (sent[r] - verified_got[r] < cap) {
                    const uint32_t slot = static_cast<uint32_t>((sent[r] / b.r_batch[r]) % b.r_depth[r]);
                    if (sent[r] % b.r_batch[r] == 0) t_wave[r][slot] = mono_ns();
                    const CUdeviceptr sdev = d_reqs[r].ptr + static_cast<size_t>(slot) * b.r_batch[r] * sizeof(Req);
                    check_cu(cuMemcpyDtoHAsync(h_stages[r].ptr, sdev, b.r_batch[r] * sizeof(Req), comps[r].s),
                             "cpu_sync req d2h");
                    drain_stream_nonblocking(comps[r].s);
                    bool ok = true;
                    for (uint32_t i = 0; i < b.r_batch[r]; ++i) {
                        if (!b.ring_ptrs[r]->req.push(h_stages[r].ptr[i])) { ok = false; break; }
                    }
                    if (!ok) break;
                    sent[r] += b.r_batch[r];
                }
                Cpl c;
                while (b.ring_ptrs[r]->cpl.pop(c)) {
                    ++got[r];
                    if (got[r] % b.r_batch[r] == 0) {
                        const uint32_t slot = static_cast<uint32_t>(((got[r] / b.r_batch[r]) - 1) % b.r_depth[r]);
                        const uint64_t now = mono_ns();
                        if (b.verify_k) {
                            const uint64_t lba_base = r * LBA_SPAN_PER_READER;
                            const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                            Req* sptr = reinterpret_cast<Req*>(d_reqs[r].ptr + static_cast<size_t>(slot) * b.r_batch[r] * sizeof(Req));
                            consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(comps[r].s)>>>(
                                r, lba_base, LBA_SPAN_PER_READER, stride,
                                reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]), sptr, b.r_batch[r], b.d_err, b.d_ver);
                            check_rt(cudaGetLastError(), "cpu_sync consumer launch");
                            drain_stream_nonblocking(comps[r].s);
                        }
                        verified_got[r] = got[r];
                        if (now >= warm_end) {
                            b.comp_waves[r]++;
                            b.comp_reqs[r] += b.r_batch[r];
                            if (r == 0 || b.is_qos) b.lats_us[r].push_back((mono_ns() - t_wave[r][slot]) / 1e3);
                        }
                    }
                }
            }
        }
        for (uint32_t r = 0; r < b.K; ++r) drain_stream_nonblocking(comps[r].s);
    });
}

double run_persistent_2sm(BenchCtx& b)
{
    const bool is_copilot = (b.opt.method == "copilot_split");
    StreamGuard persist_stream(CU_STREAM_NON_BLOCKING);
    PinnedHostGuard<DevRingPtrs> h_rp(b.K);
    RtDeviceMem<uint64_t> d_barriers(b.K);
    check_rt(cudaMemset(d_barriers.ptr, 0, b.K * sizeof(uint64_t)), "memset d_barriers");
    PinnedHostGuard<uint64_t> h_barriers_stage(b.K);
    PinnedHostGuard<uint32_t> h_stop_flag(16, cudaHostAllocMapped);
    PinnedHostGuard<uint64_t> h_done_arr(b.K, cudaHostAllocMapped);
    __atomic_store_n(h_stop_flag.ptr, 0U, __ATOMIC_RELEASE);
    memset(h_done_arr.ptr, 0, b.K * sizeof(uint64_t));

    RtDeviceMem<DevRingPtrs> d_rp(b.K);
    for (uint32_t r = 0; r < b.K; ++r) {
        h_rp.ptr[r].h_req_slot = reinterpret_cast<Req*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, slot));
        h_rp.ptr[r].h_req_tail = reinterpret_cast<volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, req) + offsetof(ReqRing, tail));
        h_rp.ptr[r].h_cpl_slot = reinterpret_cast<const volatile Cpl*>(b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, slot));
        h_rp.ptr[r].h_cpl_tail = reinterpret_cast<const volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, tail));
        h_rp.ptr[r].h_cpl_head = reinterpret_cast<volatile uint64_t*>(b.ring_dptrs[r] + offsetof(TRings, cpl) + offsetof(CplRing, head));
        h_rp.ptr[r].d_ext_words = reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]);
        h_rp.ptr[r].d_barrier = d_barriers.ptr + r;
        h_rp.ptr[r].lba_base = r * LBA_SPAN_PER_READER;
        h_rp.ptr[r].max_lbas = LBA_SPAN_PER_READER;
        h_rp.ptr[r].batch = b.r_batch[r];
        h_rp.ptr[r].depth = b.r_depth[r];
        h_rp.ptr[r].req_bytes = b.r_bytes[r];
        h_rp.ptr[r].verify = b.verify_k ? 1U : 0U;
    }
    check_cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_rp.ptr), h_rp.ptr, b.K * sizeof(DevRingPtrs), persist_stream.s), "copy d_rp");

    CUdeviceptr d_stop_dev = 0, d_done_dev = 0;
    check_cu(cuMemHostGetDevicePointer(&d_stop_dev, h_stop_flag.ptr, 0), "devptr stop");
    check_cu(cuMemHostGetDevicePointer(&d_done_dev, h_done_arr.ptr, 0), "devptr done");

    std::atomic<bool> stop_cop{false};
    std::thread cop_thread;
    StreamGuard cop_stream(CU_STREAM_NON_BLOCKING);
    if (is_copilot) {
        cop_thread = std::thread([&]() {
            try {
                check_cu(cuCtxSetCurrent(b.cu_ctx), "cop set ctx");
                std::vector<uint64_t> last_seen(b.K, 0);
                while (!stop_cop.load(std::memory_order_acquire)) {
                    bool any = false;
                    for (uint32_t r = 0; r < b.K; ++r) {
                        const uint64_t ct = b.ring_ptrs[r]->cpl.tail.load(std::memory_order_acquire);
                        if (ct != last_seen[r]) {
                            last_seen[r] = ct;
                            any = true;
                        }
                        h_barriers_stage.ptr[r] = last_seen[r];
                    }
                    if (any) {
                        check_cu(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_barriers.ptr), h_barriers_stage.ptr,
                                                   b.K * sizeof(uint64_t), cop_stream.s),
                                 "cop htod barrier");
                        drain_stream_nonblocking(cop_stream.s);
                    } else {
                        std::this_thread::yield();
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xmem::arbiter: cop_thread error: %s\n", e.what());
                b.arb_error->store(true, std::memory_order_release);
            }
        });
    }
    struct PersistJoiner {
        uint32_t* stop_flag;
        CUstream ps;
        std::atomic<bool>& stop_cop;
        std::thread& ct;
        PersistJoiner(uint32_t* sf, CUstream s, std::atomic<bool>& sc, std::thread& th)
            : stop_flag(sf), ps(s), stop_cop(sc), ct(th) {}
        ~PersistJoiner()
        {
            if (stop_flag) __atomic_store_n(stop_flag, 1U, __ATOMIC_RELEASE);
            drain_stream_nothrow(ps);
            stop_cop.store(true, std::memory_order_release);
            if (ct.joinable()) ct.join();
        }
        PersistJoiner(const PersistJoiner&) = delete;
        PersistJoiner& operator=(const PersistJoiner&) = delete;
    } persist_joiner(h_stop_flag.ptr, persist_stream.s, stop_cop, cop_thread);

    const uint64_t max_cycles = (b.opt.dur_ms + b.opt.warm_ms + 30000ULL) * 3000000ULL;
    persistent_2sm_multireader_kernel<<<dim3(2), dim3(256), 0, reinterpret_cast<cudaStream_t>(persist_stream.s)>>>(
        d_rp.ptr, b.K, is_copilot ? 1 : 0, reinterpret_cast<volatile uint32_t*>(d_stop_dev),
        max_cycles, reinterpret_cast<volatile uint64_t*>(d_done_dev), b.d_err, b.d_ver);
    check_rt(cudaGetLastError(), "persistent_2sm_multireader_kernel launch");

    std::vector<uint64_t> warm_base(b.K, 0), prev_done(b.K, 0);
    std::vector<uint64_t> wave_t(b.K, 0);
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        bool captured_warm = false;
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter/copilot failed");
            const uint64_t now = mono_ns();
            if (!captured_warm && now >= warm_end) {
                for (uint32_t r = 0; r < b.K; ++r) {
                    warm_base[r] = __atomic_load_n(h_done_arr.ptr + r, __ATOMIC_ACQUIRE);
                    prev_done[r] = warm_base[r];
                    wave_t[r] = now;
                }
                captured_warm = true;
            }
            if (captured_warm && b.is_qos) {
                const uint64_t d0 = __atomic_load_n(h_done_arr.ptr, __ATOMIC_ACQUIRE);
                if (d0 > prev_done[0]) {
                    b.lats_us[0].push_back((now - wave_t[0]) / static_cast<double>(d0 - prev_done[0]) / 1e3);
                    prev_done[0] = d0;
                    wave_t[0] = now;
                }
            }
            std::this_thread::yield();
        }
        for (uint32_t r = 0; r < b.K; ++r) {
            const uint64_t tot = __atomic_load_n(h_done_arr.ptr + r, __ATOMIC_ACQUIRE);
            b.comp_reqs[r] = (tot >= warm_base[r]) ? (tot - warm_base[r]) : 0;
            b.comp_waves[r] = b.comp_reqs[r] / b.r_batch[r];
        }
    });
}

int run_readers(const Options& opt)
{
    if (opt.readers == 0 || opt.readers > 16 || opt.depth == 0 || opt.depth > 16 || opt.batch == 0 || opt.batch > 128)
        throw std::invalid_argument("readers in 1..16, depth in 1..16, batch in 1..128");
    const uint64_t amort = std::max<uint64_t>(opt.batch, RING_CAP / 8);
    if (RING_CAP % opt.batch != 0 || static_cast<uint64_t>(opt.depth) * opt.batch + amort >= RING_CAP)
        throw std::invalid_argument("batch must divide RING_CAP and depth*batch + amort < RING_CAP");
    if (opt.method != "zerosm" && opt.method != "stream_submit" && opt.method != "cpu_sync" &&
        opt.method != "persistent_2sm" && opt.method != "copilot_split")
        throw std::invalid_argument("unknown method: " + opt.method);
    if (opt.workload != "scale" && opt.workload != "qos")
        throw std::invalid_argument("unknown workload: " + opt.workload);
    if (opt.consumer != "none" && opt.consumer != "kernel")
        throw std::invalid_argument("unknown consumer: " + opt.consumer);

    const uint32_t K = opt.readers;
    const std::string max_conn = xmem::env_str("CUDA_DEVICE_MAX_CONNECTIONS");
    if ((opt.method == "stream_submit" || K >= 4) && 2U * K > 8U && max_conn.empty()) {
        std::fprintf(stderr, "xmem::arbiter: tip: set CUDA_DEVICE_MAX_CONNECTIONS=32 when running %u concurrent reader streams to avoid Hyper-Q channel aliasing\n",
                     K);
    }

    check_rt(cudaFree(nullptr), "cudaFree(0)");
    CUcontext ctx = nullptr;
    check_cu(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");

    const bool is_qos = (opt.workload == "qos");
    const bool verify_k = (opt.consumer == "kernel");
    const bool gpu_uses_rings = (opt.method != "cpu_sync");

    const uint32_t max_req = is_qos ? std::max<uint32_t>(opt.req_bytes, 131072U) : opt.req_bytes;
    const uint64_t min_bytes = static_cast<uint64_t>(opt.depth) * opt.batch * max_req;
    const uint64_t ext_bytes = std::max<uint64_t>(EXTENT_BYTES, ((min_bytes + GPU_PAGE - 1) / GPU_PAGE) * GPU_PAGE);

    std::vector<std::unique_ptr<MappedRings>> mrings;
    std::vector<TRings*> ring_ptrs(K, nullptr);
    std::vector<CUdeviceptr> ring_dptrs(K, 0);
    std::vector<std::unique_ptr<VramExtent>> vrams;
    std::vector<CUdeviceptr> ext_bases(K, 0);

    Extents ex(LBA_BYTES, 131072);
    for (uint32_t r = 0; r < K; ++r) {
        mrings.push_back(std::make_unique<MappedRings>(gpu_uses_rings));
        ring_ptrs[r] = mrings.back()->ptr;
        ring_dptrs[r] = mrings.back()->dptr;
        vrams.push_back(std::make_unique<VramExtent>(ext_bytes));
        ext_bases[r] = vrams.back()->dev.ptr;
        std::vector<uint64_t> bus(ext_bytes / GPU_PAGE);
        for (size_t pg = 0; pg < bus.size(); ++pg) bus[pg] = ext_bases[r] + pg * GPU_PAGE;
        ex.add(Extent{r, ext_bytes, std::move(bus)});
        ex.drive(r, DriveExtent{r * LBA_SPAN_PER_READER, LBA_SPAN_PER_READER});
    }

    Config wcfg;
    wcfg.device_rate = 32.0;
    const double base_ns = static_cast<double>(opt.delay_us) * 1000.0;
    const double slope = (opt.delay_us > 0) ? 0.15 : 0.0;
    const double c0 = std::max(100.0, base_ns);
    const double sl = std::max(0.01, slope);
    wcfg.classes = {{0x02, 131072, c0, sl}};

    EmuP2PIssuer::Config icfg;
    icfg.channels = 32;
    icfg.max_inflight = std::max<unsigned>(4096U, K * opt.depth * opt.batch);
    icfg.base_ns = base_ns;
    icfg.ns_per_byte = slope;
    icfg.dma_stamp = verify_k || opt.dma_payload;
    icfg.dma_payload = opt.dma_payload;
    icfg.ctx = ctx;
    EmuP2PIssuer issuer(icfg, ext_bases);
    wcfg.depth = (is_qos || opt.delay_us > 0) ? icfg.channels : std::max<unsigned>(2048U, K * opt.depth * opt.batch);
    std::vector<double> weights(K, 1.0);
    Wfq wfq(wcfg, weights);

    std::vector<uint32_t> r_bytes(K, opt.req_bytes);
    std::vector<uint32_t> r_batch(K, opt.batch);
    std::vector<uint32_t> r_depth(K, opt.depth);
    if (is_qos) {
        r_bytes[0] = 4096;
        r_batch[0] = 1;
        r_depth[0] = 1;
        for (uint32_t r = 1; r < K; ++r) {
            r_bytes[r] = 131072;
            r_batch[r] = opt.batch;
            r_depth[r] = opt.depth;
        }
    }

    RtDeviceMem<uint64_t> d_err(8), d_ver(8);
    check_rt(cudaMemset(d_err.ptr, 0, 64), "memset d_err");
    check_rt(cudaMemset(d_ver.ptr, 0, 64), "memset d_ver");

    // Materialize CUDA kernels eagerly so lazy module loading cannot serialize behind WaitValue64.
    stream_submit_kernel<<<dim3(1), dim3(1)>>>(nullptr, 0, nullptr, nullptr, 0);
    consumer_verify_kernel<<<dim3(1), dim3(1)>>>(0, 0, 1, 1, nullptr, nullptr, 0, d_err.ptr, d_ver.ptr);
    persistent_2sm_multireader_kernel<<<dim3(1), dim3(32)>>>(nullptr, 0, 0, nullptr, 0, nullptr, d_err.ptr, d_ver.ptr);
    check_rt(cudaDeviceSynchronize(), "warmup kernels");

    std::atomic<bool> stop_arb{false};
    std::atomic<bool> arb_error{false};
    std::vector<TenantStats> arb_stats(K);
    std::atomic<double> arb_busy_ratio{0.0};
    std::thread arb_thread([&]() {
        try {
            cli::pin_to(opt.arb_cpu);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xmem::arbiter: arb pin warning: %s\n", e.what());
        }
        uint64_t polls = 0, busy = 0;
        try {
            check_cu(cuCtxSetCurrent(ctx), "arb set ctx");
            while (!stop_arb.load(std::memory_order_acquire)) {
                uint64_t sum0 = 0;
                for (uint32_t r = 0; r < K; ++r) {
                    sum0 += ring_ptrs[r]->req.head.load(std::memory_order_relaxed) +
                            ring_ptrs[r]->cpl.tail.load(std::memory_order_relaxed);
                }
                serve(ring_ptrs, ex, wfq, issuer, cli::now_ns(), arb_stats);
                uint64_t sum1 = 0;
                for (uint32_t r = 0; r < K; ++r) {
                    sum1 += ring_ptrs[r]->req.head.load(std::memory_order_relaxed) +
                            ring_ptrs[r]->cpl.tail.load(std::memory_order_relaxed);
                }
                ++polls;
                if (sum1 != sum0) ++busy;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xmem::arbiter: arb_thread failed: %s\n", e.what());
            arb_error.store(true, std::memory_order_release);
        }
        if (polls > 0) arb_busy_ratio.store(static_cast<double>(busy) / static_cast<double>(polls), std::memory_order_release);
    });
    struct ArbJoiner {
        std::atomic<bool>& stop;
        std::thread& t;
        ArbJoiner(std::atomic<bool>& s, std::thread& th) : stop(s), t(th) {}
        ~ArbJoiner()
        {
            stop.store(true, std::memory_order_release);
            if (t.joinable()) t.join();
        }
        ArbJoiner(const ArbJoiner&) = delete;
        ArbJoiner& operator=(const ArbJoiner&) = delete;
    } arb_joiner(stop_arb, arb_thread);

    BenchCtx b{opt, ctx, K, is_qos, verify_k, ring_ptrs, ring_dptrs, ext_bases, r_bytes, r_batch, r_depth,
               d_err.ptr, d_ver.ptr, &arb_error, std::vector<uint64_t>(K, 0), std::vector<uint64_t>(K, 0),
               std::vector<std::vector<double>>(K)};
    for (uint32_t r = 0; r < K; ++r) b.lats_us[r].reserve(16384);

    double meas_s = 0.0;
    if (opt.method == "zerosm") meas_s = run_zerosm(b);
    else if (opt.method == "stream_submit") meas_s = run_stream_submit(b);
    else if (opt.method == "cpu_sync") meas_s = run_cpu_sync(b);
    else meas_s = run_persistent_2sm(b);

    stop_arb.store(true, std::memory_order_release);
    if (arb_thread.joinable()) arb_thread.join();

    uint64_t h_err = 0, h_ver = 0;
    check_rt(cudaMemcpy(&h_err, d_err.ptr, sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy d_err");
    check_rt(cudaMemcpy(&h_ver, d_ver.ptr, sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy d_ver");

    uint64_t tot_reqs = 0, tot_bytes = 0, rej = 0, lost = 0;
    for (uint32_t r = 0; r < K; ++r) {
        tot_reqs += b.comp_reqs[r];
        tot_bytes += b.comp_reqs[r] * r_bytes[r];
        rej += arb_stats[r].rejected;
        lost += arb_stats[r].lost;
    }

    double light_p50 = 0.0, light_p99 = 0.0;
    if (!b.lats_us[0].empty()) {
        std::sort(b.lats_us[0].begin(), b.lats_us[0].end());
        light_p50 = b.lats_us[0][b.lats_us[0].size() / 2];
        light_p99 = b.lats_us[0][(b.lats_us[0].size() - 1) * 99 / 100];
    }

    FILE* raw = opt.out_path.empty() ? stdout : fopen(opt.out_path.c_str(), "w");
    if (!raw) throw std::runtime_error("open out_path failed");
    FileCloser fc{raw, !opt.out_path.empty()};
    fprintf(fc.f, "{\"mode\":\"readers\",\"method\":\"%s\",\"workload\":\"%s\",\"consumer\":\"%s\","
                  "\"readers\":%u,\"batch\":%u,\"depth\":%u,\"req_bytes\":%u,\"delay_us\":%llu,\"dma_payload\":%d,"
                  "\"meas_s\":%.4f,\"total_reqs\":%llu,\"total_iops\":%.1f,\"total_gbps\":%.3f,"
                  "\"light_p50_us\":%.2f,\"light_p99_us\":%.2f,"
                  "\"checksum_errors\":%llu,\"verified_reqs\":%llu,\"issuer_errors\":%u,\"rejected\":%llu,\"lost\":%llu,\"arb_busy_ratio\":%.4f,"
                  "\"per_reader_reqs\":[",
            opt.method.c_str(), opt.workload.c_str(), opt.consumer.c_str(),
            K, opt.batch, opt.depth, opt.req_bytes, static_cast<unsigned long long>(opt.delay_us),
            opt.dma_payload ? 1 : 0, meas_s, static_cast<unsigned long long>(tot_reqs),
            tot_reqs / meas_s, (tot_bytes / meas_s) / 1e9, light_p50, light_p99,
            static_cast<unsigned long long>(h_err), static_cast<unsigned long long>(h_ver),
            issuer.errors(), static_cast<unsigned long long>(rej), static_cast<unsigned long long>(lost),
            arb_busy_ratio.load(std::memory_order_acquire));
    for (uint32_t r = 0; r < K; ++r)
        fprintf(fc.f, "%s%llu", r ? "," : "", static_cast<unsigned long long>(b.comp_reqs[r]));
    fprintf(fc.f, "]}\n");
    return (h_err == 0 && issuer.errors() == 0 && rej == 0 && lost == 0 && !arb_error.load(std::memory_order_acquire)) ? 0 : 2;
}

int entry(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; ++i) {
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("missing arg for ") + f);
            return argv[++i];
        };
        const std::string a = argv[i];
        if (a == "--mode") opt.mode = need("--mode");
        else if (a == "--method") opt.method = need("--method");
        else if (a == "--workload") opt.workload = need("--workload");
        else if (a == "--consumer") opt.consumer = need("--consumer");
        else if (a == "--out") opt.out_path = need("--out");
        else if (a == "--n") opt.gemm_n = static_cast<int>(xmem::u64_in(need("--n"), "--n", 128, 16384));
        else if (a == "--readers") opt.readers = static_cast<uint32_t>(xmem::u64_in(need("--readers"), "--readers", 1, 16));
        else if (a == "--batch") opt.batch = static_cast<uint32_t>(xmem::u64_in(need("--batch"), "--batch", 1, 128));
        else if (a == "--depth") opt.depth = static_cast<uint32_t>(xmem::u64_in(need("--depth"), "--depth", 1, 16));
        else if (a == "--req_bytes") opt.req_bytes = static_cast<uint32_t>(xmem::u64_in(need("--req_bytes"), "--req_bytes", 4096, 131072));
        else if (a == "--delay_us") opt.delay_us = xmem::u64_in(need("--delay_us"), "--delay_us", 0, 10000);
        else if (a == "--dur_ms") opt.dur_ms = xmem::u64_in(need("--dur_ms"), "--dur_ms", 50, 60000);
        else if (a == "--warm_ms") opt.warm_ms = static_cast<uint32_t>(xmem::u64_in(need("--warm_ms"), "--warm_ms", 0, 10000));
        else if (a == "--dma_payload") opt.dma_payload = (xmem::u64_in(need("--dma_payload"), "--dma_payload", 0, 1) != 0);
        else throw std::invalid_argument("unknown arg: " + a);
    }
    if (opt.mode == "mps_gemm") return run_mps_gemm(opt.gemm_n, opt.dur_ms, opt.out_path);
    if (opt.mode == "readers") {
        opt.arb_cpu = cli::cpus("ARB_CORES", 1)[0];
        return run_readers(opt);
    }
    throw std::invalid_argument("unknown mode: " + opt.mode);
}

}  // namespace

int main(int argc, char** argv)
{
    return xmem::guarded("bench_multireader", entry, argc, argv);
}
