// Multi-reader zero-SM arbiter benchmark with payload checksum verification.
// Supports EmuP2PIssuer (--issuer emu) and real kernel-bypass MultiDriveCpuP2P (--issuer nvme),
// traditional Linux O_DIRECT CPU I/O (--method linux_cpu_io), and co-scheduled FP16 GEMM (--co_gemm 1).
// --check 1 (zero-SM, nvme): after the run, every destination slot against the kernel's read of its block.
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "cli.h"
#include "content_check.h"
#include "cuda_raii.h"
#include "drive_queues.h"
#include "emu_issuer.h"
#include "extent.h"
#include "nvme_p2p_issuer.h"
#include "posix_io_baseline.h"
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
constexpr uint64_t EMU_LBA_SPAN_PER_READER = 1ULL << 20;  // 4 GiB emulated span per reader
constexpr uint64_t NVME_SEED_BYTES = 64ULL << 20;         // 64 MiB deterministic pattern region on raw partition
constexpr double TIMELINE_NS = 100e6;                     // each arbiter thread's counters are sampled this often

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

inline double thread_cpu_s(clockid_t c)
{
    timespec ts{};
    if (clock_gettime(c, &ts)) throw std::runtime_error("clock_gettime(thread CPU clock) failed");
    return static_cast<double>(ts.tv_sec) + ts.tv_nsec / 1e9;
}

inline uint32_t ctz_pow2_u32(uint32_t v, const char* what)
{
    if (v == 0U || (v & (v - 1U)) != 0U)
        throw std::invalid_argument(std::string(what) + " must be a positive power of two");
    uint32_t s = 0;
    while ((v & 1U) == 0U) {
        v >>= 1U;
        ++s;
    }
    return s;
}

// Consumer kernel verifying DMA'd checksum stamps (emu_magic or physical SSD lba_magic) and updating tags/LBAs in-place.
__global__ void consumer_verify_kernel(
    uint32_t tenant, uint64_t lba_base, uint64_t max_lbas, uint64_t tag_stride, uint64_t lba_stride,
    uint32_t lba_mode, uint32_t sectors_per_4k_shift,
    volatile uint64_t* ext_words, Req* reqs, uint32_t batch, uint64_t* err_cnt, uint64_t* verified_cnt)
{
    const uint32_t block_start = blockIdx.x * blockDim.x;
    if (threadIdx.x == 0 && block_start < batch) {
        const uint32_t rem = batch - block_start;
        const uint32_t block_cnt = rem < blockDim.x ? rem : blockDim.x;
        atomicAdd(reinterpret_cast<unsigned long long*>(verified_cnt), static_cast<unsigned long long>(block_cnt));
    }
    const uint32_t b = block_start + threadIdx.x;
    if (b >= batch) return;
    const uint64_t tag = reqs[b].tag;
    const uint64_t lba = reqs[b].lba;
    const uint64_t offset = reqs[b].offset;
    const uint64_t exp = lba_mode
        ? lba_magic((lba_base + lba) >> sectors_per_4k_shift)
        : emu_magic(tenant, lba_base + lba, tag);
    const uint64_t got = ext_words[offset >> 3];
    if (got != exp) atomicAdd(reinterpret_cast<unsigned long long*>(err_cnt), 1ULL);
    ext_words[offset >> 3] = 0;
    uint64_t nlba = lba + lba_stride;
    if (nlba >= max_lbas) nlba -= max_lbas;
    reqs[b].tag = tag + tag_stride;
    reqs[b].lba = nlba;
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
    uint32_t lba_mode;
    uint32_t req_lba_bytes;
    uint32_t sectors_per_4k;
    uint64_t lba_block_step;
    uint64_t lba_block_off;
    uint32_t slot_rem[16];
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
            const uint32_t idx = r / num_warps;
            const uint32_t b_cnt = rp.batch;
            const uint32_t d_cnt = rp.depth < slots_cap ? rp.depth : slots_cap;

            while ((sent[idx] - done[idx]) < static_cast<uint64_t>(d_cnt) * b_cnt) {
                const uint64_t cur = sent[idx];
                const uint64_t wave = cur / b_cnt;
                const uint32_t slot = static_cast<uint32_t>(wave % d_cnt);
                uint32_t rem = 0;
                if (lane == 0) rem = atomicAdd(&rp.slot_rem[slot], 0U);
                rem = __shfl_sync(0xffffffffu, rem, 0);
                if (rem != 0) break;
                if (lane == 0) atomicExch(&rp.slot_rem[slot], b_cnt);
                __syncwarp();

                for (uint32_t i = lane; i < b_cnt; i += 32) {
                    const uint64_t tag = cur + i;
                    const uint64_t spr = rp.req_bytes / rp.req_lba_bytes;
                    const uint64_t nblks = rp.max_lbas / spr;
                    const uint64_t lba = ((tag * rp.lba_block_step + rp.lba_block_off) % nblks) * spr;
                    const uint64_t off = (static_cast<uint64_t>(slot) * b_cnt + i) * rp.req_bytes;
                    const uint64_t pos = (cur + i) & (RING_CAP - 1);
                    rp.h_req_slot[pos] = Req{tag, lba, off, r, rp.req_bytes, 0x02};
                }
                __threadfence_system();
                __syncwarp();
                if (lane == 0) {
                    *rp.h_req_tail = cur + b_cnt;
                    __threadfence_system();
                }
                sent[idx] = cur + b_cnt;
                if (d_cnt == 1) break;
            }

            while (done[idx] < sent[idx]) {
                const uint64_t cur_done = done[idx];
                uint64_t c_tail = 0;
                if (lane == 0) c_tail = copilot_mode ? *rp.d_barrier : *rp.h_cpl_tail;
                c_tail = __shfl_sync(0xffffffffu, c_tail, 0);
                if (c_tail <= cur_done) break;
                const uint64_t avail = c_tail - cur_done;
                const uint32_t chunk = avail > 32ULL ? 32U : static_cast<uint32_t>(avail);
                __threadfence_system();
                uint32_t my_slot = 0;
                if (lane < chunk) {
                    const uint64_t tag = rp.h_cpl_slot[(cur_done + lane) & (RING_CAP - 1)].tag;
                    my_slot = static_cast<uint32_t>((tag / b_cnt) % d_cnt);
                    if (rp.verify) {
                        const uint32_t bi = static_cast<uint32_t>(tag % b_cnt);
                        const uint64_t spr = rp.req_bytes / rp.req_lba_bytes;
                        const uint64_t nblks = rp.max_lbas / spr;
                        const uint64_t lba = ((tag * rp.lba_block_step + rp.lba_block_off) % nblks) * spr;
                        const uint64_t off = (static_cast<uint64_t>(my_slot) * b_cnt + bi) * rp.req_bytes;
                        const uint64_t exp = rp.lba_mode
                            ? lba_magic((rp.lba_base + lba) / rp.sectors_per_4k)
                            : emu_magic(r, rp.lba_base + lba, tag);
                        if (rp.d_ext_words[off >> 3] != exp)
                            atomicAdd(reinterpret_cast<unsigned long long*>(err_cnt), 1ULL);
                        rp.d_ext_words[off >> 3] = 0;
                        atomicAdd(reinterpret_cast<unsigned long long*>(verified_cnt), 1ULL);
                    }
                }
                if (rp.verify) __threadfence_system();
                __syncwarp();
                if (lane < chunk) atomicSub(&rp.slot_rem[my_slot], 1U);
                __syncwarp();
                const uint64_t next_done = cur_done + chunk;
                if (lane == 0) {
                    *rp.h_cpl_head = next_done;
                    per_reader_done[r] = next_done;
                    __threadfence_system();
                }
                done[idx] = next_done;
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

struct Options {
    std::string mode = "readers";
    std::string method = "zerosm";
    std::string issuer = "emu";
    std::string parts_arg;
    std::string workload = "scale";
    std::string pattern = "seq";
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
    bool seed_ssd = false;
    bool check = false;
    unsigned check_nonzero_pct = 100;   // PASS needs at least this share of pages on non-zero blocks
    unsigned check_ambiguous_pct = 0;   // and at most this share on blocks another drive holds too
    double rate_gbps = 0;               // ARB_RATE_GBPS: zero-SM waves paced to this total rate (0: unpaced)
    double idle_ns = 0, idle_spin_ns = 0;  // ARB_IDLE_US, ARB_IDLE_SPIN_US: cli::IdleWait of the arbiter and wave threads
    bool co_gemm = false;
    std::vector<unsigned> arb_cpus;  // one per arbiter thread
    std::vector<std::string> parts;
    std::string nvme_bdf;
    std::string max_conn;
    unsigned arb_queues = 6;
    unsigned arb_qdepth = 63;
    bool flush = true;  // ARB_FLUSH=0: no GPU write flush (for a flush on / off comparison)
    unsigned emu_drives = 1;   // EMU_DRIVES: drives the emulated issuer stripes over
    double emu_slow = 1.0;     // EMU_SLOW: service-time factor of its last drive
    bool reader_drive = false; // ARB_READER_DRIVE: reader r reads drive r mod N only
    size_t drives() const { return issuer == "emu" ? emu_drives : parts.size(); }
};

struct BenchCtx {
    const Options& opt;
    CUcontext cu_ctx = nullptr;
    uint32_t K = 0;
    bool is_qos = false;
    bool verify_k = false;
    bool lba_mode = false;
    uint32_t lba_bytes = LBA_BYTES;
    uint32_t sectors_per_4k = 1;
    uint32_t sectors_per_4k_shift = 0;
    uint64_t lba_span = 0;
    std::vector<TRings*> ring_ptrs;
    std::vector<CUdeviceptr> ring_dptrs;
    std::vector<CUdeviceptr> ext_bases;
    std::vector<uint32_t> r_bytes;
    std::vector<uint32_t> r_batch;
    std::vector<uint32_t> r_depth;
    std::vector<uint64_t> r_lba_span;
    std::vector<uint64_t> r_block_step;
    std::vector<uint64_t> r_block_off;
    std::vector<uint64_t> r_lba_stride;
    uint64_t* d_err = nullptr;
    uint64_t* d_ver = nullptr;
    std::atomic<bool>* arb_error = nullptr;
    std::atomic<bool>* gemm_measure = nullptr;
    std::vector<uint64_t> comp_waves;
    std::vector<uint64_t> comp_reqs;
    std::vector<std::vector<double>> lats_us;
    std::function<void()> stop_arb;
    std::vector<clockid_t> arb_clocks;  // CPU clocks of the arbiter threads
    std::vector<double> cpu_at_meas;    // thread CPU s at the window start: this (wave) thread, then each arbiter thread

    void begin_measure()
    {
        if (gemm_measure) gemm_measure->store(true, std::memory_order_release);
        cpu_at_meas.assign(1, thread_cpu_s(CLOCK_THREAD_CPUTIME_ID));
        for (clockid_t c : arb_clocks) cpu_at_meas.push_back(thread_cpu_s(c));
    }
};

struct StopArbGuard {
    const std::function<void()>& fn;
    explicit StopArbGuard(const std::function<void()>& f) : fn(f) {}
    ~StopArbGuard() { if (fn) fn(); }
    StopArbGuard(const StopArbGuard&) = delete;
    StopArbGuard& operator=(const StopArbGuard&) = delete;
};

template <class Fn>
double run_deadline(uint32_t warm_ms, uint64_t duration_ms, std::atomic<bool>* gemm_meas, Fn&& fn)
{
    const uint64_t t0 = mono_ns();
    const uint64_t warm_end = t0 + static_cast<uint64_t>(warm_ms) * 1000000ULL;
    const uint64_t end_ns = warm_end + duration_ms * 1000000ULL;
    fn(t0, warm_end, end_ns);
    if (gemm_meas) gemm_meas->store(false, std::memory_order_release);
    return (mono_ns() - warm_end) / 1e9;
}

inline dim3 grid_threads(uint32_t n) { return dim3(std::max<uint32_t>(32U, ((n + 31U) / 32U) * 32U)); }

std::vector<Req> build_init_reqs(uint32_t r, uint32_t s, uint32_t batch, uint32_t bytes, uint64_t lba_span,
                                 uint32_t lba_bytes, uint64_t block_step, uint64_t block_off)
{
    const uint64_t sectors_per_req = bytes / lba_bytes;
    const uint64_t num_blocks = std::max<uint64_t>(1ULL, lba_span / sectors_per_req);
    std::vector<Req> batch_reqs(batch);
    for (uint32_t b = 0; b < batch; ++b) {
        const uint64_t tag = static_cast<uint64_t>(s) * batch + b;
        const uint64_t lba = ((tag * block_step + block_off) % num_blocks) * sectors_per_req;
        const uint64_t off = (static_cast<uint64_t>(s) * batch + b) * bytes;
        batch_reqs[b] = Req{tag, lba, off, r, bytes, 0x02};
    }
    return batch_reqs;
}

// Slot s of reader r; under ARB_READER_DRIVE its blocks moved into drive r mod N's stripes of the reader's span.
std::vector<Req> slot_reqs(const BenchCtx& b, uint32_t r, uint32_t s)
{
    std::vector<Req> reqs = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r], b.r_lba_span[r], b.lba_bytes,
                                            b.r_block_step[r], b.r_block_off[r]);
    const size_t n = b.opt.drives();
    if (b.opt.reader_drive)
        for (Req& q : reqs)
            q.lba = bind_to_drive(q.lba, r * b.lba_span, b.r_lba_span[r], STRIPE_4K * b.sectors_per_4k, n, r % n);
    return reqs;
}

void init_reader_lba_schedule(uint32_t K, bool is_rand, uint64_t eff_lba_span, uint32_t eff_lba_bytes,
                              const std::vector<uint32_t>& r_bytes, const std::vector<uint32_t>& r_batch,
                              const std::vector<uint32_t>& r_depth, std::vector<uint64_t>& r_lba_span,
                              std::vector<uint64_t>& r_block_step, std::vector<uint64_t>& r_block_off,
                              std::vector<uint64_t>& r_lba_stride)
{
    auto gcd_u64 = [](uint64_t a, uint64_t b) {
        while (b) {
            const uint64_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    };
    r_lba_span.resize(K);
    r_block_step.resize(K);
    r_block_off.resize(K);
    r_lba_stride.resize(K);
    for (uint32_t r = 0; r < K; ++r) {
        const uint64_t spr = r_bytes[r] / eff_lba_bytes;
        if (eff_lba_span < spr) throw std::invalid_argument("a reader's LBA span is smaller than one request");
        const uint64_t num_blocks = eff_lba_span / spr;
        uint64_t bstep = 1ULL;
        uint64_t boff = 0ULL;
        if (is_rand && num_blocks > 1ULL) {
            bstep = 131ULL;
            while (gcd_u64(bstep, num_blocks) > 1ULL) bstep += 2ULL;
            bstep %= num_blocks;
            if (bstep == 0ULL) bstep = 1ULL;
            boff = (static_cast<uint64_t>(r) * 257ULL) % num_blocks;
        }
        r_lba_span[r] = num_blocks * spr;
        r_block_step[r] = bstep;
        r_block_off[r] = boff;
        const uint64_t wave_stride = static_cast<uint64_t>(r_depth[r]) * r_batch[r];
        r_lba_stride[r] = ((wave_stride * bstep) % num_blocks) * spr;
    }
}

// nsys --capture-range=cudaProfilerApi records only while this lives (the proof that the window launches no kernel);
// stopped on every exit, a throw included. Same thread and context as the run: cudaFree(0) in entry() made it current.
struct ProfilerRange {
    ProfilerRange() { check_rt(cudaProfilerStart(), "cudaProfilerStart"); }
    ~ProfilerRange()
    {
        if (cudaProfilerStop() != cudaSuccess) std::fprintf(stderr, "bench_multireader: cudaProfilerStop failed\n");
    }
    ProfilerRange(const ProfilerRange&) = delete;
    ProfilerRange& operator=(const ProfilerRange&) = delete;
};

double run_zerosm(BenchCtx& b)
{
    std::vector<std::unique_ptr<ZeroSmChannel<RING_CAP>>> chans;
    StopArbGuard stop_arb_guard{b.stop_arb};
    for (uint32_t r = 0; r < b.K; ++r) {
        chans.push_back(std::make_unique<ZeroSmChannel<RING_CAP>>(b.ring_ptrs[r], b.r_batch[r], b.r_depth[r], false, !b.verify_k));
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            chans.back()->stage_host_reqs(s, slot_reqs(b, r, s).data());
        }
        chans.back()->sync_all();
    }

    struct SlotState { bool active = false; bool warm = false; uint64_t t_start = 0; };
    std::vector<std::vector<SlotState>> slots(b.K);
    std::vector<uint32_t> next_slot(b.K, 0);
    for (uint32_t r = 0; r < b.K; ++r) slots[r].resize(b.r_depth[r]);
    std::vector<double> wave_ns(b.K, 0);  // ARB_RATE_GBPS split evenly: reader r's wave k not before t0 + k x wave_ns[r]
    std::vector<uint64_t> waves(b.K, 0);
    if (b.opt.rate_gbps > 0)
        for (uint32_t r = 0; r < b.K; ++r) wave_ns[r] = double(b.K) * b.r_batch[r] * b.r_bytes[r] / b.opt.rate_gbps;

    // Paced (ARB_RATE_GBPS) or not is decided once: the unpaced instantiation has no pacing code.
    std::vector<uint32_t> oldest(b.K, 0);  // per reader, the slot whose completion is seen next (slots complete in order)
    const auto loop = [&](auto paced, uint64_t t0, uint64_t warm_end, uint64_t end_ns) {
        bool started_meas = false;
        cli::IdleWait idle(b.opt.idle_ns, b.opt.idle_spin_ns);
        const auto due = [&] {  // the next time this thread has work for sure
            double d = double(started_meas ? end_ns : warm_end);
            if constexpr (decltype(paced)::value)
                for (uint32_t r = 0; r < b.K; ++r) d = std::min(d, double(t0) + double(waves[r]) * wave_ns[r]);
            return d;
        };
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            if (!started_meas && mono_ns() >= warm_end) {
                b.begin_measure();
                started_meas = true;
            }
            bool worked = false;
            for (uint32_t r = 0; r < b.K; ++r) {
                auto& ch = *chans[r];
                // Per slot visit, one clock read: reap the oldest wave if it completed (a paced reader reuses a slot only
                // depth waves later, so completions are seen as they land), then issue into the next free slot.
                for (uint32_t d = 0; d < 2 * b.r_depth[r]; ++d) {
                    const uint32_t so = oldest[r], s = next_slot[r];
                    const bool done = slots[r][so].active && ch.slot_available(so);
                    SlotState& st = slots[r][s];
                    if (!done && st.active) break;
                    const uint64_t now = mono_ns();
                    if (done) {
                        SlotState& sd = slots[r][so];
                        if (sd.warm && now >= warm_end) {
                            b.comp_waves[r]++;
                            b.comp_reqs[r] += b.r_batch[r];
                            if (r == 0 || b.is_qos) b.lats_us[r].push_back((now - sd.t_start) / 1e3);
                        }
                        sd.active = false;
                        oldest[r] = (so + 1) % b.r_depth[r];
                        worked = true;
                    }
                    if (st.active) continue;  // reaped an older wave; this slot is still in flight
                    if (now >= end_ns) break;
                    if constexpr (decltype(paced)::value) {
                        if (cli::not_yet(double(now), double(t0), waves[r], wave_ns[r])) {
                            if (done) continue;  // keep reaping
                            break;
                        }
                        ++waves[r];
                    }
                    ch.enqueue_io_wave(s);
                    if (b.verify_k) {
                        ch.begin_compute(s);
                        const uint64_t lba_base = r * b.lba_span;
                        const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                        Req* sptr = reinterpret_cast<Req*>(ch.slot_dev_ptr(s));
                        consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(ch.comp_stream())>>>(
                            r, lba_base, b.r_lba_span[r], stride, b.r_lba_stride[r], b.lba_mode ? 1U : 0U, b.sectors_per_4k_shift,
                            reinterpret_cast<volatile uint64_t*>(b.ext_bases[r]), sptr, b.r_batch[r], b.d_err, b.d_ver);
                        check_rt(cudaGetLastError(), "consumer_verify_kernel launch");
                        ch.end_compute(s);
                    }
                    st.active = true;
                    st.warm = (now >= warm_end);
                    st.t_start = now;
                    next_slot[r] = (s + 1) % b.r_depth[r];
                    worked = true;
                }
            }
            if (idle.on()) idle.after_poll(worked, double(mono_ns()), due);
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
    };
    ProfilerRange window;
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t t0, uint64_t warm_end, uint64_t end_ns) {
        if (b.opt.rate_gbps > 0) loop(std::true_type{}, t0, warm_end, end_ns);
        else loop(std::false_type{}, t0, warm_end, end_ns);
    });
}

// --check 1: after the window, every slot of every reader against the kernel's read of its block (content_check.h). With
// --consumer none a slot's request never changes (built once, re-sent every wave), so the slot holds that block.
ContentCount check_slots(const BenchCtx& b, const MultiDriveCpuP2P& md)
{
    const std::vector<std::string>& parts = b.opt.parts;
    std::vector<FdGuard> held;
    std::vector<int> fds;  // -1 where open failed: that drive's pages count as unreadable
    for (const std::string& p : parts) fds.push_back(held.emplace_back(open(("/dev/" + p).c_str(), O_RDONLY | O_DIRECT)).get());
    ContentCount c;
    for (uint32_t r = 0; r < b.K; ++r) {
        std::vector<Req> reqs;
        for (uint32_t s = 0; s < b.r_depth[r]; ++s) {
            const auto w = slot_reqs(b, r, s);
            reqs.insert(reqs.end(), w.begin(), w.end());
        }
        std::vector<uint8_t> got(static_cast<size_t>(b.r_depth[r]) * b.r_batch[r] * b.r_bytes[r]);
        const bool copied = cuMemcpyDtoH(got.data(), b.ext_bases[r], got.size()) == CUDA_SUCCESS;
        check_reader(r, reqs, copied ? got.data() : nullptr, r * b.lba_span, md, fds, parts, c, stderr);
    }
    if (c.lines > MAX_LINES) std::fprintf(stderr, "content,lines,%llu more not printed\n", static_cast<unsigned long long>(c.lines - MAX_LINES));
    return c;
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
            const auto init_batch = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r], b.r_lba_span[r], b.lba_bytes,
                                                    b.r_block_step[r], b.r_block_off[r]);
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
            static constexpr uint32_t UNBLOCK_DRAIN_MS = 1000;
            for (uint32_t r = 0; r < b.K; ++r) {
                if (!drain_stream_nothrow(ios[r].s)) {
                    b.ring_ptrs[r]->cpl.tail.store(WAIT_RELEASE_ALL, std::memory_order_release);
                    drain_stream_nothrow(ios[r].s, UNBLOCK_DRAIN_MS);
                }
                drain_stream_nothrow(comps[r].s);
            }
        }
    } stream_unblocker{b, ios, comps};
    StopArbGuard stop_arb_guard{b.stop_arb};

    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        bool started_meas = false;
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            if (!started_meas && mono_ns() >= warm_end) {
                b.begin_measure();
                started_meas = true;
            }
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
                        const uint64_t lba_base = r * b.lba_span;
                        const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                        consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(comps[r].s)>>>(
                            r, lba_base, b.r_lba_span[r], stride, b.r_lba_stride[r], b.lba_mode ? 1U : 0U, b.sectors_per_4k_shift,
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
            const auto init_batch = build_init_reqs(r, s, b.r_batch[r], b.r_bytes[r], b.r_lba_span[r], b.lba_bytes,
                                                    b.r_block_step[r], b.r_block_off[r]);
            std::memcpy(h_init.ptr + static_cast<size_t>(s) * b.r_batch[r], init_batch.data(), b.r_batch[r] * sizeof(Req));
        }
        check_cu(cuMemcpyHtoDAsync(d_reqs[r].ptr, h_init.ptr, n_reqs * sizeof(Req), comps[r].s), "init cpu reqs");
        drain_stream_nonblocking(comps[r].s);
    }
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
        bool started_meas = false;
        while (mono_ns() < end_ns) {
            if (b.arb_error->load(std::memory_order_acquire)) throw std::runtime_error("arbiter failed");
            if (!started_meas && mono_ns() >= warm_end) {
                b.begin_measure();
                started_meas = true;
            }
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
                            const uint64_t lba_base = r * b.lba_span;
                            const uint64_t stride = static_cast<uint64_t>(b.r_depth[r]) * b.r_batch[r];
                            Req* sptr = reinterpret_cast<Req*>(d_reqs[r].ptr + static_cast<size_t>(slot) * b.r_batch[r] * sizeof(Req));
                            consumer_verify_kernel<<<dim3(1), grid_threads(b.r_batch[r]), 0, reinterpret_cast<cudaStream_t>(comps[r].s)>>>(
                                r, lba_base, b.r_lba_span[r], stride, b.r_lba_stride[r], b.lba_mode ? 1U : 0U, b.sectors_per_4k_shift,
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
        h_rp.ptr[r].lba_base = r * b.lba_span;
        h_rp.ptr[r].max_lbas = b.r_lba_span[r];
        h_rp.ptr[r].batch = b.r_batch[r];
        h_rp.ptr[r].depth = b.r_depth[r];
        h_rp.ptr[r].req_bytes = b.r_bytes[r];
        h_rp.ptr[r].verify = b.verify_k ? 1U : 0U;
        h_rp.ptr[r].lba_mode = b.lba_mode ? 1U : 0U;
        h_rp.ptr[r].req_lba_bytes = b.lba_bytes;
        h_rp.ptr[r].sectors_per_4k = b.sectors_per_4k;
        h_rp.ptr[r].lba_block_step = b.r_block_step[r];
        h_rp.ptr[r].lba_block_off = b.r_block_off[r];
        std::memset(h_rp.ptr[r].slot_rem, 0, sizeof(h_rp.ptr[r].slot_rem));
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
    return run_deadline(b.opt.warm_ms, b.opt.dur_ms, b.gemm_measure, [&](uint64_t, uint64_t warm_end, uint64_t end_ns) {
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
                b.begin_measure();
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

struct MethodSpec {
    unsigned streams_per_reader;
    bool needs_ordered_cpl;
};

static MethodSpec method_spec(const std::string& method, bool verify_k)
{
    if (method == "zerosm") return {verify_k ? 3U : 2U, true};
    if (method == "stream_submit") return {2U, true};
    if (method == "cpu_sync") return {1U, true};
    return {1U, false};
}

int run_readers(const Options& opt)
{
    if (opt.readers == 0 || opt.readers > 16 || opt.depth == 0 || opt.depth > 16 || opt.batch == 0 || opt.batch > 128)
        throw std::invalid_argument("readers in 1..16, depth in 1..16, batch in 1..128");
    const uint64_t amort = std::max<uint64_t>(opt.batch, RING_CAP / 8);
    if (RING_CAP % opt.batch != 0 || static_cast<uint64_t>(opt.depth) * opt.batch + amort >= RING_CAP)
        throw std::invalid_argument("batch must divide RING_CAP and depth*batch + amort < RING_CAP");
    if (opt.method != "zerosm" && opt.method != "stream_submit" && opt.method != "cpu_sync" &&
        opt.method != "persistent_2sm" && opt.method != "copilot_split" && opt.method != "linux_cpu_io")
        throw std::invalid_argument("unknown method: " + opt.method);
    if (opt.issuer != "emu" && opt.issuer != "nvme")
        throw std::invalid_argument("unknown issuer: " + opt.issuer);
    if (opt.workload != "scale" && opt.workload != "qos")
        throw std::invalid_argument("unknown workload: " + opt.workload);
    if (opt.pattern != "seq" && opt.pattern != "rand")
        throw std::invalid_argument("unknown pattern: " + opt.pattern);
    if (opt.consumer != "none" && opt.consumer != "kernel")
        throw std::invalid_argument("unknown consumer: " + opt.consumer);
    if (opt.check && !check_refusal(opt.issuer, opt.method, opt.consumer, opt.workload).empty())
        throw std::invalid_argument(check_refusal(opt.issuer, opt.method, opt.consumer, opt.workload));
    if (opt.rate_gbps > 0 && opt.method != "zerosm") throw std::invalid_argument("ARB_RATE_GBPS paces --method zerosm only");
    if (opt.reader_drive && (opt.method != "zerosm" || opt.consumer != "none"))
        throw std::invalid_argument("ARB_READER_DRIVE: --method zerosm --consumer none only (a slot's blocks never change)");

    const uint32_t K = opt.readers;
    const bool use_nvme = (opt.issuer == "nvme");
    const bool is_linux_io = (opt.method == "linux_cpu_io");
    if ((use_nvme || is_linux_io) && opt.parts.empty())
        throw std::invalid_argument("nvme issuer and linux_cpu_io require --parts or ARB_PART");
    if (use_nvme && is_linux_io)
        throw std::invalid_argument("linux_cpu_io uses POSIX O_DIRECT pread, not --issuer nvme");

    if (opt.req_bytes % LBA_BYTES != 0)
        throw std::invalid_argument("req_bytes must be a multiple of 4096");
    if (opt.drives() > 1 && (STRIPE_4K * LBA_BYTES) % opt.req_bytes != 0)
        throw std::invalid_argument("req_bytes must divide 256 KiB stripe for multi-drive");
    const bool verify_k = (opt.consumer == "kernel");
    const MethodSpec spec = method_spec(opt.method, verify_k);
    const unsigned total_streams = spec.streams_per_reader * K + (opt.co_gemm ? 1U : 0U);
    if (total_streams > 8U && opt.max_conn.empty()) {
        std::fprintf(stderr, "xmem::arbiter: tip: set CUDA_DEVICE_MAX_CONNECTIONS=32 when running %u streams (%u readers x %u/reader) to avoid Hyper-Q channel aliasing\n",
                     total_streams, K, spec.streams_per_reader);
    }

    if (opt.seed_ssd) {
        if (opt.parts.empty()) throw std::invalid_argument("--seed_ssd 1 requires --parts or ARB_PART");
        for (size_t d = 0; d < opt.parts.size(); ++d)
            seed_nvme_pattern(opt.parts[d], NVME_SEED_BYTES, d, opt.parts.size());
    }

    check_rt(cudaFree(nullptr), "cudaFree(0)");
    CUdevice cu_dev = 0;
    CUcontext ctx = nullptr;
    check_cu(cuCtxGetDevice(&cu_dev), "cuCtxGetDevice");
    check_cu(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");

    const bool is_qos = (opt.workload == "qos");
    const bool lba_mode = (use_nvme || is_linux_io);
    const bool gpu_uses_rings = (opt.method != "cpu_sync" && !is_linux_io);

    const uint32_t max_req = is_qos ? std::max<uint32_t>(opt.req_bytes, MAX_TRANSFER) : opt.req_bytes;
    const uint64_t min_bytes = static_cast<uint64_t>(opt.depth) * opt.batch * max_req;
    const uint64_t ext_bytes = std::max<uint64_t>(EXTENT_BYTES, ((min_bytes + GPU_PAGE - 1) / GPU_PAGE) * GPU_PAGE);
    const uint64_t seed_total_lbas = lba_mode
        ? ((NVME_SEED_BYTES / LBA_BYTES) * std::max<size_t>(1, opt.parts.size()))
        : 0ULL;
    const uint64_t lba_span = lba_mode ? (seed_total_lbas / K) : EMU_LBA_SPAN_PER_READER;

    std::vector<std::unique_ptr<MappedRings>> mrings;
    std::vector<TRings*> ring_ptrs(K, nullptr);
    std::vector<CUdeviceptr> ring_dptrs(K, 0);
    std::vector<std::unique_ptr<VramExtent>> vrams;
    std::vector<std::unique_ptr<P2pVramExtent>> p2p_vrams;
    std::vector<CUdeviceptr> ext_bases(K, 0);

    for (uint32_t r = 0; r < K; ++r) {
        mrings.push_back(std::make_unique<MappedRings>(gpu_uses_rings));
        ring_ptrs[r] = mrings.back()->ptr;
        ring_dptrs[r] = mrings.back()->dptr;
        if (use_nvme) {
            p2p_vrams.push_back(std::make_unique<P2pVramExtent>(cu_dev, ext_bytes));
            if (opt.check) check_cu(cuMemsetD8(p2p_vrams.back()->ptr, CANARY, p2p_vrams.back()->len), "canary fill");
            ext_bases[r] = p2p_vrams.back()->ptr;
        } else {
            vrams.push_back(std::make_unique<VramExtent>(ext_bytes));
            ext_bases[r] = vrams.back()->dev.ptr;
        }
    }

    const double solo_gemm_tflops = opt.co_gemm ? measure_solo_gemm(opt.gemm_n, 400) : 0.0;

    RtDeviceMem<uint64_t> d_err(8), d_ver(8);
    check_rt(cudaMemset(d_err.ptr, 0, 64), "memset d_err");
    check_rt(cudaMemset(d_ver.ptr, 0, 64), "memset d_ver");

    // Materialize CUDA kernels eagerly so lazy module loading cannot serialize behind WaitValue64.
    stream_submit_kernel<<<dim3(1), dim3(1)>>>(nullptr, 0, nullptr, nullptr, 0);
    consumer_verify_kernel<<<dim3(1), dim3(1)>>>(0, 0, 1, 1, 0, 0, 0, nullptr, nullptr, 0, d_err.ptr, d_ver.ptr);
    persistent_2sm_multireader_kernel<<<dim3(1), dim3(32)>>>(nullptr, 0, 0, nullptr, 0, nullptr, d_err.ptr, d_ver.ptr);
    check_rt(cudaDeviceSynchronize(), "warmup kernels");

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

    std::vector<uint64_t> comp_waves(K, 0), comp_reqs(K, 0);
    std::vector<std::vector<double>> lats_us(K);
    for (uint32_t r = 0; r < K; ++r) lats_us[r].reserve(16384);
    double meas_s = 0.0;
    uint64_t rej = 0, lost = 0;
    ContentCount content;
    uint64_t content_expected = 0;
    unsigned issuer_errs = 0;
    double busy_ratio = 0.0;
    std::vector<double> busy_time;
    std::vector<double> arb_cpu_s;  // CPU s of each arbiter thread, and of the wave thread, in the measured window
    double wave_cpu_s = 0.0;
    std::vector<std::vector<std::vector<double>>> timeline;  // per arbiter thread, every TIMELINE_NS: busy ns, completions then in flight per drive
    unsigned workers = 0;
    bool arb_failed = false;

    CoGemmRunner co_runner(ctx, opt.gemm_n, opt.co_gemm);
    const bool is_rand = (opt.pattern == "rand");

    if (is_linux_io) {
        std::vector<uint64_t> r_lba_span, r_block_step, r_block_off, r_lba_stride;
        init_reader_lba_schedule(K, is_rand, lba_span, LBA_BYTES, r_bytes, r_batch, r_depth,
                                 r_lba_span, r_block_step, r_block_off, r_lba_stride);
        LinuxCpuIoResult lres = run_linux_cpu_io(
            ctx, opt.parts, K, r_batch, r_depth, r_bytes, ext_bases, lba_span, r_block_step, r_block_off,
            opt.warm_ms, opt.dur_ms, is_qos, verify_k,
            [&](uint32_t r, Req* d_req_slot, uint32_t batch, CUstream s) {
                const uint64_t lba_base = r * lba_span;
                const uint64_t stride = r_batch[r];
                const uint64_t spr = r_bytes[r] / LBA_BYTES;
                const uint64_t nblks = std::max<uint64_t>(1ULL, r_lba_span[r] / spr);
                const uint64_t lba_stride = ((stride * r_block_step[r]) % nblks) * spr;
                consumer_verify_kernel<<<dim3(1), grid_threads(batch), 0, reinterpret_cast<cudaStream_t>(s)>>>(
                    r, lba_base, r_lba_span[r], stride, lba_stride, 1U, 0U,
                    reinterpret_cast<volatile uint64_t*>(ext_bases[r]), d_req_slot, batch, d_err.ptr, d_ver.ptr);
                check_rt(cudaGetLastError(), "linux_cpu_io consumer launch");
            },
            opt.co_gemm ? &co_runner.measure : nullptr);
        co_runner.finish();
        meas_s = lres.meas_s;
        comp_waves = std::move(lres.comp_waves);
        comp_reqs = std::move(lres.comp_reqs);
        lats_us = std::move(lres.lats_us);
    } else {
        const unsigned W = static_cast<unsigned>(opt.arb_cpus.size());
        std::unique_ptr<HeldParts> held;  // outlives the issuers below
        std::vector<std::unique_ptr<Issuer>> issuers;  // one per arbiter thread
        std::vector<MultiDriveCpuP2P*> nvme_issuers;    // the same, when they are the drives' issuers
        uint32_t max_xfer = MAX_TRANSFER;
        uint32_t eff_lba_bytes = LBA_BYTES;
        uint32_t sectors_per_4k = 1;
        uint64_t eff_lba_span = lba_span;

        if (use_nvme) {
            held = std::make_unique<HeldParts>(opt.parts);
            for (unsigned w = 0; w < W; ++w) {
                auto is = std::make_unique<MultiDriveCpuP2P>(*held, opt.nvme_bdf, opt.arb_queues, opt.arb_qdepth, w * opt.arb_queues);
                if (!opt.flush) is->skip_flush_for_timing();
                nvme_issuers.push_back(is.get());
                issuers.push_back(std::move(is));
            }
            max_xfer = nvme_issuers[0]->max_transfer();
            eff_lba_bytes = nvme_issuers[0]->lba_bytes();
            sectors_per_4k = LBA_BYTES / eff_lba_bytes;
            eff_lba_span = lba_span * sectors_per_4k;
            for (MultiDriveCpuP2P* is : nvme_issuers)  // every issuer: a command's extent id indexes the issuer's extents too
                for (uint32_t r = 0; r < K; ++r) is->add_tenant_extent(r, *p2p_vrams[r], is->min_part_lbas());
        }
        const uint32_t sectors_per_4k_shift = ctz_pow2_u32(sectors_per_4k, "sectors_per_4k");
        std::vector<uint64_t> r_lba_span, r_block_step, r_block_off, r_lba_stride;
        init_reader_lba_schedule(K, is_rand, eff_lba_span, eff_lba_bytes, r_bytes, r_batch, r_depth,
                                 r_lba_span, r_block_step, r_block_off, r_lba_stride);

        Extents ex(eff_lba_bytes, max_xfer);
        for (uint32_t r = 0; r < K; ++r) {
            std::vector<uint64_t> bus(ext_bytes / GPU_PAGE);
            for (size_t pg = 0; pg < bus.size(); ++pg) bus[pg] = ext_bases[r] + pg * GPU_PAGE;
            ex.add(Extent{r, ext_bytes, std::move(bus)});
            ex.drive(r, DriveExtent{r * eff_lba_span, eff_lba_span});
        }

        Config wcfg;
        wcfg.device_rate = 32.0;
        const double base_ns = static_cast<double>(opt.delay_us) * 1000.0;
        const double slope = (opt.delay_us > 0) ? 0.15 : 0.0;
        const double c0 = std::max(100.0, base_ns);
        const double sl = std::max(0.01, slope);
        wcfg.classes = {{0x02, 131072, c0, sl}};

        if (use_nvme) {
            wcfg.depth = nvme_issuers[0]->min_drive_qd();
        } else {
            EmuP2PIssuer::Config icfg;
            icfg.channels = 32;
            icfg.max_inflight = std::max<unsigned>(4096U, K * opt.depth * opt.batch);
            icfg.base_ns = base_ns;
            icfg.ns_per_byte = slope;
            icfg.dma_stamp = verify_k || opt.dma_payload;
            icfg.dma_payload = opt.dma_payload;
            icfg.drives = opt.emu_drives;
            icfg.slow = opt.emu_slow;
            icfg.ctx = ctx;
            for (unsigned w = 0; w < W; ++w) issuers.push_back(std::make_unique<EmuP2PIssuer>(icfg, ext_bases));
            wcfg.depth = (is_qos || opt.delay_us > 0) ? icfg.channels : std::max<unsigned>(2048U, K * opt.depth * opt.batch);
        }

        std::vector<double> weights(K, 1.0);
        // Per arbiter thread (its readers are its only tenants): one fair queue, or with several drives one per drive, each
        // capped at wcfg.depth (one drive's queues for this thread), so no drive holds the others' slots.
        const size_t nd = opt.drives();
        const uint64_t stripe_lbas = use_nvme ? nvme_issuers[0]->stripe_lbas() : STRIPE_4K;
        std::vector<std::unique_ptr<Wfq>> wfqs;
        std::vector<std::unique_ptr<DriveQueues>> dqs;
        for (unsigned w = 0; w < W; ++w)
            if (nd > 1) dqs.push_back(std::make_unique<DriveQueues>(wcfg, weights, nd, stripe_lbas));
            else wfqs.push_back(std::make_unique<Wfq>(wcfg, weights));

        std::atomic<bool> stop_arb{false};
        std::atomic<bool> arb_error{false};
        std::vector<std::vector<TenantStats>> arb_stats(W, std::vector<TenantStats>(K));  // per thread: no shared line
        const bool use_ordered = spec.needs_ordered_cpl;
        std::vector<CommitRing<RING_CAP>> commit_rings(use_ordered ? K : 0U);
        // Per thread: polls that moved a ring index (busy_polls / polls), time in polls that moved anything (as serve_live
        // counts it; these issuers hold no completion), and every TIMELINE_NS its busy ns, completions per drive so far and
        // commands in flight per drive.
        struct alignas(64) WorkerLog { uint64_t polls = 0, busy_polls = 0; double busy_ns = 0, run_ns = 0, cpu_end_s = 0; std::vector<std::vector<double>> tl; };
        std::vector<WorkerLog> logs(W);
        const double t_start = cli::now_ns();
        const auto worker = [&](unsigned w) {
            try {
                cli::pin_to(opt.arb_cpus[w]);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xmem::arbiter: arb pin warning: %s\n", e.what());
            }
            std::vector<TRings*> mine(K, nullptr);
            for (uint32_t r = w; r < K; r += W) mine[r] = ring_ptrs[r];
            const auto ring_sum = [&] {
                return std::accumulate(mine.begin(), mine.end(), uint64_t{0}, [](uint64_t sum, const TRings* t) {
                    return t ? sum + t->req.head.load(std::memory_order_relaxed) + t->cpl.tail.load(std::memory_order_relaxed) : sum;
                });
            };
            WorkerLog& lg = logs[w];
            lg.tl.reserve(static_cast<size_t>((opt.warm_ms + opt.dur_ms) * 1e6 / TIMELINE_NS) + 16);
            const auto sample = [&] {
                const Issuer& is = *issuers[w];
                std::vector<double> row{lg.busy_ns};
                for (size_t d = 0; d < is.drive_count(); ++d) row.push_back(static_cast<double>(is.drive_taken(d)));
                for (size_t d = 0; d < is.drive_count(); ++d) row.push_back(static_cast<double>(is.drive_inflight(d)));
                lg.tl.push_back(std::move(row));
            };
            try {
                Issuer& is = *issuers[w];
                check_cu(cuCtxSetCurrent(ctx), "arb set ctx");
                cli::IdleWait idle(opt.idle_ns, opt.idle_spin_ns);
                const auto loop = [&](DriveQueues& q) {
                    double now = cli::now_ns(), next_tl = t_start + TIMELINE_NS;
                    const double t0 = now;
                    while (!stop_arb.load(std::memory_order_acquire)) {
                        const uint64_t sum0 = ring_sum();
                        const unsigned moved = use_ordered ? serve_ordered(mine, ex, q, is, now, arb_stats[w], commit_rings)
                                                           : serve(mine, ex, q, is, now, arb_stats[w]);
                        const double t = cli::now_ns();
                        ++lg.polls;
                        if (ring_sum() != sum0) ++lg.busy_polls;
                        if (moved) lg.busy_ns += t - now;
                        for (; t >= next_tl; next_tl += TIMELINE_NS) sample();
                        now = (idle.on() && idle.after_poll(moved != 0, t, [] { return HUGE_VAL; })) ? cli::now_ns() : t;  // a nap is not busy time
                    }
                    lg.run_ns = now - t0;
                };
                if (!dqs.empty()) {
                    loop(*dqs[w]);
                } else {  // one queue: main's loop as written; through the lambda above it ran 4 % slower at one drive
                    Wfq& q = *wfqs[w];
                    double now = cli::now_ns(), next_tl = t_start + TIMELINE_NS;
                    const double t0 = now;
                    while (!stop_arb.load(std::memory_order_acquire)) {
                        const uint64_t sum0 = ring_sum();
                        const unsigned moved = use_ordered ? serve_ordered(mine, ex, q, is, now, arb_stats[w], commit_rings)
                                                           : serve(mine, ex, q, is, now, arb_stats[w]);
                        const double t = cli::now_ns();
                        ++lg.polls;
                        if (ring_sum() != sum0) ++lg.busy_polls;
                        if (moved) lg.busy_ns += t - now;
                        for (; t >= next_tl; next_tl += TIMELINE_NS) sample();
                        now = (idle.on() && idle.after_poll(moved != 0, t, [] { return HUGE_VAL; })) ? cli::now_ns() : t;  // a nap is not busy time
                    }
                    lg.run_ns = now - t0;
                }
                lg.cpu_end_s = thread_cpu_s(CLOCK_THREAD_CPUTIME_ID);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xmem::arbiter: arb_thread failed: %s\n", e.what());
                arb_error.store(true, std::memory_order_release);
            }
        };
        std::vector<std::thread> arb_threads;
        struct ArbJoiner {
            std::atomic<bool>& stop;
            std::vector<std::thread>& ts;
            ArbJoiner(std::atomic<bool>& s, std::vector<std::thread>& th) : stop(s), ts(th) {}
            void stop_now()
            {
                stop.store(true, std::memory_order_release);
                for (std::thread& t : ts)
                    if (t.joinable()) t.join();
            }
            ~ArbJoiner() { stop_now(); }
            ArbJoiner(const ArbJoiner&) = delete;
            ArbJoiner& operator=(const ArbJoiner&) = delete;
        } arb_joiner(stop_arb, arb_threads);
        std::vector<clockid_t> arb_clocks(W);
        for (unsigned w = 0; w < W; ++w) {
            arb_threads.emplace_back(worker, w);
            if (pthread_getcpuclockid(arb_threads.back().native_handle(), &arb_clocks[w])) throw std::runtime_error("pthread_getcpuclockid failed");
        }

        BenchCtx b{opt, ctx, K, is_qos, verify_k, lba_mode, eff_lba_bytes, sectors_per_4k, sectors_per_4k_shift,
                   eff_lba_span, ring_ptrs, ring_dptrs, ext_bases, r_bytes, r_batch, r_depth,
                   r_lba_span, r_block_step, r_block_off, r_lba_stride,
                   d_err.ptr, d_ver.ptr, &arb_error, opt.co_gemm ? &co_runner.measure : nullptr,
                   std::vector<uint64_t>(K, 0), std::vector<uint64_t>(K, 0),
                   std::vector<std::vector<double>>(K),
                   [&]() { arb_joiner.stop_now(); }, arb_clocks, {}};
        for (uint32_t r = 0; r < K; ++r) b.lats_us[r].reserve(16384);

        if (opt.method == "zerosm") meas_s = run_zerosm(b);
        else if (opt.method == "stream_submit") meas_s = run_stream_submit(b);
        else if (opt.method == "cpu_sync") meas_s = run_cpu_sync(b);
        else meas_s = run_persistent_2sm(b);
        const double wave_cpu_end = thread_cpu_s(CLOCK_THREAD_CPUTIME_ID);

        arb_joiner.stop_now();
        co_runner.finish();
        if (opt.check) {
            content = check_slots(b, *nvme_issuers[0]);
            for (uint32_t r = 0; r < K; ++r) content_expected += static_cast<uint64_t>(r_depth[r]) * r_batch[r] * r_bytes[r] / NVME_PAGE;
        }

        comp_waves = std::move(b.comp_waves);
        comp_reqs = std::move(b.comp_reqs);
        lats_us = std::move(b.lats_us);
        for (const std::vector<TenantStats>& st : arb_stats)
            for (const TenantStats& t : st) rej += t.rejected, lost += t.lost;
        for (unsigned w = 0; w < W; ++w) {
            issuer_errs += issuers[w]->errors();
            busy_ratio += logs[w].polls ? static_cast<double>(logs[w].busy_polls) / logs[w].polls / W : 0.0;
            busy_time.push_back(logs[w].run_ns > 0 ? logs[w].busy_ns / logs[w].run_ns : 0.0);
            if (b.cpu_at_meas.size() == W + 1) arb_cpu_s.push_back(logs[w].cpu_end_s - b.cpu_at_meas[w + 1]);
        }
        if (!b.cpu_at_meas.empty()) wave_cpu_s = wave_cpu_end - b.cpu_at_meas[0];
        std::transform(logs.begin(), logs.end(), std::back_inserter(timeline), [](WorkerLog& lg) { return std::move(lg.tl); });
        workers = W;
        arb_failed = arb_error.load(std::memory_order_acquire);
        unsigned long long flushes = 0;  // shows which side of an ARB_FLUSH 1 / 0 pair a run was on
        for (const MultiDriveCpuP2P* is : nvme_issuers) flushes += is->flushes();
        if (use_nvme) std::fprintf(stderr, "flush,%d,%llu\n", int(opt.flush), flushes);
    }

    uint64_t h_err = 0, h_ver = 0;
    check_rt(cudaMemcpy(&h_err, d_err.ptr, sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy d_err");
    check_rt(cudaMemcpy(&h_ver, d_ver.ptr, sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy d_ver");

    uint64_t tot_reqs = 0, tot_bytes = 0;
    for (uint32_t r = 0; r < K; ++r) {
        tot_reqs += comp_reqs[r];
        tot_bytes += comp_reqs[r] * r_bytes[r];
    }

    double light_p50 = 0.0, light_p99 = 0.0;
    if (!lats_us[0].empty()) {
        std::sort(lats_us[0].begin(), lats_us[0].end());
        light_p50 = lats_us[0][lats_us[0].size() / 2];
        light_p99 = lats_us[0][(lats_us[0].size() - 1) * 99 / 100];
    }

    const char* result = opt.check ? content_result(content, content_expected, opt.check_nonzero_pct, opt.check_ambiguous_pct) : "off";
    FILE* raw = opt.out_path.empty() ? stdout : fopen(opt.out_path.c_str(), "w");
    if (!raw) throw std::runtime_error("open out_path failed");
    FileCloser fc{raw, !opt.out_path.empty()};
    fprintf(fc.f, "{\"mode\":\"readers\",\"method\":\"%s\",\"issuer\":\"%s\",\"workload\":\"%s\",\"pattern\":\"%s\",\"consumer\":\"%s\","
                  "\"readers\":%u,\"batch\":%u,\"depth\":%u,\"req_bytes\":%u,\"delay_us\":%llu,\"dma_payload\":%d,"
                  "\"meas_s\":%.4f,\"total_reqs\":%llu,\"total_iops\":%.1f,\"total_gbps\":%.3f,"
                  "\"light_p50_us\":%.2f,\"light_p99_us\":%.2f,"
                  "\"checksum_errors\":%llu,\"verified_reqs\":%llu,\"issuer_errors\":%u,\"rejected\":%llu,\"lost\":%llu,\"arb_busy_ratio\":%.4f,"
                  "\"content_pages\":%llu,\"content_expected\":%llu,\"content_differs\":%llu,\"content_unlanded\":%llu,"
                  "\"content_unproven\":%llu,\"content_unreadable\":%llu,\"content_zero\":%llu,\"content_ambiguous\":%llu,"
                  "\"content_result\":\"%s\",\"rate_gbps\":%.3f",
            opt.method.c_str(), opt.issuer.c_str(), opt.workload.c_str(), opt.pattern.c_str(), opt.consumer.c_str(),
            K, opt.batch, opt.depth, opt.req_bytes, static_cast<unsigned long long>(opt.delay_us),
            opt.dma_payload ? 1 : 0, meas_s, static_cast<unsigned long long>(tot_reqs),
            tot_reqs / meas_s, (tot_bytes / meas_s) / 1e9, light_p50, light_p99,
            static_cast<unsigned long long>(h_err), static_cast<unsigned long long>(h_ver),
            issuer_errs, static_cast<unsigned long long>(rej), static_cast<unsigned long long>(lost),
            busy_ratio, static_cast<unsigned long long>(content.pages), static_cast<unsigned long long>(content_expected),
            static_cast<unsigned long long>(content.differs), static_cast<unsigned long long>(content.unlanded),
            static_cast<unsigned long long>(content.unproven), static_cast<unsigned long long>(content.unreadable),
            static_cast<unsigned long long>(content.zero), static_cast<unsigned long long>(content.ambiguous), result, opt.rate_gbps);
    if (opt.co_gemm) {
        const double pct = (solo_gemm_tflops > 0.0) ? (100.0 * co_runner.tflops / solo_gemm_tflops) : 0.0;
        fprintf(fc.f, ",\"solo_gemm_tflops\":%.3f,\"co_gemm_tflops\":%.3f,\"gemm_retain_pct\":%.2f",
                solo_gemm_tflops, co_runner.tflops, pct);
    }
    fprintf(fc.f, ",\"arb_workers\":%u,\"arb_queues\":%u,\"arb_busy_time\":[", workers, opt.arb_queues);
    for (size_t w = 0; w < busy_time.size(); ++w) fprintf(fc.f, "%s%.4f", w ? "," : "", busy_time[w]);
    fprintf(fc.f, "],\"arb_cpu_s\":[");
    for (size_t w = 0; w < arb_cpu_s.size(); ++w) fprintf(fc.f, "%s%.4f", w ? "," : "", arb_cpu_s[w]);
    fprintf(fc.f, "],\"wave_cpu_s\":%.4f,\"idle_us\":%.1f,\"idle_spin_us\":%.1f", wave_cpu_s, opt.idle_ns / 1e3, opt.idle_spin_ns / 1e3);
    fprintf(fc.f, ",\"timeline_ms\":%.0f,\"timeline\":[", TIMELINE_NS / 1e6);
    for (size_t w = 0; w < timeline.size(); ++w) {
        fprintf(fc.f, "%s[", w ? "," : "");
        for (size_t i = 0; i < timeline[w].size(); ++i) {
            fprintf(fc.f, "%s[", i ? "," : "");
            for (size_t c = 0; c < timeline[w][i].size(); ++c) fprintf(fc.f, "%s%.0f", c ? "," : "", timeline[w][i][c]);
            fprintf(fc.f, "]");
        }
        fprintf(fc.f, "]");
    }
    fprintf(fc.f, "]");
    fprintf(fc.f, ",\"per_reader_reqs\":[");
    for (uint32_t r = 0; r < K; ++r)
        fprintf(fc.f, "%s%llu", r ? "," : "", static_cast<unsigned long long>(comp_reqs[r]));
    fprintf(fc.f, "]}\n");
    if (opt.check) std::fprintf(stderr, "content,result,%s\n", result);
    return (h_err == 0 && (!opt.check || std::strcmp(result, "PASS") == 0) && issuer_errs == 0 && rej == 0 && lost == 0 && !arb_failed && !co_runner.error.load(std::memory_order_acquire)) ? 0 : 2;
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
        else if (a == "--issuer") opt.issuer = need("--issuer");
        else if (a == "--parts") opt.parts_arg = need("--parts");
        else if (a == "--workload") opt.workload = need("--workload");
        else if (a == "--pattern") opt.pattern = need("--pattern");
        else if (a == "--consumer") opt.consumer = need("--consumer");
        else if (a == "--out") opt.out_path = need("--out");
        else if (a == "--n") opt.gemm_n = static_cast<int>(xmem::u64_in(need("--n"), "--n", 128, 16384));
        else if (a == "--readers") opt.readers = static_cast<uint32_t>(xmem::u64_in(need("--readers"), "--readers", 1, 16));
        else if (a == "--batch") opt.batch = static_cast<uint32_t>(xmem::u64_in(need("--batch"), "--batch", 1, 128));
        else if (a == "--depth") opt.depth = static_cast<uint32_t>(xmem::u64_in(need("--depth"), "--depth", 1, 16));
        else if (a == "--req_bytes") opt.req_bytes = static_cast<uint32_t>(xmem::u64_in(need("--req_bytes"), "--req_bytes", 4096, MAX_TRANSFER));
        else if (a == "--delay_us") opt.delay_us = xmem::u64_in(need("--delay_us"), "--delay_us", 0, 10000);
        else if (a == "--dur_ms") opt.dur_ms = xmem::u64_in(need("--dur_ms"), "--dur_ms", 50, 60000);
        else if (a == "--warm_ms") opt.warm_ms = static_cast<uint32_t>(xmem::u64_in(need("--warm_ms"), "--warm_ms", 0, 10000));
        else if (a == "--dma_payload") opt.dma_payload = (xmem::u64_in(need("--dma_payload"), "--dma_payload", 0, 1) != 0);
        else if (a == "--seed_ssd") opt.seed_ssd = (xmem::u64_in(need("--seed_ssd"), "--seed_ssd", 0, 1) != 0);
        else if (a == "--check") opt.check = (xmem::u64_in(need("--check"), "--check", 0, 1) != 0);
        else if (a == "--check_nonzero_pct") opt.check_nonzero_pct = static_cast<unsigned>(xmem::u64_in(need(a.c_str()), "--check_nonzero_pct", 0, 100));
        else if (a == "--check_ambiguous_pct") opt.check_ambiguous_pct = static_cast<unsigned>(xmem::u64_in(need(a.c_str()), "--check_ambiguous_pct", 0, 100));
        else if (a == "--co_gemm") opt.co_gemm = (xmem::u64_in(need("--co_gemm"), "--co_gemm", 0, 1) != 0);
        else throw std::invalid_argument("unknown arg: " + a);
    }
    if (opt.mode == "mps_gemm") return run_mps_gemm(opt.gemm_n, opt.dur_ms, opt.out_path);
    if (opt.mode == "readers") {
        if (!opt.parts_arg.empty()) {
            std::vector<std::string> raw_parts;
            size_t pos = 0;
            while (pos <= opt.parts_arg.size()) {
                const size_t c = opt.parts_arg.find(',', pos);
                const std::string s = opt.parts_arg.substr(pos, c == std::string::npos ? c : c - pos);
                if (!s.empty()) raw_parts.push_back(s);
                if (c == std::string::npos) break;
                pos = c + 1;
            }
            if (raw_parts.size() > xmem::DRIVES)
                throw std::invalid_argument("too many partitions in --parts (max DRIVES)");
            opt.parts = xmem::checked_parts(raw_parts);
        } else if (!xmem::env_str("ARB_PART").empty()) {
            opt.parts = xmem::checked_parts(xmem::env_list("ARB_PART"));
        }
        opt.nvme_bdf = xmem::env_str("XMEM_NVME");
        opt.rate_gbps = xmem::env_f64("ARB_RATE_GBPS", 0, 0);
        opt.idle_ns = xmem::env_f64("ARB_IDLE_US", 0, 0) * 1e3;
        opt.idle_spin_ns = xmem::env_f64("ARB_IDLE_SPIN_US", opt.idle_ns / 1e3, 0) * 1e3;
        opt.max_conn = xmem::env_str("CUDA_DEVICE_MAX_CONNECTIONS");
        opt.arb_queues = static_cast<unsigned>(xmem::env_u64("ARB_QUEUES", 6, 1, 64));
        opt.arb_qdepth = static_cast<unsigned>(xmem::env_u64("ARB_QDEPTH", 63, 1, xmem::IDS));
        opt.flush = xmem::env_u64("ARB_FLUSH", 1, 0, 1) != 0;
        opt.emu_drives = static_cast<unsigned>(xmem::env_u64("EMU_DRIVES", 1, 1, xmem::DRIVES));
        opt.emu_slow = xmem::env_f64("EMU_SLOW", 1, 1);
        opt.reader_drive = xmem::env_u64("ARB_READER_DRIVE", 0, 0, 1) != 0;
        // one arbiter thread per drive unless set; each serves readers r = w, w + W, ... on its own queues of every drive
        const size_t per_drive = opt.issuer == "nvme" ? std::min<size_t>(opt.parts.size(), opt.readers) : 1;
        const unsigned workers = static_cast<unsigned>(xmem::env_u64("ARB_WORKERS", std::max<size_t>(per_drive, 1), 1, opt.readers));
        opt.arb_cpus = cli::cpus("ARB_CORES", workers);
        opt.arb_cpus.resize(workers);
        return run_readers(opt);
    }
    throw std::invalid_argument("unknown mode: " + opt.mode);
}

}  // namespace

int main(int argc, char** argv)
{
    return xmem::guarded("bench_multireader", entry, argc, argv);
}
