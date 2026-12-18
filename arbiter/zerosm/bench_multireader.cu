// Multi-reader zero-SM arbiter benchmark with payload checksum verification. Flags and variables: docs/bench-multireader.md.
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

#include "../../bench/latency.h"
#include "core/threads.h"
#include "check/content_check.h"
#include "check/seed.h"
#include "core/cuda_raii.h"
#include "sched/drive_queues.h"
#include "issue/emu_issuer.h"
#include "sched/extent.h"
#include "issue/nvme_p2p_issuer.h"
#include "issue/posix_io_baseline.h"
#include "sched/ring.h"
#include "xmem/main.h"
#include "xmem/options.h"
#include "xmem/core/unique_fd.h"
#include "zerosm/zerosm_channel.h"
#include "zerosm/multireader/context.cuh"
#include "zerosm/multireader/gemm.cuh"
#include "zerosm/multireader/zerosm.cuh"
#include "zerosm/multireader/stream_submit.cuh"
#include "zerosm/multireader/cpu_sync.cuh"
#include "zerosm/multireader/persistent_2sm.cuh"

namespace {

using namespace xmem::arbiter;
using namespace xmem::arbiter::multireader;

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

void validate(const Options& opt)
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
}

// Each reader's rings (host-pinned, device-mapped) and destination extent in VRAM.
struct Buffers {
    std::vector<std::unique_ptr<MappedRings>> mrings;
    std::vector<TRings*> ring_ptrs;
    std::vector<CUdeviceptr> ring_dptrs;
    std::vector<std::unique_ptr<VramExtent>> vrams;
    std::vector<std::unique_ptr<xmem::vram_block>> p2p_vrams;
    std::vector<CUdeviceptr> ext_bases;
};

Buffers alloc_buffers(const Options& opt, uint64_t ext_bytes, bool gpu_uses_rings)
{
    const uint32_t K = opt.readers;
    Buffers b{{}, std::vector<TRings*>(K, nullptr), std::vector<CUdeviceptr>(K, 0), {}, {}, std::vector<CUdeviceptr>(K, 0)};
    for (uint32_t r = 0; r < K; ++r) {
        b.mrings.push_back(std::make_unique<MappedRings>(gpu_uses_rings));
        b.ring_ptrs[r] = b.mrings.back()->ptr;
        b.ring_dptrs[r] = b.mrings.back()->dptr;
        if (opt.issuer == "nvme") {
            b.p2p_vrams.push_back(std::make_unique<xmem::vram_block>(xmem::alloc_p2p_vram(ext_bytes)));
            if (opt.check) check_cu(cuMemsetD8(b.p2p_vrams.back()->ptr, CANARY, b.p2p_vrams.back()->len), "canary fill");
            b.ext_bases[r] = b.p2p_vrams.back()->ptr;
        } else {
            b.vrams.push_back(std::make_unique<VramExtent>(ext_bytes));
            b.ext_bases[r] = b.vrams.back()->dev.ptr;
        }
    }
    return b;
}

// Materialize CUDA kernels eagerly so lazy module loading cannot serialize behind WaitValue64.
void warm_kernels(uint64_t* d_err, uint64_t* d_ver)
{
    stream_submit_kernel<<<dim3(1), dim3(1)>>>(nullptr, 0, nullptr, nullptr, 0);
    consumer_verify_kernel<<<dim3(1), dim3(1)>>>(0, 0, 1, 1, 0, 0, 0, nullptr, nullptr, 0, d_err, d_ver);
    persistent_2sm_multireader_kernel<<<dim3(1), dim3(32)>>>(nullptr, 0, 0, nullptr, 0, nullptr, d_err, d_ver);
    check_rt(cudaDeviceSynchronize(), "warmup kernels");
}

// Per-reader request size, batch and depth; --workload qos makes reader 0 one light 4 KiB request at a time.
struct Shapes {
    std::vector<uint32_t> bytes, batch, depth;
};

Shapes reader_shapes(const Options& opt, bool is_qos)
{
    const uint32_t K = opt.readers;
    Shapes s{std::vector<uint32_t>(K, opt.req_bytes), std::vector<uint32_t>(K, opt.batch), std::vector<uint32_t>(K, opt.depth)};
    if (is_qos) {
        s.bytes[0] = 4096;
        s.batch[0] = 1;
        s.depth[0] = 1;
        for (uint32_t r = 1; r < K; ++r) {
            s.bytes[r] = 131072;
            s.batch[r] = opt.batch;
            s.depth[r] = opt.depth;
        }
    }
    return s;
}

// What both paths read: options, per-reader buffers and shapes, the device counters and the co-scheduled GEMM.
struct Setup {
    const Options& opt;
    CUcontext ctx;
    MethodSpec spec;
    bool is_qos, verify_k;
    uint64_t lba_span, ext_bytes;
    Buffers& buf;
    const Shapes& sh;
    uint64_t* d_err;
    uint64_t* d_ver;
    CoGemmRunner& co_runner;
};

// What a run measured.
struct RunResult {
    double meas_s = 0.0;
    std::vector<uint64_t> comp_waves, comp_reqs;
    std::vector<std::vector<double>> lats_us;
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
};

RunResult run_linux_io(const Setup& s)
{
    const uint32_t K = s.opt.readers;
    const uint64_t lba_span = s.lba_span;
    const std::vector<uint32_t>& r_bytes = s.sh.bytes;
    const std::vector<uint32_t>& r_batch = s.sh.batch;
    const std::vector<CUdeviceptr>& ext_bases = s.buf.ext_bases;
    std::vector<uint64_t> r_lba_span, r_block_step, r_block_off, r_lba_stride;
    init_reader_lba_schedule(K, s.opt.pattern == "rand", lba_span, LBA_BYTES, r_bytes, r_batch, s.sh.depth,
                             r_lba_span, r_block_step, r_block_off, r_lba_stride);
    LinuxCpuIoResult lres = run_linux_cpu_io(
        s.ctx, s.opt.parts, K, r_batch, s.sh.depth, r_bytes, ext_bases, lba_span, r_block_step, r_block_off,
        s.opt.warm_ms, s.opt.dur_ms, s.is_qos, s.verify_k,
        [&](uint32_t r, Req* d_req_slot, uint32_t batch, CUstream st) {
            const uint64_t lba_base = r * lba_span;
            const uint64_t stride = r_batch[r];
            const uint64_t spr = r_bytes[r] / LBA_BYTES;
            const uint64_t nblks = std::max<uint64_t>(1ULL, r_lba_span[r] / spr);
            const uint64_t lba_stride = ((stride * r_block_step[r]) % nblks) * spr;
            consumer_verify_kernel<<<dim3(1), grid_threads(batch), 0, reinterpret_cast<cudaStream_t>(st)>>>(
                r, lba_base, r_lba_span[r], stride, lba_stride, 1U, 0U,
                reinterpret_cast<volatile uint64_t*>(ext_bases[r]), d_req_slot, batch, s.d_err, s.d_ver);
            check_rt(cudaGetLastError(), "linux_cpu_io consumer launch");
        },
        s.opt.co_gemm ? &s.co_runner.measure : nullptr);
    s.co_runner.finish();
    RunResult res;
    res.meas_s = lres.meas_s;
    res.comp_waves = std::move(lres.comp_waves);
    res.comp_reqs = std::move(lres.comp_reqs);
    res.lats_us = std::move(lres.lats_us);
    return res;
}

constexpr unsigned EMU_CHANNELS = 32;  // the emulated issuer's channels per drive

double delay_ns(const Options& opt) { return static_cast<double>(opt.delay_us) * 1000.0; }
double delay_slope(const Options& opt) { return (opt.delay_us > 0) ? 0.15 : 0.0; }

// One issuer per arbiter thread, and the LBA geometry they serve.
struct Issuers {
    std::unique_ptr<HeldParts> held;           // outlives the issuers below
    std::vector<std::unique_ptr<Issuer>> all;  // one per arbiter thread
    std::vector<MultiDriveCpuP2P*> nvme;       // the same, when they are the drives' issuers
    uint32_t max_xfer = MAX_TRANSFER;
    uint32_t lba_bytes = LBA_BYTES;
    uint32_t sectors_per_4k = 1;
    uint64_t lba_span = 0;
};

Issuers make_issuers(const Setup& s, unsigned W)
{
    const Options& opt = s.opt;
    Issuers is;
    is.lba_span = s.lba_span;
    if (opt.issuer != "nvme") {
        EmuP2PIssuer::Config icfg;
        icfg.channels = EMU_CHANNELS;
        icfg.max_inflight = std::max<unsigned>(4096U, opt.readers * opt.depth * opt.batch);
        icfg.base_ns = delay_ns(opt);
        icfg.ns_per_byte = delay_slope(opt);
        icfg.dma_stamp = s.verify_k || opt.dma_payload;
        icfg.dma_payload = opt.dma_payload;
        icfg.drives = opt.emu_drives;
        icfg.slow = opt.emu_slow;
        icfg.ctx = s.ctx;
        for (unsigned w = 0; w < W; ++w) is.all.push_back(std::make_unique<EmuP2PIssuer>(icfg, s.buf.ext_bases));
        return is;
    }
    is.held = std::make_unique<HeldParts>(opt.parts);
    for (unsigned w = 0; w < W; ++w) {
        auto p = std::make_unique<MultiDriveCpuP2P>(*is.held, opt.nvme_bdf, opt.arb_queues, opt.arb_qdepth, w * opt.arb_queues);
        if (!opt.flush) p->skip_flush_for_timing();
        is.nvme.push_back(p.get());
        is.all.push_back(std::move(p));
    }
    is.max_xfer = is.nvme[0]->max_transfer();
    is.lba_bytes = is.nvme[0]->lba_bytes();
    is.sectors_per_4k = LBA_BYTES / is.lba_bytes;
    is.lba_span = s.lba_span * is.sectors_per_4k;
    for (MultiDriveCpuP2P* p : is.nvme)  // every issuer: a command's extent id indexes the issuer's extents too
        for (uint32_t r = 0; r < opt.readers; ++r) p->add_tenant_extent(r, *s.buf.p2p_vrams[r], p->min_part_lbas());
    return is;
}

// Each reader's destination extent (bus address per GPU page) and its own LBA range.
Extents make_extents(const Setup& s, const Issuers& is)
{
    Extents ex(is.lba_bytes, is.max_xfer);
    for (uint32_t r = 0; r < s.opt.readers; ++r) {
        std::vector<uint64_t> bus(s.ext_bytes / GPU_PAGE);
        for (size_t pg = 0; pg < bus.size(); ++pg) bus[pg] = s.buf.ext_bases[r] + pg * GPU_PAGE;
        ex.add(Extent{r, s.ext_bytes, std::move(bus)});
        ex.drive(r, DriveExtent{r * is.lba_span, is.lba_span});
    }
    return ex;
}

// The fair queues' cost model (one class, its cost from --delay_us) and depth (one drive's queues for a thread).
Config arb_config(const Setup& s, const Issuers& is)
{
    const Options& opt = s.opt;
    Config wcfg;
    wcfg.device_rate = 32.0;
    wcfg.classes = {{xmem::NVME_READ, 131072, std::max(100.0, delay_ns(opt)), std::max(0.01, delay_slope(opt))}};
    if (!is.nvme.empty()) wcfg.depth = is.nvme[0]->min_drive_qd();
    else wcfg.depth = (s.is_qos || opt.delay_us > 0) ? EMU_CHANNELS : std::max<unsigned>(2048U, opt.readers * opt.depth * opt.batch);
    return wcfg;
}

// Per arbiter thread (its readers are its only tenants): one fair queue, or with several drives one per drive, each
// capped at wcfg.depth (one drive's queues for this thread), so no drive holds the others' slots.
struct Queues {
    std::vector<std::unique_ptr<Wfq>> wfqs;
    std::vector<std::unique_ptr<DriveQueues>> dqs;
};

Queues make_queues(const Setup& s, const Issuers& is, unsigned W)
{
    const Config wcfg = arb_config(s, is);
    const std::vector<double> weights(s.opt.readers, 1.0);
    const size_t nd = s.opt.drives();
    const uint64_t stripe_lbas = !is.nvme.empty() ? is.nvme[0]->stripe_lbas() : STRIPE_4K;
    Queues q;
    for (unsigned w = 0; w < W; ++w)
        if (nd > 1) q.dqs.push_back(std::make_unique<DriveQueues>(wcfg, weights, nd, stripe_lbas));
        else q.wfqs.push_back(std::make_unique<Wfq>(wcfg, weights));
    return q;
}

// Stops and joins the arbiter threads, at the latest when it leaves scope.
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
};

// Per thread: polls that moved a ring index (busy_polls / polls), time in polls that moved anything (as serve_live
// counts it; these issuers hold no completion), and every TIMELINE_NS its busy ns, completions per drive so far and
// commands in flight per drive.
struct alignas(64) WorkerLog { uint64_t polls = 0, busy_polls = 0; double busy_ns = 0, run_ns = 0, cpu_end_s = 0; std::vector<std::vector<double>> tl; };

double run_method(BenchCtx& b)
{
    const std::string& m = b.opt.method;
    if (m == "zerosm") return run_zerosm(b);
    if (m == "stream_submit") return run_stream_submit(b);
    if (m == "cpu_sync") return run_cpu_sync(b);
    return run_persistent_2sm(b);
}

// The arbiter threads' counters after the run.
void collect(RunResult& res, BenchCtx& b, const Issuers& is, std::vector<WorkerLog>& logs,
             const std::vector<std::vector<TenantStats>>& arb_stats, double wave_cpu_end)
{
    const unsigned W = static_cast<unsigned>(logs.size());
    res.comp_waves = std::move(b.comp_waves);
    res.comp_reqs = std::move(b.comp_reqs);
    res.lats_us = std::move(b.lats_us);
    for (const std::vector<TenantStats>& st : arb_stats)
        for (const TenantStats& t : st) res.rej += t.rejected, res.lost += t.lost;
    for (unsigned w = 0; w < W; ++w) {
        res.issuer_errs += is.all[w]->errors();
        res.busy_ratio += logs[w].polls ? static_cast<double>(logs[w].busy_polls) / logs[w].polls / W : 0.0;
        res.busy_time.push_back(logs[w].run_ns > 0 ? logs[w].busy_ns / logs[w].run_ns : 0.0);
        if (b.cpu_at_meas.size() == W + 1) res.arb_cpu_s.push_back(logs[w].cpu_end_s - b.cpu_at_meas[w + 1]);
    }
    if (!b.cpu_at_meas.empty()) res.wave_cpu_s = wave_cpu_end - b.cpu_at_meas[0];
    std::transform(logs.begin(), logs.end(), std::back_inserter(res.timeline), [](WorkerLog& lg) { return std::move(lg.tl); });
    res.workers = W;
    unsigned long long flushes = 0;  // shows which side of an ARB_FLUSH 1 / 0 pair a run was on
    for (const MultiDriveCpuP2P* p : is.nvme) flushes += p->flushes();
    if (!is.nvme.empty()) std::fprintf(stderr, "flush,%d,%llu\n", int(b.opt.flush), flushes);
}

// The arbiter path: W threads serve the readers' rings while the method runs.
RunResult run_arbiter(const Setup& s)
{
    const Options& opt = s.opt;
    const uint32_t K = opt.readers;
    const CUcontext ctx = s.ctx;
    const std::vector<TRings*>& ring_ptrs = s.buf.ring_ptrs;
    const unsigned W = static_cast<unsigned>(opt.arb_cpus.size());
    Issuers iss = make_issuers(s, W);
    const std::vector<std::unique_ptr<Issuer>>& issuers = iss.all;
    const uint32_t sectors_per_4k_shift = ctz_pow2_u32(iss.sectors_per_4k, "sectors_per_4k");
    std::vector<uint64_t> r_lba_span, r_block_step, r_block_off, r_lba_stride;
    init_reader_lba_schedule(K, opt.pattern == "rand", iss.lba_span, iss.lba_bytes, s.sh.bytes, s.sh.batch, s.sh.depth,
                             r_lba_span, r_block_step, r_block_off, r_lba_stride);
    Extents ex = make_extents(s, iss);
    Queues queues = make_queues(s, iss, W);
    std::vector<std::unique_ptr<Wfq>>& wfqs = queues.wfqs;
    std::vector<std::unique_ptr<DriveQueues>>& dqs = queues.dqs;

    std::atomic<bool> stop_arb{false};
    std::atomic<bool> arb_error{false};
    std::vector<std::vector<TenantStats>> arb_stats(W, std::vector<TenantStats>(K));  // per thread: no shared line
    const bool use_ordered = s.spec.needs_ordered_cpl;
    std::vector<CommitRing<RING_CAP>> commit_rings(use_ordered ? K : 0U);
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
            const auto loop = [&](auto& q) {  // DriveQueues (several drives) or Wfq (one queue)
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
            if (!dqs.empty())
                loop(*dqs[w]);
            else
                loop(*wfqs[w]);
            lg.cpu_end_s = thread_cpu_s(CLOCK_THREAD_CPUTIME_ID);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xmem::arbiter: arb_thread failed: %s\n", e.what());
            arb_error.store(true, std::memory_order_release);
        }
    };
    std::vector<std::thread> arb_threads;
    ArbJoiner arb_joiner(stop_arb, arb_threads);
    std::vector<clockid_t> arb_clocks(W);
    for (unsigned w = 0; w < W; ++w) {
        arb_threads.emplace_back(worker, w);
        if (pthread_getcpuclockid(arb_threads.back().native_handle(), &arb_clocks[w])) throw std::runtime_error("pthread_getcpuclockid failed");
    }

    BenchCtx b{opt, ctx, K, s.is_qos, s.verify_k, opt.issuer == "nvme", iss.lba_bytes, iss.sectors_per_4k, sectors_per_4k_shift,
               iss.lba_span, s.buf.ring_ptrs, s.buf.ring_dptrs, s.buf.ext_bases, s.sh.bytes, s.sh.batch, s.sh.depth,
               r_lba_span, r_block_step, r_block_off, r_lba_stride,
               s.d_err, s.d_ver, &arb_error, opt.co_gemm ? &s.co_runner.measure : nullptr,
               std::vector<uint64_t>(K, 0), std::vector<uint64_t>(K, 0),
               std::vector<std::vector<double>>(K),
               [&]() { arb_joiner.stop_now(); }, arb_clocks, {}};
    for (uint32_t r = 0; r < K; ++r) b.lats_us[r].reserve(16384);

    RunResult res;
    res.meas_s = run_method(b);
    const double wave_cpu_end = thread_cpu_s(CLOCK_THREAD_CPUTIME_ID);
    arb_joiner.stop_now();
    s.co_runner.finish();
    if (opt.check) {
        res.content = check_slots(b, *iss.nvme[0]);
        for (uint32_t r = 0; r < K; ++r) res.content_expected += static_cast<uint64_t>(s.sh.depth[r]) * s.sh.batch[r] * s.sh.bytes[r] / NVME_PAGE;
    }
    collect(res, b, iss, logs, arb_stats, wave_cpu_end);
    res.arb_failed = arb_error.load(std::memory_order_acquire);
    return res;
}

void print_totals(FILE* f, const Options& opt, const Shapes& sh, RunResult& res, uint64_t h_err, uint64_t h_ver, const char* result)
{
    const uint32_t K = opt.readers;
    uint64_t tot_reqs = 0, tot_bytes = 0;
    for (uint32_t r = 0; r < K; ++r) {
        tot_reqs += res.comp_reqs[r];
        tot_bytes += res.comp_reqs[r] * sh.bytes[r];
    }
    const double meas_s = res.meas_s;
    const ContentCount& content = res.content;
    const double light_p50 = xmem::bench::quantile(res.lats_us[0], 1, 2), light_p99 = xmem::bench::quantile(res.lats_us[0], 99, 100);
    fprintf(f, "{\"mode\":\"readers\",\"method\":\"%s\",\"issuer\":\"%s\",\"workload\":\"%s\",\"pattern\":\"%s\",\"consumer\":\"%s\","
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
            res.issuer_errs, static_cast<unsigned long long>(res.rej), static_cast<unsigned long long>(res.lost),
            res.busy_ratio, static_cast<unsigned long long>(content.pages), static_cast<unsigned long long>(res.content_expected),
            static_cast<unsigned long long>(content.differs), static_cast<unsigned long long>(content.unlanded),
            static_cast<unsigned long long>(content.unproven), static_cast<unsigned long long>(content.unreadable),
            static_cast<unsigned long long>(content.zero), static_cast<unsigned long long>(content.ambiguous), result, opt.rate_gbps);
}

void print_threads(FILE* f, const Options& opt, const RunResult& res)
{
    fprintf(f, ",\"arb_workers\":%u,\"arb_queues\":%u,\"arb_busy_time\":[", res.workers, opt.arb_queues);
    for (size_t w = 0; w < res.busy_time.size(); ++w) fprintf(f, "%s%.4f", w ? "," : "", res.busy_time[w]);
    fprintf(f, "],\"arb_cpu_s\":[");
    for (size_t w = 0; w < res.arb_cpu_s.size(); ++w) fprintf(f, "%s%.4f", w ? "," : "", res.arb_cpu_s[w]);
    fprintf(f, "],\"wave_cpu_s\":%.4f,\"idle_us\":%.1f,\"idle_spin_us\":%.1f", res.wave_cpu_s, opt.idle_ns / 1e3, opt.idle_spin_ns / 1e3);
    fprintf(f, ",\"timeline_ms\":%.0f,\"timeline\":[", TIMELINE_NS / 1e6);
    for (size_t w = 0; w < res.timeline.size(); ++w) {
        fprintf(f, "%s[", w ? "," : "");
        for (size_t i = 0; i < res.timeline[w].size(); ++i) {
            fprintf(f, "%s[", i ? "," : "");
            for (size_t c = 0; c < res.timeline[w][i].size(); ++c) fprintf(f, "%s%.0f", c ? "," : "", res.timeline[w][i][c]);
            fprintf(f, "]");
        }
        fprintf(f, "]");
    }
    fprintf(f, "]");
    fprintf(f, ",\"per_reader_reqs\":[");
    for (uint32_t r = 0; r < opt.readers; ++r)
        fprintf(f, "%s%llu", r ? "," : "", static_cast<unsigned long long>(res.comp_reqs[r]));
    fprintf(f, "]}\n");
}

// One JSON line; exit 0 only when the run had no error of any kind.
int report(const Options& opt, const Shapes& sh, RunResult& res, const uint64_t* d_err, const uint64_t* d_ver,
           double solo_gemm_tflops, const CoGemmRunner& co_runner)
{
    uint64_t h_err = 0, h_ver = 0;
    check_rt(cudaMemcpy(&h_err, d_err, sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy d_err");
    check_rt(cudaMemcpy(&h_ver, d_ver, sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy d_ver");
    const char* result = opt.check ? content_result(res.content, res.content_expected, opt.check_nonzero_pct, opt.check_ambiguous_pct) : "off";
    FILE* raw = opt.out_path.empty() ? stdout : fopen(opt.out_path.c_str(), "w");
    if (!raw) throw std::runtime_error("open out_path failed");
    FileCloser fc{raw, !opt.out_path.empty()};
    print_totals(fc.f, opt, sh, res, h_err, h_ver, result);
    if (opt.co_gemm) {
        const double pct = (solo_gemm_tflops > 0.0) ? (100.0 * co_runner.tflops / solo_gemm_tflops) : 0.0;
        fprintf(fc.f, ",\"solo_gemm_tflops\":%.3f,\"co_gemm_tflops\":%.3f,\"gemm_retain_pct\":%.2f",
                solo_gemm_tflops, co_runner.tflops, pct);
    }
    print_threads(fc.f, opt, res);
    if (opt.check) std::fprintf(stderr, "content,result,%s\n", result);
    return (h_err == 0 && (!opt.check || std::strcmp(result, "PASS") == 0) && res.issuer_errs == 0 && res.rej == 0 && res.lost == 0 &&
            !res.arb_failed && !co_runner.error.load(std::memory_order_acquire)) ? 0 : 2;
}

int run_readers(const Options& opt)
{
    validate(opt);
    const uint32_t K = opt.readers;
    const bool use_nvme = (opt.issuer == "nvme");
    const bool is_linux_io = (opt.method == "linux_cpu_io");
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
    const uint32_t max_req = is_qos ? std::max<uint32_t>(opt.req_bytes, MAX_TRANSFER) : opt.req_bytes;
    const uint64_t min_bytes = static_cast<uint64_t>(opt.depth) * opt.batch * max_req;
    const uint64_t ext_bytes = std::max<uint64_t>(EXTENT_BYTES, ((min_bytes + GPU_PAGE - 1) / GPU_PAGE) * GPU_PAGE);
    const uint64_t seed_total_lbas = lba_mode
        ? ((NVME_SEED_BYTES / LBA_BYTES) * std::max<size_t>(1, opt.parts.size()))
        : 0ULL;
    const uint64_t lba_span = lba_mode ? (seed_total_lbas / K) : EMU_LBA_SPAN_PER_READER;

    Buffers buf = alloc_buffers(opt, ext_bytes, opt.method != "cpu_sync" && !is_linux_io);
    const double solo_gemm_tflops = opt.co_gemm ? measure_solo_gemm(opt.gemm_n, 400) : 0.0;
    RtDeviceMem<uint64_t> d_err(8), d_ver(8);
    check_rt(cudaMemset(d_err.ptr, 0, 64), "memset d_err");
    check_rt(cudaMemset(d_ver.ptr, 0, 64), "memset d_ver");
    warm_kernels(d_err.ptr, d_ver.ptr);
    const Shapes sh = reader_shapes(opt, is_qos);
    CoGemmRunner co_runner(ctx, opt.gemm_n, opt.co_gemm);
    const Setup s{opt, ctx, spec, is_qos, verify_k, lba_span, ext_bytes, buf, sh, d_err.ptr, d_ver.ptr, co_runner};
    RunResult res = is_linux_io ? run_linux_io(s) : run_arbiter(s);
    return report(opt, sh, res, d_err.ptr, d_ver.ptr, solo_gemm_tflops, co_runner);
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
