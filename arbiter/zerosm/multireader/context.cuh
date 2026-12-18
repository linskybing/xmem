// bench_multireader's shared parts: limits, clocks, the consumer kernel, rings, options, run context, schedules.
#pragma once

namespace xmem::arbiter::multireader {
namespace {  // internal linkage: one program (bench_multireader.cu) includes the parts

constexpr unsigned RING_CAP = 8192;
using TRings = TenantRings<RING_CAP>;
using ReqRing = Ring<Req, RING_CAP>;
using CplRing = Ring<Cpl, RING_CAP>;
constexpr uint64_t EXTENT_BYTES = 16ULL << 20;  // 16 MiB floor per reader
constexpr uint64_t LBA_BYTES = 4096;
constexpr uint64_t EMU_LBA_SPAN_PER_READER = 1ULL << 20;  // 4 GiB emulated span per reader
constexpr uint64_t NVME_SEED_BYTES = 64ULL << 20;         // 64 MiB deterministic pattern region on raw partition
constexpr double TIMELINE_NS = 100e6;                     // each arbiter thread's counters are sampled this often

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

using cli::mono_ns;
using cli::thread_cpu_s;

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
        batch_reqs[b] = Req{tag, lba, off, r, bytes, xmem::NVME_READ};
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

}  // namespace
}  // namespace xmem::arbiter::multireader
