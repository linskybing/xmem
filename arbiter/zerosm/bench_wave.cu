// bench_wave: the zero-SM read path with waves the GPU sizes, on one drive, every payload word checked. A deciding kernel
// writes each wave's size and blocks; one issuer thread (WaveIssuer over MultiDriveCpuP2P) reads them from mapped memory,
// issues NVMe reads into VRAM by P2P and publishes done[w] behind the GPU write flush; each wave's consumer, released by
// done[w] on its stream, checks every word against a reference copy of the blocks read through Linux before the run
// (wave_check.cuh). No GPU thread waits; no kernel but the deciding and consuming ones runs during the window.
// WAVE_RELAY=1, the relay arm (wave_relay.h): the same waves and check, but the CQs are in VRAM, a stream waits on their
// entries and writes done[w], and each consumer checks the status and phase of its wave's entries before its payload.
// env: ARB_PART (one partition), XMEM_NVME, ARB_QUEUES (1), ARB_QDEPTH (63), ARB_CORE (issuer CPU; else the last one
//      allowed), ARB_FLUSH (1; 0: no GPU write flush), ARB_TIMEOUT_MS (1000), WAVE_SLOTS (16), WAVE_BATCH (32),
//      WAVE_CTAS (one warp per batch position: 4 at the defaults) x WAVE_THREADS (256) per consumer, WAVE_BLOCKS (4096
//      reference blocks of 4 KiB, an odd number of pages apart: at a power-of-two distance the drive itself is slower),
//      WAVE_SPAN_GIB (128), WAVE_SECS (10), WAVE_PAYLOAD (1; 0: the consumer checks the header only, to time the path
//      without the check; the summary then says check=off), WAVE_NAP_US (0: an idle host thread yields; else it sleeps
//      this long: less CPU, later pickup of completions and free slots, so fewer reads and longer waves), WAVE_EARLY
//      (sensitivity: 1 = a consumer released when its requests are written, before done; 2 = released by the previous
//      wave's done; either way its slot is retired on a stream of its own after it and done, the slot's poison written
//      again over a late DMA, so the next consumer never waits for done; needs ARB_FLUSH=1), WAVE_RELAY (0; 1: the relay arm, without WAVE_EARLY; a queue
//      then carries one wave at a time, so ARB_QUEUES bounds the waves in flight: compare the arms at WAVE_SLOTS =
//      ARB_QUEUES; ARB_FLUSH=1 asks the stream wait to flush where the GPU can, flush= says whether it does;
//      ARB_TIMEOUT_MS is a wave's deadline)
// out: "tl <epoch s> <completions> <submitted> <in flight>" every 100 ms; after the run "lw <epoch s> <n> <p50 us> <p99 us>"
//      (release latency per second of publication) and "summary check=pass|fail io=ok|fail key=value ...". io=ok: the run
//      drained, every issued word compared, the flush as asked (flushes > 0, or 0 with ARB_FLUSH=0), no timeout, failed
//      wave, bad request, refusal, header, (without WAVE_EARLY) early consumer or (WAVE_EARLY) wrong word in a recycled
//      slot (its poison rewrite or ordering failed). check=pass: io=ok and no stale or wrong word (WAVE_EARLY: stale
//      words seen in a recycled slot). Stale and wrong words also by wave: cold (s <= WAVE_SLOTS, wave 0's poison) and
//      recycled. rc 0 when the run ends with its summary, whatever the check says; 2 on an error (a reference block that
//      is zero or not distinct is one: the check could pass by chance; WAVE_EARLY without ARB_FLUSH=1 is another).
//      arm=done|relay; host_cq_reads: CQ entries the host loaded (relay arm: none, or io=fail); cqe_status, cqe_phase:
//      the entries a relay consumer found with an error status or another lap's phase (any: io=fail). Relay arm: "tl"
//      counts a completion once its consumer ended; a lost wave ends the run with io=fail, then the process, whose exit
//      deletes the queues.
// Two latencies, up to SAMPLES waves spread evenly over WAVE_SECS; the consumer stamps the GPU clock at its start, the issuer
// thread the host clock, mapped by pings before and after. lat_*: from right after the poll that published the wave (not in
// the relay arm, whose done the host does not write). wave_*, both arms: from the start of the poll that issued the wave's
// last command. The relay arm's consumer is launched after that poll, by a thread that may be in its WAVE_NAP_US: with a
// nap near the drive's latency, wave_* shows the nap.
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../bench/latency.h"
#include "core/threads.h"
#include "core/cuda_raii.h"
#include "sched/extent.h"
#include "issue/nvme_p2p_issuer.h"
#include "zerosm/wave_check.cuh"
#include "zerosm/wave_done.h"
#include "zerosm/wave_issuer.h"
#include "xmem/options.h"
#include "xmem/core/unique_fd.h"
#include "zerosm/zerosm_channel.h"

using namespace xmem::arbiter;
using namespace xmem::arbiter::wave_check;

namespace {

constexpr uint32_t SAMPLES = 1 << 16;  // release-latency samples per run
constexpr double MIN_SAMPLE_GAP_NS = 1e5;
constexpr double TL_NS = 100e6;

std::string one_part()
{
    const std::vector<std::string> p = xmem::checked_parts(xmem::env_list("ARB_PART"));
    if (p.size() != 1) throw std::invalid_argument("ARB_PART: one partition");
    return p[0];
}

struct Options {
    std::string part = one_part(), nvme = xmem::env_str("XMEM_NVME");
    unsigned queues = unsigned(xmem::env_u64("ARB_QUEUES", 1, 1, 64)), qdepth = unsigned(xmem::env_u64("ARB_QDEPTH", 63, 1, xmem::IDS));
    unsigned core = cli::cpus("ARB_CORE", 1)[0];
    bool flush = xmem::env_u64("ARB_FLUSH", 1, 0, 1) != 0;
    double timeout_ns = double(xmem::env_u64("ARB_TIMEOUT_MS", 1000, 1, 60000)) * 1e6;
    uint32_t slots = uint32_t(xmem::env_u64("WAVE_SLOTS", 16, 2, 4096)), batch = uint32_t(xmem::env_u64("WAVE_BATCH", 32, 2, 1024));
    uint32_t threads = uint32_t(xmem::env_u64("WAVE_THREADS", 256, 32, 1024));
    uint32_t ctas = uint32_t(xmem::env_u64("WAVE_CTAS", (uint64_t{batch} * 32 + threads - 1) / threads, 1, 1024));
    uint32_t blocks = uint32_t(xmem::env_u64("WAVE_BLOCKS", 4096, 1, 1 << 20));
    uint64_t span_gib = xmem::env_u64("WAVE_SPAN_GIB", 128, 1, 1 << 20), secs = xmem::env_u64("WAVE_SECS", 10, 1, 3600);
    unsigned early = unsigned(xmem::env_u64("WAVE_EARLY", 0, 0, 2));
    bool payload = xmem::env_u64("WAVE_PAYLOAD", 1, 0, 1) != 0;
    unsigned nap_us = unsigned(xmem::env_u64("WAVE_NAP_US", 0, 0, 1000));
    bool relay = xmem::env_u64("WAVE_RELAY", 0, 0, 1) != 0;
};

cudaStream_t rt(CUstream s) { return reinterpret_cast<cudaStream_t>(s); }

// The GPU clock minus the host's (ns), from the ping with the shortest round trip, and that round trip.
struct Offset { double host_ns, off_ns, rtt_ns; };
Offset clock_offset(CUstream st)
{
    constexpr uint32_t ROUNDS = 200;
    PinnedHostGuard<uint64_t> flag(1, cudaHostAllocMapped), at(ROUNDS + 1, cudaHostAllocMapped);
    flag.ptr[0] = 0, at.ptr[0] = 0;
    uint64_t *d_flag, *d_at;
    check_rt(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_flag), flag.ptr, 0), "ping flag");
    check_rt(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_at), at.ptr, 0), "ping times");
    clock_ping<<<1, 1, 0, rt(st)>>>(d_flag, d_at, ROUNDS);
    check_rt(cudaGetLastError(), "ping launch");
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f(flag.ptr[0]), got(at.ptr[0]);
    Offset best{0, 0, 1e18};
    for (uint32_t i = 1; i <= ROUNDS; i++) {
        const double t0 = cli::now_ns();
        f.store(i, cuda::memory_order_release);
        while (got.load(cuda::memory_order_acquire) < i)
            if (cli::now_ns() - t0 > 1e9) {  // e.g. no SM free beside a co-runner
                f.store(~0ull, cuda::memory_order_release);  // ends the kernel whenever it runs
                if (!drain_stream_nothrow(st, 1000)) flag.ptr = nullptr, at.ptr = nullptr;  // still queued: leave it its memory
                throw std::runtime_error("clock ping: no answer in 1 s");
            }
        const double t1 = cli::now_ns(), mid = (t0 + t1) / 2;
        if (t1 - t0 < best.rtt_ns) best = {mid, double(at.ptr[i]) - mid, t1 - t0};
    }
    check_cu(cuStreamSynchronize(st), "ping end");
    return best;
}

// The reference: block b (LBA b x stride) of the partition, read through Linux.
std::vector<uint64_t> read_reference(const Options& o, uint64_t stride, uint32_t lba_bytes)
{
    xmem::unique_fd fd(open(("/dev/" + o.part).c_str(), O_RDONLY | O_DIRECT));
    if (fd.get() < 0) throw std::runtime_error("open /dev/" + o.part + ": " + std::strerror(errno));
    PinnedHostGuard<uint64_t> buf(WORDS);  // page-aligned, as O_DIRECT needs
    std::vector<uint64_t> ref(size_t{o.blocks} * WORDS);
    for (uint32_t b = 0; b < o.blocks; b++) {
        if (pread(fd.get(), buf.ptr, PAGE, off_t(b * stride * lba_bytes)) != PAGE)
            throw std::runtime_error("reference read of block " + std::to_string(b) + ": " + std::strerror(errno));
        std::memcpy(&ref[size_t{b} * WORDS], buf.ptr, PAGE);
    }
    return ref;
}

// Zero blocks, and blocks equal to another, in the reference: either lets a misdirected read pass.
std::pair<uint32_t, uint32_t> zero_and_distinct(const std::vector<uint64_t>& ref, uint32_t blocks)
{
    const auto blk = [&](uint32_t b) { return &ref[size_t{b} * WORDS]; };
    uint32_t zero = 0, distinct = blocks ? 1 : 0;
    std::vector<uint32_t> order(blocks);
    for (uint32_t b = 0; b < blocks; b++) {
        order[b] = b;
        zero += std::all_of(blk(b), blk(b) + WORDS, [](uint64_t w) { return w == 0; });
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return std::memcmp(blk(a), blk(b), PAGE) < 0; });
    for (uint32_t i = 1; i < blocks; i++) distinct += std::memcmp(blk(order[i - 1]), blk(order[i]), PAGE) != 0;
    return {zero, distinct};
}

// Relay arm, R4: the deciding and the consuming kernel run once, on scratch words, before any wait is parked.
void warm(WaveChannel& ch, const Options& o)
{
    CuDevicePtrGuard scratch((NCOUNT + 3) * 8);  // counts; a writer's k, s and claim counters
    check_cu(cuMemsetD8(scratch.ptr, 0, (NCOUNT + 3) * 8), "warm scratch");
    unsigned long long* p = reinterpret_cast<unsigned long long*>(scratch.ptr);
    const WaveWriter none{nullptr, reinterpret_cast<uint32_t*>(p + NCOUNT), reinterpret_cast<uint64_t*>(p + NCOUNT + 1),
                          reinterpret_cast<uint32_t*>(p + NCOUNT + 2), 0, 0};  // batch 0: no request
    decide<<<1, std::min(o.batch, 256u), 0, rt(ch.comp_stream())>>>(none, o.blocks, 0, o.slots);
    check_rt(cudaGetLastError(), "warm decide");
    consume<<<o.ctas, o.threads, 0, rt(ch.comp_stream())>>>(ch.view(0), nullptr, nullptr, o.batch, o.slots, o.blocks, 0, p, nullptr, -1, false);
    check_rt(cudaGetLastError(), "warm consume");
    check_cu(cuStreamSynchronize(ch.comp_stream()), "warm");
}

// Relay: NoRelay (the host publishes done) or CqRelay<RelayOps>.
template <class Relay> int run(const Options& o)
{
    constexpr bool RELAY = !std::is_same_v<Relay, NoRelay>;
    if (RELAY && o.early) throw std::invalid_argument("WAVE_EARLY is a sensitivity arm of the default path, not of WAVE_RELAY=1");
    if (o.early && !o.payload) throw std::invalid_argument("WAVE_EARLY needs WAVE_PAYLOAD=1: it shows what the payload check sees");
    if (o.early && !o.flush) throw std::invalid_argument("WAVE_EARLY needs ARB_FLUSH=1: its power is shown with the flush on");
    const PrimaryContext cuda;
    const CUdevice dev = cuda.dev;
    const CUcontext ctx = cuda.ctx;
    if (RELAY && !device_can(CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR))
        throw std::runtime_error("WAVE_RELAY=1: the GPU cannot wait for a phase bit of 0 (CU_STREAM_WAIT_VALUE_NOR)");
    const bool flush = o.flush && (!RELAY || device_can(CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES));

    const uint64_t words = uint64_t{o.slots} * o.batch * WORDS;
    const xmem::vram_block ext = xmem::alloc_p2p_vram(words * 8);  // the wave slots' payload; freed after the drive's queues
    HeldParts held({o.part});
    MultiDriveCpuP2P md(held, o.nvme, o.queues, o.qdepth, 0, RELAY ? Memory::vram : Memory::host);
    if (!o.flush) md.skip_flush_for_timing();
    md.add_tenant_extent(0, ext, md.min_part_lbas());
    const uint32_t lba_bytes = md.lba_bytes(), per_page = PAGE / lba_bytes;
    const uint64_t span = std::min<uint64_t>(o.span_gib * (1ull << 30) / lba_bytes, md.min_part_lbas());
    const uint64_t pages = per_page ? span / o.blocks / per_page : 0, stride = pages ? ((pages - 1) | 1) * per_page : 0;
    if (!stride) throw std::invalid_argument("WAVE_BLOCKS of 4 KiB do not fit in WAVE_SPAN_GIB of the partition");

    const std::vector<uint64_t> ref = read_reference(o, stride, lba_bytes);
    const auto [ref_zero, ref_distinct] = zero_and_distinct(ref, o.blocks);
    std::printf("reference blocks=%u zero=%u distinct=%u\n", o.blocks, ref_zero, ref_distinct);
    if (ref_zero || ref_distinct < o.blocks - o.blocks / 1000)  // >= 99.9 % distinct
        throw std::runtime_error("reference: zero or repeated blocks, the check could pass by chance");
    CuDevicePtrGuard d_ref(ref.size() * 8), d_cnt(2 * NCOUNT * 8), d_start(size_t{SAMPLES} * 8);
    check_cu(cuMemcpyHtoD(d_ref.ptr, ref.data(), ref.size() * 8), "reference copy");
    check_cu(cuMemsetD8(d_cnt.ptr, 0, 2 * NCOUNT * 8), "counts");  // the cold waves', then the recycled ones'
    check_cu(cuMemsetD8(d_start.ptr, 0, size_t{SAMPLES} * 8), "start stamps");
    uint64_t* slot_words = reinterpret_cast<uint64_t*>(ext.ptr);
    poison_words<<<64, 256>>>(slot_words, 0, words, 0);
    check_rt(cudaDeviceSynchronize(), "poison");

    Extents ex(lba_bytes, md.max_transfer());
    std::vector<uint64_t> bus(ext.len / GPU_PAGE);
    for (size_t pg = 0; pg < bus.size(); pg++) bus[pg] = ext.ptr + pg * GPU_PAGE;
    ex.add(Extent{0, ext.len, std::move(bus)});
    ex.drive(0, DriveExtent{0, span});

    WaveChannel ch(o.batch, o.slots, 0, RELAY ? md.queues() : 0);
    StreamGuard ping(CU_STREAM_NON_BLOCKING);
    EventGuard decided(CU_EVENT_DISABLE_TIMING);
    WaveDone wd(ch.slots(), o.slots, o.batch, md.queues(), md.depth());
    std::optional<RelayOps> ops;
    std::optional<Relay> relay;
    if constexpr (RELAY) {
        ops.emplace(RelayOps{ch, md.cq_device(), md.cq_entries(), flush});
        relay.emplace(*ops, md.queues(), md.cq_entries());
        relay->start([&] { warm(ch, o); });
    }
    WaveIssuer<MultiDriveCpuP2P, Relay> wi(wd, ch.requests(0), o.batch, o.slots, ex, 0, md, o.timeout_ns, relay ? &*relay : nullptr);
    std::vector<double> pub_at(SAMPLES, 0), sent_at(SAMPLES, 0);
    std::vector<uint64_t> sample_s(SAMPLES, 0);  // the sampled waves, in order
    std::atomic<uint32_t> sampled{0};
    std::atomic<uint64_t> launched{0};
    std::atomic<bool> stop{false}, failed{false};
    std::string error;

    const auto idle = [&] {  // a host thread with nothing to do
        if (o.nap_us) std::this_thread::sleep_for(std::chrono::microseconds(o.nap_us));
        else std::this_thread::yield();
    };
    if (o.nap_us) prctl(PR_SET_TIMERSLACK, 1000);  // the issuer thread inherits it
    const Offset before = clock_offset(ping.s);
    std::thread issuer([&] {
        try {
            cli::pin_to(o.core);
            check_cu(cuCtxSetCurrent(ctx), "issuer context");  // then only the flush, or the relay's stream operations
            uint32_t next = 0, sent = 0;  // the next sample to stamp: published, issued
            double next_tl = cli::now_ns() + TL_NS;
            while (!stop.load(std::memory_order_acquire) || wd.published() < launched.load(std::memory_order_acquire)) {
                const double now = cli::now_ns();
                const bool worked = wi.poll(now);
                const uint32_t n = sampled.load(std::memory_order_acquire);
                for (; sent < n && wi.sent() >= sample_s[sent]; sent++) sent_at[sent] = now;  // the poll's start, before its doorbell
                if constexpr (!RELAY)  // the relay arm's consumer starts before the host sees the wave published
                    for (; next < n && wd.published() >= sample_s[next]; next++) pub_at[next] = cli::now_ns();
                if (!worked) idle();
                if (now >= next_tl) {
                    next_tl += TL_NS;
                    std::printf("tl %.3f %llu %llu %llu\n", std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(),
                                wi.taken(), wi.issued(), wi.issued() - wi.taken());
                    std::fflush(stdout);
                }
            }
        } catch (const std::exception& e) {
            error = e.what();
            failed.store(true, std::memory_order_release);
        }
    });

    const auto decide_wave = [&](const WaveWriter& wv, CUstream st) {
        decide<<<1, std::min(o.batch, 256u), 0, rt(st)>>>(wv, o.blocks, stride, o.slots);
        return cudaGetLastError();
    };
    const double t0 = cli::now_ns(), end = t0 + double(o.secs) * 1e9;
    const double gap = std::max(double(o.secs) * 1e9 / SAMPLES, MIN_SAMPLE_GAP_NS);
    const double epoch0 = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - t0 / 1e9;
    double next_sample = t0;
    const auto consume_wave = [&](uint64_t s, int64_t stamp) {
        if (o.early) {  // the sensitivity arms: the consumer may read before its data land
            check_cu(cuEventRecord(decided.e, ch.sub_stream()), "decided");
            check_cu(cuStreamWaitEvent(ch.comp_stream(), decided.e, 0), "wait decided");
            if (o.early == 2 && s > 1) ch.begin_compute(s - 1);
        } else {
            ch.begin_compute(s);
        }
        unsigned long long* counts = reinterpret_cast<unsigned long long*>(d_cnt.ptr) + (s > o.slots ? NCOUNT : 0);
        consume<<<o.ctas, o.threads, 0, rt(ch.comp_stream())>>>(ch.view(s), reinterpret_cast<const uint64_t*>(d_ref.ptr), slot_words, o.batch,
                                                              o.slots, o.blocks, stride, counts,
                                                              reinterpret_cast<unsigned long long*>(d_start.ptr), stamp, o.payload);
        check_rt(cudaGetLastError(), "consumer launch");
        if (!o.early)
            ch.end_compute(s);
        else  // used[w] only after done[w]; a DMA that landed after this consumer wrote its poison must not read as wrong
            ch.retire(s, [&](CUstream st) {
                poison_words<<<o.ctas, o.threads, 0, rt(st)>>>(slot_words, (s % o.slots) * o.batch * WORDS, uint64_t{o.batch} * WORDS, s);
                return cudaGetLastError();
            });
        launched.store(s, std::memory_order_release);
    };
    try {
        uint32_t stamped = 0;    // samples whose consumer is enqueued
        uint64_t consumers = 0;  // waves whose consumer is enqueued: at once, in the relay arm after the relay's done write
        for (double now = t0; (now < end || consumers < ch.launched()) && !failed.load(std::memory_order_acquire); now = cli::now_ns()) {
            const bool launch = now < end && ch.can_launch();
            if (launch) {  // sampled before its launch, so the issuer knows the wave before it can publish it
                if (const uint32_t n = sampled.load(std::memory_order_relaxed); n < SAMPLES && cli::now_ns() >= next_sample) {
                    sample_s[n] = ch.launched() + 1, next_sample += gap;
                    sampled.store(n + 1, std::memory_order_release);
                }
                ch.launch_wave(decide_wave);  // can_launch() holds: only this thread launches
            }
            const bool consumer = consumers < ch.launched() && ch.can_compute(consumers + 1);
            if (consumer) {
                const bool stamp = stamped < sampled.load(std::memory_order_relaxed) && sample_s[stamped] == consumers + 1;
                consume_wave(++consumers, stamp ? int64_t(stamped++) : -1);
            }
            if (!launch && !consumer) idle();
        }
    } catch (const std::exception& e) {  // end the issuer thread before the objects it uses
        launched.store(0), stop.store(true);
        issuer.join();
        if (!RELAY) throw;
        std::fprintf(stderr, "bench_wave: %s\n", e.what());  // a wait may be parked: no CUDA free, as at the end
        std::_Exit(2);
    }
    const double window_s = (cli::now_ns() - t0) / 1e9;
    stop.store(true, std::memory_order_release);
    const uint64_t waves = launched.load();
    const double drain_end = cli::now_ns() + 2 * o.timeout_ns + 5e9;
    while (wd.published() < waves && !failed.load() && cli::now_ns() < drain_end) std::this_thread::yield();
    const bool drained = wd.published() >= waves;
    if (!drained) launched.store(0);  // the issuer thread ends; ~WaveChannel fails and releases the unpublished waves
    issuer.join();
    if (!drained && error.empty()) error = "waves_not_published";
    if (drained) {
        drain_stream_nonblocking(ch.comp_stream());
        drain_stream_nonblocking(ch.sub_stream());
    }
    Offset after = before;
    bool ping_after = false;  // false: the run's drift is unknown, `before` maps every sample
    if (drained) try {
            after = clock_offset(ping.s), ping_after = true;
        } catch (const std::exception&) {
        }

    std::vector<unsigned long long> by_wave(2 * NCOUNT), cnt(NCOUNT), start(SAMPLES);
    check_cu(cuMemcpyDtoH(by_wave.data(), d_cnt.ptr, 2 * NCOUNT * 8), "counts back");
    const unsigned long long *cold = by_wave.data(), *rec = cold + NCOUNT;
    for (unsigned c = 0; c < NCOUNT; c++) cnt[c] = cold[c] + rec[c];
    check_cu(cuMemcpyDtoH(start.data(), d_start.ptr, size_t{SAMPLES} * 8), "stamps back");
    std::vector<double> wave_us;  // the start of the poll that issued its last command (host, mapped) -> consumer start, us: both arms
    std::vector<double> lat;  // done published (host, mapped to the GPU clock) -> consumer start (GPU clock), us
    std::vector<std::vector<double>> per_s(size_t(window_s) + 32);  // by second of publication since the start
    const double slope = after.host_ns > before.host_ns ? (after.off_ns - before.off_ns) / (after.host_ns - before.host_ns) : 0;
    const auto since = [&](uint32_t i, double at) { return (double(start[i]) - at - before.off_ns - slope * (at - before.host_ns)) / 1e3; };
    for (uint32_t i = 0; i < sampled.load(); i++)
        if (start[i] && sent_at[i] > 0) wave_us.push_back(since(i, sent_at[i]));
    for (uint32_t i = 0; i < sampled.load(); i++)
        if (start[i] && pub_at[i] > 0) {
            lat.push_back(since(i, pub_at[i]));
            per_s[std::min(per_s.size() - 1, size_t(std::max(0.0, pub_at[i] - t0) / 1e9))].push_back(lat.back());
        }
    for (size_t k = 0; k < per_s.size(); k++)
        if (!per_s[k].empty())
            std::printf("lw %.0f %zu %.2f %.2f\n", epoch0 + t0 / 1e9 + double(k), per_s[k].size(), xmem::bench::quantile(per_s[k], 1, 2), xmem::bench::quantile(per_s[k], 99, 100));

    const unsigned long long compared = cnt[OK] + cnt[STALE] + cnt[WRONG], expected = o.payload ? wi.issued() * WORDS : 0;
    const bool all_compared = waves > 0 && compared == expected;
    const bool flush_as_asked = (md.flushes() > 0) == (flush && !RELAY);  // the relay arm's flush is its stream's
    const bool cq_as_asked = !RELAY || md.cq_reads() + cnt[CQ_STATUS] + cnt[CQ_PHASE] == 0;
    const bool io = drained && error.empty() && all_compared && flush_as_asked && cq_as_asked &&
                    cnt[HEADER] + cnt[FAILED] + cnt[REQ] + wi.timeouts() + wi.refused() + (o.early ? rec[WRONG] : cnt[EARLY]) == 0;
    const bool pass = io && (o.early ? rec[STALE] > 0 : cnt[STALE] + cnt[WRONG] == 0);
    std::printf("summary check=%s io=%s early=%u flush=%d slots=%u batch=%u ctas=%u threads=%u qd=%u queues=%u blocks=%u "
                "ref_zero=%u ref_distinct=%u "
                "stride_lbas=%llu lba_bytes=%u waves=%llu secs=%.2f commands=%llu words_compared=%llu words_expected=%llu "
                "gib_s=%.3f ok=%llu stale=%llu wrong=%llu stale_cold=%llu stale_recycled=%llu wrong_cold=%llu wrong_recycled=%llu "
                "ambiguous=%llu consumer_early=%llu header=%llu "
                "failed_waves=%llu bad_req=%llu refused=%llu timeouts=%llu late=%llu flushes=%llu lat_n=%zu lat_min_us=%.2f "
                "lat_p50_us=%.2f lat_p99_us=%.2f lat_max_us=%.2f ping_rtt_us=%.2f/%.2f ping_after=%d drift_ns=%.0f "
                "wave_n=%zu wave_p50_us=%.2f wave_p99_us=%.2f arm=%s host_cq_reads=%llu cqe_status=%llu cqe_phase=%llu%s%s\n",
                !o.payload ? "off" : pass ? "pass" : "fail", io ? "ok" : "fail", o.early, int(flush), o.slots, o.batch, o.ctas, o.threads, o.qdepth,
                o.queues, o.blocks, ref_zero, ref_distinct,
                (unsigned long long) stride, lba_bytes, (unsigned long long) waves, window_s, wi.issued(), compared, expected,
                double(wi.issued()) * PAGE / window_s / double(1ull << 30), cnt[OK], cnt[STALE], cnt[WRONG], cold[STALE], rec[STALE],
                cold[WRONG], rec[WRONG], cnt[AMBIGUOUS],
                cnt[EARLY], cnt[HEADER], cnt[FAILED], cnt[REQ], wi.refused(), wi.timeouts(), wd.late(), md.flushes(),
                lat.size(), xmem::bench::quantile(lat, 0, 1), xmem::bench::quantile(lat, 1, 2), xmem::bench::quantile(lat, 99, 100), xmem::bench::quantile(lat, 1, 1), before.rtt_ns / 1e3, after.rtt_ns / 1e3,
                int(ping_after), after.off_ns - before.off_ns, wave_us.size(), xmem::bench::quantile(wave_us, 1, 2), xmem::bench::quantile(wave_us, 99, 100), RELAY ? "relay" : "done", md.cq_reads(), cnt[CQ_STATUS], cnt[CQ_PHASE],
                error.empty() ? "" : " error=", error.c_str());
    if (RELAY && !error.empty()) {  // a wait may be parked for good, and a CUDA free would block on it
        std::fflush(stdout);
        std::_Exit(0);
    }
    return 0;
}

}  // namespace

int main()
{
    try {
        const Options o;
        return o.relay ? run<CqRelay<RelayOps>>(o) : run<NoRelay>(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_wave: %s\n", e.what());
        return 2;
    }
}
