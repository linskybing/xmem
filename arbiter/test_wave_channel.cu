// GPU side of the per-wave done word (WaveChannel, zerosm_channel.h) with its host side (WaveDone, wave_done.h) and the
// issuer's loop (WaveIssuer, wave_issuer.h); no drive, no NVMe, no module. A reaper thread runs WaveIssuer against a fake
// drive thread that completes the requests the deciding kernel wrote, in a random order after a random delay, writing a
// 4 KiB pattern payload where each request points (mapped pinned host memory: zero-copy, not P2P; test_wave_host.h).
// The deciding kernel (several CTAs) sizes each wave: 0..batch requests, every 97th wave past batch (refused); it checks
// that the consumer of its slot's last wave has ended. The consumer checks done[w] >= s at its start, the header, err,
// every request and payload word of its wave (relay arm: and its failed CQ entries), then zeroes the payload.
//   C1-C3  three shapes, the producer 4 x slots waves ahead                                  -> 0 bad
//   C4     consumer slowed by 50 us, so the producer must wait on used[w]                     -> 0 bad
//   F1     every 50th wave's first launch fails (invalid block size) and is retried           -> 0 bad, same numbering
//   N1     completion posted, its data never land                                             -> bad payload (sensitivity)
//   N2     consumer launched without its wait on done                                         -> early start (sensitivity)
//   N3     as C4, the deciding kernels on a stream without the wait on used                   -> producer early, overwrite
//   N4     the payload lands after its completion is posted (not under sanitizers)            -> bad payload (sensitivity)
//   Q1     relay arm (wave_relay.h): 3 queues of 4 ids, CQs of 8 entries in mapped host memory that a controller thread
//          fills in arrival order with plain stores (no stream operation or kernel releases a wait) while the fake drive
//          completes out of order, within a wave and across its queues; the host reads no CQ entry (counted); both
//          kernels run once before any wait, with no kernel running (R4); each consumer's wait is enqueued after the
//          relay's done write of its wave (can_compute); the wait flush where the GPU has it. Request 0 of every 5th
//          wave completes with an error status, which flips the phase too: its consumer must count exactly that entry
//          (WaveView::relay_failed) and clean waves none, and reports it; the host adds it to err once used -> 0 bad
//   Q2     bench_wave's consumer (wave_check.cuh) on a relay wave: clean entries -> every payload word read; one with an
//          error status and one with another lap's phase -> both counted and reported, no payload word read
//   H1/H2  512 slots x 1, launches 16 / 512 waves past the last published one (H2 last: the launch-queue hang probe)
//   L1/L2  release latency, one wave in flight (L1: GPU clock, a polling warp sees done -> the consumer starts; host
//          round trip to the consumer's store; L2: a stream write-value instead of a kernel)
//   D1     a channel destroyed with waves never published returns and its unblock runs them
// usage: test_wave_channel [waves per config, 100000] [latency waves, 2000] [park us, 200]; ARB_FLUSH=0: no reaper
// flush; ARB_Q1=1: Q1 and Q2 alone. A reaper that sees no wave move for 30 s prints the slots', streams' and CQs' state first.
// Latency 0 (the sanitizer runs) skips L1, L2 and D1, whose one thread would hang there on a launch behind its own wait.
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "test_wave_host.h"
#include "wave_check.cuh"
#include "wave_relay.h"
#include "zerosm_channel.h"
#include "xmem/main.h"
#include "xmem/options.h"

using namespace xmem::arbiter;
using namespace xmem::arbiter::wave_test;

namespace {

constexpr uint32_t MAX_BATCH = 64;  // the consumer tracks a wave's tags in 64 bits
constexpr uint64_t WARMUP = 20;     // latency waves left out of the statistics
constexpr uint32_t RELAY_QUEUES = 3, RELAY_IDS = 4, RELAY_ENTRIES = 8;  // Q1: a wave of 8 spans queues

enum Bad : unsigned { EARLY, HEADER, ERR, REQ, PAYLOAD, TAGS, PRODUCER, CQ, NBAD };
const char* const BAD_NAME[NBAD] = {"early start", "header k", "err", "request", "payload word", "tags", "producer early",
                                    "failed cq entries"};

using wave_check::gtime;

// The deciding kernel: k requests of wave s for pages page0.. of the destination, each stored by the thread that claims
// it; consumed (if given): the last wave whose consumer ended, which must be >= s - slots.
__global__ void decide(WaveWriter wv, uint32_t k, uint64_t page0, unsigned long long* consumed, uint32_t slots,
                       unsigned long long* bad)
{
    if (consumed && blockIdx.x == 0 && threadIdx.x == 0 &&
        cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>(*consumed).load(cuda::memory_order_relaxed) + slots < wv.s)
        atomicAdd(&bad[PRODUCER], 1ull);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) {
        const uint32_t j = wv.claim();
        if (j < wv.batch) wv.req[j] = Req{i, lba_of(wv.s, i), (page0 + j) * PAGE, 0, PAGE, 2};
    }
    wv.close();
}

// The consumer of wave s: header, err, requests and payload of its slot's pages (after spinning spin_ns), relay arm:
// its failed CQ entries; then zeroes the pages and records that it ended.
__global__ void consume(WaveView v, uint64_t* dest, uint64_t page0, uint32_t batch, unsigned spin_ns, bool relay,
                        unsigned long long* consumed, unsigned long long* bad)
{
    __shared__ unsigned long long tags;
    __shared__ uint32_t k, seen;
    const uint32_t fails = relay ? failed_of(v.s, batch) : 0;
    if (threadIdx.x == 0) {
        if (!v.ready()) atomicAdd(&bad[EARLY], 1ull);
        for (const unsigned long long end = gtime() + spin_ns; gtime() < end;) {}
        const uint32_t want = k_of(v.s, batch), err = v.failed();
        k = v.count();
        if (k != want) atomicAdd(&bad[HEADER], 1ull);
        if (want > batch ? !err : err > fails) atomicAdd(&bad[ERR], 1ull);  // a failed completion reaches err after done
        tags = 0, seen = 0;
    }
    __syncthreads();
    if (const uint32_t n = v.relay_failed(threadIdx.x, blockDim.x)) atomicAdd(&seen, n);
    const uint32_t lane = threadIdx.x % 32, n = k > batch ? 0 : k;
    for (uint32_t j = threadIdx.x / 32; j < n; j += blockDim.x / 32) {
        const Req r = v.req[j];
        const bool ok = r.tag < n && r.lba == lba_of(v.s, r.tag) && r.offset == (page0 + j) * PAGE && r.bytes == PAGE;
        if (lane == 0 && !ok) atomicAdd(&bad[REQ], 1ull);
        if (lane == 0 && ok) atomicOr(&tags, 1ull << r.tag);
        uint64_t* p = dest + (page0 + j) * WORDS;
        for (uint32_t t = lane; t < WORDS; t += 32) {
            if (p[t] != word_of(r.lba, t)) atomicAdd(&bad[PAYLOAD], 1ull);
            p[t] = 0;
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    if (tags != (n == 64 ? ~0ull : (1ull << n) - 1)) atomicAdd(&bad[TAGS], 1ull);
    if (seen != fails) atomicAdd(&bad[CQ], 1ull);
    v.relay_report(seen);
    atomicMax(consumed, v.s);
}

// Latency: stamps its start on the GPU clock and tells the host it started.
__global__ void started(WaveView v, uint64_t* seen, unsigned long long* start_at, unsigned long long* bad)
{
    start_at[v.s] = gtime();
    if (!v.ready()) atomicAdd(&bad[EARLY], 1ull);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*seen).store(v.s, cuda::memory_order_release);
}

// Latency: one thread polls the done word of waves 1..waves (slots 0 and 1) and stamps when each turns; res: the GPU
// clock's smallest step.
__global__ void observe(uint64_t* done0, uint64_t* done1, uint64_t waves, const volatile uint64_t* stop,
                        unsigned long long* seen_at, unsigned long long* res)
{
    unsigned long long r = ~0ull, t0 = gtime();
    for (int i = 0; i < 256;)
        if (const unsigned long long t = gtime(); t != t0) r = min(r, t - t0), t0 = t, i++;
    *res = r;
    for (uint64_t s = 1; s <= waves; s++) {
        uint64_t& d = *(s % 2 ? done1 : done0);
        while (cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(d).load(cuda::memory_order_acquire) < s)
            if (*stop) return;
        seen_at[s] = gtime();
    }
}

void spin_for(double ns)
{
    for (const double end = cli::now_ns() + ns; cli::now_ns() < end;) {}
}

void launched(const char* what) { check_rt(cudaGetLastError(), what); }
cudaStream_t rt(CUstream s) { return reinterpret_cast<cudaStream_t>(s); }

template <class T> struct DevArray {
    CuDevicePtrGuard mem;
    size_t n;
    explicit DevArray(size_t count) : mem(count * sizeof(T)), n(count) { check_cu(cuMemsetD8(mem.ptr, 0, n * sizeof(T)), "zero"); }
    T* dev() const { return reinterpret_cast<T*>(mem.ptr); }
    std::vector<T> read() const
    {
        std::vector<T> out(n);
        check_cu(cuMemcpyDtoH(out.data(), mem.ptr, n * sizeof(T)), "read back");
        return out;
    }
};

struct Shape {
    const char* name;
    uint32_t slots, batch, ctas, threads;
    unsigned max_delay_us;
};
struct Arm {
    const char* name = "";
    Land land = Land::before;
    bool no_wait = false, free_producer = false;
    unsigned slow_us = 0, fail_every = 0;
    uint32_t ahead = 0;  // waves launched past the last published one (0: 4 x slots; 1 without a wait)
    bool relay = false;  // Q1
};

// Relay arm, R4: the deciding and the consuming kernel run once, on scratch words, before any wait is parked.
void warm(WaveChannel& ch, const Shape& c, uint64_t* dest)
{
    DevArray<unsigned long long> scratch(NBAD + 4);  // bad counts; a writer's k, s and claim counters; consumed
    unsigned long long* p = scratch.dev();
    const WaveWriter wv{nullptr, reinterpret_cast<uint32_t*>(p + NBAD), reinterpret_cast<uint64_t*>(p + NBAD + 1),
                        reinterpret_cast<uint32_t*>(p + NBAD + 2), c.batch, 0};
    decide<<<1, 32, 0, rt(ch.comp_stream())>>>(wv, 0, 0, nullptr, c.slots, p);
    launched("warm decide");
    consume<<<1, 256, 0, rt(ch.comp_stream())>>>(ch.view(0), dest, 0, c.batch, 0, true, p + NBAD + 3, p);  // k 0: reads no payload
    launched("warm consume");
    check_cu(cuStreamSynchronize(ch.comp_stream()), "warm");
}

// Bad counts per kind, then the requests the host read wrong and the CQ entries it read.
std::vector<unsigned long long> run(const Shape& c, uint64_t waves, const Arm& a, CUcontext ctx, bool flush)
{
    if (c.batch > MAX_BATCH) throw std::invalid_argument("batch above 64");
    const size_t words = size_t{c.slots} * c.batch * WORDS;
    PinnedHostGuard<uint64_t> dest(words, cudaHostAllocMapped);
    std::memset(dest.ptr, 0, words * sizeof(uint64_t));
    CUdeviceptr d_dest = 0;
    check_cu(cuMemHostGetDevicePointer(&d_dest, dest.ptr, 0), "destination device pointer");
    DevArray<unsigned long long> bad(NBAD), consumed(1);
    unsigned long long host_bad = 0, host_reads = 0, failed_launches = 0;
    PinnedHostGuard<std::atomic<uint32_t>> cq;  // relay arm: its CQs, which its stream waits on, outlive the channel
    CUdeviceptr d_cq = 0;
    if (a.relay) {
        const size_t words = size_t{RELAY_QUEUES} * RELAY_ENTRIES * 4;
        cq = PinnedHostGuard<std::atomic<uint32_t>>(words, cudaHostAllocMapped);
        for (size_t i = 0; i < words; i++) new (&cq.ptr[i]) std::atomic<uint32_t>(0);
        check_cu(cuMemHostGetDevicePointer(&d_cq, cq.ptr, 0), "cq device pointer");
    }
    {
        // Without a wait a consumer or producer runs at once: one wave ahead keeps it from overwriting unread headers.
        WaveChannel ch(c.batch, c.slots, a.ahead ? a.ahead : a.no_wait || a.free_producer ? 1 : 4 * c.slots,
                       a.relay ? RELAY_QUEUES : 0);
        StreamGuard free_stream(CU_STREAM_NON_BLOCKING);  // N3: deciding kernels without the wait on used
        WaveDone wd(ch.slots(), c.slots, c.batch, a.relay ? RELAY_QUEUES : 1, a.relay ? RELAY_IDS : c.slots * c.batch);
        FakeSource src(dest.ptr, c.max_delay_us, a.land, c.slots * 131 + c.batch);
        const auto launch = [&](const WaveWriter& wv, CUstream st) {
            decide<<<c.ctas, c.threads, 0, rt(a.free_producer ? free_stream.s : st)>>>(
                wv, k_of(wv.s, c.batch), (wv.s % c.slots) * c.batch, consumed.dev(), c.slots, bad.dev());
            return cudaGetLastError();
        };
        const auto invalid = [&](const WaveWriter& wv, CUstream st) {
            decide<<<1, 2048, 0, rt(st)>>>(wv, 0, 0, nullptr, c.slots, bad.dev());  // above 1024 threads: refused
            return cudaGetLastError();
        };
        std::atomic<uint64_t> consumers{0};  // the last wave whose consumer the application enqueued, for the stall report
        // The application's thread; check() throws the host side's errors.
        const auto launch_all = [&](auto&& check, const auto& reaper) {
            const double t0 = cli::now_ns();
            for (uint64_t s = 1; s <= waves; s++) {
                spin_until([&] { check(); return ch.can_launch(); }, "the reaper to publish");
                if (a.fail_every && s % a.fail_every == 0) {
                    try {
                        ch.launch_wave(invalid);
                        throw std::logic_error("an invalid launch was accepted");
                    } catch (const std::runtime_error&) {
                        failed_launches++;
                    }
                }
                if (ch.launch_wave(launch) != s) throw std::logic_error("a failed launch took a wave number");
                if (a.relay) spin_until([&] { check(); return ch.can_compute(s); }, "the relay to enqueue the wave's done write");
                if (!a.no_wait) ch.begin_compute(s);
                consume<<<1, 256, 0, rt(ch.comp_stream())>>>(ch.view(s), reinterpret_cast<uint64_t*>(d_dest),
                                                             (s % c.slots) * c.batch, c.batch, a.slow_us * 1000u, a.relay,
                                                             consumed.dev(), bad.dev());
                launched("consume");
                ch.end_compute(s);
                consumers.store(s, std::memory_order_relaxed);
            }
            spin_until([&] { check(); return wd.published() == waves; }, "the last wave");
            drain_stream_nonblocking(free_stream.s, 30000);
            drain_stream_nonblocking(ch.sub_stream(), 30000);
            drain_stream_nonblocking(ch.comp_stream(), 30000);
            const double secs = (cli::now_ns() - t0) / 1e9;
            std::printf("  %s%s: %u slots x %u, %u x %u threads, delay <= %u us: %llu waves, %llu requests, %llu failed "
                        "launches, %.2f s (%.0f waves/s)\n", c.name, a.name, c.slots, c.batch, c.ctas, c.threads,
                        c.max_delay_us, (unsigned long long) waves, reaper.requests(), failed_launches, secs, double(waves) / secs);
        };
        if (a.relay) {
            CqDev<RELAY_ENTRIES> dev(src, wd, cq.ptr, d_cq, RELAY_QUEUES, RELAY_IDS);
            RelayOps ops{ch, dev.cq_device(), RELAY_ENTRIES, flush && device_can(CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES)};
            CqRelay<RelayOps> relay(ops, RELAY_QUEUES, RELAY_ENTRIES);
            relay.start([&] { warm(ch, c, reinterpret_cast<uint64_t*>(d_dest)); });
            Reaper<CqDev<RELAY_ENTRIES>, CqRelay<RelayOps>> reaper(ch, c.batch, c.slots, wd, dev, ctx, waves, &relay, [&] {
                std::printf("  consumers enqueued to wave %llu, relay done writes to wave %llu\n",
                            (unsigned long long) consumers.load(), (unsigned long long) ch.relayed());
                dev.report();
            });
            launch_all([&] { reaper.check(), dev.check(); }, reaper);
            host_bad = dev.host_bad(), host_reads = dev.host_reads();
        } else {
            FakeDev dev(src, wd, c.slots * c.batch, flush);
            Reaper<FakeDev> reaper(ch, c.batch, c.slots, wd, dev, ctx, waves);
            launch_all([&] { reaper.check(); }, reaper);
            host_bad = dev.host_bad();
        }
    }
    std::vector<unsigned long long> out = bad.read();
    out.push_back(host_bad), out.push_back(host_reads);
    std::printf("   ");
    for (unsigned b = 0; b < NBAD; b++) std::printf(" %s %llu,", BAD_NAME[b], out[b]);
    std::printf(" host request %llu, host CQ reads %llu\n", host_bad, host_reads);
    return out;
}

// Q2: wave 1's consumer over a hand-written CQ, first clean, then with a failed and a stale entry; no wait, no drive.
bool bench_consumer()
{
    constexpr uint32_t BATCH = 4, SLOTS = 2, ENTRIES = 8, BLOCKS = 1;
    PinnedHostGuard<uint32_t> cq(size_t{ENTRIES} * 4, cudaHostAllocMapped);
    for (uint32_t i = 0; i < ENTRIES * 4; i++) cq.ptr[i] = i % 4 == 3 && i / 4 < BATCH ? xmem::CQE_PHASE : 0;
    CUdeviceptr d_cq = 0;
    check_cu(cuMemHostGetDevicePointer(&d_cq, cq.ptr, 0), "Q2 cq device pointer");
    DevArray<uint64_t> ref(size_t{BLOCKS} * WORDS), words(size_t{SLOTS} * BATCH * WORDS);
    WaveChannel ch(BATCH, SLOTS, 0, 1);
    ch.launch_wave([&](const WaveWriter& wv, CUstream st) {
        wave_check::decide<<<1, 32, 0, rt(st)>>>(wv, BLOCKS, 1, SLOTS);
        return cudaGetLastError();
    });
    check_cu(cuStreamSynchronize(ch.sub_stream()), "Q2 decide");
    ch.relay_span(1, 0, {d_cq, ENTRIES, 0, BATCH});
    const auto consumed = [&] {
        DevArray<unsigned long long> cnt(wave_check::NCOUNT);
        wave_check::consume<<<2, 64, 0, rt(ch.comp_stream())>>>(ch.view(1), ref.dev(), words.dev(), BATCH, SLOTS, BLOCKS, 1, cnt.dev(), nullptr, -1, true);
        launched("Q2 consume");
        check_cu(cuStreamSynchronize(ch.comp_stream()), "Q2 consume");
        return cnt.read();
    };
    const auto read = [](const std::vector<unsigned long long>& c) { return c[wave_check::OK] + c[wave_check::STALE] + c[wave_check::WRONG]; };
    const auto& told = ch.slots()[1].gpu.cq_bad;
    const auto clean = consumed();
    const bool quiet = clean[wave_check::CQ_STATUS] + clean[wave_check::CQ_PHASE] + told.load() == 0;
    cq.ptr[1 * 4 + 3] |= uint32_t(MEDIA_ERROR) << 17, cq.ptr[2 * 4 + 3] = 0;
    const auto bad = consumed();
    std::printf("  Q2: payload words read %llu clean, %llu failed; failed entries: status %llu, phase %llu, reported %#x\n", read(clean),
                read(bad), bad[wave_check::CQ_STATUS], bad[wave_check::CQ_PHASE], told.load());
    return quiet && read(clean) == uint64_t{wave_check::wave_k(1, BATCH)} * WORDS && read(bad) == 0 &&
           bad[wave_check::CQ_STATUS] == 1 && bad[wave_check::CQ_PHASE] == 1 && told.load() == CQ_STALE + 1;
}

struct Release { std::vector<double> rtt_us, flush_us, gpu_us; unsigned long long early = 0, res_ns = 0; };

// One wave of one request in flight; done is written park_ns after the consumer was enqueued behind its wait.
Release latency(uint64_t waves, bool kernel, double park_ns)
{
    Release r;
    WaveChannel ch(1, 2);
    WaveDone wd(ch.slots(), 2, 1, 1, 1);
    MappedAtomicU64 seen(0), stop(0);
    DevArray<unsigned long long> bad(NBAD), start_at(waves + 1), seen_at(waves + 1), res(1);
    StreamGuard obs(CU_STREAM_NON_BLOCKING);
    struct StopObserver {
        MappedAtomicU64& f;
        CUstream st;
        ~StopObserver() { f.host()->store(1, std::memory_order_release), drain_stream_nothrow(st); }
    } stop_observer{stop, obs.s};
    if (kernel) {
        cudaFuncAttributes fa;  // load them now: a lazy load waits for the spinning observer, which never ends
        check_rt(cudaFuncGetAttributes(&fa, decide), "load decide");
        check_rt(cudaFuncGetAttributes(&fa, started), "load started");
        observe<<<1, 1, 0, rt(obs.s)>>>(ch.view(0).done, ch.view(1).done, waves, reinterpret_cast<uint64_t*>(stop.dev()),
                                        seen_at.dev(), res.dev());
        launched("observe");
    }
    const char* range = kernel ? "flush/kernel" : "flush/memop";
    const auto launch = [](const WaveWriter& wv, CUstream st) {
        decide<<<1, 32, 0, rt(st)>>>(wv, 1, wv.s % 2, nullptr, 2, nullptr);
        return cudaGetLastError();
    };
    for (uint64_t s = 1; s <= waves; s++) {
        ch.launch_wave(launch);
        ch.begin_compute(s);
        if (kernel) started<<<1, 1, 0, rt(ch.comp_stream())>>>(ch.view(s), reinterpret_cast<uint64_t*>(seen.dev()), start_at.dev(), bad.dev());
        else check_cu(cuStreamWriteValue64(ch.comp_stream(), seen.dev(), s, CU_STREAM_WRITE_VALUE_DEFAULT), "seen");
        launched("started");
        ch.end_compute(s);
        spin_until([&] { return wd.open() >= 0; }, "the wave's header");
        wd.issued(0, 0, s);
        const std::vector<Taken> taken{wd.take(0, 0, 0)};
        spin_for(park_ns);
        double f0 = 0, f1 = 0;
        wd.count(taken, [&] {
            nvtxRangePushA(range);
            f0 = cli::now_ns();
            flush_peer_writes();
            f1 = cli::now_ns();
            nvtxRangePop();
        });
        spin_until([&] { return seen.host()->load(std::memory_order_acquire) == s; }, "the consumer");
        const double t = cli::now_ns();
        if (s > WARMUP) r.rtt_us.push_back((t - f1) / 1e3), r.flush_us.push_back((f1 - f0) / 1e3);
    }
    drain_stream_nonblocking(ch.sub_stream());
    drain_stream_nonblocking(ch.comp_stream());
    drain_stream_nonblocking(obs.s);
    r.early = bad.read()[EARLY];
    if (kernel) {
        const auto a = start_at.read(), b = seen_at.read();
        for (uint64_t s = WARMUP + 1; s <= waves; s++) r.gpu_us.push_back((double(a[s]) - double(b[s])) / 1e3);
        r.res_ns = res.read()[0];
    }
    return r;
}

// D1: destroyed while consumer 1 waits on done and producer 3 on used, nothing published: the destructor's unblock
// must release both, so every consumer runs before the memory goes.
bool destroy_unpublished()
{
    MappedAtomicU64 seen(0);
    DevArray<unsigned long long> bad(NBAD), start_at(4);
    const double t0 = cli::now_ns();
    {
        WaveChannel ch(1, 2, 3);  // three waves past none published
        for (uint64_t s = 1; s <= 3; s++) {
            ch.launch_wave([](const WaveWriter& wv, CUstream st) {
                decide<<<1, 32, 0, rt(st)>>>(wv, 1, wv.s % 2, nullptr, 2, nullptr);
                return cudaGetLastError();
            });
            ch.begin_compute(s);
            started<<<1, 1, 0, rt(ch.comp_stream())>>>(ch.view(s), reinterpret_cast<uint64_t*>(seen.dev()), start_at.dev(), bad.dev());
            launched("started");
            ch.end_compute(s);
        }
    }
    const uint64_t ran = seen.host()->load(std::memory_order_acquire);
    std::printf("  D1: channel destroyed with 3 waves unpublished (one drain timeout of 2 s expected): returned in %.2f s,"
                " last consumer run %llu of 3\n", (cli::now_ns() - t0) / 1e9, (unsigned long long) ran);
    return ran == 3;
}

void print_stats(const char* name, std::vector<double> v)
{
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    const auto q = [&](double p) { return v[std::min(v.size() - 1, size_t(p * double(v.size())))]; };
    std::printf("    %s (us, n %zu): min %.1f p10 %.1f p25 %.1f p50 %.1f p75 %.1f p90 %.1f p99 %.1f max %.1f mean %.1f\n",
                name, v.size(), v.front(), q(0.1), q(0.25), q(0.5), q(0.75), q(0.9), q(0.99), v.back(),
                std::accumulate(v.begin(), v.end(), 0.0) / double(v.size()));
}

uint64_t arg(int argc, char** argv, int i, uint64_t dflt)
{
    if (argc <= i) return dflt;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(argv[i], &end, 10);
    if (errno || end == argv[i] || *end) throw std::invalid_argument("usage: test_wave_channel [waves] [latency waves] [park us]");
    return v;
}

void print_device(CUdevice d)
{
    char name[128] = {};
    int order = 0, flush_opts = 0, remote_flush = 0;
    check_cu(cuDeviceGetName(name, sizeof(name), d), "device name");
    check_cu(cuDeviceGetAttribute(&order, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, d), "rdma ordering");
    check_cu(cuDeviceGetAttribute(&flush_opts, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, d), "flush options");
    check_cu(cuDeviceGetAttribute(&remote_flush, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, d), "remote flush");
    std::printf("%s: GPUDirect RDMA write ordering %d, flush options %d, wait-value flush %d\n", name, order, flush_opts,
                remote_flush);
}

int entry(int argc, char** argv)
{
    const bool q1 = xmem::env_u64("ARB_Q1", 0, 0, 1) != 0;  // Q1 and Q2 alone
    const uint64_t waves = arg(argc, argv, 1, 100000), lat = q1 ? 0 : arg(argc, argv, 2, 2000), park_us = arg(argc, argv, 3, 200);
    const bool flush = xmem::env_u64("ARB_FLUSH", 1, 0, 1) != 0;
    CUdevice d;
    CUcontext ctx;  // the reaper's too: set once at its start
    check_cu(cuInit(0), "cuInit");
    check_cu(cuDeviceGet(&d, 0), "device");
    check_cu(cuDevicePrimaryCtxRetain(&ctx, d), "context");
    check_cu(cuCtxSetCurrent(ctx), "set context");
    print_device(d);
    std::printf("reaper flush %s\n", flush ? "on" : "off (ARB_FLUSH=0)");
    int fails = 0;
    const auto expect = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; };
    const auto clean = [](const std::vector<unsigned long long>& b) { return std::all_of(b.begin(), b.end(), [](auto x) { return x == 0; }); };
    if (waves && !q1) {
        const Shape shapes[] = {{"C1", 4, 64, 4, 64, 20}, {"C2", 2, 8, 3, 32, 5}, {"C3", 16, 32, 8, 32, 50}};
        for (const Shape& c : shapes) expect(clean(run(c, waves, Arm{}, ctx, flush)), c.name);
        const uint64_t few = std::min<uint64_t>(waves, 500);
        const Shape c4{"C4", 2, 8, 3, 32, 5};
        expect(clean(run(c4, few, Arm{" slow consumer", Land::before, false, false, 50}, ctx, flush)), "C4 the producer waits on used[w]");
        expect(clean(run(shapes[0], std::min<uint64_t>(waves, 5000), Arm{" failing launches", Land::before, false, false, 0, 50}, ctx, flush)),
               "F1 a failed launch is retried as the same wave");
        expect(run(shapes[0], few, Arm{" lost", Land::never}, ctx, flush)[PAYLOAD] > 0, "N1 a completion whose data never land is seen (sensitivity)");
        expect(run(shapes[0], few, Arm{" no-wait", Land::before, true}, ctx, flush)[EARLY] > 0, "N2 a consumer without its wait is seen (sensitivity)");
        const auto n3 = run(c4, few, Arm{" free producer", Land::before, false, true, 50}, ctx, flush);
        expect(n3[PRODUCER] > 0 && n3[REQ] + n3[HEADER] + n3[PAYLOAD] > 0, "N3 a producer without its wait on used is seen (sensitivity)");
        if (lat)  // under a sanitizer the slowed consumer reads after the late data land
            expect(run(shapes[0], few, Arm{" late data", Land::after}, ctx, flush)[PAYLOAD] > 0, "N4 data landing after the completion are seen (sensitivity)");
    }
    if (waves) {
        if (!device_can(CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR))
            std::printf("Q1 skipped: the device cannot wait with CU_STREAM_WAIT_VALUE_NOR (odd laps of a CQ)\n");
        else
            expect(clean(run(Shape{"Q1", 4, 8, 2, 32, 20}, waves, Arm{" relay arm", Land::before, false, false, 0, 0, 0, true}, ctx, flush)),
                   "Q1 relay arm: the host reads no CQ entry, out-of-order completions within a wave and across queues");
        expect(bench_consumer(), "Q2 bench_wave's consumer checks its CQ entries before the payload");
    }
    for (const bool kernel : {true, false}) {
        if (!lat) break;
        const Release r = latency(lat, kernel, double(park_us) * 1e3);
        std::printf("  %s: done written -> %s, one wave in flight, parked %llu us\n", kernel ? "L1" : "L2",
                    kernel ? "consumer kernel start" : "stream write-value after the wait", (unsigned long long) park_us);
        if (kernel) std::printf("    GPU clock step %llu ns\n", r.res_ns);
        print_stats("GPU clock: done seen by a polling thread -> consumer start", r.gpu_us);
        print_stats("host round trip: flush end -> consumer's store seen", r.rtt_us);
        print_stats("flush", r.flush_us);
        if (kernel) expect(r.early == 0, "L1 no consumer before done");
    }
    if (lat) expect(destroy_unpublished(), "D1 the destructor releases waits on unpublished waves");
    const Shape h{"H", 512, 1, 1, 32, 5};  // last: H2 may hang if a launch blocks behind waits only the reaper releases
    for (const uint32_t ahead : {16u, 512u})
        if (waves && !q1) expect(clean(run(h, std::min<uint64_t>(waves, 5000), Arm{"", Land::before, false, false, 0, 0, ahead}, ctx, flush)),
                          ahead == 16 ? "H1 512 slots, 16 waves ahead" : "H2 512 slots, 512 waves ahead (hang probe)");
    check_cu(cuDevicePrimaryCtxRelease(d), "release context");
    std::printf("%s (%d failed)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("test_wave_channel", entry, argc, argv); }
