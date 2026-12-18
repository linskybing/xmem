// Host side of test_wave_channel: a fake drive that completes the requests the deciding kernel wrote, its devices for
// the default and the relay arm, and the reaper thread that runs the issuer's own loop (WaveIssuer) against them. The
// drive makes no CUDA call; the reaper only the flush, or in the relay arm the stream operations (and its context, once).
#pragma once
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/clock.h"
#include "core/cuda_raii.h"
#include "sched/extent.h"
#include "check/pattern.h"
#include "xmem/nvme/queue_pair.h"
#include "sched/ring.h"
#include "zerosm/wave_done.h"
#include "zerosm/wave_issuer.h"
#include "zerosm/zerosm_channel.h"

namespace xmem::arbiter::wave_test {

constexpr uint32_t PAGE = 4096, WORDS = PAGE / 8;  // the issuer's extent check takes 4 KiB commands
constexpr uint32_t REFUSE_EVERY = 97, FAIL_EVERY = 5;
constexpr uint16_t MEDIA_ERROR = 0x0281;  // NVMe unrecovered read error (SCT 2, SC 0x81)
constexpr double STALL_NS = 30e9;

#ifdef __CUDACC__
#define WAVE_TEST_HD __host__ __device__
#else
#define WAVE_TEST_HD
#endif
WAVE_TEST_HD inline uint64_t lba_of(uint64_t s, uint64_t i) { return pattern_word(s * 1315423911ull + i) >> 8; }
WAVE_TEST_HD inline uint64_t word_of(uint64_t lba, uint32_t t) { return pattern_word(lba * WORDS + t); }
// Requests of wave s: 0..batch; every REFUSE_EVERY-th wave past batch, so the host refuses it.
WAVE_TEST_HD inline uint32_t k_of(uint64_t s, uint32_t batch)
{
    return s % REFUSE_EVERY ? uint32_t(pattern_word(~s) % (batch + 1)) : batch + 1 + uint32_t(s % 3);
}
// Relay arm: failed completions of wave s, every FAIL_EVERY-th wave's request 0 (CqDev posts it with an error status).
WAVE_TEST_HD inline uint32_t failed_of(uint64_t s, uint32_t batch)
{
    const uint32_t k = k_of(s, batch);
    return s % FAIL_EVERY == 0 && k && k <= batch;
}

inline void flush_peer_writes()
{
    check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                        CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER),
             "cuFlushGPUDirectRDMAWrites");
}

template <class P> void spin_until(P&& p, const char* what)
{
    for (const double since = cli::now_ns(); !p();) {
        if (cli::now_ns() - since > STALL_NS) throw std::runtime_error(std::string("stalled: ") + what);
        std::this_thread::yield();
    }
}

// When the payload lands: before its completion is posted (a drive), never or after it (the negative controls).
enum class Land { before, never, after };

// The drive: completes its commands in a random order, none before its due time, writing the payload where the
// request points.
class FakeSource {
public:
    FakeSource(uint64_t* dest, unsigned max_delay_us, Land land, uint32_t seed)
        : dest_(dest), max_delay_ns_(max_delay_us * 1e3), land_(land), rng_(seed), th_([this] { run(); }) {}
    ~FakeSource()
    {
        stop_.store(true, std::memory_order_release);
        th_.join();
    }
    FakeSource(const FakeSource&) = delete;
    FakeSource& operator=(const FakeSource&) = delete;

    void submit(unsigned cid, const Req& r)
    {
        std::lock_guard<std::mutex> lk(mu_);
        const double delay = std::uniform_real_distribution<double>(0, max_delay_ns_)(rng_);
        pending_.push_back({cid, r, cli::now_ns() + delay});
    }
    void poll(std::vector<unsigned>& out)
    {
        std::lock_guard<std::mutex> lk(mu_);
        out.swap(cq_);
        cq_.clear();
    }

private:
    struct Cmd { unsigned cid; Req r; double due; };
    void run()
    {
        while (!stop_.load(std::memory_order_acquire)) {
            Cmd c;
            if (!pick(c)) {
                std::this_thread::yield();
                continue;
            }
            if (land_ == Land::before) land(c.r);
            {
                std::lock_guard<std::mutex> lk(mu_);
                cq_.push_back(c.cid);
            }
            if (land_ == Land::after) {  // the data trail the completion by up to the drive's delay
                const double at = cli::now_ns() + std::uniform_real_distribution<double>(0, max_delay_ns_)(late_rng_);
                while (cli::now_ns() < at) {}
                land(c.r);
            }
        }
    }
    bool pick(Cmd& c)  // a random command among those due
    {
        std::lock_guard<std::mutex> lk(mu_);
        const double now = cli::now_ns();
        due_.clear();
        for (size_t i = 0; i < pending_.size(); i++)
            if (pending_[i].due <= now) due_.push_back(i);
        if (due_.empty()) return false;
        const size_t i = due_[rng_() % due_.size()];
        c = pending_[i];
        pending_[i] = pending_.back();
        pending_.pop_back();
        return true;
    }
    void land(const Req& r)
    {
        uint64_t* p = dest_ + r.offset / 8;
        for (uint32_t t = 0; t < WORDS; t++) p[t] = word_of(r.lba, t);
    }

    uint64_t* dest_;
    double max_delay_ns_;
    Land land_;
    std::mutex mu_;
    std::mt19937_64 rng_, late_rng_{7};  // late_rng_: the drive thread's own
    std::vector<Cmd> pending_;
    std::vector<size_t> due_;
    std::vector<unsigned> cq_;
    std::atomic<bool> stop_{false};
    std::thread th_;  // last: starts after every member it uses
};

// WaveIssuer's device over the fake drive: one queue of `ids` command ids; flushed() is the real flush (on mapped host
// memory it only times the call). WaveIssuer opens a wave only after the last one is fully issued, so a command's wave
// is wd.opened() at its submission: the host's check of the request it read from the slot.
class FakeDev {
public:
    FakeDev(FakeSource& src, const WaveDone& wd, unsigned ids, bool flush) : src_(src), wd_(wd), sent_(ids, -1), flush_(flush)
    {
        for (unsigned i = 0; i < ids; i++) free_.push_back(i);
    }
    bool submit(const Cmd& c, double now_ns, CmdId& at)
    {
        if (free_.empty()) return false;
        at = {0, free_.back()};
        free_.pop_back();
        sent_[at.cid] = now_ns;
        if (c.lba != lba_of(wd_.opened(), c.tag)) host_bad_.fetch_add(1, std::memory_order_relaxed);
        src_.submit(at.cid, Req{c.tag, c.lba, c.offset, c.extent, c.bytes, c.op});
        return true;
    }
    void kick() {}
    template <class F> unsigned take_each(unsigned max, double, F&& f)
    {
        if (head_ == cqe_.size()) cqe_.clear(), head_ = 0, src_.poll(cqe_);
        unsigned n = 0;
        for (; n < max && head_ < cqe_.size(); n++) {
            const unsigned cid = cqe_[head_++];
            f(CmdId{0, cid}, Done{});
            sent_[cid] = -1;
            free_.push_back(cid);
        }
        return n;
    }
    template <class F> void overdue(double before_ns, F&& f) const
    {
        for (unsigned i = 0; i < sent_.size(); i++)
            if (sent_[i] >= 0 && sent_[i] < before_ns) f(CmdId{0, i});
    }
    unsigned flushed(unsigned n)
    {
        if (n && flush_) flush_peer_writes();
        return n;
    }
    unsigned long long host_bad() const { return host_bad_.load(std::memory_order_relaxed); }

private:
    FakeSource& src_;
    const WaveDone& wd_;
    std::vector<double> sent_;  // per id: submitted at, -1 free
    std::vector<unsigned> free_, cqe_;
    size_t head_ = 0;
    bool flush_;
    std::atomic<unsigned long long> host_bad_{0};
};

// The issuer's view of a relay CQ through its queue_pair: counts the entries it reads (the relay arm reads none).
struct CountedCq {
    const volatile uint32_t* p;
    std::atomic<unsigned long long>* reads;
    uint32_t operator[](size_t i) const { return reads->fetch_add(1, std::memory_order_relaxed), p[i]; }
};

// The relay arm's device (WaveIssuer with CqRelay): queues x ids over the fake drive. A controller thread (the drive's
// own) posts each completion to its queue's CQ of E entries in mapped host memory, in arrival order with its lap's
// phase and, for request 0 of every FAIL_EVERY-th wave, an error status (failed_of); the issuer's reads of a CQ entry
// are counted (host_reads, 0 expected); one that would overflow its CQ (the host did not move the head) stops the run.
template <uint32_t E> class CqDev {
public:
    // cq: queues x E entries of mapped host memory at device address d_cq, zeroed, outliving the WaveChannel
    CqDev(FakeSource& src, const WaveDone& wd, std::atomic<uint32_t>* cq, CUdeviceptr d_cq, unsigned queues, unsigned ids)
        : src_(src), wd_(wd), cq_(cq), d_cq_(d_cq), ids_(ids), q_(queues), status_(size_t{queues} * ids)
    {
        static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "the GPU and the queue pair read plain words");
        for (unsigned i = 0; i < queues; i++) {
            Queue& x = q_[i];
            x.qp.cq = {reinterpret_cast<const volatile uint32_t*>(cq + size_t{i} * E * 4), &reads_};
            x.qp.cq_db = &x.head;
            for (unsigned c = 0; c < ids; c++) x.free.push_back(c);
        }
        th_ = std::thread([this] { guarded(); });
    }
    ~CqDev()
    {
        stop_.store(true, std::memory_order_release);
        th_.join();
    }
    CqDev(const CqDev&) = delete;
    CqDev& operator=(const CqDev&) = delete;

    template <class Usable> bool submit(const Cmd& c, double, CmdId& at, Usable&& usable)
    {
        for (unsigned i = 0; i < q_.size(); i++) {  // round robin, so a wave spreads over queues
            const unsigned q = next_++ % unsigned(q_.size());
            Queue& x = q_[q];
            if (x.free.empty() || !usable(q)) continue;
            at = {q, x.free.back()};
            x.free.pop_back(), x.order.push_back(at.cid), x.held++;
            const uint64_t s = wd_.opened();
            if (c.lba != lba_of(s, c.tag)) host_bad_.fetch_add(1, std::memory_order_relaxed);
            status_[q * ids_ + at.cid] = c.tag == 0 && s % FAIL_EVERY == 0 ? MEDIA_ERROR : 0;  // read after src_'s lock
            src_.submit(q * ids_ + at.cid, Req{c.tag, c.lba, c.offset, c.extent, c.bytes, c.op});
            return true;
        }
        return false;
    }
    void kick() {}
    uint64_t cq_head(unsigned q) const { return q_[q].qp.position(); }
    template <class F> void free_ids(unsigned q, unsigned n, F&& f)
    {
        Queue& x = q_[q];
        if (n > x.order.size()) throw std::logic_error("cq dev: more ids freed than submitted");
        for (unsigned i = 0; i < n; i++, x.order.pop_front()) {
            f(CmdId{q, x.order.front()});
            x.free.push_back(x.order.front());
        }
    }
    void release(unsigned q, unsigned n)
    {
        Queue& x = q_[q];
        if (n > x.held) throw std::logic_error("cq dev: more entries released than submitted");
        x.held -= n, x.qp.release(n);
    }
    unsigned queues() const { return unsigned(q_.size()); }
    unsigned depth() const { return ids_; }
    static constexpr uint32_t cq_entries() { return E; }
    unsigned reach() const { return queues(); }
    std::vector<CUdeviceptr> cq_device() const  // per queue, for RelayOps
    {
        std::vector<CUdeviceptr> d;
        for (unsigned q = 0; q < q_.size(); q++) d.push_back(d_cq_ + size_t{q} * E * xmem::CQE_BYTES);
        return d;
    }
    void check() const
    {
        if (failed_.load(std::memory_order_acquire)) throw std::runtime_error("controller: " + error_);
    }
    unsigned long long host_bad() const { return host_bad_.load(std::memory_order_relaxed); }
    unsigned long long host_reads() const { return reads_.load(std::memory_order_relaxed); }
    // The stall report's part, on the issuer's thread: per queue, the host's CQ position and each entry's phase bit.
    void report() const
    {
        for (unsigned q = 0; q < q_.size(); q++) {
            std::printf("  queue %u: host CQ position %llu, phase bits ", q, (unsigned long long) cq_head(q));
            for (uint32_t e = 0; e < E; e++) std::printf("%u", cq_[(size_t{q} * E + e) * 4 + 3].load() >> 16 & 1);
            std::printf("\n");
        }
    }

private:
    struct Queue {
        xmem::queue_pair<E, std::atomic<uint32_t>, CountedCq> qp{};  // the issuer's side
        std::atomic<uint32_t> head{0};                        // its CQ head doorbell
        std::vector<unsigned> free;
        std::deque<unsigned> order;  // submitted, ids not freed, oldest first
        unsigned held = 0;           // submitted, entries the CQ head has not passed
        uint64_t tail = 0;  // the controller's: completions posted
    };
    void guarded()
    {
        try {
            std::vector<unsigned> got;
            while (!stop_.load(std::memory_order_acquire)) {
                src_.poll(got);
                if (got.empty()) std::this_thread::yield();
                for (const unsigned c : got) post(c / ids_, c % ids_);
            }
        } catch (const std::exception& e) {
            error_ = e.what();
            failed_.store(true, std::memory_order_release);
        }
    }
    void post(unsigned q, unsigned cid)
    {
        Queue& x = q_[q];
        if ((x.tail + 1) % E == x.head.load(std::memory_order_acquire)) throw std::runtime_error("a completion overflows its CQ");
        const uint32_t status = status_[q * ids_ + cid];
        cq_[(size_t{q} * E + x.tail % E) * 4 + 3].store(cid | uint32_t(x.tail / E % 2 == 0) << 16 | status << 17,
                                                         std::memory_order_release);
        x.tail++;
    }

    FakeSource& src_;
    const WaveDone& wd_;
    std::atomic<uint32_t>* cq_;
    CUdeviceptr d_cq_;
    unsigned ids_, next_ = 0;
    std::vector<Queue> q_;
    std::vector<uint16_t> status_;  // per command id: the status its completion carries
    std::string error_;
    std::atomic<bool> failed_{false}, stop_{false};
    std::atomic<unsigned long long> host_bad_{0}, reads_{0};
    std::thread th_;  // started last, in the constructor body
};

// Extents of the test: tenant 0's slots (extent 0, pinned host memory) and any LBA lba_of() gives.
inline Extents slot_extents(uint32_t slots, uint32_t batch)
{
    Extents ex(PAGE, MAX_TRANSFER, Memory::host);
    ex.add(Extent{0, uint64_t{slots} * batch * PAGE, std::vector<uint64_t>(size_t{slots} * batch, 0)});
    ex.drive(0, DriveExtent{0, 1ull << 57});
    return ex;
}

// The issuer's thread: WaveIssuer::poll until every wave is published (FakeDev: its flush kept whatever the GPU's
// write-ordering attribute says; CqDev with a CqRelay: the relay arm).
template <class Dev, class Relay = NoRelay> class Reaper {
public:
    // stalled: the caller's part of the stall report, on this thread
    Reaper(const WaveChannel& ch, uint32_t batch, uint32_t slots, WaveDone& wd, Dev& dev, CUcontext ctx, uint64_t waves,
           Relay* relay = nullptr, std::function<void()> stalled = {})
        : ch_(ch), slots_(slots), ex_(slot_extents(slots, batch)), wd_(wd),
          wi_(wd, ch.requests(0), batch, slots, ex_, 0, dev, STALL_NS, relay), ctx_(ctx), waves_(waves),
          stalled_(std::move(stalled)), th_([this] { guarded(); }) {}
    ~Reaper()
    {
        stop_.store(true, std::memory_order_release);
        th_.join();
    }
    Reaper(const Reaper&) = delete;
    Reaper& operator=(const Reaper&) = delete;

    void check() const
    {
        if (failed_.load(std::memory_order_acquire)) throw std::runtime_error("reaper: " + error_);
    }
    unsigned long long requests() const { return issued_.load(std::memory_order_relaxed); }

private:
    void guarded()
    {
        try {
            run();
        } catch (const std::exception& e) {
            error_ = e.what();
            failed_.store(true, std::memory_order_release);
        }
    }
    void run()
    {
        check_cu(cuCtxSetCurrent(ctx_), "reaper context");
        double moved_at = cli::now_ns();
        while (wd_.published() < waves_ && !stop_.load(std::memory_order_acquire)) {
            const double now = cli::now_ns();
            if (wi_.poll(now)) moved_at = now, issued_.store(wi_.issued(), std::memory_order_relaxed);
            else if (now - moved_at > STALL_NS) report(), throw std::runtime_error("no wave moved for 30 s");
            else std::this_thread::yield();
        }
    }
    // A stall explains itself: the issuer's counts, each slot's words, which streams still hold work, then the caller's.
    void report() const
    {
        const auto idle = [](CUstream s) { return cuStreamQuery(s) == CUDA_SUCCESS ? "idle" : "busy"; };
        std::printf("stall: opened %llu, published %llu, requests issued %llu, completions taken %llu; streams: sub %s, "
                    "comp %s, relay %s\n", (unsigned long long) wd_.opened(), (unsigned long long) wd_.published(),
                    wi_.issued(), wi_.taken(), idle(ch_.sub_stream()), idle(ch_.comp_stream()), idle(ch_.relay_stream()));
        for (uint32_t w = 0; w < slots_; w++) {
            const WaveSlot& g = ch_.slots()[w];
            std::printf("  slot %u: s %llu k %u used %llu | done %llu err %u\n", w, (unsigned long long) g.gpu.s.load(),
                        g.gpu.k, (unsigned long long) g.gpu.used.load(), (unsigned long long) g.host.done.load(), g.host.err.load());
        }
        if (stalled_) stalled_();
    }

    const WaveChannel& ch_;
    uint32_t slots_;
    Extents ex_;
    WaveDone& wd_;
    WaveIssuer<Dev, Relay> wi_;
    CUcontext ctx_;
    uint64_t waves_;
    std::function<void()> stalled_;
    std::string error_;
    std::atomic<bool> failed_{false}, stop_{false};
    std::atomic<unsigned long long> issued_{0};
    std::thread th_;  // last
};

}  // namespace xmem::arbiter::wave_test
