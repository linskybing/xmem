// xmem::split runners: a step's work divided among readers by a policy (xmem/split.h). The caller says where a step
// starts and runs its sync points; the runner reports the step to the policy (its time, which reader finished first,
// and each reader's time at a sync point when the policy reads it). runner: a GPU stream and the calling thread, as
// lambdas; reader_runner: any list of split::reader.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xmem/split.h"

namespace xmem::split {

inline double now_seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

namespace detail {

constexpr long TIMED_SYNCS = 2;  // sync points timed per step; the last one counts (the first warms up)

inline void check(cudaError_t e)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("xmem: split: ") + cudaGetErrorString(e));
}

// An event, destroyed with its owner.
class event {
public:
    explicit event(bool timing) { check(cudaEventCreateWithFlags(&e_, timing ? cudaEventDefault : cudaEventDisableTiming)); }
    ~event() { cudaEventDestroy(e_); }  // nothing to do on failure in a destructor
    event(const event&) = delete;
    event& operator=(const event&) = delete;
    cudaEvent_t get() const { return e_; }

private:
    cudaEvent_t e_{};
};

inline bool event_ready(cudaEvent_t e)
{
    const cudaError_t q = cudaEventQuery(e);
    if (q == cudaErrorNotReady)
        return false;
    check(q);
    return true;
}

// Seconds between two recorded events, NaN while the second is not done.
inline double elapsed(const event& from, const event& to)
{
    if (!event_ready(to.get()))
        return std::numeric_limits<double>::quiet_NaN();
    float ms = 0;
    check(cudaEventElapsedTime(&ms, from.get(), to.get()));
    return ms / 1e3;
}

// A policy's steps: begin() closes the previous one (took(i): reader i's time) and opens the next.
class steps {
public:
    explicit steps(std::shared_ptr<policy> p)
        : policy_(p ? std::move(p) : throw std::invalid_argument("xmem: split: null policy")), timed_(policy_->timed())
    {
    }
    steps(const steps&) = delete;
    steps& operator=(const steps&) = delete;

    template <class Took> const std::vector<long>& begin(int key, long total, size_t readers, Took&& took)
    {
        if (total < 0)
            throw std::invalid_argument("xmem: split: total units must be >= 0");
        const double now = now_seconds();
        if (open_) {
            step_.seconds = now - start_;
            step_.first_done = votes_ ? static_cast<double>(first_) / static_cast<double>(votes_) : 0;
            step_.done.assign(readers, std::numeric_limits<double>::quiet_NaN());
            for (size_t i = 0; timed_ && syncs_ && i < readers; i++)
                step_.done[i] = took(i);
            policy_->observe(step_);
        }
        open_ = false;
        step_.counts.clear();
        std::vector<long> chosen = policy_->choose(key, total);
        long sum = 0;
        bool ok = chosen.size() == readers;
        for (long c : chosen) {
            ok = ok && c >= 0 && c <= total - sum;
            if (ok)
                sum += c;
        }
        if (!ok || sum != total)
            throw std::invalid_argument("xmem: split policy: counts must be " + std::to_string(readers) + " non-negative parts of total");
        start_ = now, open_ = true, first_ = votes_ = syncs_ = 0;
        step_.key = key;
        step_.counts = std::move(chosen);
        return step_.counts;
    }
    bool timing() const { return timed_ && syncs_ < TIMED_SYNCS; }  // whether the coming sync point is timed
    void synced(bool vote, bool first)
    {
        syncs_++;
        if (vote)
            first_ += first, votes_++;
    }
    const std::vector<long>& counts() const { return step_.counts; }
    const policy& tuned() const { return *policy_; }

private:
    std::shared_ptr<policy> policy_;
    bool timed_;
    step step_;
    double start_ = 0;
    bool open_ = false;
    long first_ = 0, votes_ = 0, syncs_ = 0;
};

}  // namespace detail

// One reader of a step's units. start() is called at every sync point with the reader's range (possibly empty) and
// returns once the units are issued, or done for a reader that runs on the calling thread; `timed`: measure this
// start. finished() tells without waiting whether everything started is done; took() is the seconds the last timed
// start took, NaN while unknown without waiting.
class reader {
public:
    virtual ~reader() = default;
    virtual void start(long lo, long hi, bool timed) = 0;
    virtual bool finished() = 0;
    virtual double took() = 0;
};

// Units enqueued on a stream by enqueue(lo, hi); an empty range enqueues nothing. Timed with events around the work.
class stream_reader : public reader {
public:
    using work = std::function<void(long, long)>;
    stream_reader(cudaStream_t s, work enqueue) : stream_(s), enqueue_(std::move(enqueue)), last_(false) {}

    void start(long lo, long hi, bool timed) override
    {
        if (timed && !from_)
            from_ = std::make_unique<detail::event>(true), to_ = std::make_unique<detail::event>(true);
        if (timed)
            detail::check(cudaEventRecord(from_->get(), stream_));
        if (hi > lo)
            enqueue_(lo, hi);
        if (timed)
            detail::check(cudaEventRecord(to_->get(), stream_));
        detail::check(cudaEventRecord(last_.get(), stream_));
        started_ = true;
    }
    bool finished() override { return !started_ || detail::event_ready(last_.get()); }
    double took() override { return from_ ? detail::elapsed(*from_, *to_) : std::numeric_limits<double>::quiet_NaN(); }

private:
    cudaStream_t stream_;
    work enqueue_;
    detail::event last_;
    std::unique_ptr<detail::event> from_, to_;  // made at the first timed start
    bool started_ = false;
};

// Units run on the calling thread by run(lo, hi); an empty range runs nothing.
class inline_reader : public reader {
public:
    using work = std::function<void(long, long)>;
    explicit inline_reader(work run) : run_(std::move(run)) {}
    void start(long lo, long hi, bool timed) override
    {
        const double from = timed ? now_seconds() : 0;
        if (hi > lo)
            run_(lo, hi);
        if (timed)
            took_ = now_seconds() - from;
    }
    bool finished() override { return true; }
    double took() override { return took_; }

private:
    work run_;
    double took_ = std::numeric_limits<double>::quiet_NaN();
};

// Two readers: a GPU stream (reader 0) and the calling thread (reader 1).
class runner {
public:
    explicit runner(std::shared_ptr<policy> p) : steps_(std::move(p)), gpu_done_(false) {}

    // Starts a step of `total` units in context `key` (closing the previous step); returns the units per side.
    const std::vector<long>& begin(int key, long total)
    {
        return steps_.begin(key, total, 2, [&](size_t i) { return i == 0 ? detail::elapsed(*from_, *to_) : cpu_took_; });
    }

    // One sync point: gpu(0, n) enqueues the GPU's units on `stream`, then cpu(n, total) runs on this thread.
    template <class Gpu, class Cpu>
    void run(cudaStream_t stream, Gpu&& gpu, Cpu&& cpu)
    {
        if (steps_.counts().size() != 2)
            throw std::logic_error("xmem: split: run() before begin()");
        const long n = steps_.counts()[0], total = n + steps_.counts()[1];
        const bool timed = steps_.timing();
        if (timed && !from_)
            from_ = std::make_unique<detail::event>(true), to_ = std::make_unique<detail::event>(true);
        if (timed)
            detail::check(cudaEventRecord(from_->get(), stream));
        gpu(0L, n);
        if (timed)
            detail::check(cudaEventRecord(to_->get(), stream));
        detail::check(cudaEventRecord(gpu_done_.get(), stream));
        if (n == total) {
            if (timed)
                cpu_took_ = std::numeric_limits<double>::quiet_NaN();
            steps_.synced(false, false);
            return;
        }
        const double from = timed ? now_seconds() : 0;
        cpu(n, total);
        if (timed)
            cpu_took_ = now_seconds() - from;
        steps_.synced(true, detail::event_ready(gpu_done_.get()));
    }

    const std::vector<long>& counts() const { return steps_.counts(); }
    const policy& tuned() const { return steps_.tuned(); }

private:
    detail::steps steps_;
    detail::event gpu_done_;
    std::unique_ptr<detail::event> from_, to_;  // made at the first timed sync point (policies that read step.done)
    double cpu_took_ = std::numeric_limits<double>::quiet_NaN();
};

// Any number of readers; they outlive the runner. Readers that return at once go before those that run on this
// thread, so their work overlaps.
class reader_runner {
public:
    reader_runner(std::shared_ptr<policy> p, std::vector<reader*> readers) : steps_(std::move(p)), readers_(std::move(readers))
    {
        if (readers_.empty())
            throw std::invalid_argument("xmem: split: a runner needs a reader");
        for (const reader* r : readers_)
            if (!r)
                throw std::invalid_argument("xmem: split: null reader");
    }
    reader_runner(const reader_runner&) = delete;
    reader_runner& operator=(const reader_runner&) = delete;

    const std::vector<long>& begin(int key, long total)
    {
        return steps_.begin(key, total, readers_.size(), [&](size_t i) { return readers_[i]->took(); });
    }

    // One sync point: each reader starts on its range, in order (reader 0 takes the first units).
    void run()
    {
        const std::vector<long>& c = steps_.counts();
        if (c.size() != readers_.size())
            throw std::logic_error("xmem: split: run() before begin()");
        const bool timed = steps_.timing();
        long lo = 0;
        for (size_t i = 0; i < readers_.size(); i++) {
            readers_[i]->start(lo, lo + c[i], timed);
            lo += c[i];
        }
        const bool vote = readers_.size() > 1 && c[1] > 0;
        steps_.synced(vote, vote && readers_[0]->finished());
    }

    const std::vector<long>& counts() const { return steps_.counts(); }
    const policy& tuned() const { return steps_.tuned(); }

private:
    detail::steps steps_;
    std::vector<reader*> readers_;
};

}  // namespace xmem::split
