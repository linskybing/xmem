// xmem::split::runner: runs work that a GPU and CPU threads both process in place, divided at each step by a policy
// (xmem/split.h). The caller says where a step starts and supplies the two halves of each sync point; the runner times
// the steps, watches which side finishes first and reports it to the policy.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <memory>
#include <stdexcept>
#include <vector>

#include "xmem/split.h"

namespace xmem::split {

class runner {
public:
    explicit runner(std::shared_ptr<policy> p) : policy_(std::move(p)) {
        if (cudaEventCreateWithFlags(&gpu_done_, cudaEventDisableTiming) != cudaSuccess) throw std::runtime_error("cudaEventCreate");
    }
    ~runner() { cudaEventDestroy(gpu_done_); }
    runner(const runner&) = delete;
    runner& operator=(const runner&) = delete;

    // Starts a step of `total` units in context `key` (closing the previous step); returns the units per side.
    const std::vector<long>& begin(int key, long total) {
        auto now = clock::now();
        if (open_) {
            step_.seconds = seconds(now - start_);
            step_.first_done = syncs_ ? double(gpu_first_) / syncs_ : 0;
            step_.rates = {0, cpu_seconds_ > 0 ? cpu_units_ / cpu_seconds_ : 0};
            policy_->observe(step_);
        }
        start_ = now, open_ = true, gpu_first_ = syncs_ = 0, cpu_seconds_ = cpu_units_ = 0;
        step_.key = key;
        step_.counts = policy_->choose(key, total);
        const auto& c = step_.counts;
        if (c.size() != 2 || c[0] < 0 || c[1] < 0 || c[0] + c[1] != total) throw std::invalid_argument("split policy: counts must be two non-negative parts of total");
        return step_.counts;
    }

    // One sync point: gpu(0, n) enqueues the GPU's units on `stream`, then cpu(n, total) runs on this thread.
    template <class Gpu, class Cpu>
    void run(cudaStream_t stream, Gpu&& gpu, Cpu&& cpu) {
        long n = step_.counts[0], total = n + step_.counts[1];
        gpu(0L, n);
        cudaEventRecord(gpu_done_, stream);
        if (n == total) return;
        auto t = clock::now();
        cpu(n, total);
        cpu_seconds_ += seconds(clock::now() - t), cpu_units_ += double(total - n);
        gpu_first_ += cudaEventQuery(gpu_done_) == cudaSuccess, syncs_++;
    }

    const std::vector<long>& counts() const { return step_.counts; }
    const policy& tuned() const { return *policy_; }

private:
    using clock = std::chrono::steady_clock;
    static double seconds(clock::duration d) { return std::chrono::duration<double>(d).count(); }

    std::shared_ptr<policy> policy_;
    cudaEvent_t gpu_done_{};
    step step_;
    clock::time_point start_;
    bool open_ = false;
    long gpu_first_ = 0, syncs_ = 0;
    double cpu_seconds_ = 0, cpu_units_ = 0;
};

}  // namespace xmem::split
