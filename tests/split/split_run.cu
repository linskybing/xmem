// xmem::split::runner over host data read in place (pinned): two readers through run(stream, gpu, cpu) under
// finish_order, then three (two GPU streams, the calling thread) under plan_policy; every step's sum is exact and the
// readers that had units report their times.
#include <cmath>
#include <cstdio>
#include <memory>

#include "../check.h"
#include "xmem/split/model.h"
#include "xmem/split/split_run.cuh"
#include "xmem/main.h"
#include "xmem/core/process.h"

__global__ void sum_k(const float* x, long lo, long hi, float* out)
{
    float s = 0;
    for (long i = lo + threadIdx.x; i < hi; i += blockDim.x)
        s += x[i];
    atomicAdd(out, s);
}

struct host_floats {  // pinned host RAM: the GPU reads it in place over PCIe
    float* p = nullptr;
    explicit host_floats(long n)
    {
        CK(cudaHostAlloc(&p, n * sizeof(float), cudaHostAllocMapped) == cudaSuccess);
        for (long i = 0; i < n; i++)
            p[i] = 1.0f;
    }
    ~host_floats() { xmem::freed(cudaFreeHost(p), "host floats"); }
    host_floats(const host_floats&) = delete;
    host_floats& operator=(const host_floats&) = delete;
};

static void two_readers(const float* x, long n, float* gpu_sum)
{
    xmem::split::runner r(std::make_shared<xmem::split::finish_order>(n / 2, false, 1024));
    for (int step = 0; step < 30; step++) {
        r.begin(1, n);
        double cpu_sum = 0;
        *gpu_sum = 0;
        r.run(nullptr, [&](long lo, long hi) { sum_k<<<1, 256>>>(x, lo, hi, gpu_sum); },
              [&](long lo, long hi) { for (long i = lo; i < hi; i++) cpu_sum += x[i]; });
        CK(cudaDeviceSynchronize() == cudaSuccess);
        CK(*gpu_sum + cpu_sum == double(n));
    }
    auto& tuned = static_cast<const xmem::split::finish_order&>(r.tuned());
    std::printf("two readers: GPU share %.2f of %ld units\n", double(tuned.at().at(1)) / double(n), n);
}

static void three_readers(const float* x, long n, float* sums)
{
    cudaStream_t s[2];
    CK(cudaStreamCreate(&s[0]) == cudaSuccess && cudaStreamCreate(&s[1]) == cudaSuccess);
    double cpu_sum = 0;
    xmem::split::stream_reader a(s[0], [&](long lo, long hi) { sum_k<<<1, 256, 0, s[0]>>>(x, lo, hi, sums); });
    xmem::split::stream_reader b(s[1], [&](long lo, long hi) { sum_k<<<1, 64, 0, s[1]>>>(x, lo, hi, sums + 1); });
    xmem::split::inline_reader c([&](long lo, long hi) { for (long i = lo; i < hi; i++) cpu_sum += x[i]; });
    xmem::split::model m;  // a first guess (all alike); the policy learns the measured rates
    m.pairs = {{"a", 0, {}}, {"b", 0, {}}, {"c", 0, {}}};
    for (auto& p : m.pairs)
        p.rate = 1e9;
    auto policy = std::make_shared<xmem::split::plan_policy>(m, 0);
    xmem::split::reader_runner r(policy, {&a, &b, &c});
    std::vector<long> counts;
    for (int step = 0; step < 30; step++) {
        counts = r.begin(1, n);
        cpu_sum = 0;
        double gpu_sum = 0;
        for (int sync = 0; sync < 3; sync++) {  // three sync points, each over all units (a float holds each exactly)
            sums[0] = sums[1] = 0;
            r.run();
            CK(cudaDeviceSynchronize() == cudaSuccess);
            gpu_sum += double(sums[0]) + double(sums[1]);
        }
        CK(gpu_sum + cpu_sum == 3.0 * double(n));
    }
    r.begin(1, n);  // closes the last step: every reader with units was timed
    const auto& rates = policy->current().pairs;
    for (int k = 0; k < 3; k++)
        CK(std::isfinite(rates[k].rate) && rates[k].rate > 0);
    std::printf("three readers: units %ld / %ld / %ld, rates %.3g / %.3g / %.3g per s\n", counts[0], counts[1], counts[2],
                rates[0].rate, rates[1].rate, rates[2].rate);
    CK(cudaStreamDestroy(s[0]) == cudaSuccess && cudaStreamDestroy(s[1]) == cudaSuccess);
}

static void timed_runner_and_checks(const float* x, long n, float* sums)
{
    // Verify two-reader timed runner resets cpu_took_ to NaN when GPU takes all units.
    struct spy_policy : xmem::split::policy {
        long gpu_units = 0;
        bool bad = false;
        double last_cpu_done = 0;
        std::vector<long> choose(int, long total) override
        {
            if (bad)
                return {-1, total + 1};
            return {gpu_units, total - gpu_units};
        }
        void observe(const xmem::split::step& s) override { last_cpu_done = s.done.at(1); }
        bool timed() const override { return true; }
    };
    auto spy = std::make_shared<spy_policy>();
    xmem::split::runner tr(spy);
    spy->gpu_units = n / 2;
    tr.begin(0, n);
    double cpu_sum = 0;
    *sums = 0;
    tr.run(nullptr, [&](long lo, long hi) { sum_k<<<1, 128>>>(x, lo, hi, sums); },
           [&](long lo, long hi) { for (long i = lo; i < hi; i++) cpu_sum += x[i]; });
    CK(cudaDeviceSynchronize() == cudaSuccess);
    CK(*sums + cpu_sum == double(n));
    spy->gpu_units = n;
    tr.begin(0, n);  // closes first step: cpu_done finite
    CK(std::isfinite(spy->last_cpu_done));
    *sums = 0;
    tr.run(nullptr, [&](long lo, long hi) { sum_k<<<1, 128>>>(x, lo, hi, sums); }, [&](long, long) {});
    CK(cudaDeviceSynchronize() == cudaSuccess);
    CK(*sums == double(n));
    tr.begin(0, n);  // closes second step where n == total: cpu_done must be NaN
    CK(std::isnan(spy->last_cpu_done));

    // Verify API boundary checks reject null/uninitialized/invalid calls without leaving stale counts.
    auto threw = [](auto&& fn) {
        try { fn(); } catch (const std::exception&) { return true; }
        return false;
    };
    spy->bad = true;
    CK(threw([&] { tr.begin(0, n); }));
    CK(threw([&] { tr.run(nullptr, [](long, long) {}, [](long, long) {}); }));
    xmem::split::inline_reader dummy([](long, long) {});
    CK(threw([&] { xmem::split::runner(nullptr); }));
    CK(threw([&] { xmem::split::reader_runner(spy, {&dummy, nullptr}); }));
    xmem::split::runner unbegun(spy);
    CK(threw([&] { unbegun.run(nullptr, [](long, long) {}, [](long, long) {}); }));
    xmem::split::reader_runner r_unbegun(spy, {&dummy});
    CK(threw([&] { r_unbegun.run(); }));
    CK(threw([&] { unbegun.begin(0, -1); }));
}

static int run()
{
    const long n = 1 << 24;
    host_floats x(n);
    float* sums = nullptr;
    CK(cudaMallocManaged(&sums, 2 * sizeof(float)) == cudaSuccess);
    two_readers(x.p, n, sums);
    three_readers(x.p, n, sums);
    timed_runner_and_checks(x.p, 1 << 16, sums);
    xmem::freed(cudaFree(sums), "sums");
    std::puts("split_run ok");
    return 0;
}

int main() { return xmem::guarded("split_run", run); }
