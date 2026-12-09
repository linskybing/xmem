// A step reduces D bytes of pinned host RAM, split between a GPU reading it in place (zero copy) and CPU threads, under a
// fixed share or xmem::split::finish_order, while a neighbour load changes by phase (the policy is not told):
//   W warm-up, Q quiet, D DIMM (threads streaming memcpy), P PCIe (another GPU copying host->device), C CPU (ALU spin).
// One line per step: phase,step,gpu_share,seconds. Every step's sum is checked (the data are all 1.0).
// usage: split_ram POLICY [--mb D] [--steps S] [--phases WQDPCQ] [--threads T] [--nb B] [--gpu G] [--nbgpu H]
//   POLICY: fixed:F (GPU share F in [0, 1]) | dyn (finish_order from 0.5) | rate (rate_shift from 0.5) | adam:LR (Adam on the finish gap, from 0.5)
// Run under numactl --cpunodebind=N --membind=N with N the GPU's node.
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xmem/main.h"
#include "xmem/split.h"
#include "xmem/split_run.cuh"

namespace {

void ck(cudaError_t e, const char* what)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void sum_k(const float4* x, long lo, long hi, double* out)
{
    float s = 0;  // each thread adds far fewer than 2^24 ones: exact
    for (long i = lo + blockIdx.x * long(blockDim.x) + threadIdx.x; i < hi; i += long(gridDim.x) * blockDim.x) {
        const float4 v = x[i];
        s += v.x + v.y + v.z + v.w;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, double(s));
}

// Neighbour load of the current phase; threads idle in the others.
struct neighbours {
    std::atomic<char> phase{'W'};
    std::atomic<bool> stop{false};
    std::vector<std::thread> t;

    neighbours(int nb, int nbgpu, size_t bytes)
    {
        for (int i = 0; i < nb; i++)
            t.emplace_back([this, bytes] {
                std::vector<char> a(bytes / 8, 1), b(bytes / 8, 2);
                volatile unsigned long z = 1;
                while (!stop) {
                    const char p = phase;
                    if (p == 'D') std::memcpy(b.data(), a.data(), a.size()), std::swap(a, b);
                    else if (p == 'C') for (int k = 0; k < 1 << 20; k++) z = z * 6364136223846793005ul + 1;
                    else std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            });
        t.emplace_back([this, nbgpu, bytes] {
            ck(cudaSetDevice(nbgpu), "neighbour gpu");
            void *h = nullptr, *d = nullptr;
            cudaStream_t s;
            ck(cudaHostAlloc(&h, bytes / 4, cudaHostAllocDefault), "neighbour pinned"), ck(cudaMalloc(&d, bytes / 4), "neighbour vram");
            ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "neighbour stream");
            while (!stop) {
                if (phase == 'P') ck(cudaMemcpyAsync(d, h, bytes / 4, cudaMemcpyHostToDevice, s), "neighbour copy"), ck(cudaStreamSynchronize(s), "neighbour sync");
                else std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            cudaStreamDestroy(s), cudaFree(d), cudaFreeHost(h);
        });
    }
    ~neighbours()
    {
        stop = true;
        for (auto& x : t) x.join();
    }
};

// Baseline for the comparison only: the GPU share as one parameter trained by Adam on the finish-time gap
// g = (t_gpu - t_cpu) / (t_gpu + t_cpu) (> 0: the GPU is late, its share should fall).
class adam_share : public xmem::split::policy {
public:
    adam_share(double start, long grain, double lr) : s_(start), grain_(grain), lr_(lr) {}
    std::vector<long> choose(int, long total) override {
        total_ = total;
        return xmem::split::two(xmem::split::grains(std::lround(s_ * double(total)), total, grain_), total);
    }
    void observe(const xmem::split::step& st) override {
        if (st.done.size() != 2 || !(st.done[0] > 0) || !(st.done[1] > 0)) return;
        const double g = (st.done[0] - st.done[1]) / (st.done[0] + st.done[1]);
        t_++, m_ = B1 * m_ + (1 - B1) * g, v_ = B2 * v_ + (1 - B2) * g * g;
        const double mh = m_ / (1 - std::pow(B1, t_)), vh = v_ / (1 - std::pow(B2, t_));
        s_ = std::clamp(s_ - lr_ * mh / (std::sqrt(vh) + 1e-8), 0.0, 1.0);
    }
    bool timed() const override { return true; }

private:
    static constexpr double B1 = 0.9, B2 = 0.999;
    double s_;
    long grain_, total_ = 0;
    double lr_, m_ = 0, v_ = 0;
    int t_ = 0;
};

long arg(int argc, char** argv, const char* name, long dflt)
{
    for (int i = 2; i + 1 < argc; i++)
        if (!std::strcmp(argv[i], name)) return std::stol(argv[i + 1]);
    return dflt;
}

int run(int argc, char** argv)
{
    if (argc < 2) throw std::invalid_argument("usage: split_ram fixed:F|dyn [--mb D] [--steps S] [--phases P] [--threads T] [--nb B] [--gpu G] [--nbgpu H]");
    const std::string pol = argv[1];
    const long mb = arg(argc, argv, "--mb", 256), steps = arg(argc, argv, "--steps", 40);
    const int threads = int(arg(argc, argv, "--threads", 8)), nb = int(arg(argc, argv, "--nb", 4));
    const int gpu = int(arg(argc, argv, "--gpu", 1)), nbgpu = int(arg(argc, argv, "--nbgpu", 2));
    std::string phases = "WQDPCQ";
    for (int i = 2; i + 1 < argc; i++)
        if (!std::strcmp(argv[i], "--phases")) phases = argv[i + 1];
    const long n4 = mb * (1 << 20) / 16, grain = 1 << 14;

    std::shared_ptr<xmem::split::policy> p;
    if (pol == "dyn") p = std::make_shared<xmem::split::finish_order>(n4 / 2 / grain * grain, false, grain);
    else if (pol.rfind("adam:", 0) == 0) p = std::make_shared<adam_share>(0.5, grain, std::stod(pol.substr(5)));
    else if (pol == "rate") p = std::make_shared<xmem::split::rate_shift>(n4 / 2 / grain * grain, grain);
    else if (pol.rfind("fixed:", 0) == 0) {
        const double f = std::stod(pol.substr(6));
        if (!(f >= 0 && f <= 1)) throw std::invalid_argument("fixed share outside [0, 1]");
        p = std::make_shared<xmem::split::fixed>(long(f * n4) / grain * grain, grain);
    } else throw std::invalid_argument("policy: fixed:F, dyn or rate");

    ck(cudaSetDevice(gpu), "gpu");
    float4* x = nullptr;
    ck(cudaHostAlloc(&x, n4 * 16, cudaHostAllocMapped), "pinned data");
    std::fill(reinterpret_cast<float*>(x), reinterpret_cast<float*>(x) + n4 * 4, 1.0f);
    double* gsum = nullptr;
    ck(cudaMallocManaged(&gsum, sizeof(double)), "sum");
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    int sms = 0;
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu), "sms");
    neighbours nbr(nb, nbgpu, size_t(mb) << 20);
    xmem::split::runner r(p);
    std::printf("phase,step,gpu_share,seconds\n");
    for (const char ph : phases) {
        nbr.phase = ph;
        for (long k = 0; k < steps; k++) {
            const double t0 = now();
            const std::vector<long> c = r.begin(1, n4);
            *gsum = 0;
            double csum = 0;
            r.run(s, [&](long lo, long hi) { if (hi > lo) sum_k<<<sms * 4, 256, 0, s>>>(x, lo, hi, gsum); },
                  [&](long lo, long hi) {
                      double acc = 0;
#pragma omp parallel for num_threads(threads) reduction(+ : acc) schedule(static)
                      for (long i = lo; i < hi; i++) acc += double(x[i].x + x[i].y + x[i].z + x[i].w);
                      csum = acc;
                  });
            ck(cudaStreamSynchronize(s), "step");
            const double dt = now() - t0;
            if (*gsum + csum != 4.0 * double(n4)) throw std::runtime_error("step " + std::to_string(k) + ": wrong sum");
            std::printf("%c,%ld,%.4f,%.6f\n", ph, k, double(c[0]) / double(n4), dt);
        }
    }
    r.begin(1, n4);
    ck(cudaStreamDestroy(s), "stream"), ck(cudaFree(gsum), "sum"), ck(cudaFreeHost(x), "data");
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("split_ram", run, argc, argv); }
