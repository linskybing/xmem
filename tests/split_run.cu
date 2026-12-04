// xmem::split::runner with a GPU kernel and a CPU loop that each sum their share of one host array read in place: the
// division converges where both finish together, and the result is exact at every step.
#include <cassert>
#include <cstdio>

#include "xmem/split_run.cuh"

__global__ void sum_k(const float* x, long lo, long hi, float* out) {
    float s = 0;
    for (long i = lo + threadIdx.x; i < hi; i += blockDim.x) s += x[i];
    atomicAdd(out, s);
}

static int run() {
    const long n = 1 << 24;
    float *x, *gpu_sum;
    cudaHostAlloc(&x, n * sizeof(float), cudaHostAllocMapped);  // pinned host RAM: the GPU reads it in place over PCIe
    cudaMallocManaged(&gpu_sum, sizeof(float));
    for (long i = 0; i < n; i++) x[i] = 1.0f;
    xmem::split::runner r(std::make_shared<xmem::split::finish_order>(n / 2, false, 1024));
    for (int step = 0; step < 30; step++) {
        r.begin(1, n);
        double cpu_sum = 0;
        *gpu_sum = 0;
        r.run(0, [&](long lo, long hi) { if (hi > lo) sum_k<<<1, 256>>>(x, lo, hi, gpu_sum); },
                 [&](long lo, long hi) { for (long i = lo; i < hi; i++) cpu_sum += x[i]; });
        cudaDeviceSynchronize();
        assert(*gpu_sum + cpu_sum == double(n));
    }
    auto& tuned = static_cast<const xmem::split::finish_order&>(r.tuned());
    std::printf("split_run ok: GPU share %.2f of %ld units\n", double(tuned.at().at(1)) / n, n);
    return 0;
}

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "split_run: %s\n", e.what());
        return 1;
    }
}
