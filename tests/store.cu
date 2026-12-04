// xmem::store end to end on the SSD the environment names (none, XMEM_EMU=1 or XMEM_PART): pages written before the
// cache through put/commit (a kernel fills each put) are read back through the cache, every word checked on the GPU;
// with every page in L2 there must be no SSD read or write; once the store is gone, its VRAM is free again.
// Usage: store PAGES [L2_PAGES|auto] [PUT_PAGES=4096]   (page size: XMEM_PAGE)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "check.h"
#include "xmem/store.h"

__host__ __device__ inline uint64_t word(uint64_t p, uint64_t w) { return p << 32 ^ w * 0x9E3779B97F4A7C15ull; }

__global__ void fill(uint64_t* dst, uint64_t first, uint64_t n, uint64_t words)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n * words; i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        dst[i] = word(first + i / words, i % words);
}

__global__ void check(xmem::cache c, uint64_t pages, uint64_t words, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pages * words; i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        if (xmem::read<uint64_t>(c, i) != word(i / words, i % words))
            atomicAdd(wrong, 1);
}

static int run(int argc, char** argv)
{
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // the emulator's kernel never ends: load ours first
    CK(argc > 1);
    const uint64_t pages = xmem::arg_u64(argc, argv, 1, 0), per_put = xmem::arg_u64(argc, argv, 3, 4096, 1);
    xmem::store::sizes s;
    if (argc > 2 && strcmp(argv[2], "auto") != 0)
        s.l2 = xmem::arg_u64(argc, argv, 2, 0);
    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    size_t free0, free1, total;
    CK(cudaMemGetInfo(&free0, &total) == cudaSuccess);
    auto keep = std::make_unique<xmem::store>(pages, s);
    xmem::store& st = *keep;
    const uint64_t words = (uint64_t) 1 << xmem::page_shift() >> 3;
    cudaStream_t q;
    CK(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking) == cudaSuccess);
    for (uint64_t first = 0; first < pages; first += per_put) {
        const uint64_t n = std::min(per_put, pages - first);
        fill<<<256, 256, 0, q>>>(reinterpret_cast<uint64_t*>(st.put(first, n)), first, n, words);
        st.commit(q);
    }
    unsigned long long* wrong;
    CK(cudaMallocManaged(&wrong, 8) == cudaSuccess);
    *wrong = 0;
    st.open();
    st.start();
    check<<<256, 256, 0, q>>>(st.get(), pages, words, wrong);
    CK(cudaStreamSynchronize(q) == cudaSuccess);
    unsigned long long n[4];
    st.counters(n);
    st.stop();
    const bool right = !*wrong && (!st.fits() || (!n[2] && !n[3]));
    printf("store %llu pages, L1 %llu, L2 %llu%s: wrong words %llu, L1 hits %llu, L2 hits %llu, SSD reads %llu, "
           "SSD writes %llu\n", (unsigned long long) pages, (unsigned long long) st.l1(), (unsigned long long) st.l2(),
           st.fits() ? " (all in L2)" : "", *wrong, n[0], n[1], n[2], n[3]);
    keep.reset();
    cudaFree(wrong), cudaStreamDestroy(q);
    CK(cudaMemGetInfo(&free1, &total) == cudaSuccess);
    const bool freed = free1 + (16 << 20) >= free0;  // slack: the context's own growth
    printf("VRAM after the store: %lld MiB below the start\n%s\n", ((long long) free0 - (long long) free1) >> 20,
           right && freed ? "STORE OK" : "STORE FAILED");
    return !(right && freed);
}

int main(int argc, char** argv)
{
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "store: %s\n", e.what());
        return 1;
    }
}
