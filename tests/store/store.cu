// xmem::store end to end on the SSD the environment names (none, XMEM_EMU=1 or XMEM_PART): two buffers copied from host
// vectors are checked and rewritten by a kernel through their views and copied back; a third, never written, reads as
// zeros; a fourth, written then freed, reads as zeros again; with everything in L2 there is no SSD read or write; once
// the store is gone its VRAM is free again.
// Usage: store ELEMENTS   (page size: XMEM_PAGE; tiers: XMEM_L1_BYTES, XMEM_L2_BYTES)
#include <cstdio>
#include <memory>
#include <optional>
#include <vector>

#include "../check.h"
#include "xmem/main.h"
#include "xmem/store.h"

__host__ __device__ inline uint64_t word(uint64_t i) { return i * 0x9E3779B97F4A7C15ull; }

__global__ void check(xmem::array<const uint64_t> a, xmem::array<uint32_t> b, xmem::array<const uint64_t> z,
                      unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < a.size(); i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint32_t v = b[i];
        if (a[i] != word(i) || v != static_cast<uint32_t>(word(i)) || z[i])
            atomicAdd(wrong, 1ull);
        b[i] = ~v;
    }
}

__global__ void zeros(xmem::array<const uint64_t> z, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < z.size(); i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        if (z[i])
            atomicAdd(wrong, 1ull);
}

static int run(int argc, char** argv)
{
    CK(argc > 1);
    const uint64_t n = xmem::arg_u64(argc, argv, 1, 0, 1);
    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    size_t free0, free1, total;
    CK(cudaMemGetInfo(&free0, &total) == cudaSuccess);
    std::vector<uint64_t> a(n);
    std::vector<uint32_t> b(n), back(n);
    for (uint64_t i = 0; i < n; i++)
        a[i] = word(i), b[i] = static_cast<uint32_t>(word(i));
    unsigned long long *wrong, c[4];
    CK(cudaMallocHost(&wrong, 2 * sizeof *wrong) == cudaSuccess);
    wrong[0] = wrong[1] = 0;
    bool fits;
    uint64_t l1, l2, pages;
    std::error_code status;
    {
        xmem::store st;
        auto ha = st.allocate<uint64_t>(n);
        auto hb = st.allocate<uint32_t>(n);
        auto hz = st.allocate<uint64_t>(n);
        std::optional<xmem::buffer<uint64_t>> hf(st.allocate<uint64_t>(n));  // freed below
        st.open();
        const auto s = st.stream();
        xmem::copy(a, ha, s);
        xmem::copy(b, hb, s);
        xmem::copy(a, *hf, s);
        check<<<256, 256, 0, s.get()>>>(ha.view(), hb.view(), hz.view(), wrong);
        const uint64_t freed = hf->first();
        hf.reset();
        zeros<<<256, 256, 0, s.get()>>>(xmem::make_array<const uint64_t>(st.cache(), freed, n), wrong + 1);
        s.sync();
        status = st.status();
        xmem::copy(hb, back, s);
        st.counters(c);
        l1 = st.l1(), l2 = st.l2(), pages = st.pages(), fits = l2 >= pages;
    }
    uint64_t flipped_wrong = 0;
    for (uint64_t i = 0; i < n; i++)
        flipped_wrong += back[i] != ~b[i];
    const bool right = !wrong[0] && !wrong[1] && !flipped_wrong && !status && (!fits || (!c[2] && !c[3]));
    printf("store %llu elements x 4 (%llu pages), L1 %llu, L2 %llu%s: wrong in the kernel %llu, freed not zero %llu, after the "
           "copy back %llu, status \"%s\"; L1 hits %llu, L2 hits %llu, SSD reads %llu, SSD writes %llu\n", (unsigned long long) n,
           (unsigned long long) pages, (unsigned long long) l1, (unsigned long long) l2, fits ? " (all in L2)" : "", wrong[0],
           wrong[1], (unsigned long long) flipped_wrong, status.message().c_str(), c[0], c[1], c[2], c[3]);
    cudaFreeHost(wrong);
    CK(cudaMemGetInfo(&free1, &total) == cudaSuccess);
    const bool freed = free1 + (16 << 20) >= free0;  // slack: the context's own growth
    printf("VRAM after the store: %lld MiB below the start\n%s\n", ((long long) free0 - (long long) free1) >> 20,
           right && freed ? "STORE OK" : "STORE FAILED");
    return !(right && freed);
}

int main(int argc, char** argv) { return xmem::guarded("store", run, argc, argv); }
