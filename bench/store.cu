// xmem::store's own paths, timed, on the SSD the environment names (none, XMEM_EMU=1 or XMEM_PART; tiers XMEM_L1_BYTES /
// XMEM_L2_BYTES): open() and the destructor; copies in, out and in again of a buffer of ELEMENTS 8-byte words
// against copies of the same pageable memory (cudaMemcpy, the reference); random reads of never-written data (zero pages) against the same
// reads of loaded data; first writes, one per page, of never-written data against writes to loaded pages.
//   store ELEMENTS REPS   one CSV row per repetition: what,bytes,rep,us,rate,reference_rate
//   (rates: load / fetch / reload / copies in GB/s, reads and writes in accesses/s)
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../tests/check.h"
#include "xmem/main.h"
#include "xmem/store.h"

__global__ void random_reads(xmem::array<const uint64_t> a, unsigned reads, unsigned long long* sum)
{
    uint64_t x = (blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x) * 0x9E3779B97F4A7C15ull + 1, s = 0;
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        s += a[x % a.size()];
    }
    if (s == 1)  // keeps the reads; never true for the data here
        atomicAdd(sum, s);
}

// Thread t writes the first word of page t (pages of `per` words), so each write is a page's first.
__global__ void page_writes(xmem::array<uint64_t> a, uint64_t per)
{
    const uint64_t t = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    if (t * per < a.size())
        a[t * per] = t;
}

static double seconds(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static void row(const char* what, uint64_t bytes, unsigned rep, double s, double rate, double ref)
{
    printf("%s,%llu,%u,%.0f,%.6g,%.6g\n", what, (unsigned long long) bytes, rep, s * 1e6, rate, ref);
    fflush(stdout);
}

static int run(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: store ELEMENTS REPS\n");
        return 2;
    }
    const uint64_t n = xmem::arg_u64(argc, argv, 1, 0, 1), bytes = n * 8;
    const double gb = static_cast<double>(bytes) * 1e-9;
    const unsigned reps = xmem::arg_u32(argc, argv, 2, 0, 1), threads = 1 << 16, reads = 256;
    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    std::vector<uint64_t> host(n);
    for (uint64_t i = 0; i < n; i++)
        host[i] = i | 1;  // nonzero
    uint64_t *pinned, *dev;
    unsigned long long* sum;
    CK(cudaMallocHost(&pinned, bytes) == cudaSuccess && cudaMalloc(&dev, bytes) == cudaSuccess && cudaMallocHost(&sum, 8) == cudaSuccess);
    for (unsigned rep = 0; rep < reps; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        CK(cudaMemcpy(dev, pinned, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        const double h2d = gb / seconds(t0);
        t0 = std::chrono::steady_clock::now();
        CK(cudaMemcpy(pinned, dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double d2h = gb / seconds(t0);
        row("copy_h2d", bytes, rep, gb / h2d, h2d, h2d);
        row("copy_d2h", bytes, rep, gb / d2h, d2h, d2h);
        // the same copies from and to the caller's pageable memory (what load and fetch move), and the host's own copy
        t0 = std::chrono::steady_clock::now();
        CK(cudaMemcpy(dev, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        const double h2d_pageable = gb / seconds(t0);
        t0 = std::chrono::steady_clock::now();
        CK(cudaMemcpy(host.data(), dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double d2h_pageable = gb / seconds(t0);
        t0 = std::chrono::steady_clock::now();
        memcpy(pinned, host.data(), bytes);
        const double host_copy = gb / seconds(t0);
        row("copy_h2d_pageable", bytes, rep, gb / h2d_pageable, h2d_pageable, h2d_pageable);
        row("copy_d2h_pageable", bytes, rep, gb / d2h_pageable, d2h_pageable, d2h_pageable);
        row("host_memcpy", bytes, rep, gb / host_copy, host_copy, host_copy);
        t0 = std::chrono::steady_clock::now();
        auto st = std::make_unique<xmem::store>();
        {
            auto loaded = st->allocate<uint64_t>(n), fresh = st->allocate<uint64_t>(n);
            st->open();
            row("open", 2 * bytes, rep, seconds(t0), 0, 0);
            const auto s = st->stream();
            t0 = std::chrono::steady_clock::now();
            xmem::copy(host, loaded, s);
            row("load", bytes, rep, seconds(t0), gb / seconds(t0), h2d_pageable);
            t0 = std::chrono::steady_clock::now();
            xmem::copy(loaded, host, s);
            row("fetch", bytes, rep, seconds(t0), gb / seconds(t0), d2h_pageable);
            t0 = std::chrono::steady_clock::now();
            xmem::copy(host, loaded, s);  // again, over pages now in the tiers
            row("reload", bytes, rep, seconds(t0), gb / seconds(t0), h2d_pageable);
            for (uint64_t i = 0; i < n; i++)
                CK(host[i] == (i | 1));
            double rate[2];
            for (int z = 0; z < 2; z++) {
                const auto& h = z ? fresh : loaded;
                random_reads<<<threads / 256, 256, 0, s.get()>>>(h.view(), reads, sum);  // warm
                s.sync();
                t0 = std::chrono::steady_clock::now();
                random_reads<<<threads / 256, 256, 0, s.get()>>>(h.view(), reads, sum);
                s.sync();
                rate[z] = double(threads) * reads / seconds(t0);
            }
            row("read_loaded", bytes, rep, threads * double(reads) / rate[0], rate[0], rate[0]);
            row("read_zero", bytes, rep, threads * double(reads) / rate[1], rate[1], rate[0]);
            const uint64_t per = st->cache().shift >= 3 ? uint64_t{1} << (st->cache().shift - 3) : 1, pages = n / per;
            double write[2];
            for (int z = 0; z < 2; z++) {
                t0 = std::chrono::steady_clock::now();
                page_writes<<<static_cast<unsigned>((pages + 255) / 256), 256, 0, s.get()>>>((z ? fresh : loaded).view(), per);
                s.sync();
                write[z] = static_cast<double>(pages) / seconds(t0);
            }
            row("first_write_loaded", bytes, rep, static_cast<double>(pages) / write[0], write[0], write[0]);
            row("first_write_zero", bytes, rep, static_cast<double>(pages) / write[1], write[1], write[0]);
            CK(!st->status());
        }  // the buffers go before their store
        t0 = std::chrono::steady_clock::now();
        st.reset();
        row("destroy", 2 * bytes, rep, seconds(t0), 0, 0);
    }
    cudaFreeHost(pinned), cudaFree(dev), cudaFreeHost(sum);
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("store", run, argc, argv); }
