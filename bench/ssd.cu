// xmem on a real SSD (environment: see include/xmem/host.h). Run as root.
// XMEM_SOFT=1: no NVMe; a CPU thread plays the controller on the partitions of XMEM_PART (tests/softnvme.h), so pages
// really reach the disks, through Linux, but timings are the CPU's.
//   ssd fill PAGES [L1 L2]       GPU writes a pattern into every page of the partition's first PAGES pages
//   ssd check PAGES L1 L2        GPU reads every word back and counts mismatches
//   ssd rand PAGES L1 L2 THREADS READS HOT
//                                random 8-byte reads, HOT% from a set that fits L1, the rest uniform;
//                                prints CSV: pages,l1,l2,threads,reads,us,reads_per_s,l1_hits,l2_hits,ssd_reads,ssd_writes,error
#include <fcntl.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "xmem/drives.h"
#include "../tests/softnvme.h"
#include "xmem/host.h"

__host__ __device__ inline uint64_t word(uint64_t p, unsigned w) { return p << 32 | w; }
__device__ inline unsigned words(const xmem::cache& c) { return xmem::page_bytes(c) / 8; }

__global__ void fill(xmem::cache c, uint64_t pages)
{
    const uint64_t warps = gridDim.x * blockDim.x / 32;
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < pages; p += warps)
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            xmem::write<uint64_t>(c, p * words(c) + w, word(p, w));
}

__global__ void check(xmem::cache c, uint64_t pages, unsigned long long* wrong)
{
    const uint64_t warps = gridDim.x * blockDim.x / 32;
    for (uint64_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32; p < pages; p += warps)
        for (unsigned w = xmem::lane_id(); w < words(c); w += 32)
            if (xmem::read<uint64_t>(c, p * words(c) + w) != word(p, w))
                atomicAdd(wrong, 1ull);
}

__global__ void rand_reads(xmem::cache c, uint64_t pages, unsigned reads, unsigned hot, unsigned long long* sum)
{
    uint64_t x = (blockIdx.x * blockDim.x + threadIdx.x) * 0x9E3779B97F4A7C15ull + 1, s = 0;
    for (unsigned r = 0; r < reads; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t p = (x >> 8) % (x % 100 < hot ? c.n1 / 2 : pages);
        s += xmem::read<uint64_t>(c, p * words(c) + (x >> 40) % words(c));
    }
    atomicAdd(sum, (unsigned long long) s);  // keeps the reads
}

static int run(int argc, char** argv)
{
    const char* mode = argc > 2 ? argv[1] : "";
    if (strcmp(mode, "fill") != 0 && strcmp(mode, "check") != 0 && strcmp(mode, "rand") != 0) {
        fprintf(stderr, "usage: ssd fill|check|rand PAGES [L1 L2 THREADS READS HOT]\n");
        return 2;
    }
    const uint64_t pages = xmem::arg_u64(argc, argv, 2, 0);
    const auto n1 = static_cast<uint32_t>(xmem::arg_u64(argc, argv, 3, 4096, 1, UINT32_MAX)),
               n2 = static_cast<uint32_t>(xmem::arg_u64(argc, argv, 4, 16384, 0, UINT32_MAX));
    const auto threads = static_cast<unsigned>(xmem::arg_u64(argc, argv, 5, 16384, 1, UINT32_MAX)),
               reads = static_cast<unsigned>(xmem::arg_u64(argc, argv, 6, 256, 0, UINT32_MAX)),
               hot = static_cast<unsigned>(xmem::arg_u64(argc, argv, 7, 50, 0, 100));
    const bool soft = getenv("XMEM_SOFT");
    if (soft)
        setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // see softnvme.h
    try {
        std::unique_ptr<xmem::device> hw;
        std::unique_ptr<soft_device> sw;
        if (soft) {
            std::vector<int> fds;
            for (const std::string& part : xmem::parts()) {
                const std::string dev = "/dev/" + part;
                fds.push_back(open(dev.c_str(), O_RDWR | O_EXCL));  // a mounted partition is busy
                if (fds.back() < 0)
                    throw std::runtime_error("xmem: " + dev + ": " + strerror(errno));
            }
            for (int fd : fds)
                if (lseek(fd, 0, SEEK_END) < (off_t) ((pages + fds.size() - 1) / fds.size() << xmem::page_shift()))
                    throw std::runtime_error("xmem: a partition of XMEM_PART is smaller than its share of the array");
            sw = std::make_unique<soft_device>(fds, 512, n1, n2, pages, 0);  // pages from block 0, as the SSD path
        } else
            hw = std::make_unique<xmem::device>(n1, n2, pages);
        const xmem::cache& c = soft ? sw->get() : hw->get();
        unsigned long long* out;
        cudaMallocManaged(&out, 8);
        *out = 0;
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0), cudaEventCreate(&t1);
        cudaEventRecord(t0);
        if (strcmp(mode, "fill") == 0)
            fill<<<1024, 128>>>(c, pages);
        else if (strcmp(mode, "check") == 0)
            check<<<1024, 128>>>(c, pages, out);
        else
            rand_reads<<<(threads + 127) / 128, 128>>>(c, pages, reads, hot, out);
        xmem::flush(c, 0);
        cudaEventRecord(t1);
        if (cudaError_t e = cudaDeviceSynchronize()) {
            fprintf(stderr, "kernel: %s\n", cudaGetErrorString(e));
            return 1;
        }
        unsigned long long n[4];
        unsigned err;
        float ms;
        xmem::counters(c, n);
        cudaMemcpy(&err, c.error, sizeof(err), cudaMemcpyDeviceToHost);
        cudaEventElapsedTime(&ms, t0, t1);
        if (strcmp(mode, "rand") == 0)
            printf("%llu,%u,%u,%u,%u,%.0f,%.0f,%llu,%llu,%llu,%llu,0x%x\n", (unsigned long long) pages, n1, n2, threads,
                   reads, ms * 1e3, (double) threads * reads / ms * 1e3, n[0], n[1], n[2], n[3], err);
        else
            printf("%s %llu pages: %.0f ms (%.2f GB/s), SSD reads %llu, SSD writes %llu, wrong words %llu, NVMe error 0x%x\n",
                   mode, (unsigned long long) pages, ms, static_cast<double>(pages * xmem::page_bytes(c)) / (ms * 1e6), n[2], n[3], *out, err);
        return err || (strcmp(mode, "rand") != 0 && *out) ? 1 : 0;  // rand: out is a checksum
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv)
{
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "ssd: %s\n", e.what());
        return 1;
    }
}
