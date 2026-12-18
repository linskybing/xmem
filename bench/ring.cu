// The Level A ring's cost: the path emulator used directly (rounds of `batch` and matched-concurrency random pages
// from a host loop) against the same plugin behind the ring, serving cache misses of GPU lanes (L1 far smaller than
// the pages read, no L2). Prints pages / s of both, their ratios, and the pump's rounds by size.
// Usage: ring LANES READS PAGES LAT_NS MBPS BATCH REPS   (page size: XMEM_PAGE)
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "xmem/main.h"
#include "xmem/options.h"
#include "xmem/paths/emu.h"
#include "xmem/core/process.h"
#include "xmem/paths/ring.cuh"

using cache = xmem::ring_device<>::cache_type;

constexpr uint32_t L1_SLOTS = 256, ENTRIES = 1024;

__host__ __device__ inline uint64_t word(uint64_t page) { return page * 0x9E3779B97F4A7C15ull + 1; }

// Each lane reads the first word of READS pages drawn from its own sequence; wrong counts words that do not match.
__global__ void misses(cache c, uint64_t pages, uint32_t lanes, unsigned reads, unsigned seed, unsigned long long* wrong)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= lanes)
        return;
    const uint64_t per = xmem::page_bytes(c) / 8;
    uint64_t x = (tid + 1) * 0x9E3779B97F4A7C15ull ^ seed;
    for (unsigned i = 0; i < reads; i++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const uint64_t p = x % pages;
        if (xmem::read<uint64_t>(c, p * per) != word(p))
            atomicAdd(wrong, 1ull);
    }
}

static double seconds_since(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

static xmem::config emu(uint64_t pages, uint64_t page, uint64_t lat_ns, uint64_t mbps, uint64_t batch)
{
    return {{"pages", std::to_string(pages)}, {"page", std::to_string(page)}, {"slots", std::to_string(2 * batch)},
            {"batch", std::to_string(batch)}, {"lat_ns", std::to_string(lat_ns)}, {"mbps", std::to_string(mbps)}};
}

static void fill(xmem::emu_path& p)
{
    const xmem::caps& c = p.capabilities();
    std::vector<xmem::move> m(c.batch);
    for (uint64_t first = 0; first < c.pages; first += c.batch) {
        const size_t n = std::min<uint64_t>(c.batch, c.pages - first);
        for (size_t k = 0; k < n; k++) {
            m[k] = {first + k, static_cast<uint32_t>(k)};
            *reinterpret_cast<uint64_t*>(p.slots() + k * c.page_bytes) = word(first + k);
        }
        p.write(m.data(), n);
        if (p.wait())
            throw std::runtime_error("ring: filling the emulator failed");
    }
}

// Pages per second of rounds of `round_batch` random pages, issued back to back.
static double direct(xmem::emu_path& p, uint64_t moves, uint64_t round_batch)
{
    const xmem::caps& c = p.capabilities();
    const uint32_t b = static_cast<uint32_t>(std::min<uint64_t>(c.batch, std::max<uint64_t>(1, round_batch)));
    std::vector<xmem::move> m(b);
    std::mt19937_64 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same pages every run
    const auto t = std::chrono::steady_clock::now();
    for (uint64_t done = 0; done < moves; done += b) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(b, moves - done));
        for (size_t k = 0; k < n; k++)
            m[k] = {rng() % c.pages, static_cast<uint32_t>(k)};
        p.read(m.data(), n);
        if (p.wait())
            throw std::runtime_error("ring: a direct round failed");
    }
    return static_cast<double>(moves) / seconds_since(t);
}

static int run(int argc, char** argv)
{
    if (argc < 8) {
        std::fprintf(stderr, "usage: ring LANES READS PAGES LAT_NS MBPS BATCH REPS\n");
        return 2;
    }
    const uint32_t lanes = xmem::arg_u32(argc, argv, 1, 128, 1), reads = xmem::arg_u32(argc, argv, 2, 64, 1);
    const uint64_t pages = xmem::arg_u64(argc, argv, 3, 8192, 1), lat_ns = xmem::arg_u64(argc, argv, 4, 50000, 0);
    const uint64_t mbps = xmem::arg_u64(argc, argv, 5, 4000, 0), batch = xmem::arg_u64(argc, argv, 6, 32, 1);
    const uint32_t reps = xmem::arg_u32(argc, argv, 7, 5, 1);
    const uint64_t page = uint64_t{1} << xmem::page_shift();
    xmem::require_eager_loading();
    xmem::config cfg = emu(pages, page, lat_ns, mbps, batch);
    xmem::emu_path p(cfg);
    fill(p);
    auto free_wrong = [](unsigned long long* q) { xmem::freed(cudaFree(q), "wrong"); };
    unsigned long long* wrong_raw = nullptr;
    if (cudaMallocManaged(&wrong_raw, sizeof *wrong_raw) != cudaSuccess)
        throw std::runtime_error("ring: cudaMallocManaged");
    std::unique_ptr<unsigned long long, decltype(free_wrong)> wrong(wrong_raw, free_wrong);
    const uint32_t block = std::min<uint32_t>(lanes, 128);
    const uint32_t grid = (lanes + block - 1) / block;
    std::vector<uint64_t> last_hist;
    std::printf("rep,lanes,reads,direct_pages_s,matched_direct_s,ring_pages_s,ratio,ratio_matched,ring_reads,wrong,error\n");
    for (uint32_t rep = 0; rep < reps; rep++) {
        const double d = direct(p, uint64_t{lanes} * reads, batch);
        double r = 0;
        unsigned long long n[4] = {};
        unsigned err = 0;
        uint64_t mean_b = 1;
        {
            xmem::ring_device<> dev(p, &p, L1_SLOTS, 0, ENTRIES);
            *wrong = 0;
            const auto t = std::chrono::steady_clock::now();
            misses<<<grid, block>>>(dev.cache(), pages, lanes, reads, rep + 1, wrong.get());
            if (cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("ring: the kernel failed");
            const double s = seconds_since(t);
            if (xmem::counters(dev.cache(), n) != cudaSuccess)
                throw std::runtime_error("ring: counters");
            err = xmem::error(dev.cache());
            r = static_cast<double>(n[xmem::SSD_READS]) / s;
            const std::vector<uint64_t> h = dev.pump().rounds_by_size();
            uint64_t rounds = 0, moves = 0;
            for (size_t k = 1; k < h.size(); k++)
                rounds += h[k], moves += h[k] * k;
            mean_b = rounds ? std::max<uint64_t>(1, (moves + rounds / 2) / rounds) : batch;
            if (rep + 1 == reps)
                last_hist = h;
        }
        const double dm = direct(p, std::max<uint64_t>(mean_b, n[xmem::SSD_READS]), mean_b);
        std::printf("%u,%u,%u,%.0f,%.0f,%.0f,%.3f,%.3f,%llu,%llu,0x%x\n",
                    rep, lanes, reads, d, dm, r, r / d, r / dm, n[xmem::SSD_READS], *wrong, err);
    }
    if (!last_hist.empty()) {
        std::printf("# rounds by size:");
        for (size_t k = 1; k < last_hist.size(); k++)
            if (last_hist[k])
                std::printf(" %zu:%llu", k, (unsigned long long) last_hist[k]);
        std::printf("\n");
    }
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("ring", run, argc, argv); }
