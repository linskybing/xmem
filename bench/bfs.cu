// BFS over an R-MAT graph whose neighbor array lives on the emulated SSD (xmem/nvme/emu.cuh) and is read
// through an xmem::array; offsets and levels stay in VRAM. Each level's frontier is sorted by vertex, so the
// warps walk the neighbor array in order (a page holds the lists of many consecutive vertices), and split
// into chunks of one page of neighbors, one warp per chunk, so hubs do not leave a tail of single warps.
// Levels are checked against a CPU BFS.
//   bfs SCALE DEGREE L1 L2 QUEUES LAT_NS IOPS REPS [BLOCKS=1024 of 128 threads [MBPS]]   (page size: XMEM_PAGE)
// One CSV row per repetition:
//   scale,degree,edges,pages,l1,l2,lat_ns,iops,rep,us,edges_per_s,l1_hits,l2_hits,ssd_reads,wrong,page,mbps,error
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <cstdio>
#include <cstdlib>
#include <queue>
#include <random>

#include "xmem/array.cuh"
#include "xmem/nvme/emu.cuh"
#include "xmem/main.h"

constexpr uint32_t UNSEEN = ~0u;

constexpr bool SORT = true;  // false: frontier in discovery order, for comparison
constexpr bool USE_PIN = true;  // false: the array's operator[] per element, for comparison
// step's blocks: 4 of 128 threads per SM need <= 128 registers; at 129-130 only 3 fit, 25 % fewer misses in flight
constexpr int STEP_THREADS = 128, STEP_BLOCKS = 4;

__global__ void chunks(const uint64_t* off, const uint32_t* in, uint32_t n_in, uint32_t chunk, uint32_t* count)
{
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < n_in; k += gridDim.x * blockDim.x)
        count[k] = (off[in[k] + 1] - off[in[k]] + chunk - 1) / chunk;
}

__global__ void __launch_bounds__(STEP_THREADS, STEP_BLOCKS)
step(xmem::array<const uint32_t, xmem::cache> nbr, const uint64_t* off, uint32_t* level, const uint32_t* in, uint32_t n_in,
     const uint32_t* first, uint32_t n_chunks, uint32_t* out, uint32_t* n_out, uint32_t depth)
{
    const uint32_t warps = gridDim.x * blockDim.x / 32, lane = xmem::lane_id(), chunk = xmem::page_bytes(nbr.accessor().cache()) / 4;
    for (uint32_t k = (blockIdx.x * blockDim.x + threadIdx.x) / 32; k < n_chunks; k += warps) {
        uint32_t lo = 0, hi = n_in - 1;  // the frontier vertex whose chunks include k
        while (lo < hi) {
            const uint32_t mid = (lo + hi + 1) / 2;
            first[mid] <= k ? lo = mid : hi = mid - 1;
        }
        const uint32_t u = in[lo];
        const uint64_t begin = off[u] + (uint64_t) (k - first[lo]) * chunk, end = min(begin + chunk, off[u + 1]);
        auto nb = xmem::pin(nbr, begin);  // a chunk spans at most two pages: keep them while the lanes walk it
        for (uint64_t e = begin + lane; e < end; e += 32) {  // lanes read consecutive neighbors
            const uint32_t v = USE_PIN ? nb[e] : nbr[e];
            if (atomicCAS(&level[v], UNSEEN, depth + 1) == UNSEEN)
                out[atomicAdd(n_out, 1u)] = v;
        }
    }
}

static int run(int argc, char** argv)
{
    xmem::require_eager_loading();  // the controller kernel never ends; cub launches kernels of its own
    if (argc < 9) {
        fprintf(stderr, "usage: bfs SCALE DEGREE L1 L2 QUEUES LAT_NS IOPS REPS [BLOCKS [MBPS]]\n");
        return 2;
    }
    const auto scale = xmem::arg_u32(argc, argv, 1, 0, 1, 31),
               degree = xmem::arg_u32(argc, argv, 2, 0, 1),
               reps = xmem::arg_u32(argc, argv, 8, 0, 1);
    const auto n1 = xmem::arg_u32(argc, argv, 3, 0, 0),
               n2 = xmem::arg_u32(argc, argv, 4, 0, 0),
               nq = xmem::arg_u32(argc, argv, 5, 0, 1);
    const uint64_t lat = xmem::arg_u64(argc, argv, 6, 0), iops = xmem::arg_u64(argc, argv, 7, 0);
    const auto blocks = xmem::arg_u32(argc, argv, 9, 1024, 1);
    const uint64_t mbps = xmem::arg_u64(argc, argv, 10, 0);
    const uint32_t n = 1u << scale;
    const size_t nz = n;  // sizes below are in size_t
    const uint64_t m = static_cast<uint64_t>(n) * degree;

    // R-MAT edges (a=0.57, b=c=0.19), undirected, as CSR.
    std::mt19937_64 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): fixed seed, reproducible graph
    std::uniform_real_distribution<double> r01(0, 1);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(2 * m);
    for (uint64_t e = 0; e < m; e++) {
        uint32_t u = 0, v = 0;
        for (unsigned b = 0; b < scale; b++) {
            const double x = r01(rng);
            const unsigned bu = x >= 0.57 + 0.19, bv = (x >= 0.57 && x < 0.76) || x >= 0.95;
            u |= bu << b, v |= bv << b;
        }
        edges.emplace_back(u, v), edges.emplace_back(v, u);
    }
    std::vector<uint64_t> off(n + 1, 0);
    for (auto& [u, v] : edges)
        off[u + 1]++;
    for (uint32_t u = 0; u < n; u++)
        off[u + 1] += off[u];
    std::vector<uint32_t> nbr(edges.size());
    {
        std::vector<uint64_t> pos(off.begin(), off.end() - 1);
        for (auto& [u, v] : edges)
            nbr[pos[u]++] = v;
    }
    uint32_t src = 0;
    while (off[src + 1] == off[src])
        src++;
    std::vector<uint32_t> ref(n, UNSEEN);  // CPU BFS
    {
        std::queue<uint32_t> q;
        ref[src] = 0, q.push(src);
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            for (uint64_t e = off[u]; e < off[u + 1]; e++)
                if (ref[nbr[e]] == UNSEEN)
                    ref[nbr[e]] = ref[u] + 1, q.push(nbr[e]);
        }
    }

    const uint64_t page = 1ull << xmem::page_shift(), pages = (nbr.size() * 4 + page - 1) / page;
    emu_device d(n1, n2, nq, pages, xmem::page_shift());
    cudaMemcpy(d.disk, nbr.data(), nbr.size() * 4, cudaMemcpyHostToDevice);
    const auto nbr_array = xmem::make_array<const uint32_t>(d.c, 0, nbr.size());
    uint64_t* doff;
    uint32_t *level, *fa, *fb, *count, *n_next, *first;
    const uint32_t zero = 0;
    cudaMalloc(&doff, (nz + 1) * 8), cudaMalloc(&level, nz * 4), cudaMalloc(&fa, nz * 4), cudaMalloc(&fb, nz * 4);
    cudaMalloc(&count, 4), cudaMallocHost(&n_next, 8), cudaMalloc(&first, (nz + 1) * 4);
    uint32_t* sorted;
    cudaMalloc(&sorted, nz * 4);
    size_t scan_len = 0, sort_len = 0;  // allocated before the controller runs: cudaFree would wait for it
    void *scratch = nullptr, *sort_scratch = nullptr;
    cub::DeviceScan::ExclusiveSum(scratch, scan_len, first, first, n + 1);
    cub::DeviceRadixSort::SortKeys(sort_scratch, sort_len, fa, sorted, n, 0, static_cast<int>(scale));
    cudaMalloc(&scratch, scan_len), cudaMalloc(&sort_scratch, sort_len);
    cudaMemcpy(doff, off.data(), (nz + 1) * 8, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    d.start(lat, iops, mbps * 1000000);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0), cudaEventCreate(&t1);
    std::vector<uint32_t> got(n);
    for (unsigned rep = 0; rep < reps; rep++) {
        unsigned long long a[4], b[4];
        xmem::counters(d.c, a);
        cudaMemsetAsync(level, 0xff, nz * 4, s);
        cudaMemcpyAsync(level + src, &zero, 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(fa, &src, 4, cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);
        cudaEventRecord(t0, s);
        uint32_t n_in = 1;
        for (uint32_t depth = 0; n_in; depth++) {
            cub::DeviceRadixSort::SortKeys(sort_scratch, sort_len, depth % 2 ? fb : fa, sorted, n_in, 0, static_cast<int>(scale), s);
            const uint32_t* in = SORT ? sorted : depth % 2 ? fb : fa;
            chunks<<<256, 256, 0, s>>>(doff, in, n_in, page / 4, first);
            cudaMemsetAsync(first + n_in, 0, 4, s);
            cub::DeviceScan::ExclusiveSum(scratch, scan_len, first, first, n_in + 1, s);  // first[n_in] = total
            cudaMemcpyAsync(n_next + 1, first + n_in, 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            cudaMemsetAsync(count, 0, 4, s);
            step<<<blocks, STEP_THREADS, 0, s>>>(nbr_array, doff, level, in, n_in, first, n_next[1], depth % 2 ? fa : fb, count, depth);
            cudaMemcpyAsync(n_next, count, 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            n_in = *n_next;
        }
        cudaEventRecord(t1, s);
        cudaStreamSynchronize(s);
        float ms;
        cudaEventElapsedTime(&ms, t0, t1);
        cudaMemcpy(got.data(), level, nz * 4, cudaMemcpyDeviceToHost);
        size_t wrong = 0;
        for (uint32_t u = 0; u < n; u++)
            wrong += got[u] != ref[u];
        xmem::counters(d.c, b);
        unsigned err;
        cudaMemcpy(&err, d.c.error, 4, cudaMemcpyDeviceToHost);
        printf("%u,%u,%zu,%llu,%u,%u,%llu,%llu,%u,%.0f,%.0f,%llu,%llu,%llu,%zu,%llu,%llu,0x%x\n", scale, degree, nbr.size(),
               (unsigned long long) pages, n1, n2, (unsigned long long) lat, (unsigned long long) iops, rep, ms * 1e3,
               static_cast<double>(nbr.size()) / (ms * 1e-3), b[0] - a[0], b[1] - a[1], b[2] - a[2], wrong, (unsigned long long) page,
               (unsigned long long) mbps, err);
        fflush(stdout);
    }
    d.stop_controller();
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("bfs", run, argc, argv); }
