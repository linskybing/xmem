// scatter_by_drive against drive_partition: for each drive count and batch size, every drive's segment must hold exactly
// the (page, slot) pairs whose page maps to that drive, each slot once; inputs: random pages, all on one drive,
// alternating drives. Sizes straddle warp and block edges. Run under compute-sanitizer memcheck / racecheck / synccheck.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pages.h"
#include "read/scatter.cuh"

namespace {

void ck(cudaError_t e, const char* w)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
}

// Returns true if the GPU's segments equal the host's partition (as multisets of (page, slot)).
bool one(const std::vector<uint64_t>& page, uint32_t nd)
{
    const uint32_t n = uint32_t(page.size());
    std::vector<uint32_t> cnt, off;
    vsearch::drive_partition(page, nd, cnt, off);
    uint64_t *dp = nullptr, *dout = nullptr;
    uint32_t *dcur = nullptr, *dslot = nullptr;
    ck(cudaMalloc(&dp, n * 8ull), "page"), ck(cudaMalloc(&dout, n * 8ull), "out"), ck(cudaMalloc(&dslot, n * 4ull), "slot");
    ck(cudaMalloc(&dcur, nd * 4ull), "cursor");
    ck(cudaMemcpy(dp, page.data(), n * 8ull, cudaMemcpyHostToDevice), "page in");
    ck(cudaMemcpy(dcur, off.data(), nd * 4ull, cudaMemcpyHostToDevice), "cursor in");
    ck(cudaMemset(dout, 0xff, n * 8ull), "out fill"), ck(cudaMemset(dslot, 0xff, n * 4ull), "slot fill");
    vsearch::scatter_by_drive<<<(n + 255) / 256, 256, nd * 2 * sizeof(uint32_t)>>>(dp, n, nd, dcur, dout, dslot);
    ck(cudaGetLastError(), "launch"), ck(cudaDeviceSynchronize(), "sync");
    std::vector<uint64_t> out(n);
    std::vector<uint32_t> slot(n), cur(nd);
    ck(cudaMemcpy(out.data(), dout, n * 8ull, cudaMemcpyDeviceToHost), "out");
    ck(cudaMemcpy(slot.data(), dslot, n * 4ull, cudaMemcpyDeviceToHost), "slot out");
    ck(cudaMemcpy(cur.data(), dcur, nd * 4ull, cudaMemcpyDeviceToHost), "cursor out");
    cudaFree(dp), cudaFree(dout), cudaFree(dslot), cudaFree(dcur);
    bool ok = true;
    std::vector<char> seen(n, 0);
    for (uint32_t d = 0; d < nd; d++) {
        ok &= cur[d] == off[d] + cnt[d];  // every block's reservation accounted for
        for (uint32_t k = off[d]; k < off[d] + cnt[d]; k++) {
            const uint32_t j = slot[k];
            if (j >= n || seen[j] || out[k] != page[j] || vsearch::drive_of(page[j], nd) != d) { ok = false; continue; }
            seen[j] = 1;
        }
    }
    return ok && std::all_of(seen.begin(), seen.end(), [](char c) { return c; });
}

}  // namespace

int main()
{
    try {
        std::mt19937_64 rng(42);
        unsigned cases = 0, bad = 0;
        for (uint32_t nd : {1u, 2u, 3u, 4u, 5u, 8u, 16u, 300u})
            for (uint32_t n : {1u, 31u, 32u, 33u, 255u, 257u, 4096u, 100003u})
                for (int kind = 0; kind < 3; kind++) {
                    std::vector<uint64_t> page(n);
                    for (uint32_t j = 0; j < n; j++) page[j] = kind == 0 ? rng() >> 4 : kind == 1 ? uint64_t(nd) * (rng() >> 8) : j;
                    cases++;
                    if (!one(page, nd)) { bad++; std::printf("  FAIL nd=%u n=%u kind=%d\n", nd, n, kind); }
                }
        std::printf("%s scatter_by_drive: %u cases, %u failed\n", bad ? "FAIL" : "PASS", cases, bad);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_scatter: %s\n", e.what());
        return 2;
    }
}
