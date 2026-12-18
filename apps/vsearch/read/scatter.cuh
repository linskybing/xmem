// Page indices of one batch scattered into per-drive segments (drive = page % nd): a warp groups equal drives with
// __match_any_sync and takes one shared-memory atomic per group, a block one global atomic per drive. cursor[d] starts at
// drive d's segment offset (drive_partition in pages.h); every slot j < n lands once in its drive's segment.
#pragma once
#include <cstdint>

namespace vsearch {

__device__ inline unsigned lanemask_lt()
{
    unsigned m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

__global__ void scatter_by_drive(const uint64_t* page, uint32_t n, uint32_t nd, uint32_t* cursor, uint64_t* out_page, uint32_t* out_slot)
{
    extern __shared__ uint32_t sm[];
    uint32_t* blk_cnt = sm;
    uint32_t* blk_base = sm + nd;
    const uint32_t tid = threadIdx.x;
    for (uint32_t d = tid; d < nd; d += blockDim.x) blk_cnt[d] = 0;
    __syncthreads();

    const uint64_t j = uint64_t(blockIdx.x) * blockDim.x + tid;
    uint32_t drv = 0, local_off = 0;
    uint64_t pg = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned active = __ballot_sync(__activemask(), j < n);
#endif
    if (j < n) {
        pg = page[j];
        drv = ((nd & (nd - 1u)) == 0u) ? uint32_t(pg & (nd - 1u)) : uint32_t(pg % nd);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(active, drv);
        const unsigned leader = unsigned(__ffs(int(peers)) - 1);
        const unsigned rank = unsigned(__popc(peers & lanemask_lt()));
        uint32_t warp_base = 0;
        if ((tid & 31u) == leader) warp_base = atomicAdd(&blk_cnt[drv], uint32_t(__popc(peers)));
        local_off = __shfl_sync(peers, warp_base, int(leader)) + rank;
#else
        local_off = atomicAdd(&blk_cnt[drv], 1u);
#endif
    }
    __syncthreads();

    for (uint32_t d = tid; d < nd; d += blockDim.x) {
        const uint32_t c = blk_cnt[d];
        blk_base[d] = c ? atomicAdd(cursor + d, c) : 0u;
    }
    __syncthreads();

    if (j < n) {
        const uint32_t pos = blk_base[drv] + local_off;
        out_page[pos] = pg;
        out_slot[pos] = uint32_t(j);
    }
}

}  // namespace vsearch
