// Arm iii, the BaM class: xmem direct. GPU threads write the commands, ring the doorbells and poll the completions on
// the GPU's reserved queues (xmem::device; XMEM_DEV: through a claim's node), each page by P2P into its slot of the
// device's VRAM. Root. Reads only: every command is NVME_READ of a page of the plan, inside the range.
#pragma once
#include <cuda.h>

#include <memory>

#include "core/cuda_raii.h"
#include "read/reader.h"
#include "xmem/nvme/host.h"

namespace vsearch {

// depth threads share the queues in whole warps (xmem::warp_queue), each with one read in flight; the thread of rank r
// reads pages r, r + depth, ... on queue r % nq.
__global__ void gpu_reads(xmem::cache c, const uint64_t* page, uint64_t n, unsigned depth, uint64_t page0, unsigned long long* failed)
{
    unsigned r = 0;
    xmem::nvme_queue* q = xmem::warp_queue(c.dev, depth, blockIdx.x * blockDim.x + threadIdx.x, r);
    if (!q) return;
    for (uint64_t j = r; j < n; j += depth)
        if (xmem::nvme_io(*q, c.dev.nsid[0], xmem::NVME_READ, c.dev.lba0[0] + (page0 + page[j]) * c.dev.lbas, c.dev.lbas,
                          c.dev.bus[j], c.dev.bus[c.dev.slots + j])) {
            atomicAdd(failed, 1ull);
            return;
        }
}

class gpu_reader : public reader {
public:
    gpu_reader(const xmem::drive_options& o, size_t pages, unsigned depth, uint64_t first)
        : hw_(uint32_t(pages), 0, 0, nullptr, o), depth_(depth), page0_(first / PAGE)
    {
        if (xmem::page_bytes(hw_.get()) != PAGE) throw std::runtime_error("gpu: XMEM_PAGE must be 4096");
        if (!depth || depth > hw_.get().dev.nq * xmem::IDS) throw std::runtime_error("gpu: VSEARCH_DEPTH from 1 to XMEM_QUEUES x 63");
        unsigned long long* f = nullptr;  // managed, as bench/ssd.cu's counters: read after the sync without a copy
        xmem::arbiter::check_rt(cudaMallocManaged(&f, sizeof *f), "gpu: failure count");
        failed_.reset(f);
        *f = 0;
    }
    const char* base() const override { return reinterpret_cast<const char*>(hw_.get().l1); }
    void read(const plan& p, const uint64_t* dev_page) override
    {
        const uint64_t n = p.page.size();
        const unsigned nq = hw_.get().dev.nq, t = nq * xmem::warp_queue_threads(depth_, nq);
        gpu_reads<<<(t + 127) / 128, std::min(t, 128u)>>>(hw_.get(), dev_page, n, depth_, page0_, failed_.get());
        xmem::arbiter::check_rt(cudaDeviceSynchronize(), "gpu: read kernel");
        if (*failed_) throw std::runtime_error("gpu: " + std::to_string(*failed_) + " reads failed or timed out");
        if (hw_.needs_p2p_flush())  // this GPU may show a completion before the data it follows
            xmem::arbiter::check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                               CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER), "gpu: flush peer writes");
        drive_bytes = n * PAGE;
    }

private:
    xmem::device hw_;
    unsigned depth_;
    uint64_t page0_;
    std::unique_ptr<unsigned long long, cudaError_t (*)(void*)> failed_{nullptr, &cudaFree};
};

}  // namespace vsearch
