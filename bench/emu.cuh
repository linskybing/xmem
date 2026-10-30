// An NVMe controller played by the GPU itself, for benchmarks on machines without an SSD: one warp per
// queue fetches submission entries from host RAM, moves the data between a disk image in VRAM and the
// PRP address (a device pointer in this mode) and completes each command lat_ns after it arrived and no
// sooner than gap_ns after the queue's previous completion (an IOPS ceiling of nq * 1e9 / gap_ns), in arrival
// order. It shows what the GPU side of xmem sustains under an SSD-like latency and rate; it is not an SSD.
#pragma once
#include <cstring>
#include <stdexcept>
#include <vector>

#include "xmem/cache.cuh"

struct emu_queue { const uint4* sq; const volatile uint32_t* sq_db; volatile uint32_t* cq; };

__global__ void emu_nvme(const emu_queue* qs, uint8_t* disk, unsigned blk, uint64_t lat_ns, uint64_t gap_ns,
                         const volatile int* stop)
{
    __shared__ unsigned id[xmem::QD];
    __shared__ uint64_t due[xmem::QD];
    const emu_queue q = qs[blockIdx.x];  // one warp per block, one block per queue
    const unsigned lane = threadIdx.x;
    unsigned head = 0, done = 0, arrived = 0;
    uint64_t last = 0;  // due time of the latest arrival
    while (!*stop) {
        const unsigned tail = *q.sq_db, ready = (tail - head) % xmem::QD;
        for (unsigned b = 0; b < ready; b += 8) {  // up to 8 entries per round, 4 lanes each
            const unsigned k = lane / 4, mine = b + k < ready;
            const uint4 v = mine ? __ldcv(q.sq + (head + b + k) % xmem::QD * 4 + lane % 4) : make_uint4(0, 0, 0, 0);
            const unsigned g = lane & ~3u;  // first lane of this entry's group
            const unsigned dw0 = __shfl_sync(~0u, v.x, g), dw12 = __shfl_sync(~0u, v.x, g + 3);
            const uint64_t prp = __shfl_sync(~0u, v.z, g + 1) | (uint64_t) __shfl_sync(~0u, v.w, g + 1) << 32;
            const uint64_t lba = __shfl_sync(~0u, v.z, g + 2) | (uint64_t) __shfl_sync(~0u, v.w, g + 2) << 32;
            if (mine) {
                const unsigned n = ((dw12 & 0xffff) + 1) * blk;
                const uint4* src = (const uint4*) ((dw0 & 0xff) == xmem::NVME_READ ? disk + lba * blk : (uint8_t*) prp);
                uint4* dst = (uint4*) ((dw0 & 0xff) == xmem::NVME_READ ? (uint8_t*) prp : disk + lba * blk);
                for (unsigned i = lane % 4 * 8; i < n / 16; i += 32) {  // 8 loads in flight per lane
                    uint4 x[8];
#pragma unroll
                    for (int u = 0; u < 8; u++)
                        x[u] = __ldcg(src + i + u);
#pragma unroll
                    for (int u = 0; u < 8; u++)
                        __stcg(dst + i + u, x[u]);
                }
                if (lane % 4 == 0)
                    id[(arrived + k) % xmem::QD] = dw0 >> 16;
            }
            for (unsigned k = 0; k < min(8u, ready - b); k++)  // every lane keeps `last`
                last = max(xmem::now() + lat_ns, last + gap_ns), due[(arrived + k) % xmem::QD] = last;
            arrived += min(8u, ready - b);
        }
        head = tail;
        __syncwarp();
        __threadfence();  // data before completions
        __syncwarp();
        for (; done != arrived && xmem::now() >= due[done % xmem::QD]; done++)
            if (lane == 0)
                q.cq[done % xmem::QD * 4 + 3] = id[done % xmem::QD] | ((done / xmem::QD & 1) ^ 1) << 16;
        __syncwarp();
    }
}

// xmem::cache over a disk image of `pages` pages in VRAM, served by emu_nvme; L1 in VRAM, L2 in host RAM.
struct emu_device {
    xmem::cache c{};
    uint8_t* disk = nullptr;
    emu_queue* eq = nullptr;
    int* stop = nullptr;
    cudaStream_t stream{};

    emu_device(uint32_t n1, uint32_t n2, uint32_t nq, uint64_t pages)
    {
        c.n1 = n1, c.n2 = n2, c.nq = nq, c.lbas = 1, c.nsid = 1;
        uint8_t *sq, *l2, *dsq;
        uint32_t *db, *cq;
        std::vector<uint64_t> bus(n1 + n2);
        if (cudaMalloc(&c.l1, (size_t) n1 * xmem::PAGE) || cudaHostAlloc(&l2, (size_t) (n2 + 1) * xmem::PAGE, cudaHostAllocMapped) ||
            cudaHostGetDevicePointer(&c.l2, l2, 0) || cudaHostAlloc(&sq, nq * 4096, cudaHostAllocMapped) ||
            cudaHostGetDevicePointer(&dsq, sq, 0) || cudaMalloc(&db, nq * 8) || cudaMemset(db, 0, nq * 8) ||
            cudaMalloc(&cq, nq * xmem::QD * 16) || cudaMemset(cq, 0, nq * xmem::QD * 16) ||
            cudaMalloc(&disk, pages * xmem::PAGE) || cudaMalloc(&stop, 4) ||
            xmem::alloc_state(c, pages) || cudaMalloc(&c.q, nq * sizeof(xmem::nvme_queue)) ||
            cudaMalloc(&eq, nq * sizeof(emu_queue)) || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))
            throw std::runtime_error("emu_device: CUDA allocation failed");
        for (uint32_t i = 0; i < n1; i++)
            bus[i] = (uint64_t) (c.l1 + (size_t) i * xmem::PAGE);
        for (uint32_t j = 0; j < n2; j++)
            bus[n1 + j] = (uint64_t) (c.l2 + (size_t) j * xmem::PAGE);
        uint64_t* dbus;
        std::vector<xmem::nvme_queue> hq(nq);
        std::vector<emu_queue> he(nq);
        for (uint32_t k = 0; k < nq; k++) {
            memset(&hq[k], 0, sizeof(hq[k]));
            hq[k].sq = (uint4*) (dsq + k * 4096);
            hq[k].cq = cq + k * xmem::QD * 4;
            hq[k].sq_db = db + k * 2;
            hq[k].cq_db = db + k * 2 + 1;
            he[k] = {(const uint4*) (dsq + k * 4096), db + k * 2, cq + k * xmem::QD * 4};
        }
        if (cudaMalloc(&dbus, bus.size() * 8) || cudaMemcpy(dbus, bus.data(), bus.size() * 8, cudaMemcpyHostToDevice) ||
            cudaMemcpy(c.q, hq.data(), nq * sizeof(hq[0]), cudaMemcpyHostToDevice) ||
            cudaMemcpy(eq, he.data(), nq * sizeof(he[0]), cudaMemcpyHostToDevice))
            throw std::runtime_error("emu_device: CUDA copy failed");
        c.l1_bus = dbus, c.l2_bus = dbus + n1;
    }

    // Starts the controller; returns when it is stopped by stop_controller().
    void start(uint64_t lat_ns, uint64_t iops)
    {
        cudaMemset(stop, 0, 4);
        emu_nvme<<<c.nq, 32, 0, stream>>>(eq, disk, xmem::PAGE, lat_ns, iops ? c.nq * 1000000000ull / iops : 0, stop);
    }
    void stop_controller()
    {
        cudaMemset(stop, 1, 4);  // legacy stream: runs beside the controller's non-blocking stream
        cudaStreamSynchronize(stream);
    }
};
