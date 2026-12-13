// An NVMe controller played by the GPU itself, for benchmarks on machines without an SSD: one warp per
// queue fetches submission entries from host RAM, moves the data between a disk image in VRAM and the
// PRP1/PRP2/PRP list addresses (device pointers in this mode) and completes each command lat_ns after it
// arrived, in arrival order per queue. Like an SSD's IOPS and bandwidth limits, service time is shared by all
// queues: each command takes the larger of gap_ns (an IOPS ceiling of 1e9 / gap_ns) and its bytes at ps_per_byte
// (a bandwidth ceiling of 1e12 / ps_per_byte) of one device-wide clock, and completes no sooner than its turn ends.
// It shows what the GPU side of xmem sustains under an SSD-like latency, rate and bandwidth; it is not an SSD.
#pragma once
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/default_cache.cuh"
#include "xmem/options.h"

struct emu_queue { const uint4* sq; const volatile uint32_t* sq_db; volatile uint32_t* cq; };

__global__ void emu_nvme(const emu_queue* qs, uint8_t* disk, unsigned blk, uint64_t lat_ns, uint64_t gap_ns,
                         uint64_t ps_per_byte, unsigned long long* clock, const volatile int* stop)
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
            const uint4 v = mine ? __ldcv(q.sq + static_cast<size_t>((head + b + k) % xmem::QD * 4) + lane % 4) : make_uint4(0, 0, 0, 0);
            const unsigned g = lane & ~3u;  // first lane of this entry's group
            const auto pair = [&](unsigned lo, unsigned hi, unsigned from) {  // a 64-bit field of the entry, held by lane `from` of the group
                return xmem::shfl(~0u, lo, from) | static_cast<uint64_t>(xmem::shfl(~0u, hi, from)) << 32;
            };
            const unsigned dw0 = xmem::shfl(~0u, v.x, g), dw12 = xmem::shfl(~0u, v.x, g + 3);
            const uint64_t prp1 = pair(v.z, v.w, g + 1), prp2 = pair(v.x, v.y, g + 2), lba = pair(v.z, v.w, g + 2);
            if (mine) {
                const unsigned n = (dw0 & 0xff) == xmem::NVME_FLUSH ? 0 : ((dw12 & 0xffff) + 1) * blk, pieces = n / xmem::MPS, per = xmem::MPS / 16;
                const bool read = (dw0 & 0xff) == xmem::NVME_READ;
                uint4* at = reinterpret_cast<uint4*>(disk + lba * blk);
                for (unsigned i = lane % 4 * 8; i < n / 16; i += 32) {  // 8 loads in flight per lane, in one piece
                    const unsigned p = i / per;
                    uint4* mem = reinterpret_cast<uint4*>(p == 0 ? prp1 : pieces == 2 ? prp2 : __ldcg(reinterpret_cast<const uint64_t*>(prp2) + p - 1)) + i % per;
                    const uint4* src = read ? at + i : mem;
                    uint4* dst = read ? mem : at + i;
                    uint4 x[8];
#pragma unroll
                    for (int u = 0; u < 8; u++)
                        x[u] = __ldcg(src + u);
#pragma unroll
                    for (int u = 0; u < 8; u++)
                        __stcg(dst + u, x[u]);
                }
                if (lane % 4 == 0)
                    id[(arrived + k) % xmem::QD] = dw0 >> 16;
            }
            const unsigned m = min(8u, ready - b);
            uint64_t svc[8], total = 0, t = xmem::now(), turn = 0;  // every lane keeps them, and `last`
            for (unsigned k = 0; k < m; k++)
                total += svc[k] = max(gap_ns, static_cast<uint64_t>(((xmem::shfl(~0u, dw12, 4 * k) & 0xffff) + 1) * blk) * ps_per_byte / 1000);
            if (lane == 0 && total) {  // the clock never lags behind now: an idle SSD starts at once
                atomicMax(clock, (unsigned long long) t);
                turn = atomicAdd(clock, (unsigned long long) total);
            }
            turn = xmem::shfl(~0u, turn, 0);
            for (unsigned k = 0; k < m; k++) {
                turn += svc[k];
                last = max(last, max(t + lat_ns, turn)), due[(arrived + k) % xmem::QD] = last;
            }
            arrived += m;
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
    unsigned long long* clock = nullptr;
    cudaStream_t stream{};

    // host_disk: the image in pinned host RAM, for arrays larger than VRAM (the controller then moves data over PCIe, as
    // an SSD does). image: one the caller made (GPU-addressable, pages pages; e.g. filled before the cache took its
    // VRAM), used instead of a new one. l2: the L2 pages in the caller's cudaHostAlloc'ed mapped memory (see adopt_l2),
    // used instead of new memory. shift: page bytes as a shift.
    emu_device(uint32_t n1, uint32_t n2, uint32_t nq, uint64_t pages, uint32_t shift, bool host_disk = false,
               uint8_t* image = nullptr, uint8_t* l2 = nullptr)
    {
        try {
            setup(n1, n2, nq, pages, host_disk, image, l2, shift);
        } catch (...) {
            release();
            throw;
        }
    }
    ~emu_device() { release(); }
    emu_device(const emu_device&) = delete;
    emu_device& operator=(const emu_device&) = delete;

    // Starts the controller (iops, bytes_per_s: 0 for no ceiling); it runs until stop_controller().
    void start(uint64_t lat_ns, uint64_t iops, uint64_t bytes_per_s = 0)
    {
        running_ = true;
        cudaMemsetAsync(stop, 0, 4, stream), cudaMemsetAsync(clock, 0, 8, stream);  // ordered before the controller's first read
        emu_nvme<<<c.dev.nq, 32, 0, stream>>>(eq, disk, xmem::page_bytes(c), lat_ns, iops ? 1000000000ull / iops : 0,
                                          bytes_per_s ? 1000000000000ull / bytes_per_s : 0, clock, stop);
    }
    void stop_controller()
    {
        cudaMemset(stop, 1, 4);  // legacy stream: runs beside the controller's non-blocking stream
        cudaStreamSynchronize(stream);
        running_ = false;
    }

private:
    void setup(uint32_t n1, uint32_t n2, uint32_t nq, uint64_t pages, bool host_disk, uint8_t* image, uint8_t* l2,
               uint32_t shift)
    {
        c.dev.nd = 1, c.n1 = n1, c.n2 = n2, c.dev.nq = nq, c.dev.lbas = 1, c.dev.nsid[0] = 1, c.dev.pages[0] = pages, c.shift = shift;
        const size_t page = xmem::page_bytes(c), lists_len = xmem::prp_list_bytes(shift, 1, size_t{n1} + n2);
        uint8_t *dlists, *dsq;
        own_disk_ = !image, host_disk_ = host_disk;
        if (image)
            disk = image;
        const size_t cq_bytes = 16ul * xmem::QD * nq;
        if (cudaMalloc(&c.l1, n1 * page) ||
            (!l2 && cudaHostAlloc(&own_l2_, xmem::pieces(shift, n2) * xmem::MPS + xmem::MPS, cudaHostAllocMapped)) ||
            cudaHostGetDevicePointer(&c.l2, l2 ? l2 : own_l2_, 0) ||
            cudaHostAlloc(&lists, lists_len + xmem::MPS, cudaHostAllocMapped) ||
            cudaHostGetDevicePointer(&dlists, lists, 0) || cudaHostAlloc(&sq, 4096ul * nq, cudaHostAllocMapped) ||
            cudaHostGetDevicePointer(&dsq, sq, 0) || cudaMalloc(&db, 8ul * nq) || cudaMemset(db, 0, 8ul * nq) ||
            cudaMalloc(&cq, cq_bytes) || cudaMemset(cq, 0, cq_bytes) ||
            (!image && (host_disk ? cudaHostAlloc(&disk, pages * page, cudaHostAllocMapped) || cudaHostGetDevicePointer(&disk, disk, 0)
                                  : cudaMalloc(&disk, pages * page) != cudaSuccess)) ||
            cudaMalloc(&stop, 4) || cudaMalloc(&clock, 8) ||
            xmem::alloc_state(c, pages) || cudaMalloc(&c.dev.q, nq * sizeof(xmem::nvme_queue)) ||
            cudaMalloc(&eq, nq * sizeof(emu_queue)) || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))
            throw std::runtime_error("emu_device: CUDA allocation failed (" + std::to_string(pages * page) + " B of disk, " +
                                     std::to_string(n1) + " L1 slots): " + cudaGetErrorString(cudaGetLastError()));
        const size_t p1 = xmem::pieces(shift, n1), p2 = xmem::pieces(shift, n2);
        std::vector<uint64_t> piece(p1 + p2), lists_bus(lists_len / xmem::MPS);
        for (size_t k = 0; k < p1; k++)
            piece[k] = reinterpret_cast<uint64_t>(c.l1 + k * xmem::MPS);
        for (size_t k = 0; k < p2; k++)
            piece[p1 + k] = reinterpret_cast<uint64_t>(c.l2 + k * xmem::MPS);
        for (size_t k = 0; k < lists_bus.size(); k++)
            lists_bus[k] = reinterpret_cast<uint64_t>(dlists + k * xmem::MPS);
        std::vector<xmem::nvme_queue> hq(nq);
        std::vector<emu_queue> he(nq);
        for (size_t k = 0; k < nq; k++) {
            memset(&hq[k], 0, sizeof(hq[k]));
            hq[k].sq = reinterpret_cast<uint4*>(dsq + k * 4096);
            hq[k].cq = cq + k * xmem::QD * 4;
            hq[k].sq_db = db + k * 2;
            hq[k].cq_db = db + k * 2 + 1;
            he[k] = {reinterpret_cast<const uint4*>(dsq + k * 4096), db + k * 2, cq + k * xmem::QD * 4};
        }
        if (xmem::set_slots(c.dev, shift, n1, n2, piece, reinterpret_cast<uint64_t*>(lists), lists_bus.data()) ||
            cudaMemcpy(c.dev.q, hq.data(), nq * sizeof(hq[0]), cudaMemcpyHostToDevice) ||
            cudaMemcpy(eq, he.data(), nq * sizeof(he[0]), cudaMemcpyHostToDevice))
            throw std::runtime_error("emu_device: CUDA copy failed");
    }

    // The controller stopped, then everything this device allocated freed (not the caller's image or L2).
    void release()
    {
        if (running_)
            stop_controller();
        cudaDeviceSynchronize();
        xmem::freed(xmem::free_state(c), "the page table");
        xmem::freed(xmem::free_slots(c.dev), "the slot table");
        for (void* p : {static_cast<void*>(c.l1), static_cast<void*>(c.dev.q), static_cast<void*>(eq), static_cast<void*>(stop),
                        static_cast<void*>(clock), static_cast<void*>(db), static_cast<void*>(cq)})
            xmem::freed(cudaFree(p), "the emulator's device memory");
        for (void* p : {static_cast<void*>(own_l2_), static_cast<void*>(lists), static_cast<void*>(sq)})
            xmem::freed(cudaFreeHost(p), "the emulator's host memory");
        if (own_disk_)
            xmem::freed(host_disk_ ? cudaFreeHost(disk) : cudaFree(disk), "the emulator's disk");
        if (stream)
            cudaStreamDestroy(stream);
        c.l1 = nullptr, c.dev.q = nullptr, eq = nullptr, stop = nullptr, clock = nullptr, db = nullptr, cq = nullptr;
        own_l2_ = lists = sq = disk = nullptr, stream = nullptr;
    }

    uint8_t *own_l2_ = nullptr, *lists = nullptr, *sq = nullptr;  // host RAM: L2 unless given, PRP lists, submission rings
    uint32_t *db = nullptr, *cq = nullptr;                         // doorbells, completion rings
    bool own_disk_ = false, host_disk_ = false, running_ = false;
};
