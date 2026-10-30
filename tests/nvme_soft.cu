// xmem::nvme_io against the soft controller: many GPU threads on few queues (so ids, ring
// positions and phases wrap many times) read random 1- and 2-block extents of a patterned file
// into VRAM (PRP1, PRP1+PRP2), and write then read back private blocks.
// Usage: nvme_soft [THREADS=4096 REQS=64 QUEUES=4]   (file in $TMPDIR, default /tmp)
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "softnvme.h"

#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

constexpr unsigned BLK = 4096, WORDS = BLK / 8, READ_BLOCKS = 16384;  // 64 MiB of patterned blocks
constexpr uint64_t BUS = 0x7e0000000000ull;                          // made-up bus address of the buffers
__host__ __device__ inline uint64_t word(uint64_t lba, unsigned i) { return lba << 32 | i; }
__device__ inline uint64_t v(const uint64_t& x) { return xmem::vload(x); }  // the SSD wrote it: skip L1

__global__ void io(xmem::nvme_queue* qs, unsigned nq, unsigned threads, unsigned reqs, uint64_t* buf, unsigned long long* err)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads)
        return;
    xmem::nvme_queue& q = qs[t % nq];
    uint64_t* b = buf + (size_t) t * 2 * WORDS;
    const uint64_t bus = BUS + (uint64_t) t * 2 * BLK;
    uint64_t x = t * 0x9E3779B97F4A7C15ull + 1;
    for (unsigned r = 0; r < reqs; r++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const unsigned n = 1 + (r & 1);
        const uint64_t lba = x % (READ_BLOCKS - 1);
        if (xmem::nvme_io(q, 1, xmem::NVME_READ, lba, n, bus, n == 2 ? bus + BLK : 0) ||
            v(b[0]) != word(lba, 0) || v(b[WORDS - 1]) != word(lba, WORDS - 1) ||
            (n == 2 && (v(b[WORDS]) != word(lba + 1, 0) || v(b[2 * WORDS - 1]) != word(lba + 1, WORDS - 1))))
            atomicAdd(err, 1ull);
    }
    const uint64_t own = READ_BLOCKS + t;  // write a private block, then read it back
    b[0] = word(own, 0), b[WORDS - 1] = word(own, WORDS - 1);
    __threadfence();
    b[WORDS] = b[2 * WORDS - 1] = 0;
    if (xmem::nvme_io(q, 1, xmem::NVME_WRITE, own, 1, bus, 0) ||
        xmem::nvme_io(q, 1, xmem::NVME_READ, own, 1, bus + BLK, 0) ||
        v(b[WORDS]) != word(own, 0) || v(b[2 * WORDS - 1]) != word(own, WORDS - 1))
        atomicAdd(err, 1ull);
}

int main(int argc, char** argv)
{
    const unsigned threads = argc > 1 ? atoi(argv[1]) : 4096, reqs = argc > 2 ? atoi(argv[2]) : 64,
                   nq = argc > 3 ? atoi(argv[3]) : 4;
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/xmem-soft-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    unlink(path.c_str());
    std::vector<uint64_t> blk(WORDS);
    for (uint64_t lba = 0; lba < READ_BLOCKS; lba++) {
        for (unsigned i = 0; i < WORDS; i++)
            blk[i] = word(lba, i);
        CK(pwrite(fd, blk.data(), BLK, lba * BLK) == BLK);
    }

    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    uint8_t *sq, *db;
    CK(cudaHostAlloc(&sq, nq * 4096, cudaHostAllocMapped) == cudaSuccess);
    CK(cudaHostAlloc(&db, nq * 8, cudaHostAllocMapped) == cudaSuccess);
    memset(db, 0, nq * 8);
    uint8_t *cq, *dsq, *ddb;
    uint64_t* buf;
    CK(cudaMalloc(&cq, nq * xmem::QD * 16) == cudaSuccess && cudaMemset(cq, 0, nq * xmem::QD * 16) == cudaSuccess);
    CK(cudaMalloc(&buf, (size_t) threads * 2 * BLK) == cudaSuccess);
    CK(cudaHostGetDevicePointer(&dsq, sq, 0) == cudaSuccess && cudaHostGetDevicePointer(&ddb, db, 0) == cudaSuccess);
    std::vector<xmem::nvme_queue> hq(nq);
    std::vector<soft_nvme::queue> sqs;
    for (unsigned i = 0; i < nq; i++) {
        memset(&hq[i], 0, sizeof(hq[i]));
        hq[i].sq = (uint4*) (dsq + i * 4096);
        hq[i].cq = (const uint32_t*) (cq + i * xmem::QD * 16);
        hq[i].sq_db = (uint32_t*) (ddb + i * 8);
        hq[i].cq_db = (uint32_t*) (ddb + i * 8 + 4);
        sqs.push_back({(const uint32_t*) (sq + i * 4096), (CUdeviceptr) (cq + i * xmem::QD * 16), (const uint32_t*) (db + i * 8)});
    }
    xmem::nvme_queue* dq;
    CK(cudaMalloc(&dq, nq * sizeof(*dq)) == cudaSuccess);
    CK(cudaMemcpy(dq, hq.data(), nq * sizeof(*dq), cudaMemcpyHostToDevice) == cudaSuccess);
    unsigned long long *err, h_err = 0;
    CK(cudaMalloc(&err, sizeof(*err)) == cudaSuccess && cudaMemset(err, 0, sizeof(*err)) == cudaSuccess);

    soft_nvme ctrl(fd, BLK, {{BUS, (uint64_t) threads * 2 * BLK, nullptr, (CUdeviceptr) buf}}, sqs);
    cudaStream_t s;
    cudaEvent_t t0, t1;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    cudaEventCreate(&t0), cudaEventCreate(&t1);
    cudaEventRecord(t0, s);
    io<<<(threads + 127) / 128, 128, 0, s>>>(dq, nq, threads, reqs, buf, err);
    cudaEventRecord(t1, s);
    CK(cudaStreamSynchronize(s) == cudaSuccess);
    CK(cudaMemcpy(&h_err, err, sizeof(h_err), cudaMemcpyDeviceToHost) == cudaSuccess);
    CK(cudaMemcpy(hq.data(), dq, nq * sizeof(*dq), cudaMemcpyDeviceToHost) == cudaSuccess);
    unsigned long long cmds = 0;
    for (auto& q : hq)
        cmds += q.ticket;
    float ms;
    cudaEventElapsedTime(&ms, t0, t1);
    printf("%u threads, %u queues: %llu commands, %llu wrong, %.0f ms (soft controller)\n", threads, nq, cmds, h_err, ms);
    CK(cmds == (unsigned long long) threads * (reqs + 2));
    printf("%s\n", h_err ? "NVME QUEUES FAILED" : "NVME QUEUES OK");
    return h_err != 0;
}
