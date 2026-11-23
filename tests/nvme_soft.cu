// xmem::nvme_io against the soft controller: many GPU threads on few queues (so ids, ring
// positions and phases wrap many times) read random 1- and 2-block extents of a patterned file
// into VRAM (PRP1, PRP1+PRP2), and write then read back private blocks. Then split-phase batches on one queue: a
// kernel submits and ends, the stream waits for the last completion (nvme_wait: no SM held), a kernel takes them; every
// batch must be fully posted when the wait ends, over several passes of the ring.
// Usage: nvme_soft [THREADS=4096 REQS=64 QUEUES=4]   (file in $TMPDIR, default /tmp)
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "softnvme.h"
#include "xmem/host.h"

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

constexpr unsigned BATCH = 40, ROUNDS = 8;  // 320 commands: five passes of the ring, both phases
__device__ inline uint64_t batch_lba(unsigned round, unsigned t) { return (round * 131ull + t * 7) % (READ_BLOCKS - 1); }

__global__ void submit(xmem::nvme_queue* q, unsigned round, unsigned long long* pos)
{
    if (threadIdx.x < BATCH)
        pos[threadIdx.x] = xmem::nvme_submit(*q, 1, xmem::NVME_READ, batch_lba(round, threadIdx.x), 1, BUS + (uint64_t) threadIdx.x * 2 * BLK, 0);
}

// Counts the batch's completions that are posted before anything reaps them (done: commands completed before the batch).
__global__ void posted(const xmem::nvme_queue* q, unsigned long long done, unsigned long long* n)
{
    for (unsigned long long p = done; p < done + BATCH; p++)
        *n += (q->cq[p % xmem::QD * 4 + 3] >> 16 & 1) != (p / xmem::QD & 1);
}

__global__ void take(xmem::nvme_queue* q, unsigned round, const unsigned long long* pos, const uint64_t* buf, unsigned long long* err)
{
    const unsigned t = threadIdx.x;
    const uint64_t* b = buf + (size_t) t * 2 * WORDS;
    const uint64_t lba = batch_lba(round, t);
    if (t < BATCH && (pos[t] == xmem::NO_POS || xmem::nvme_take(*q, pos[t]) || v(b[0]) != word(lba, 0) || v(b[WORDS - 1]) != word(lba, WORDS - 1)))
        atomicAdd(err, 1ull);
}

int main(int argc, char** argv)
{
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // see softnvme.h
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
    uint64_t* buf;
    CK(cudaMalloc(&buf, (size_t) threads * 2 * BLK) == cudaSuccess);
    std::unique_ptr<soft_nvme> ctrl;
    xmem::nvme_queue* dq = soft_queues(nq, fd, BLK, {{BUS, (uint64_t) threads * 2 * BLK, nullptr, (CUdeviceptr) buf}}, ctrl);
    CK(dq);
    unsigned long long *err, h_err = 0;
    CK(cudaMalloc(&err, sizeof(*err)) == cudaSuccess && cudaMemset(err, 0, sizeof(*err)) == cudaSuccess);

    cudaStream_t s;
    cudaEvent_t t0, t1;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    cudaEventCreate(&t0), cudaEventCreate(&t1);
    cudaEventRecord(t0, s);
    io<<<(threads + 127) / 128, 128, 0, s>>>(dq, nq, threads, reqs, buf, err);
    cudaEventRecord(t1, s);
    CK(cudaStreamSynchronize(s) == cudaSuccess);
    CK(cudaMemcpy(&h_err, err, sizeof(h_err), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<xmem::nvme_queue> hq(nq);
    CK(cudaMemcpy(hq.data(), dq, nq * sizeof(*dq), cudaMemcpyDeviceToHost) == cudaSuccess);
    unsigned long long cmds = 0;
    for (auto& q : hq)
        cmds += q.ticket;
    float ms;
    cudaEventElapsedTime(&ms, t0, t1);
    printf("%u threads, %u queues: %llu commands, %llu wrong, %.0f ms (soft controller)\n", threads, nq, cmds, h_err, ms);
    CK(cmds == (unsigned long long) threads * (reqs + 2));

    unsigned long long *pos, *seen, h_seen = 0, done = hq[0].ticket;  // every earlier command of queue 0 has completed
    CK(threads >= BATCH && cudaMalloc(&pos, BATCH * sizeof(*pos)) == cudaSuccess);
    CK(cudaMalloc(&seen, sizeof(*seen)) == cudaSuccess && cudaMemset(seen, 0, sizeof(*seen)) == cudaSuccess);
    for (unsigned r = 0; r < ROUNDS; r++, done += BATCH) {  // all rounds are enqueued before any runs: the stream orders them
        submit<<<1, 64, 0, s>>>(dq, r, pos);
        CK(xmem::nvme_wait((CUstream) s, (CUdeviceptr) hq[0].cq, done, BATCH) == CUDA_SUCCESS);
        posted<<<1, 1, 0, s>>>(dq, done, seen);
        take<<<1, 64, 0, s>>>(dq, r, pos, buf, err);
    }
    CK(cudaStreamSynchronize(s) == cudaSuccess);
    CK(cudaMemcpy(&h_err, err, sizeof(h_err), cudaMemcpyDeviceToHost) == cudaSuccess);
    CK(cudaMemcpy(&h_seen, seen, sizeof(h_seen), cudaMemcpyDeviceToHost) == cudaSuccess);
    printf("split-phase: %u batches of %u, %llu completions posted when the stream wait ended, %llu wrong\n", ROUNDS, BATCH, h_seen, h_err);
    h_err += h_seen != ROUNDS * BATCH;
    printf("%s\n", h_err ? "NVME QUEUES FAILED" : "NVME QUEUES OK");
    return h_err != 0;
}
