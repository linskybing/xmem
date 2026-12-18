// xmem::nvme_io against the soft controller: many GPU threads on few queues (so ids, ring
// positions and phases wrap many times) read random 1- and 2-block extents of a patterned file
// into VRAM (PRP1, PRP1+PRP2), and write then read back private blocks. Then the two halves of a command apart: one
// kernel submits reads and ends, the stream waits for their completions on no SM (xmem::nvme_wait), another takes them.
// Then a usual read behind reads nobody takes (see behind). Last, the controller's strict checks catch each kind of break
// written straight to a queue (strict_catches).
// Usage: nvme_soft [THREADS=4096 REQS=64 QUEUES=4]   (file in $TMPDIR, default /tmp)
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "../check.h"
#include "../softnvme.h"
#include "xmem/nvme/host.h"
#include "xmem/main.h"


constexpr unsigned BLK = 4096, WORDS = BLK / 8, READ_BLOCKS = 16384;  // 64 MiB of patterned blocks
constexpr uint64_t BUS = 0x7e0000000000ull;                          // made-up bus address of the buffers
constexpr unsigned BEHIND = 96;                                      // threads of behind: three warps
__host__ __device__ inline uint64_t word(uint64_t lba, unsigned i) { return lba << 32 | i; }
__device__ inline uint64_t v(const uint64_t& x) { return xmem::vload(x); }  // the SSD wrote it: skip L1

__global__ void io(xmem::nvme_queue* qs, unsigned nq, unsigned threads, unsigned reqs, uint64_t* buf, unsigned long long* err)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads)
        return;
    xmem::nvme_queue& q = qs[t / 32 % nq];  // one queue per warp, as on an SSD (docs/design.md, NVMe queues)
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

// Threads t < n submit a read of block t on queue q and end without waiting.
__global__ void submits(xmem::nvme_queue* q, unsigned n, unsigned long long* pos)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n)
        pos[t] = xmem::nvme_submit(*q, xmem::nvme_claim(*q), 1, xmem::NVME_READ, t, 1, BUS + (uint64_t) t * 2 * BLK,
                                   0);
}

// Flags a kernel raises in host-mapped memory for the host to see (handshakes, not sleeps). One writer each and a plain
// store: system-scope atomics on host memory need native host atomics, which a PCIe host lacks (compute-sanitizer
// reports them invalid on a V100).
enum { SENT, READING, TAKING, FLAGS };
__device__ void raise_flag(unsigned* f) { *static_cast<volatile unsigned*>(f) = 1; __threadfence_system(); }

// Threads t < n take the command submits left at pos[t] and check its block. First, before anything is reaped, the entry
// of the last command (position last; NO_POS: no stream wait before it) must hold its new phase: the stream wait
// (nvme_wait) let this kernel start.
__global__ void takes(xmem::nvme_queue* q, unsigned n, unsigned long long last, const unsigned long long* pos, const uint64_t* buf,
                      unsigned long long* err, unsigned* flags)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0)
        raise_flag(&flags[TAKING]);
    if (t == 0 && last != xmem::NO_POS && (xmem::vload(q->cq[last % xmem::QD * 4 + 3]) >> 16 & 1) != !(last / xmem::QD & 1))
        atomicAdd(err, 1ull);
    __syncwarp();  // one warp (takes<<<1, 32>>>): the others take once lane 0 has checked; a block barrier would
                   // follow lane 0's divergent branch (synccheck: barrier error)
    if (t >= n)
        return;
    const uint64_t* b = buf + (size_t) t * 2 * WORDS;
    if (pos[t] == xmem::NO_POS || xmem::nvme_take(*q, pos[t]) || v(b[0]) != word(t, 0) || v(b[WORDS - 1]) != word(t, WORDS - 1))
        atomicAdd(err, 1ull);
}

// Threads t < IDS each send a read nobody takes, so every id of the queue is out, and wait for the third warp, which
// reads the usual way once all are sent (the last sender raises flags[SENT]; the third warp raises flags[READING]): its
// first read needs an id whose completion nobody else is there to take. Then the senders collect their results. The
// waits are counters in shared memory with a deadline: a block barrier after the senders' divergent claims was reported
// by compute-sanitizer synccheck on a V100 even with the warps reconverged first.
__global__ void behind(xmem::nvme_queue* q, unsigned* result, unsigned* flags, const uint64_t* buf, unsigned long long* err)
{
    __shared__ unsigned sent, reads_done;
    const unsigned t = threadIdx.x, readers = blockDim.x - 64;
    const uint64_t bus = BUS + (uint64_t) t * 2 * BLK + BLK;  // the half of its buffer that holds no patterned block yet
    unsigned s = 0;
    if (t == 0)
        sent = 0, reads_done = 0;
    __syncthreads();  // converged here: nothing has diverged yet
    // counter reaches n; false at the deadline (an error, not a hang)
    const auto reaches = [](const unsigned& counter, unsigned n) {
        for (const uint64_t t0 = xmem::now(); xmem::vload(counter) < n;)
            if (xmem::now() - t0 > xmem::TIMEOUT_NS)
                return false;
        return true;
    };
    if (t < xmem::IDS) {
        s = xmem::nvme_submit(*q, xmem::nvme_claim(*q), 1, xmem::NVME_READ, t, 1, bus, 0, result + t) == xmem::NO_POS;
        if (atomicAdd(&sent, 1u) == xmem::IDS - 1)
            raise_flag(&flags[SENT]);
        s = s || !reaches(reads_done, readers);
        if (!s)
            s = xmem::nvme_result(*q, result + t);
    } else if (t >= 64) {
        s = !reaches(sent, xmem::IDS);
        if (t == 64)
            raise_flag(&flags[READING]);
        if (!s)
            s = xmem::nvme_io(*q, 1, xmem::NVME_READ, t, 1, bus, 0);
        atomicAdd(&reads_done, 1u);
    }
    if (t != xmem::IDS && (s || v(buf[(size_t) t * 2 * WORDS + WORDS]) != word(t, 0)))
        atomicAdd(err, 1ull);
}

// Word v at p, alone: a doorbell write for strict_catches.
__global__ void store(volatile uint32_t* p, uint32_t v)
{
    *p = v;
    __threadfence_system();
}

// Queue q's ring positions 0 and 1 both with id 5 (they should hold ids 0 and 1), the second with an unknown opcode.
__global__ void bad_entries(xmem::nvme_queue* q)
{
    for (unsigned k = 0; k < 8; k++)
        q->sq[k] = k % 4 ? make_uint4(0, 0, 0, 0) : make_uint4((k ? 0x7fu : xmem::NVME_READ) | 5u << 16, 1, 0, 0);
    __threadfence_system();
}

constexpr int WATCH_MS = 50, HANDSHAKE_MS = 10000;  // how long "did not start" is watched; a handshake's deadline

// Waits up to ms for flags[f] to reach want (the kernel's side of a handshake); false at the deadline.
static bool until(const volatile unsigned* flags, int f, unsigned want, int ms)
{
    for (const auto t0 = std::chrono::steady_clock::now(); flags[f] < want;) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms))
            return false;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

// A fresh queue gets every break but a full CQ, each written alone and held longer than the controller's polling;
// true if the controller counted each kind.
static bool strict_catches(int fd, uint64_t* buf, size_t bytes)
{
    constexpr auto HOLD = std::chrono::milliseconds(20);
    std::unique_ptr<soft_nvme> ctrl;
    xmem::nvme_queue* dq = soft_queues(1, {fd}, BLK, {{BUS, bytes, nullptr, (CUdeviceptr) buf}}, ctrl);
    xmem::nvme_queue q;
    CK(dq && cudaMemcpy(&q, dq, sizeof q, cudaMemcpyDeviceToHost) == cudaSuccess);
    ctrl->watch();
    const auto put = [&](volatile uint32_t* p, uint32_t v) {
        store<<<1, 1>>>(p, v);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        std::this_thread::sleep_for(HOLD);
    };
    ctrl->stalled = true;  // fetches nothing: the watcher sees the tail go back
    bad_entries<<<1, 1>>>(dq);
    put(q.sq_db, 5);
    put(q.sq_db, 2);
    ctrl->stalled = false;  // positions 0 and 1: ids out of order, the second's busy and its opcode unknown
    std::this_thread::sleep_for(HOLD);
    put(q.sq_db, 3);   // position 2 never written
    put(q.sq_db, 70);  // out of range
    put(q.cq_db, 9);   // past the 6 completions posted
    put(q.cq_db, 70);  // out of range
    bool all = true;
    for (unsigned k = 0; k < soft_nvme::KINDS; k++)
        all &= k == soft_nvme::CQ_FULL || ctrl->broken[k] > 0;
    ctrl.reset();  // prints what it saw
    printf("%s\n", all ? "STRICT CONTROLLER OK" : "STRICT CONTROLLER FAILED");
    return all;
}

static int run(int argc, char** argv)
{
    const unsigned threads = xmem::arg_u32(argc, argv, 1, 4096, 1), reqs = xmem::arg_u32(argc, argv, 2, 64, 1),
                   nq = xmem::arg_u32(argc, argv, 3, 4, 1);
    std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-soft-XXXXXX";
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
    const size_t bytes = (size_t) std::max(threads, BEHIND) * 2 * BLK;
    CK(cudaMalloc(&buf, bytes) == cudaSuccess);
    std::unique_ptr<soft_nvme> ctrl;
    xmem::nvme_queue* dq = soft_queues(nq, {fd}, BLK, {{BUS, bytes, nullptr, (CUdeviceptr) buf}}, ctrl);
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

    // three rounds of 32: the last command of the first and the third lie 64 apart, on passes of the ring of opposite
    // phase, so both kinds of stream wait (AND for a new phase of 1, NOR for 0) are checked before anything is reaped.
    // The controller holds the completions while the host watches, for WATCH_MS after the submits ended, whether the take
    // kernel starts anyway: a wait that does not wait is then seen every time.
    const unsigned n = 32;  // fewer than a queue's ids: all in flight at once
    unsigned long long *pos, h_split = 0, done = hq[0].ticket;  // queue 0 completed its ticket so far
    unsigned *flags, *dflags;  // host-mapped: the kernels' side of the handshakes
    cudaEvent_t submitted;
    CK(cudaMalloc(&pos, n * sizeof(*pos)) == cudaSuccess && cudaMemset(err, 0, sizeof(*err)) == cudaSuccess &&
       cudaHostAlloc(&flags, FLAGS * sizeof(*flags), cudaHostAllocMapped) == cudaSuccess &&
       cudaHostGetDevicePointer(&dflags, flags, 0) == cudaSuccess && cudaEventCreate(&submitted) == cudaSuccess);
    int nor = 0;  // odd passes of the ring wait with CU_STREAM_WAIT_VALUE_NOR, an optional feature
    CK(cuDeviceGetAttribute(&nor, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR, 0) == CUDA_SUCCESS);
    for (int round = 0; round < 3; round++, done += n) {
        if (!nor && (done + n - 1) / xmem::QD % 2) {
            printf("stream wait on an odd pass skipped: the device cannot wait with NOR\n");
            submits<<<1, 32, 0, s>>>(dq, n, pos);  // the commands still go, so the next round's positions hold
            takes<<<1, 32, 0, s>>>(dq, n, xmem::NO_POS, pos, buf, err, dflags);
            CK(cudaStreamSynchronize(s) == cudaSuccess);
            continue;
        }
        memset(flags, 0, FLAGS * sizeof(*flags));
        ctrl->stalled = true;
        submits<<<1, 32, 0, s>>>(dq, n, pos);
        CK(cudaEventRecord(submitted, s) == cudaSuccess);
        CK(xmem::nvme_wait(s, (CUdeviceptr) hq[0].cq, done, n) == CUDA_SUCCESS);
        takes<<<1, 32, 0, s>>>(dq, n, done + n - 1, pos, buf, err, dflags);
        CK(cudaEventSynchronize(submitted) == cudaSuccess);
        if (until(flags, TAKING, 1, WATCH_MS))  // started before any completion was posted: the wait did not wait (a bounded
            h_split++;                    // watch: "did not start" can only be seen as "not within WATCH_MS")
        ctrl->stalled = false;
        CK(cudaStreamSynchronize(s) == cudaSuccess);
    }
    unsigned long long wrong = 0;
    CK(cudaMemcpy(&wrong, err, sizeof(wrong), cudaMemcpyDeviceToHost) == cudaSuccess);
    h_split += wrong;
    printf("submit, stream wait, take, 3 rounds (both phases): %u commands each, %llu wrong\n", n, h_split);

    unsigned* result;  // per sender
    unsigned long long h_behind = 0;
    CK(cudaMalloc(&result, xmem::IDS * sizeof(*result)) == cudaSuccess &&
       cudaMemset(result, 0, xmem::IDS * sizeof(*result)) == cudaSuccess && cudaMemset(err, 0, sizeof(*err)) == cudaSuccess);
    memset(flags, 0, FLAGS * sizeof(*flags));
    ctrl->stalled = true;  // every completion comes after the last send and the reader's start: no sender takes one
    behind<<<1, BEHIND, 0, s>>>(dq, result, dflags, buf, err);
    if (!until(flags, SENT, 1, HANDSHAKE_MS) || !until(flags, READING, 1, HANDSHAKE_MS))
        h_behind++;
    ctrl->stalled = false;
    CK(cudaStreamSynchronize(s) == cudaSuccess);
    CK(cudaMemcpy(&wrong, err, sizeof(wrong), cudaMemcpyDeviceToHost) == cudaSuccess);
    h_behind += wrong;  // a handshake that timed out counts too
    printf("usual reads behind %u reads nobody takes: %llu wrong\n", xmem::IDS, h_behind);
    printf("%s\n", h_err || h_split || h_behind ? "NVME QUEUES FAILED" : "NVME QUEUES OK");
    ctrl.reset();  // the controller stopped before the memory it serves goes
    const bool strict = strict_catches(fd, buf, bytes);
    cudaFree(buf), cudaFree(err), cudaFree(pos), cudaFree(result), cudaFreeHost(flags);
    cudaEventDestroy(t0), cudaEventDestroy(t1), cudaEventDestroy(submitted), cudaStreamDestroy(s);
    close(fd);
    return h_err || h_split || h_behind || !strict;
}

int main(int argc, char** argv) { return xmem::guarded("nvme_soft", run, argc, argv); }
