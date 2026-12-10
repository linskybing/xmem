// Fine-grained gathers from pinned host RAM, split between a GPU reading in place (one warp per item) and CPU threads.
// A step gathers N random items of S bytes; the items in [0, N) of the step's list are divided by METHOD:
//   fixed:F    GPU takes the first F*N items, the CPU the rest; no claims
//   claim:K    both sides claim K items at a time from the two ends of [0, N) (GPU low end, CPU high end)
//   disp:K     claim:K with a CPU dispatcher handing GPU blocks K items through mailboxes (the cheapest GPU claim)
//   guided     the same with claims of max(8, remaining / 4) (factoring)
//   rate       xmem::split::rate_shift predicts the cut; no claims
//   margin:W   rate_shift's cut c; [0, c - W*N/2) GPU, [c + W*N/2, N) CPU, the margin claimed as claim:64
// A claim is a Peterson lock between the GPU and the CPU on mapped host memory (fence.sc.sys / seq_cst); GPU blocks
// serialise on a device lock, CPU threads on a mutex, so one claimer per side. Phases: W warm-up, Q quiet, D DIMM
// neighbour. One line per step: phase,step,gpu_items,claims,seconds. Every step's sum is checked (data all 1.0).
// usage: gather_claim METHOD --size S [--n N] [--steps T] [--gb G] [--threads C] [--nb B] [--gpu I] [--phases P]
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xmem/main.h"
#include "xmem/split.h"

namespace {

void ck(cudaError_t e, const char* what)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Shared by the GPU and the CPU in mapped host memory; each field on its own line.
struct alignas(64) Slot {
    volatile long long v;
    char pad[56];
};
struct Claims {
    Slot front, back;  // unclaimed items: [front, back)
    Slot flag[2], turn;
    Slot gpu_claims;
};

// claim:K's best case for the GPU (disp:K): a CPU dispatcher thread hands each GPU block its next K items through the
// block's mailbox; the block posts `done` and polls `seq`, one PCIe read per batch; CPU threads claim locally.
struct alignas(64) Box {
    volatile long long lo, hi, seq, done;
};

__device__ __forceinline__ void fence_sc_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }

// The GPU side of one claim: up to `want` items from the low end, or guided when want == 0. Returns [lo, hi).
__device__ void gpu_claim(Claims* c, int* dev_lock, long long want, long long& lo, long long& hi)
{
    while (atomicCAS(dev_lock, 0, 1) != 0) {}
    c->flag[0].v = 1, c->turn.v = 1;
    fence_sc_sys();
    while (c->flag[1].v && c->turn.v == 1) {}
    const long long f = c->front.v, b = c->back.v, left = b - f;
    long long take = want ? want : max(8LL, left / 4);
    take = min(take, max(0LL, left));
    c->front.v = f + take, c->gpu_claims.v = c->gpu_claims.v + (take > 0);
    fence_sc_sys();
    c->flag[0].v = 0;
    fence_sc_sys();
    atomicExch(dev_lock, 0);
    lo = f, hi = f + take;
}

__device__ float warp_item(const float4* base, unsigned words)
{
    float s = 0;
    for (unsigned w = threadIdx.x & 31; w < words; w += 32) {
        const float4 v = base[w];
        s += v.x + v.y + v.z + v.w;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    return s;
}

// Static items [0, gs), then claims (want: items per claim, 0 guided, -1 none) until the range is empty.
__global__ void gpu_k(const char* data, const unsigned long long* off, unsigned size, long long gs, long long want,
                      Claims* c, int* dev_lock, Box* boxes, double* sum, unsigned long long* items)
{
    const unsigned words = size / 16, warp = threadIdx.x / 32, wpb = blockDim.x / 32;
    const long long gw = (long long)blockIdx.x * wpb + warp, nw = (long long)gridDim.x * wpb;
    float s = 0;
    long long mine = 0;
    for (long long i = gw; i < gs; i += nw) s += warp_item(reinterpret_cast<const float4*>(data + off[i]), words), mine++;
    if (boxes) {
        __shared__ long long blo, bhi;
        Box* bx = boxes + blockIdx.x;
        for (long long seq = 1;; seq++) {
            if (threadIdx.x == 0) {
                while (bx->seq < seq) {}
                __threadfence_system();
                blo = bx->lo, bhi = bx->hi;
            }
            __syncthreads();
            const long long l = blo, h = bhi;
            __syncthreads();
            if (l >= h) break;
            for (long long i = l + warp; i < h; i += wpb) s += warp_item(reinterpret_cast<const float4*>(data + off[i]), words), mine++;
            __syncthreads();
            if (threadIdx.x == 0) bx->done = seq;
        }
    } else if (want >= 0) {
        __shared__ long long lo, hi;
        for (;;) {
            if (threadIdx.x == 0) gpu_claim(c, dev_lock, want, lo, hi);
            __syncthreads();
            const long long l = lo, h = hi;
            __syncthreads();
            if (l >= h) break;
            for (long long i = l + warp; i < h; i += wpb) s += warp_item(reinterpret_cast<const float4*>(data + off[i]), words), mine++;
        }
    }
    if ((threadIdx.x & 31) == 0) atomicAdd(sum, double(s)), atomicAdd(items, (unsigned long long)mine);
}

struct Cpu {
    Claims* c;
    std::mutex mu;
    long long claims = 0;

    // disp:K: both ends are only touched on the CPU, under mu.
    bool take(bool from_front, long long want, long long& lo, long long& hi)
    {
        std::lock_guard<std::mutex> lk(mu);
        const long long f = c->front.v, b = c->back.v, t = std::min(want, std::max(0LL, b - f));
        if (from_front) c->front.v = f + t, lo = f, hi = f + t;
        else c->back.v = b - t, lo = b - t, hi = b;
        claims += t > 0;
        return t > 0;
    }

    bool claim(long long want, long long& lo, long long& hi)
    {
        std::lock_guard<std::mutex> lk(mu);
        auto& flag0 = reinterpret_cast<std::atomic<long long>&>(const_cast<long long&>(c->flag[0].v));
        auto& flag1 = reinterpret_cast<std::atomic<long long>&>(const_cast<long long&>(c->flag[1].v));
        auto& turn = reinterpret_cast<std::atomic<long long>&>(const_cast<long long&>(c->turn.v));
        flag1.store(1), turn.store(0);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        while (flag0.load() && turn.load() == 0) {}
        const long long f = c->front.v, b = c->back.v, left = b - f;
        long long take = want ? want : std::max(8LL, left / 4);
        take = std::min(take, std::max(0LL, left));
        c->back.v = b - take, claims += take > 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        flag1.store(0);
        lo = b - take, hi = b;
        return take > 0;
    }
};

double cpu_items(const char* data, const unsigned long long* off, unsigned size, long long lo, long long hi)
{
    double s = 0;
    for (long long i = lo; i < hi; i++) {
        const float* p = reinterpret_cast<const float*>(data + off[i]);
        float t = 0;
        for (unsigned k = 0; k < size / 4; k++) t += p[k];
        s += t;
    }
    return s;
}

struct Neighbour {  // DIMM load in phase D
    std::atomic<char> phase{'W'};
    std::atomic<bool> stop{false};
    std::vector<std::thread> t;
    explicit Neighbour(int nb)
    {
        for (int i = 0; i < nb; i++)
            t.emplace_back([this] {
                std::vector<char> a(64 << 20, 1), b(64 << 20, 2);
                while (!stop)
                    if (phase == 'D') std::memcpy(b.data(), a.data(), a.size()), std::swap(a, b);
                    else std::this_thread::sleep_for(std::chrono::microseconds(200));
            });
    }
    ~Neighbour() { stop = true; for (auto& x : t) x.join(); }
};

std::string sarg(int argc, char** argv, const char* name, const char* dflt)
{
    for (int i = 2; i + 1 < argc; i++)
        if (!std::strcmp(argv[i], name)) return argv[i + 1];
    return dflt;
}

int run(int argc, char** argv)
{
    if (argc < 2) throw std::invalid_argument("usage: gather_claim METHOD --size S [--n N] [--steps T] [--gb G] [--threads C] [--nb B] [--gpu I] [--phases P]");
    const std::string m = argv[1];
    const unsigned size = std::stoul(sarg(argc, argv, "--size", "512"));
    const long long n = std::stoll(sarg(argc, argv, "--n", "65536")), steps = std::stoll(sarg(argc, argv, "--steps", "40"));
    const size_t bytes = size_t(std::stoul(sarg(argc, argv, "--gb", "8"))) << 30;
    const int threads = std::stoi(sarg(argc, argv, "--threads", "8")), nb = std::stoi(sarg(argc, argv, "--nb", "4"));
    const int gpu = std::stoi(sarg(argc, argv, "--gpu", "1"));
    const std::string phases = sarg(argc, argv, "--phases", "WQD");
    if (size % 64 || size > 65536) throw std::invalid_argument("--size: a multiple of 64 up to 64 KiB");

    double fixed = 0, margin = 0;
    long long want = -1;  // claims per side: -1 none, 0 guided, else items per claim
    bool predict = false, disp = false;
    if (m.rfind("fixed:", 0) == 0) fixed = std::stod(m.substr(6));
    else if (m.rfind("claim:", 0) == 0) want = std::stoll(m.substr(6));
    else if (m.rfind("disp:", 0) == 0) want = std::stoll(m.substr(5)), disp = true;
    else if (m == "guided") want = 0;
    else if (m == "rate") predict = true;
    else if (m.rfind("margin:", 0) == 0) predict = true, margin = std::stod(m.substr(7)), want = 64;
    else throw std::invalid_argument("METHOD: fixed:F claim:K disp:K guided rate margin:W");
    const bool all_claimed = want >= 0 && !predict;

    ck(cudaSetDevice(gpu), "gpu");
    char* data = nullptr;
    ck(cudaHostAlloc(&data, bytes, cudaHostAllocMapped), "pinned data");
    std::fill(reinterpret_cast<float*>(data), reinterpret_cast<float*>(data + bytes), 1.0f);
    Claims* cl = nullptr;
    ck(cudaHostAlloc(&cl, sizeof(Claims), cudaHostAllocMapped), "claims");
    std::memset(cl, 0, sizeof(Claims));
    unsigned long long *off_h = nullptr, *off_d = nullptr, *items = nullptr;
    ck(cudaHostAlloc(&off_h, n * 8, cudaHostAllocDefault), "offsets"), ck(cudaMalloc(&off_d, n * 8), "offsets d");
    double* gsum = nullptr;
    int* dev_lock = nullptr;
    ck(cudaMallocManaged(&gsum, sizeof(double)), "sum"), ck(cudaMallocManaged(&items, 8), "items"), ck(cudaMalloc(&dev_lock, 4), "lock");
    ck(cudaMemset(dev_lock, 0, 4), "lock 0");
    Box* boxes = nullptr;
    if (disp) ck(cudaHostAlloc(&boxes, sizeof(Box) * 4096, cudaHostAllocMapped), "boxes");
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    int sms = 0;
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu), "sms");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event"), ck(cudaEventCreate(&e1), "event");
    Neighbour nbr(nb);
    Cpu cpu{cl};
    xmem::split::rate_shift rs(n / 2, 1);
    std::mt19937_64 rng(42);
    const unsigned long long slots = bytes / size;
    std::printf("phase,step,gpu_items,claims,seconds\n");
    for (const char ph : phases) {
        nbr.phase = ph;
        for (long long k = 0; k < (ph == 'W' ? 20 : steps); k++) {
            for (long long i = 0; i < n; i++) off_h[i] = (rng() % slots) * size;
            ck(cudaMemcpyAsync(off_d, off_h, n * 8, cudaMemcpyHostToDevice, s), "offsets copy"), ck(cudaStreamSynchronize(s), "offsets");
            long long gs = 0, cs = n;  // static GPU [0, gs), static CPU [cs, n), claimed [gs, cs)
            if (predict) {
                const long long cut = rs.choose(1, n)[0], w = (long long)std::llround(margin * double(n) / 2);
                gs = std::max(0LL, cut - w), cs = std::min(n, cut + w);
            } else if (!all_claimed) gs = cs = (long long)std::llround(fixed * double(n));
            cl->front.v = all_claimed ? 0 : gs, cl->back.v = all_claimed ? n : cs, cl->gpu_claims.v = 0, cpu.claims = 0;
            const long long gstatic = all_claimed ? 0 : gs, cstatic_lo = all_claimed ? n : cs;
            *gsum = 0, *items = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            const double t0 = now();
            ck(cudaEventRecord(e0, s), "e0");
            const int blocks = sms * 2;
            if (disp) std::memset(boxes, 0, sizeof(Box) * blocks);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            gpu_k<<<blocks, 256, 0, s>>>(data, off_d, size, gstatic, want, cl, dev_lock, disp ? boxes : nullptr, gsum, items);
            std::thread dispatcher;
            if (disp)
                dispatcher = std::thread([&] {
                    std::vector<char> ended(blocks, 0);
                    for (int left = blocks; left;)
                        for (int b = 0; b < blocks; b++) {
                            Box& x = boxes[b];
                            if (ended[b] || x.done != x.seq) continue;
                            long long lo = 0, hi = 0;
                            if (!cpu.take(true, want, lo, hi)) lo = hi = 0, ended[b] = 1, left--;
                            x.lo = lo, x.hi = hi;
                            std::atomic_thread_fence(std::memory_order_release);
                            x.seq = x.seq + 1;
                        }
                });
            ck(cudaEventRecord(e1, s), "e1");
            double csum = 0;
            long long cdone = 0;
            const double c0 = now();
#pragma omp parallel num_threads(threads) reduction(+ : csum, cdone)
            {
                const int me = omp_get_thread_num();
                const long long len = n - cstatic_lo, a = cstatic_lo + len * me / threads, b = cstatic_lo + len * (me + 1) / threads;
                csum += cpu_items(data, off_h, size, a, b), cdone += b - a;
                long long lo, hi;
                if (disp)
                    while (cpu.take(false, want, lo, hi)) csum += cpu_items(data, off_h, size, lo, hi), cdone += hi - lo;
                else if (want >= 0)
                    while (cpu.claim(want == 0 ? 0 : want, lo, hi)) csum += cpu_items(data, off_h, size, lo, hi), cdone += hi - lo;
            }
            const double ct = now() - c0;
            if (dispatcher.joinable()) dispatcher.join();
            ck(cudaStreamSynchronize(s), "step");
            const double dt = now() - t0;
            float gms = 0;
            ck(cudaEventElapsedTime(&gms, e0, e1), "elapsed");
            const long long gdone = (long long)*items;
            if (*gsum + csum != double(n) * size / 4 || gdone + cdone != n)
                throw std::runtime_error("step " + std::to_string(k) + ": wrong sum or count");
            if (predict && gdone > 0 && cdone > 0) {
                xmem::split::step st;
                st.key = 1, st.counts = {gdone, cdone}, st.seconds = dt, st.done = {gms / 1e3, ct};
                st.first_done = gms / 1e3 < ct ? 1.0 : 0.0;
                rs.observe(st);
            }
            std::printf("%c,%lld,%lld,%lld,%.6f\n", ph, k, gdone, (long long)cl->gpu_claims.v + cpu.claims, dt);
        }
    }
    cudaEventDestroy(e0), cudaEventDestroy(e1), cudaStreamDestroy(s);
    if (boxes) cudaFreeHost(boxes);
    cudaFree(dev_lock), cudaFree(items), cudaFree(gsum), cudaFree(off_d), cudaFreeHost(off_h), cudaFreeHost(cl), cudaFreeHost(data);
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("gather_claim", run, argc, argv); }
