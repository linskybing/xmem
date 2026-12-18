// The Level A ring when the plugin stops answering: lanes time out after TIMEOUT_NS instead of hanging, the ring is
// then dead (later moves return NOT_SENT immediately, as an NVMe queue after a timeout), the cache reports
// errc::timeout and the device is destroyed without waiting on the lanes.
#define XMEM_TIMEOUT_NS 500'000'000ull  // before the headers: half a second, the emulator answers after two

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

#include "../check.h"
#include "xmem/error.h"
#include "xmem/main.h"
#include "xmem/paths/emu.h"
#include "xmem/paths/ring.cuh"

using cache = xmem::ring_device<>::cache_type;

__global__ void read_one_page_each(cache c, unsigned* status_seen)
{
    const uint64_t page = blockIdx.x * blockDim.x + threadIdx.x;
    (void) xmem::read<uint64_t>(c, page * xmem::page_bytes(c) / 8);
    if (threadIdx.x == 0)
        atomicAdd(status_seen, 1u);
}

__global__ void post_after_timeout(cache c, unsigned* read_status, unsigned* write_status)
{
    if (threadIdx.x != 0)
        return;
    const auto rk = xmem::ring_backend::submit_read(c.dev, 200, 0);
    *read_status = xmem::ring_backend::wait(c.dev, rk);
    const auto wk = xmem::ring_backend::submit_write(c.dev, 201, 0);
    *write_status = xmem::ring_backend::wait(c.dev, wk);
}

static int run()
{
    xmem::config cfg = {{"pages", "256"}, {"page", "4096"}, {"slots", "64"}, {"batch", "32"}, {"lat_ns", "2000000000"}};
    xmem::emu_path p(cfg);
    auto dev_free = [](unsigned* q) { xmem::freed(cudaFree(q), "managed word"); };
    unsigned* raw = nullptr;
    CK(cudaMallocManaged(&raw, 3 * sizeof(unsigned)) == cudaSuccess);
    std::unique_ptr<unsigned, decltype(dev_free)> words(raw, dev_free);
    words.get()[0] = 0, words.get()[1] = 0, words.get()[2] = 0;

    const auto t0 = std::chrono::steady_clock::now();
    unsigned e = 0;
    double after_s = 0;
    {
        xmem::ring_device<> d(p, &p, 64, 0, 64);
        read_one_page_each<<<4, 32>>>(d.cache(), words.get());
        CK(cudaDeviceSynchronize() == cudaSuccess);
        e = xmem::error(d.cache());
        const auto t1 = std::chrono::steady_clock::now();
        post_after_timeout<<<1, 32>>>(d.cache(), words.get() + 1, words.get() + 2);
        CK(cudaDeviceSynchronize() == cudaSuccess);
        after_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("ring timeout: error 0x%x (%s), %u warps returned, after NOT_SENT=(0x%x, 0x%x) in %.4f s, %.2f s total\n",
                e, xmem::device_error(e).message().c_str(), words.get()[0], words.get()[1], words.get()[2], after_s, s);
    CK(e == xmem::TIMEOUT && xmem::device_error(e) == xmem::errc::timeout && words.get()[0] == 4 && s < 10);
    CK(words.get()[1] == xmem::NOT_SENT && words.get()[2] == xmem::NOT_SENT && after_s < 0.25);
    std::puts("RING OK");
    return 0;
}

int main() { return xmem::guarded("ring", run); }
