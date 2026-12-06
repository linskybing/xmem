// Arm iv, the CAM / uGDS class: the mediated path. This process is a tenant of arb_server (arbiter/tenant.h; any user
// the server names), its extent the slots' VRAM. Per wave a kernel turns a slice of the page list into requests in a
// slot of the zero-SM channel, which copies them into the tenant ring by copy engine, publishes the tail by a stream
// write and waits for the completion count by a stream wait: no SM and no CPU write per request. The server checks
// each request against the tenant's range, reads by P2P on its reserved queues and flushes GPU writes before it posts a
// completion (CpuP2P::reap). Reads only: every request is op 0x02 (and a server config with read cost classes only
// refuses writes, wfq.h). The channel never pops a completion: the ring's failure count, which the server raises
// before it posts a rejected or failed one, fails the batch instead.
#pragma once
#include <memory>
#include <string>

#include "cuda_raii.h"
#include "reader.h"
#include "tenant.h"
#include "zerosm_channel.h"

namespace vsearch {

__global__ void make_reqs(xmem::arbiter::Req* out, const uint64_t* page, uint32_t n, uint64_t slot0, uint64_t lba0, uint32_t lbas, uint32_t extent)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = xmem::arbiter::Req{slot0 + i, lba0 + page[i] * lbas, (slot0 + i) * PAGE, extent, uint32_t(PAGE), 0x02};
}

class arb_reader : public reader {
    using channel = xmem::arbiter::ZeroSmChannel<xmem::arbiter::XRING>;

public:
    // id: the tenant id at the server; wave: requests per channel wave (divides the ring); [first, ...) the range
    arb_reader(uint32_t id, size_t pages, uint32_t wave, const std::string& sock, uint32_t pci, const std::string& node, uint64_t first)
        : t_(xmem::arbiter::join(id, pages * PAGE, sock, pci, node)), wave_(wave)
    {
        if (PAGE % t_.rp.lba || first % t_.rp.lba || first < t_.rp.lo) throw std::runtime_error("arb: the range starts before the tenant's or not on an LBA");
        lba0_ = (first - t_.rp.lo) / t_.rp.lba, lbas_ = uint32_t(PAGE / t_.rp.lba);
        const uint32_t room = xmem::arbiter::XRING - std::max<uint32_t>(wave, xmem::arbiter::XRING / 8) - 1;  // channel's bound
        if (!wave || room < wave) throw std::runtime_error("arb: VSEARCH_WAVE a power of two up to 1024");
        waves_ = room / wave;
        ch_ = std::make_unique<channel>(t_.r, wave, waves_, true, true);
    }
    const char* base() const override { return reinterpret_cast<const char*>(t_.va); }
    void read(const plan& p, const uint64_t* dev_page) override
    {
        const uint64_t n = p.page.size(), failed = t_.r->failed.load(std::memory_order_relaxed);
        for (uint64_t k = 0; k * wave_ < n; k++) {
            const uint32_t s = uint32_t(k % waves_), m = uint32_t(std::min<uint64_t>(wave_, n - k * wave_));
            for (const double end = xmem::arbiter::cli::now_ns() + xmem::TIMEOUT_NS; !ch_->slot_available(s);)
                if (xmem::arbiter::cli::now_ns() > end) throw std::runtime_error("arb: the server did not complete a wave in time");
            make_reqs<<<(m + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(ch_->sub_stream())>>>(
                reinterpret_cast<xmem::arbiter::Req*>(ch_->slot_dev_ptr(s)), dev_page + k * wave_, m, k * wave_, lba0_, lbas_, t_.extent);
            xmem::arbiter::check_rt(cudaGetLastError(), "arb: request kernel");
            ch_->enqueue_io_wave(s, m);
        }
        ch_->sync_all();
        if (t_.r->cpl.tail.load(std::memory_order_acquire) < ch_->submitted())  // acquire: the counts before these posts
            throw std::logic_error("arb: the channel ended a batch before its completions");
        if (const uint64_t f = t_.r->failed.load(std::memory_order_relaxed) - failed)
            throw std::runtime_error("arb: " + std::to_string(f) + " requests rejected or failed (outside the tenant's range?)");
        drive_bytes = n * PAGE;
    }

private:
    xmem::arbiter::Tenant t_;
    uint32_t wave_, waves_ = 0, lbas_ = 0;
    uint64_t lba0_ = 0;
    std::unique_ptr<channel> ch_;
};

}  // namespace vsearch
