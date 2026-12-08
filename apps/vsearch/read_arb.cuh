// Arm iv, the CAM / uGDS class: the mediated path. This process is a tenant of one arb_server per drive (arbiter/tenant.h;
// any user the servers name), one VRAM slot buffer pinned for every drive's controller. The server checks each request
// against the tenant's range, reads by P2P on its reserved queues and flushes GPU writes before it posts a completion
// (CpuP2P::reap). Reads only: every request is op 0x02 (and a server config with read cost classes only refuses writes,
// wfq.h). Two ways to hand the requests over:
//   host  (arm arb): this thread pushes them into the drives' rings from the host's page list and pops the completions,
//         spinning (as the servers do); no GPU work on the request path. In flight per drive: what its server admits
//         (ARB_QUEUES x ARB_QDEPTH), the rest waits in the ring. Several drives: the replicated layout (pages.h drive_of).
//   zerosm (arm arbz, one drive): per wave a kernel turns a slice of the page list into requests in a slot of the zero-SM
//         channel, which copies them into the ring by copy engine, publishes the tail by a stream write and waits for the
//         completion count by a stream wait: no SM and no CPU write per request, but copies and waits in this process's
//         GPU context. The channel never pops a completion: the ring's failure count, which the server raises before it
//         posts a rejected or failed one, fails the batch instead.
#pragma once
#include <memory>
#include <string>
#include <vector>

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
    struct drive { xmem::arbiter::Tenant t; uint64_t lba0 = 0; uint32_t lbas = 0, out = 0; };

public:
    struct server { std::string sock; uint32_t pci = 0; };  // one per drive
    // id: the tenant id at every server; wave: requests per channel wave (zerosm; divides the ring); [first, ...) the range
    arb_reader(uint32_t id, size_t pages, const std::vector<server>& sv, const std::string& node, uint64_t first, bool zerosm, uint32_t wave)
        : wave_(wave)
    {
        if (zerosm && sv.size() != 1) throw std::runtime_error("arbz: one drive");
        const xmem::arbiter::Vram v = xmem::arbiter::p2p_alloc(pages * PAGE);
        for (const server& s : sv) {
            drive d{xmem::arbiter::join(id, v, s.sock, s.pci, node)};
            if (PAGE % d.t.rp.lba || first % d.t.rp.lba || first < d.t.rp.lo) throw std::runtime_error("arb: the range starts before the tenant's or not on an LBA");
            d.lba0 = (first - d.t.rp.lo) / d.t.rp.lba, d.lbas = uint32_t(PAGE / d.t.rp.lba);
            d_.push_back(d);
        }
        if (!zerosm) return;
        const uint32_t room = xmem::arbiter::XRING - std::max<uint32_t>(wave, xmem::arbiter::XRING / 8) - 1;  // channel's bound
        if (!wave || room < wave) throw std::runtime_error("arb: VSEARCH_WAVE a power of two up to 1024");
        waves_ = room / wave;
        ch_ = std::make_unique<channel>(d_[0].t.r, wave, waves_, true, true);
    }
    const char* base() const override { return reinterpret_cast<const char*>(d_[0].t.va); }
    void read(const plan& p, const uint64_t* dev_page) override
    {
        if (ch_) read_zerosm(p, dev_page);
        else read_host(p);
        drive_bytes = p.page.size() * PAGE;
    }

private:
    // Slot j's request to drive drive_of(page j); at most XRING out per drive, so its completion ring cannot overflow.
    void read_host(const plan& p)
    {
        const size_t n = p.page.size();
        double last = xmem::arbiter::cli::now_ns();
        for (size_t next = 0, done = 0; done < n;) {
            for (; next < n; next++) {  // in slot order; a full drive holds the rest back (the drives fill evenly)
                drive& d = d_[drive_of(p.page[next], d_.size())];
                const xmem::arbiter::Req q{next, d.lba0 + p.page[next] * d.lbas, next * PAGE, d.t.extent, uint32_t(PAGE), 0x02};
                if (d.out == xmem::arbiter::XRING || !d.t.r->req.push(q)) break;
                d.out++;
            }
            for (drive& d : d_) xmem::arbiter::wake(*d.t.r, d.t.sock);  // a system call only if that server announced it sleeps
            bool got = false;
            for (drive& d : d_)
                for (xmem::arbiter::Cpl c; d.t.r->cpl.pop(c); d.out--, done++, got = true)
                    if (c.status) throw std::runtime_error("arb: request " + std::to_string(c.tag) + " rejected or failed, status " + std::to_string(c.status));
            if (got) last = xmem::arbiter::cli::now_ns();
            else if (xmem::arbiter::cli::now_ns() - last > xmem::TIMEOUT_NS) throw std::runtime_error("arb: no completion in time");
        }
    }
    void read_zerosm(const plan& p, const uint64_t* dev_page)
    {
        const drive& d = d_[0];
        const uint64_t n = p.page.size(), failed = d.t.r->failed.load(std::memory_order_relaxed);
        for (uint64_t k = 0; k * wave_ < n; k++) {
            const uint32_t s = uint32_t(k % waves_), m = uint32_t(std::min<uint64_t>(wave_, n - k * wave_));
            for (const double end = xmem::arbiter::cli::now_ns() + xmem::TIMEOUT_NS; !ch_->slot_available(s);)
                if (xmem::arbiter::cli::now_ns() > end) throw std::runtime_error("arb: the server did not complete a wave in time");
            make_reqs<<<(m + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(ch_->sub_stream())>>>(
                reinterpret_cast<xmem::arbiter::Req*>(ch_->slot_dev_ptr(s)), dev_page + k * wave_, m, k * wave_, d.lba0, d.lbas, d.t.extent);
            xmem::arbiter::check_rt(cudaGetLastError(), "arb: request kernel");
            ch_->enqueue_io_wave(s, m);
        }
        ch_->sync_all();
        if (d.t.r->cpl.tail.load(std::memory_order_acquire) < ch_->submitted())  // acquire: the counts before these posts
            throw std::logic_error("arb: the channel ended a batch before its completions");
        if (const uint64_t f = d.t.r->failed.load(std::memory_order_relaxed) - failed)
            throw std::runtime_error("arb: " + std::to_string(f) + " requests rejected or failed (outside the tenant's range?)");
    }
    std::vector<drive> d_;
    uint32_t wave_, waves_ = 0;
    std::unique_ptr<channel> ch_;
};

}  // namespace vsearch
