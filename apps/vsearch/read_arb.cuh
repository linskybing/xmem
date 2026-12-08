// Arm iv, the CAM / uGDS class: the mediated path. This process is a tenant of one arb_server per drive (arbiter/tenant.h;
// any user the servers name), one VRAM slot buffer pinned for every drive's controller. The server checks each request
// against the tenant's range, reads by P2P on its reserved queues and flushes GPU writes before it posts a completion
// (CpuP2P::reap). Reads only: every request is op 0x02 (and a server config with read cost classes only refuses writes,
// wfq.h). Two ways to hand the requests over:
//   host  (arm arb): this thread pushes them into the drives' rings from the host's page list and pops the completions,
//         spinning (as the servers do); no GPU work on the request path. In flight per drive: what its server admits
//         (ARB_QUEUES x ARB_QDEPTH), the rest waits in the ring. Several drives: the replicated layout (pages.h drive_of).
//   zerosm (arm arbz, one or more drives): per wave a kernel turns a slice of the page list into requests in a slot of
//         each drive's zero-SM channel, which copies them into the ring by copy engine, publishes the tail by a stream
//         write and waits for the completion count by a stream wait: no SM and no CPU write per request, but copies and
//         waits in this process's GPU context. The channel never pops a completion: the ring's failure count, which the
//         server raises before it posts a rejected or failed one, fails the batch instead.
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

__device__ inline unsigned lanemask_lt()
{
    unsigned m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

__global__ void scatter_by_drive(const uint64_t* page, uint32_t n, uint32_t nd, uint32_t* cursor, uint64_t* out_page, uint32_t* out_slot)
{
    extern __shared__ uint32_t sm[];
    uint32_t* blk_cnt = sm;
    uint32_t* blk_base = sm + nd;
    const uint32_t tid = threadIdx.x;
    for (uint32_t d = tid; d < nd; d += blockDim.x) blk_cnt[d] = 0;
    __syncthreads();

    const uint64_t j = uint64_t(blockIdx.x) * blockDim.x + tid;
    uint32_t drv = 0, local_off = 0;
    uint64_t pg = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned active = __ballot_sync(__activemask(), j < n);
#endif
    if (j < n) {
        pg = page[j];
        drv = ((nd & (nd - 1u)) == 0u) ? uint32_t(pg & (nd - 1u)) : uint32_t(pg % nd);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(active, drv);
        const unsigned leader = unsigned(__ffs(int(peers)) - 1);
        const unsigned rank = unsigned(__popc(peers & lanemask_lt()));
        uint32_t warp_base = 0;
        if ((tid & 31u) == leader) warp_base = atomicAdd(&blk_cnt[drv], uint32_t(__popc(peers)));
        local_off = __shfl_sync(peers, warp_base, int(leader)) + rank;
#else
        local_off = atomicAdd(&blk_cnt[drv], 1u);
#endif
    }
    __syncthreads();

    for (uint32_t d = tid; d < nd; d += blockDim.x) {
        const uint32_t c = blk_cnt[d];
        blk_base[d] = c ? atomicAdd(cursor + d, c) : 0u;
    }
    __syncthreads();

    if (j < n) {
        const uint32_t pos = blk_base[drv] + local_off;
        out_page[pos] = pg;
        out_slot[pos] = uint32_t(j);
    }
}

__global__ void make_reqs_indexed(xmem::arbiter::Req* out, const uint64_t* page, const uint32_t* slot, uint32_t n, uint64_t lba0, uint32_t lbas,
                                  uint32_t extent)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint64_t s = slot[i];
        out[i] = xmem::arbiter::Req{s, lba0 + page[i] * lbas, s * PAGE, extent, uint32_t(PAGE), 0x02};
    }
}

class arb_reader : public reader {
    using channel = xmem::arbiter::ZeroSmChannel<xmem::arbiter::XRING>;
    struct drive { xmem::arbiter::Tenant t; uint64_t lba0 = 0; uint32_t lbas = 0, out = 0; };

public:
    struct server { std::string sock; uint32_t pci = 0; };  // one per drive
    // id: the tenant id at every server; wave: requests per channel wave (zerosm; divides the ring); [first, ...) the range
    arb_reader(uint32_t id, size_t pages, const std::vector<server>& sv, const std::string& node, uint64_t first, bool zerosm, uint32_t wave)
        : pages_(pages), wave_(wave)
    {
        if (sv.empty()) throw std::invalid_argument("arb: no servers");
        if (pages_ > UINT32_MAX) throw std::invalid_argument("arb: reader capacity exceeds 32-bit slot range");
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
        if (d_.size() > 1) {
            h_off_ = xmem::arbiter::PinnedHostGuard<uint32_t>(d_.size());
            d_part_page_ = xmem::arbiter::RtDeviceMem<uint64_t>(pages);
            d_part_slot_ = xmem::arbiter::RtDeviceMem<uint32_t>(pages);
            d_cursor_ = xmem::arbiter::RtDeviceMem<uint32_t>(d_.size());
            scatter_done_ = xmem::arbiter::EventGuard(CU_EVENT_DISABLE_TIMING);
        }
        ch_.reserve(d_.size());
        for (drive& d : d_) ch_.push_back(std::make_unique<channel>(d.t.r, wave, waves_, true, true));
    }
    const char* base() const override { return reinterpret_cast<const char*>(d_[0].t.va); }
    void read(const plan& p, const uint64_t* dev_page) override
    {
        if (!ch_.empty()) read_zerosm(p, dev_page);
        else read_host(p);
        drive_bytes = p.page.size() * PAGE;
    }

private:
    // Slot j's request to drive drive_of(page j); at most XRING out per drive, so its completion ring cannot overflow.
    void read_host(const plan& p)
    {
        const size_t n = p.page.size();
        if (n > pages_) throw std::invalid_argument("arb: batch pages exceed reader capacity");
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
        const uint64_t n = p.page.size();
        if (!n) return;
        if (n > pages_ || n > UINT32_MAX - 255) throw std::invalid_argument("arb: batch pages exceed reader capacity");
        const size_t nd = d_.size();
        std::vector<uint64_t> failed0(nd);
        for (size_t r = 0; r < nd; r++) {
            failed0[r] = d_[r].t.r->failed.load(std::memory_order_relaxed);
            xmem::arbiter::wake(*d_[r].t.r, d_[r].t.sock);
        }
        if (nd == 1) {
            const drive& d = d_[0];
            for (uint64_t k = 0; k * wave_ < n; k++) {
                const uint32_t s = uint32_t(k % waves_), m = uint32_t(std::min<uint64_t>(wave_, n - k * wave_));
                for (const double end = xmem::arbiter::cli::now_ns() + xmem::TIMEOUT_NS; !ch_[0]->slot_available(s);) {
                    xmem::arbiter::wake(*d_[0].t.r, d_[0].t.sock);
                    if (xmem::arbiter::cli::now_ns() > end) throw std::runtime_error("arb: the server did not complete a wave in time");
                }
                make_reqs<<<(m + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(ch_[0]->sub_stream())>>>(
                    reinterpret_cast<xmem::arbiter::Req*>(ch_[0]->slot_dev_ptr(s)), dev_page + k * wave_, m, k * wave_, d.lba0, d.lbas, d.t.extent);
                xmem::arbiter::check_rt(cudaGetLastError(), "arb: request kernel");
                ch_[0]->enqueue_io_wave(s, m);
            }
        } else {
            drive_partition(p.page, nd, cnt_, off_);
            std::memcpy(h_off_.ptr, off_.data(), nd * sizeof(uint32_t));
            const auto s0 = reinterpret_cast<cudaStream_t>(ch_[0]->sub_stream());
            xmem::arbiter::check_rt(cudaMemcpyAsync(d_cursor_.ptr, h_off_.ptr, nd * sizeof(uint32_t), cudaMemcpyHostToDevice, s0), "arb: partition cursors");
            const unsigned grid = unsigned((n + 255) / 256);
            const size_t smem = nd * 2 * sizeof(uint32_t);
            scatter_by_drive<<<grid, 256, smem, s0>>>(dev_page, uint32_t(n), uint32_t(nd), d_cursor_.ptr, d_part_page_.ptr, d_part_slot_.ptr);
            xmem::arbiter::check_rt(cudaGetLastError(), "arb: scatter kernel");
            xmem::arbiter::check_cu(cuEventRecord(scatter_done_.e, ch_[0]->sub_stream()), "arb: scatter event");
            for (size_t r = 1; r < nd; r++)
                xmem::arbiter::check_cu(cuStreamWaitEvent(ch_[r]->sub_stream(), scatter_done_.e, 0), "arb: wait scatter");

            std::vector<uint64_t> wk(nd, 0), wtot(nd, 0);
            uint64_t remaining = 0;
            for (size_t r = 0; r < nd; r++) {
                wtot[r] = (uint64_t(cnt_[r]) + wave_ - 1) / wave_;
                remaining += wtot[r];
            }
            double last = xmem::arbiter::cli::now_ns();
            while (remaining) {
                bool pushed = false;
                for (size_t r = 0; r < nd; r++) {
                    if (wk[r] >= wtot[r]) continue;
                    const uint32_t s = uint32_t(wk[r] % waves_);
                    if (!ch_[r]->slot_available(s)) continue;
                    const uint64_t base = wk[r] * wave_;
                    const uint32_t m = uint32_t(std::min<uint64_t>(wave_, uint64_t(cnt_[r]) - base));
                    const drive& d = d_[r];
                    make_reqs_indexed<<<(m + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(ch_[r]->sub_stream())>>>(
                        reinterpret_cast<xmem::arbiter::Req*>(ch_[r]->slot_dev_ptr(s)), d_part_page_.ptr + off_[r] + base,
                        d_part_slot_.ptr + off_[r] + base, m, d.lba0, d.lbas, d.t.extent);
                    xmem::arbiter::check_rt(cudaGetLastError(), "arb: indexed request kernel");
                    ch_[r]->enqueue_io_wave(s, m);
                    wk[r]++, remaining--, pushed = true;
                }
                if (pushed) {
                    last = xmem::arbiter::cli::now_ns();
                } else {
                    for (size_t r = 0; r < nd; r++)
                        if (wk[r] < wtot[r]) xmem::arbiter::wake(*d_[r].t.r, d_[r].t.sock);
                    if (xmem::arbiter::cli::now_ns() - last > xmem::TIMEOUT_NS)
                        throw std::runtime_error("arb: the server did not complete a wave in time");
                }
            }
        }
        for (size_t r = 0; r < nd; r++) {
            xmem::arbiter::drain_stream_nonblocking(ch_[r]->sub_stream());  // ensure WriteValue64(req.tail) landed before wake
            xmem::arbiter::wake(*d_[r].t.r, d_[r].t.sock);
            ch_[r]->sync_all();
            if (d_[r].t.r->cpl.tail.load(std::memory_order_acquire) < ch_[r]->submitted())
                throw std::logic_error("arb: the channel ended a batch before its completions");
            if (const uint64_t f = d_[r].t.r->failed.load(std::memory_order_relaxed) - failed0[r])
                throw std::runtime_error("arb: " + std::to_string(f) + " requests rejected or failed (outside the tenant's range?)");
        }
    }
    std::vector<drive> d_;
    size_t pages_ = 0;
    uint32_t wave_, waves_ = 0;
    std::vector<uint32_t> cnt_, off_;
    xmem::arbiter::PinnedHostGuard<uint32_t> h_off_;
    xmem::arbiter::RtDeviceMem<uint64_t> d_part_page_;
    xmem::arbiter::RtDeviceMem<uint32_t> d_part_slot_;
    xmem::arbiter::RtDeviceMem<uint32_t> d_cursor_;
    xmem::arbiter::EventGuard scatter_done_;
    // Declared last so ~ZeroSmChannel() unblocks/drains streams before scatter/cursor buffers free.
    std::vector<std::unique_ptr<channel>> ch_;
};

}  // namespace vsearch
