// CPU-issued P2P issuer: one host thread drives `nq` NVMe queue pairs on reserved queue ids of one drive bound to
// xmem_nvme. The SQs live in pinned host RAM, the CQs too, or in VRAM for the relay arm, which reads them on the GPU only
// (wave_relay.h); the data moves SSD <-> VRAM by P2P, into the tenants' extents (extent.h);
// per command slot one PRP-list page in pinned host RAM holds the pieces past PRP1. Queue setup as bench/ssd_cpu.cu
// (XMEM_HOST, XMEM_QUEUE, BAR0 doorbells). The extents' VRAM is pinned under the issuer's own /dev/xmem file too (pin,
// adopt), so closing it, also at exit or on a crash, deletes the queues before anything they use is unpinned.
// Wherever the GPU offers the host flush, reap flushes the peer writes before it returns completions, so
// the issuer is made, and reaps, with that GPU's context current; the flushes are counted and timed, and completions are
// held so that one flush covers several (FlushHold, issuer.h). One SQ doorbell
// write per queue and kick(). Over Memory::host extents (pin_host) the data land in host RAM instead: no P2P, no flush.
#pragma once
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_raii.h"
#include "sched/extent.h"
#include "sched/issuer.h"
#include "xmem/nvme/host.h"  // xmem_host, xmem_queue, XMEM_HOST, XMEM_QUEUE, QD, IDS, NVME_* opcodes
#include "xmem/nvme/queue_pair.h"

namespace xmem::arbiter {

class CpuP2P : public Issuer {
public:
    // bdf: the controller's PCI address; dma: domain << 16 | bus << 8 | devfn; qid0: the first reserved queue id
    // (xmem_first_qid, clear of Linux's doorbells); nq queues of `depth` (<= IDS) commands each; nsid of the namespace.
    // cq: Memory::vram for the relay arm (cq_device); the host then cannot reap.
    CpuP2P(const std::string& bdf, uint32_t dma, uint16_t qid0, unsigned nq, unsigned depth, uint32_t nsid,
           uint32_t lba_bytes, const Extents& ex, Memory cq = Memory::host)
        : ex_(ex), nsid_(nsid), lba_bytes_(lba_bytes), depth_(depth), dma_(dma)
    {
        if (!lba_bytes)
            throw std::invalid_argument("cpu issuer: an LBA size of 0");
        try {
            setup(bdf, dma, qid0, nq, depth, cq);
        } catch (...) {  // the destructor does not run for a constructor that throws
            destroy();
            throw;
        }
    }
    ~CpuP2P() override { destroy(); }
    CpuP2P(const CpuP2P&) = delete;
    CpuP2P& operator=(const CpuP2P&) = delete;

    // Bus addresses (per 64 KiB) of len bytes of VRAM, pinned for the drive under the issuer's file: pin, memory this
    // process exported as vfd (mapped at va); adopt, the pins of another /dev/xmem file (a tenant's), which move here.
    // Either way the addresses come from the kernel, never from a tenant. claim: the uid of the claim the adopted pins
    // stay charged to ("" for /dev/xmem).
    std::vector<uint64_t> pin(int vfd, uint64_t va, uint64_t len) const
    {
        if (!ex_.vram() || len % GPU_PAGE)
            throw std::invalid_argument("cpu issuer: pin VRAM: VRAM extents and whole 64 KiB pages only");
        std::vector<uint64_t> bus(len / GPU_PAGE);
        xmem_pin p{vfd, 0, len, reinterpret_cast<uint64_t>(bus.data()), dma_, 0, va};
        if (ioctl(xm_, XMEM_PIN, &p))
            throw std::runtime_error("cpu issuer: pin VRAM: " + std::string(strerror(errno)));
        return bus;
    }
    std::vector<uint64_t> adopt(int xfd, uint64_t len, std::string& claim, uint64_t* adopt_id = nullptr) const
    {
        if (!ex_.vram() || len % GPU_PAGE)
            throw std::invalid_argument("cpu issuer: adopt a tenant's pin: VRAM extents and whole 64 KiB pages only");
        std::vector<uint64_t> bus(len / GPU_PAGE);
        xmem_adopt a{xfd, dma_, len, reinterpret_cast<uint64_t>(bus.data()), {}, 0};
        if (ioctl(xm_, XMEM_ADOPT, &a))
            throw std::runtime_error("cpu issuer: adopt a tenant's pin: " + std::string(strerror(errno)));
        claim.assign(a.uid, strnlen(a.uid, sizeof a.uid));
        if (adopt_id) *adopt_id = a.adopt_id;
        return bus;
    }
    // Unpins all VRAM extents moved by adopt_id. Returns false (leaving pins held) if the peer drive is stuck (-EIO).
    bool unpin_vram(uint64_t adopt_id) const
    {
        if (!ex_.vram() || xm_ < 0 || !adopt_id) return true;
        if (ioctl(xm_, XMEM_UNPIN_VRAM, &adopt_id)) {
            if (errno == EIO)
                return false;
            throw std::runtime_error("cpu issuer: unpin VRAM: " + std::string(strerror(errno)));
        }
        return true;
    }
    // Bus addresses (per 4 KiB) of len bytes of host RAM at p, pinned under the issuer's file, for Memory::host extents.
    std::vector<uint64_t> pin_host(void* p, uint64_t len) const
    {
        if (ex_.vram() || len % NVME_PAGE || reinterpret_cast<uint64_t>(p) % NVME_PAGE)
            throw std::invalid_argument("cpu issuer: pin host memory: host extents only, 4 KiB aligned and sized");
        return pin_host_pages(p, len);
    }

    bool submit(const Cmd& c, double now_ns) override
    {
        CmdId at;
        return submit(c, now_ns, at);
    }
    // As submit(); at: the queue index and command id it used, for a caller that keys its records by them (WaveIssuer).
    bool submit(const Cmd& c, double now_ns, CmdId& at)
    {
        return take_slot(c, now_ns, at, [](unsigned) { return true; });
    }
    // As submit(), on the queues usable(queue index) allows (WaveIssuer's relay arm), the last one used first: a queue
    // carries one wave at a time, so a wave on few queues leaves the others to the next waves.
    template <class Usable> bool submit(const Cmd& c, double now_ns, CmdId& at, Usable&& usable)
    {
        if (!take_slot(c, now_ns, at, usable)) return false;
        next_ = at.queue;
        return true;
    }
    void kick() override
    {
        for (Q& q : q_) q.kick();
    }

    unsigned reap(Done* out, unsigned max, double now_ns) override
    {
        if (!flush_ || timing_only_) return flushed(take_unflushed(out, max, now_ns));  // no flush to share: none held
        return hold_.reap(out, max, now_ns, hold_ns(), in_flight_,
                          [&](Done* d, unsigned m) { return take_unflushed(d, m, now_ns); }, [&](unsigned n) { flushed(n); });
    }
    // reap without the flush, for a caller that passes the count to flushed() before it hands any completion on
    // (MultiDriveCpuP2P: one flush covers all its drives)
    unsigned take_unflushed(Done* out, unsigned max, double now_ns)
    {
        return take_each(max, now_ns, [&](CmdId, const Done& d) { *out++ = d; });
    }
    // f(where, completion) for each completion taken, at most max, before any flush: the caller hands none on before
    // flushed() (take_unflushed, WaveIssuer). The command id is free again once f returns.
    template <class F> unsigned take_each(unsigned max, double now_ns, F&& f)
    {
        unsigned n = 0;
        for (unsigned k = 0; k < q_.size(); k++) {
            Q& q = q_[k];
            n += q.reap(max - n, [&](unsigned id, uint16_t status) {
                if (id >= depth_ || !q.busy[id])  // the real command is unknown: its count and budget would leak for good
                    throw std::runtime_error("cpu issuer: a completion for no command in flight; the controller is not trusted");
                q.busy[id] = 0;
                errors_ += status != 0;
                f(CmdId{k, id}, Done{q.cmd[id], now_ns - q.sent[id], status});
                q.free.push_back(id);
            });
        }
        in_flight_ -= n, taken_ += n;
        return n;
    }
    // f(where) for each command in flight that was sent before sent_before_ns (a deadline scan; it stays in flight).
    template <class F> void overdue(double sent_before_ns, F&& f) const
    {
        for (unsigned k = 0; k < q_.size(); k++)
            for (unsigned id = 0; id < depth_; id++)
                if (q_[k].busy[id] && q_[k].sent[id] < sent_before_ns) f(CmdId{k, id});
    }
    unsigned queues() const { return unsigned(q_.size()); }
    unsigned depth() const { return depth_; }
    // The relay arm (WaveIssuer): no CQ entry is read, so errors() counts nothing and nothing is taken by take_each().
    // free_ids(q, n, f): the n oldest commands on queue q are done; f(where) for each, then its id is free.
    // release(q, n): the CQ head passes n entries.
    static constexpr unsigned cq_entries() { return QD; }
    unsigned reach() const { return queues(); }  // the queues one command may go to
    uint64_t cq_head(unsigned q) const { return q_[q].position(); }
    template <class F> void free_ids(unsigned q, unsigned n, F&& f)
    {
        Q& x = q_[q];
        x.oldest(n, [&](unsigned id) {
            x.busy[id] = 0;
            f(CmdId{q, id});
            x.free.push_back(id);
        });
        in_flight_ -= n;
    }
    void release(unsigned q, unsigned n) { q_[q].release(n), taken_ += n; }
    // The CQs in VRAM, one per queue, for the relay arm's stream waits and its consumers (RelayOps).
    std::vector<CUdeviceptr> cq_device() const
    {
        if (!cq_) throw std::logic_error("cpu issuer: the CQs are in host memory");
        std::vector<CUdeviceptr> d;
        for (size_t k = 0; k < q_.size(); k++) d.push_back(cq_->ptr + k * NVME_PAGE);
        return d;
    }
    unsigned long long cq_reads() const  // CQ entries the host loaded (queue_pair::reads)
    {
        unsigned long long n = 0;
        for (const Q& q : q_) n += q.reads;
        return n;
    }
    // n completions just taken, returned once their data are visible to the GPU
    unsigned flushed(unsigned n)
    {
        if (n && flush_ && !timing_only_) {  // else a GPU consumer could see a completion before its data
            const auto t0 = std::chrono::steady_clock::now();
            check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER),
                     "cuFlushGPUDirectRDMAWrites");
            flush_ns_ += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            flushes_++;
        }
        return n;
    }
    unsigned errors() const override { return errors_; }
    unsigned long long taken() const override { return taken_; }
    unsigned in_flight() const { return in_flight_; }

    // Measurement only, to time the flush by its absence: reap no longer flushes, so a GPU consumer may see a
    // completion before its data have landed.
    void skip_flush_for_timing() { timing_only_ = true; }
    // How long the oldest held completion may wait for others to share its flush (default: one mean flush time).
    void hold_for(double ns) { hold_ns_ = ns; }
    void hold_min_qd(unsigned qd) { hold_min_qd_ = qd; }
    double hold_ns() const { return in_flight_ < hold_min_qd_ ? 0.0 : hold_ns_ >= 0 ? hold_ns_ : flushes_ ? flush_ns_ / flushes_ : 0; }
    bool needs_flush() const { return flush_; }
    unsigned long long flushes() const { return flushes_; }
    double flush_ns() const { return flush_ns_; }

private:
    template <class Usable> bool take_slot(const Cmd& c, double now_ns, CmdId& at, Usable&& usable)
    {
        Q* q = nullptr;
        for (unsigned i = 0; i < q_.size() && !q; i++) {  // round robin over queues with a free id
            at.queue = next_;
            Q& t = q_[next_];
            if (++next_ == q_.size()) next_ = 0;
            if (!t.free.empty() && usable(at.queue)) q = &t;
        }
        if (!q)
            return false;
        uint64_t prp1 = 0, prp2 = 0;
        const unsigned id = q->free.back();
        if (c.bytes == NVME_PAGE) {
            prp1 = ex_.bus_addr(c.extent, c.offset);
        } else {
            uint64_t piece[64];  // up to 256 KiB in 4 KiB pieces; the Extents' max transfer sets the real limit
            const unsigned n = ex_.pieces(c, piece, 64);
            if (n == 0 || n * NVME_PAGE != c.bytes || n > 1 + 4096 / 8)
                throw std::logic_error("cpu issuer: command pieces do not match its size");
            prp1 = piece[0];
            if (n == 2)
                prp2 = piece[1];
            else if (n > 2) {
                memcpy(q->list[id], piece + 1, (n - 1) * sizeof(uint64_t));
                prp2 = q->list_bus[id];
            }
        }
        q->free.pop_back();
        q->busy[id] = 1;
        at.cid = id;
        xmem::nvme_rw_entry(q->entry(), uint8_t(c.op), id, nsid_, prp1, prp2, c.lba, c.bytes >> ex_.lba_shift());
        q->cmd[id] = c;
        q->sent[id] = now_ns;
        in_flight_++;
        return true;
    }
    std::vector<uint64_t> pin_host_pages(const void* p, uint64_t len) const
    {
        std::vector<uint64_t> bus(len / NVME_PAGE);
        xmem_host h{reinterpret_cast<uint64_t>(p), len, reinterpret_cast<uint64_t>(bus.data()), dma_, 0};
        if (ioctl(xm_, XMEM_HOST, &h))
            throw std::runtime_error("cpu issuer: pin host memory: " + std::string(strerror(errno)));
        return bus;
    }
    // Whether completions need a GPU write flush first; throws when the GPU can order peer writes neither way.
    void check_ordering(Memory cq)
    {
        CUdevice dev = 0;
        int order = 0, flush_opts = 0;
        check_cu(cuCtxGetDevice(&dev), "cpu issuer: current CUDA device");
        check_cu(cuDeviceGetAttribute(&order, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, dev),
                 "gpu direct rdma ordering");
        check_cu(cuDeviceGetAttribute(&flush_opts, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, dev),
                 "gpu direct rdma flush opts");
        // Flush wherever the GPU offers it: the ordering attribute orders peer writes into the GPU, not a data write
        // against its completion, which goes to host memory. Host extents: no peer write to the GPU.
        flush_ = ex_.vram() && (flush_opts & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST);
        if (ex_.vram() && !flush_ && order < CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER)
            throw std::runtime_error("cpu issuer: GPU lacks GPUDirect RDMA ordering and host flush");
        // CQs in VRAM: no host flush runs, so the GPU orders peer writes itself or behind a stream wait.
        if (cq == Memory::vram && order < CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER && !device_can(CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES))
            throw std::runtime_error("cpu issuer: CQs in VRAM need GPUDirect RDMA write ordering or a stream wait that flushes");
    }
    void setup(const std::string& bdf, uint32_t dma, uint16_t qid0, unsigned nq, unsigned depth, Memory cq)
    {
        if (!nq || !depth || depth > IDS)
            throw std::invalid_argument("cpu issuer: 1 <= depth <= 63 and at least one queue");
        check_ordering(cq);
        xm_ = open("/dev/xmem", O_RDWR);
        if (xm_ < 0)
            throw std::runtime_error("cpu issuer: open /dev/xmem");
        db_ = xmem::map_doorbells("/sys/bus/pci/devices/" + bdf + "/resource0", qid0 + nq);
        // per queue: SQ page, CQ page, then one PRP-list page per command slot
        const size_t per = NVME_PAGE * (2 + depth);
        host_ = xmem::queue_memory(nq * per);
        const std::vector<uint64_t> bus = pin_host_pages(host_.get(), host_.size());
        const std::vector<uint64_t> cq_bus = cq == Memory::vram ? vram_cqs(nq) : std::vector<uint64_t>();
        for (unsigned k = 0; k < nq; k++) {
            Q q{};
            q.qid = uint16_t(qid0 + k);
            q.sq = reinterpret_cast<uint32_t*>(host_.get() + k * per);
            q.cq = cq_ ? nullptr : reinterpret_cast<const volatile uint32_t*>(host_.get() + k * per + NVME_PAGE);
            q.sq_db = db_.sq(q.qid);
            q.cq_db = db_.cq(q.qid);
            for (unsigned b = 0; b < depth; b++) {
                q.list.push_back(reinterpret_cast<uint64_t*>(host_.get() + k * per + NVME_PAGE * (2 + b)));
                q.list_bus.push_back(bus[(k * per) / NVME_PAGE + 2 + b]);
                q.free.push_back(b);
            }
            q.cmd.resize(depth);
            q.sent.resize(depth);
            q.busy.resize(depth);
            xmem_queue x{dma, q.qid, (uint16_t) QD, bus[(k * per) / NVME_PAGE], cq_ ? cq_bus[k] : bus[(k * per) / NVME_PAGE + 1]};
            if (ioctl(xm_, XMEM_QUEUE, &x))
                throw std::runtime_error("cpu issuer: create queue " + std::to_string(q.qid) + ": " + strerror(errno));
            q_.push_back(std::move(q));
        }
    }
    // A page of VRAM per CQ, zeroed (phase 0: nothing posted) and pinned for the drive; returns their bus addresses.
    // Ordering: an entry and its command's payload are then posted writes of one PCIe function to one BAR, so the payload
    // arrives first and no host flush is needed (a drive that writes entries with Relaxed Ordering breaks this). With the
    // CQ in host RAM nothing would order the two. bench_wave's content check is the test of it.
    std::vector<uint64_t> vram_cqs(unsigned nq)
    {
        cq_ = std::make_unique<xmem::vram_block>(xmem::alloc_p2p_vram(size_t{nq} * NVME_PAGE));
        check_cu(cuStreamSynchronize(nullptr), "cpu issuer: clear the CQs");  // before the drive can post
        const std::vector<uint64_t> pages = pin(cq_->export_fd().get(), cq_->ptr, cq_->len);
        std::vector<uint64_t> bus;
        for (size_t at = 0; at < size_t{nq} * NVME_PAGE; at += NVME_PAGE) bus.push_back(xmem::bus_at(pages, at));
        return bus;
    }
    void destroy()
    {
        if (xm_ >= 0) close(xm_), xm_ = -1;  // deletes the queues first, then unpins (kernel/xmem.c)
        if (in_flight_) (void) cq_.release();  // a stream may still wait on an entry that never comes: kept until exit
        if (db_.base) munmap(db_.base, db_.len);
        db_.base = nullptr;
        host_ = xmem::queue_memory();  // after the queues: a page xmem still pins stays with the kernel
    }

    struct Q : xmem::queue_pair<QD> {  // at most depth <= IDS = QD - 1 ids in flight
        uint16_t qid = 0;
        std::vector<uint64_t*> list;
        std::vector<uint64_t> list_bus;
        std::vector<unsigned> free;
        std::vector<Cmd> cmd;
        std::vector<double> sent;
        std::vector<uint8_t> busy;  // per id: a command is in flight
    };
    const Extents& ex_;
    uint32_t nsid_, lba_bytes_;
    unsigned depth_, next_ = 0, errors_ = 0, in_flight_ = 0;
    unsigned long long taken_ = 0;
    FlushHold hold_;
    double hold_ns_ = -1;
    unsigned hold_min_qd_ = 0;
    uint32_t dma_;
    int xm_ = -1;
    xmem::doorbells db_;
    xmem::queue_memory host_;  // per queue: SQ page, CQ page, a PRP list page per command id
    std::unique_ptr<xmem::vram_block> cq_;  // the CQs, a page per queue, when they are in VRAM
    bool flush_ = false, timing_only_ = false;
    unsigned long long flushes_ = 0;
    double flush_ns_ = 0;
    std::vector<Q> q_;
};

}  // namespace xmem::arbiter
