// CPU-issued P2P issuer: one host thread drives `nq` NVMe queue pairs on reserved queue ids of one drive bound to
// xmem_nvme. SQ and CQ live in pinned host RAM; the data moves SSD <-> VRAM by P2P, into the tenants' extents (extent.h);
// per command slot one PRP-list page in pinned host RAM holds the pieces past PRP1. Queue setup as bench/ssd_cpu.cu
// (XMEM_HOST, XMEM_QUEUE, BAR0 doorbells). The extents' VRAM is pinned under the issuer's own /dev/xmem file too (pin,
// adopt), so closing it, also at exit or on a crash, deletes the queues before anything they use is unpinned.
// On a GPU without GPUDirect RDMA write ordering reap flushes the peer writes before it returns completions, so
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
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_raii.h"
#include "extent.h"
#include "issuer.h"
#include "queue_pair.h"
#include "xmem/host.h"  // xmem_host, xmem_queue, XMEM_HOST, XMEM_QUEUE, QD, IDS, NVME_* opcodes

namespace xmem::arbiter {

class CpuP2P : public Issuer {
public:
    // bdf: the controller's PCI address; dma: domain << 16 | bus << 8 | devfn; qid0: the first reserved queue id
    // (xmem_first_qid, clear of Linux's doorbells); nq queues of `depth` (<= IDS) commands each; nsid of the namespace.
    CpuP2P(const std::string& bdf, uint32_t dma, uint16_t qid0, unsigned nq, unsigned depth, uint32_t nsid,
           uint32_t lba_bytes, const Extents& ex)
        : ex_(ex), nsid_(nsid), lba_bytes_(lba_bytes), depth_(depth), dma_(dma)
    {
        if (!lba_bytes)
            throw std::invalid_argument("cpu issuer: an LBA size of 0");
        try {
            setup(bdf, dma, qid0, nq, depth);
        } catch (...) {  // the destructor does not run for a constructor that throws
            release();
            throw;
        }
    }
    ~CpuP2P() override { release(); }
    CpuP2P(const CpuP2P&) = delete;
    CpuP2P& operator=(const CpuP2P&) = delete;

    // Bus addresses (per 64 KiB) of len bytes of VRAM, pinned for the drive under the issuer's file: pin, memory this
    // process exported as vfd (mapped at va); adopt, the pins of another /dev/xmem file (a tenant's), which move here.
    // Either way the addresses come from the kernel, never from a tenant. claim: the uid of the claim the adopted pins
    // stay charged to ("" for /dev/xmem).
    std::vector<uint64_t> pin(int vfd, uint64_t va, uint64_t len) const
    {
        std::vector<uint64_t> bus(len / GPU_PAGE);
        xmem_pin p{vfd, 0, len, reinterpret_cast<uint64_t>(bus.data()), dma_, 0, va};
        if (!ex_.vram() || len % GPU_PAGE || ioctl(xm_, XMEM_PIN, &p))
            throw std::runtime_error("cpu issuer: pin VRAM: " + std::string(strerror(errno)));
        return bus;
    }
    std::vector<uint64_t> adopt(int xfd, uint64_t len, std::string& claim, uint64_t* adopt_id = nullptr) const
    {
        std::vector<uint64_t> bus(len / GPU_PAGE);
        xmem_adopt a{xfd, dma_, len, reinterpret_cast<uint64_t>(bus.data()), {}, 0};
        if (!ex_.vram() || len % GPU_PAGE || ioctl(xm_, XMEM_ADOPT, &a))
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
        std::vector<uint64_t> bus(len / NVME_PAGE);
        xmem_host h{reinterpret_cast<uint64_t>(p), len, reinterpret_cast<uint64_t>(bus.data()), dma_, 0};
        if (ex_.vram() || len % NVME_PAGE || reinterpret_cast<uint64_t>(p) % NVME_PAGE || ioctl(xm_, XMEM_HOST, &h))
            throw std::runtime_error("cpu issuer: pin host memory: " + std::string(strerror(errno)));
        return bus;
    }

    bool submit(const Cmd& c, double now_ns) override
    {
        Q* q = nullptr;
        for (unsigned i = 0; i < q_.size() && !q; i++) {  // round robin over queues with a free id
            Q& t = q_[next_];
            if (++next_ == q_.size()) next_ = 0;
            if (!t.free.empty()) q = &t;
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
        uint32_t* e = q->entry();
        e[0] = uint32_t(c.op) | id << 16;
        e[1] = nsid_;
        e[6] = uint32_t(prp1), e[7] = uint32_t(prp1 >> 32);
        e[8] = uint32_t(prp2), e[9] = uint32_t(prp2 >> 32);
        e[10] = uint32_t(c.lba), e[11] = uint32_t(c.lba >> 32);
        e[12] = (c.bytes >> ex_.lba_shift()) - 1;
        q->cmd[id] = c;
        q->sent[id] = now_ns;
        in_flight_++;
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
        unsigned n = 0;
        for (Q& q : q_)
            q.reap(max - n, [&](unsigned id, uint16_t status) {
                if (id >= depth_ || !q.busy[id])  // the real command is unknown: its count and budget would leak for good
                    throw std::runtime_error("cpu issuer: a completion for no command in flight; the controller is not trusted");
                q.busy[id] = 0;
                errors_ += status != 0;
                out[n++] = Done{q.cmd[id], now_ns - q.sent[id], status};
                q.free.push_back(id);
            });
        in_flight_ -= n, taken_ += n;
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
    void setup(const std::string& bdf, uint32_t dma, uint16_t qid0, unsigned nq, unsigned depth)
    {
        if (!nq || !depth || depth > IDS)
            throw std::invalid_argument("cpu issuer: 1 <= depth <= 63 and at least one queue");
        CUdevice dev = 0;
        int order = 0;
        check_cu(cuCtxGetDevice(&dev), "cpu issuer: current CUDA device");
        check_cu(cuDeviceGetAttribute(&order, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, dev),
                 "gpu direct rdma ordering");
        flush_ = ex_.vram() && order < CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER;  // host extents: no peer write to the GPU
        if (flush_) {
            int flush_opts = 0;
            check_cu(cuDeviceGetAttribute(&flush_opts, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, dev),
                     "gpu direct rdma flush opts");
            if (!(flush_opts & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST))
                throw std::runtime_error("cpu issuer: GPU lacks GPUDirect RDMA ordering and host flush");
        }
        xm_ = open("/dev/xmem", O_RDWR);
        if (xm_ < 0)
            throw std::runtime_error("cpu issuer: open /dev/xmem");
        const int r = open(("/sys/bus/pci/devices/" + bdf + "/resource0").c_str(), O_RDWR | O_SYNC);
        if (r < 0)
            throw std::runtime_error("cpu issuer: open BAR0");
        void* regs = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, r, 0);
        if (regs == MAP_FAILED) {
            close(r);
            throw std::runtime_error("cpu issuer: map BAR0");
        }
        const size_t stride = size_t{4} << (((const volatile uint64_t*) regs)[0] >> 32 & 0xf);
        munmap(regs, 4096);
        db_len_ = ((2 * (qid0 + nq) + 2) * stride + 4095) / 4096 * 4096;
        db_ = (uint8_t*) mmap(nullptr, db_len_, PROT_READ | PROT_WRITE, MAP_SHARED, r, 0x1000);
        close(r);
        if (db_ == MAP_FAILED)
            throw std::runtime_error("cpu issuer: map doorbells");
        // per queue: SQ page, CQ page, then one PRP-list page per command slot
        const size_t per = 4096ul * (2 + depth);
        host_len_ = nq * per;
        host_ = (uint8_t*) aligned_alloc(4096, host_len_);
        if (!host_)
            throw std::runtime_error("cpu issuer: host memory");
        memset(host_, 0, host_len_);
        std::vector<uint64_t> bus(host_len_ / 4096);
        xmem_host hp{(uint64_t) host_, host_len_, (uint64_t) bus.data(), dma, 0};
        if (ioctl(xm_, XMEM_HOST, &hp))
            throw std::runtime_error("cpu issuer: pin host memory");
        host_pinned_ = true;
        for (unsigned k = 0; k < nq; k++) {
            Q q{};
            q.qid = uint16_t(qid0 + k);
            q.sq = reinterpret_cast<uint32_t*>(host_ + k * per);
            q.cq = reinterpret_cast<const volatile uint32_t*>(host_ + k * per + 4096);
            q.sq_db = reinterpret_cast<volatile uint32_t*>(db_ + 2ul * q.qid * stride);
            q.cq_db = reinterpret_cast<volatile uint32_t*>(db_ + (2 * q.qid + 1) * stride);
            for (unsigned b = 0; b < depth; b++) {
                q.list.push_back(reinterpret_cast<uint64_t*>(host_ + k * per + 4096ul * (2 + b)));
                q.list_bus.push_back(bus[(k * per) / 4096 + 2 + b]);
                q.free.push_back(b);
            }
            q.cmd.resize(depth);
            q.sent.resize(depth);
            q.busy.resize(depth);
            xmem_queue x{dma, q.qid, (uint16_t) QD, bus[(k * per) / 4096], bus[(k * per) / 4096 + 1]};
            if (ioctl(xm_, XMEM_QUEUE, &x))
                throw std::runtime_error("cpu issuer: create queue " + std::to_string(q.qid) + ": " + strerror(errno));
            q_.push_back(std::move(q));
        }
    }
    void release()
    {
        if (xm_ >= 0) close(xm_), xm_ = -1;  // deletes the queues first, then unpins (kernel/xmem.c)
        if (db_ && db_ != MAP_FAILED) munmap(db_, db_len_);
        db_ = nullptr;
        // host_ is freed only if it was never pinned: if a queue could not be deleted, xmem keeps its pages pinned and
        // the drive may still write there, so they must not go back to this process's allocator (released at exit)
        if (!host_pinned_)
            free(host_), host_ = nullptr;
    }

    struct Q : QueuePair<QD> {  // at most depth <= IDS = QD - 1 ids in flight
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
    uint8_t* db_ = nullptr;
    size_t db_len_ = 0, host_len_ = 0;
    uint8_t* host_ = nullptr;
    bool host_pinned_ = false, flush_ = false, timing_only_ = false;
    unsigned long long flushes_ = 0;
    double flush_ns_ = 0;
    std::vector<Q> q_;
};

}  // namespace xmem::arbiter
