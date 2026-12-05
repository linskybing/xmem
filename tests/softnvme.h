// A CPU thread that plays the NVMe controller behind xmem::nvme_queue on machines without an
// NVMe SSD: it fetches SQ entries from host RAM when the GPU rings a doorbell page in host RAM,
// serves READ/WRITE (PRP1, PRP2 or one unchained PRP list) from a file or block device and FLUSH with fdatasync
// (several files play several drives: the queues are divided evenly among them, in order; drive d answers only to
// namespace d + 1 and addresses every region at its bus + d * STEP, so a command built with another drive's values fails),
// writes data and completions with cuMemcpy and completes each batch in shuffled order. Timings are the CPU's, not an SSD's.
// Tests can make it fail reads or writes (DATA_ERROR), stop answering, run writes late (fetched, held past the GPU's
// timeout, then run with the source as it is then: a controller slow but alive) or send a completion with a bad CID.
// Programs must load kernels eagerly (CUDA_MODULE_LOADING=EAGER, checked when the queues are made): lazily loading a
// kernel launched while another runs stalls the CUDA calls this thread needs to finish the running one.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "xmem/default_cache.cuh"

struct soft_region { uint64_t bus = 0, len = 0; uint8_t* host = nullptr; CUdeviceptr dev = 0; };  // host == nullptr: VRAM at dev
// The queue memory soft_queues allocates (host-mapped SQs and doorbells, CQs and queue array in VRAM); its controller frees it.
struct soft_rings {
    uint8_t *sq = nullptr, *db = nullptr, *cq = nullptr;
    xmem::nvme_queue* dq = nullptr;
    void release() const { cudaFreeHost(sq), cudaFreeHost(db), cudaFree(cq), cudaFree(dq); }
};

class soft_nvme {
public:
    struct queue { const uint32_t* sq = nullptr; CUdeviceptr cq = 0; const volatile uint32_t* sq_db = nullptr; unsigned head = 0, cq_tail = 0; };

    soft_nvme(std::vector<int> fds, unsigned blk, std::vector<soft_region> regions, std::vector<queue> queues, const soft_rings& rings)
        : fds_(std::move(fds)), blk_(blk), regions_(std::move(regions)), queues_(std::move(queues)), rings_(rings)
    {
        cuCtxGetCurrent(&ctx_);
        cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING);
        thread_ = std::thread([this] { run(); });
    }
    ~soft_nvme()
    {
        stop_ = true;
        thread_.join();
        cuStreamDestroy(stream_);
        rings_.release();
    }

    std::atomic<bool> fail_reads{false}, fail_writes{false}, stalled{false};  // faults for tests
    std::atomic<unsigned> late{0};       // writes still to hold for late_ns before running them
    std::atomic<uint64_t> late_ns{0};
    std::atomic<int> wrong_cid{-1};      // the next completion names this CID instead of its own
    std::atomic<unsigned> flushes[xmem::DRIVES]{};  // FLUSH commands each drive got
    std::atomic<uint64_t> read_bytes{0}, write_bytes{0};  // data moved by READs and WRITEs that succeeded
    static constexpr uint64_t STEP = 1ull << 36;    // between the drives' bus addresses of one region

private:
    enum : unsigned { OK = 0, INVALID_FIELD = 0x2, DATA_ERROR = 0x4 };

    bool copy(uint64_t bus, uint8_t* buf, size_t len, bool to_bus)
    {
        bus -= drive_ * STEP;
        for (const soft_region& r : regions_)
            if (bus >= r.bus && bus + len <= r.bus + r.len) {
                const uint64_t off = bus - r.bus;
                if (r.host)
                    to_bus ? memcpy(r.host + off, buf, len) : memcpy(buf, r.host + off, len);
                else if (to_bus)
                    cuMemcpyHtoDAsync(r.dev + off, buf, len, stream_);
                else
                    cuMemcpyDtoHAsync(buf, r.dev + off, len, stream_);
                return cuStreamSynchronize(stream_) == CUDA_SUCCESS;
            }
        return false;
    }

    // Moves the command's data between buf_ and the pieces its PRPs name.
    bool move(const std::vector<uint64_t>& prp, size_t len, size_t first, bool to_bus)
    {
        for (size_t k = 0, at = 0; k < prp.size(); at += k ? 4096 : first, k++)
            if (!copy(prp[k], buf_.data() + at, k ? std::min<size_t>(4096, len - at) : first, to_bus))
                return false;
        return true;
    }

    unsigned exec(unsigned qid, const uint32_t* e)
    {
        drive_ = qid * fds_.size() / queues_.size();
        const int fd = fds_[drive_];
        const unsigned op = e[0] & 0xff;
        if (e[1] != drive_ + 1)
            return INVALID_FIELD;
        if (op == xmem::NVME_FLUSH)
            return flushes[drive_]++, fdatasync(fd) ? DATA_ERROR : OK;
        const uint64_t prp1 = e[6] | (uint64_t) e[7] << 32, prp2 = e[8] | (uint64_t) e[9] << 32;
        const uint64_t lba = e[10] | (uint64_t) e[11] << 32;
        const size_t len = ((e[12] & 0xffff) + 1) * (size_t) blk_, first = std::min<size_t>(len, 4096 - prp1 % 4096);
        const size_t more = (len - first + 4095) / 4096;  // pieces after the first
        if ((op != xmem::NVME_READ && op != xmem::NVME_WRITE) || (more > 1 && (prp2 % 8 || prp2 % 4096 + more * 8 > 4096)))
            return INVALID_FIELD;  // a list that would need chaining is not supported
        if (op == xmem::NVME_READ ? fail_reads : fail_writes)
            return DATA_ERROR;
        prp_.assign(1 + more, prp2);
        prp_[0] = prp1;
        if (more > 1 && !copy(prp2, reinterpret_cast<uint8_t*>(&prp_[1]), more * 8, false))
            return DATA_ERROR;
        buf_.resize(len);
        if (op == xmem::NVME_WRITE && !move(prp_, len, first, false))
            return DATA_ERROR;
        const auto at = static_cast<off_t>(lba * blk_);
        if ((op == xmem::NVME_READ ? pread(fd, buf_.data(), len, at) : pwrite(fd, buf_.data(), len, at)) != (ssize_t) len)
            return DATA_ERROR;
        if (op == xmem::NVME_READ && !move(prp_, len, first, true))
            return DATA_ERROR;
        (op == xmem::NVME_READ ? read_bytes : write_bytes) += len;
        return OK;
    }

    // Posts one completion on queue qid.
    void complete(unsigned qid, unsigned id, unsigned status)
    {
        queue& q = queues_[qid];
        if (const int wrong = wrong_cid.exchange(-1); wrong >= 0)
            id = wrong;
        const unsigned phase = (q.cq_tail / xmem::QD & 1) ^ 1;
        const uint32_t c[4] = {0, 0, q.head | (qid + 1) << 16, id | phase << 16 | status << 17};
        cuMemcpyHtoDAsync(q.cq + static_cast<CUdeviceptr>(q.cq_tail++ % xmem::QD) * 16, c, sizeof(c), stream_);
    }

    void run()
    {
        cuCtxSetCurrent(ctx_);
        std::mt19937 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): fixed seed, reproducible completion order
        std::vector<std::pair<unsigned, unsigned>> batch;  // id, status
        struct held { unsigned qid = 0; uint32_t e[16] = {}; std::chrono::steady_clock::time_point due{}; };
        std::vector<held> holding;
        while (!stop_)
            for (size_t qid = 0; qid < queues_.size(); qid++) {
                if (stalled) {  // takes nothing, completes nothing
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                for (auto h = holding.begin(); h != holding.end();)
                    if (std::chrono::steady_clock::now() >= h->due) {
                        complete(h->qid, h->e[0] >> 16, exec(h->qid, h->e));
                        h = holding.erase(h);
                    } else
                        h++;
                queue& q = queues_[qid];
                batch.clear();
                const unsigned tail = *q.sq_db % xmem::QD;
                std::atomic_thread_fence(std::memory_order_acquire);  // entries are read after the doorbell
                for (; q.head != tail; q.head = (q.head + 1) % xmem::QD) {
                    const uint32_t* e = q.sq + static_cast<size_t>(q.head) * 16;
                    if ((e[0] & 0xff) == xmem::NVME_WRITE && late) {
                        late--;
                        holding.push_back({(unsigned) qid, {}, std::chrono::steady_clock::now() + std::chrono::nanoseconds(late_ns)});
                        memcpy(holding.back().e, e, 64);
                    } else
                        batch.emplace_back(e[0] >> 16, exec(qid, e));
                }
                std::shuffle(batch.begin(), batch.end(), rng);
                for (auto [id, status] : batch)
                    complete(qid, id, status);
                cuStreamSynchronize(stream_);
            }
    }

    std::vector<int> fds_;
    unsigned blk_, drive_ = 0;  // drive_: of the command being run
    std::vector<soft_region> regions_;
    std::vector<queue> queues_;
    std::vector<uint8_t> buf_;
    std::vector<uint64_t> prp_;
    CUcontext ctx_;
    CUstream stream_;
    std::atomic<bool> stop_{false};
    soft_rings rings_;
    std::thread thread_;
};

// nq queue pairs in GPU memory served by a soft_nvme over fds; returns the device array of queues.
inline xmem::nvme_queue* soft_queues(unsigned nq, std::vector<int> fds, unsigned blk, std::vector<soft_region> regions,
                                     std::unique_ptr<soft_nvme>& ctrl)
{
    xmem::require_eager_loading();
    soft_rings r;
    uint8_t *dsq, *ddb;
    const size_t n = nq;
    if (cudaHostAlloc(&r.sq, n * 4096, cudaHostAllocMapped) || cudaHostAlloc(&r.db, n * 8, cudaHostAllocMapped) ||
        cudaMalloc(&r.cq, n * xmem::QD * 16) || cudaMemset(r.cq, 0, n * xmem::QD * 16) || cudaHostGetDevicePointer(&dsq, r.sq, 0) ||
        cudaHostGetDevicePointer(&ddb, r.db, 0) || cudaMalloc(&r.dq, n * sizeof(xmem::nvme_queue)))
        return r.release(), nullptr;
    const auto [sq, db, cq, dq] = r;
    memset(db, 0, n * 8);
    std::vector<xmem::nvme_queue> hq(n);
    std::vector<soft_nvme::queue> sqs;
    for (size_t i = 0; i < n; i++) {
        memset(&hq[i], 0, sizeof(hq[i]));
        hq[i].sq = reinterpret_cast<uint4*>(dsq + i * 4096);
        hq[i].cq = reinterpret_cast<const uint32_t*>(cq + i * xmem::QD * 16);
        hq[i].sq_db = reinterpret_cast<uint32_t*>(ddb + i * 8);
        hq[i].cq_db = reinterpret_cast<uint32_t*>(ddb + i * 8 + 4);
        sqs.push_back({reinterpret_cast<const uint32_t*>(sq + i * 4096), reinterpret_cast<CUdeviceptr>(cq + i * xmem::QD * 16),
                       reinterpret_cast<const uint32_t*>(db + i * 8)});
    }
    if (cudaMemcpy(dq, hq.data(), n * sizeof(*dq), cudaMemcpyHostToDevice))
        return r.release(), nullptr;
    ctrl = std::make_unique<soft_nvme>(std::move(fds), blk, std::move(regions), std::move(sqs), r);
    return dq;
}

// xmem::cache with L1 in VRAM and L2 in host RAM over a soft_nvme on fds (one drive each; drive d's pages start at
// block d * first of its file, blk bytes a block), like xmem::device on SSDs; pages of 1 << shift bytes.
class soft_device {
public:
    soft_device(int fd, unsigned blk, uint32_t n1, uint32_t n2, uint64_t pages, uint32_t shift)
        : soft_device(std::vector<int>{fd}, blk, n1, n2, pages, shift) {}
    soft_device(std::vector<int> fds, unsigned blk, uint32_t n1, uint32_t n2, uint64_t pages, uint32_t shift,
                uint64_t first = LBA0)
    {
        xmem::nvme_backend::state& drv = c_.dev;
        c_.shift = shift;
        const size_t page = xmem::page_bytes(c_);
        drv.nd = fds.size(), c_.n1 = n1, c_.n2 = n2, drv.lbas = page / blk, drv.nq = QUEUES;
        if (!drv.lbas || !drv.nd || drv.nd > xmem::DRIVES)
            throw std::runtime_error("soft_device: a page is smaller than a block, or not 1 to 8 drives");
        lists_.resize(xmem::prp_list_bytes(shift, drv.nd, size_t{n1} + n2) / 8);
        const size_t p1 = xmem::pieces(shift, n1), p2 = xmem::pieces(shift, n2), list_pieces = lists_.size() * 8 / xmem::MPS;
        std::vector<uint64_t> piece(drv.nd * (p1 + p2)), lists_bus(drv.nd * list_pieces);
        for (size_t d = 0; d < drv.nd; d++) {  // each drive has its own namespace, first block and addresses
            drv.nsid[d] = d + 1, drv.lba0[d] = d * first;
            for (size_t k = 0; k < p1; k++)
                piece[d * (p1 + p2) + k] = BUS1 + d * soft_nvme::STEP + k * xmem::MPS;
            for (size_t k = 0; k < p2; k++)
                piece[d * (p1 + p2) + p1 + k] = BUS2 + d * soft_nvme::STEP + k * xmem::MPS;
            for (size_t k = 0; k < list_pieces; k++)
                lists_bus[d * list_pieces + k] = BUS3 + d * soft_nvme::STEP + k * xmem::MPS;
        }
        if (cudaMalloc(&c_.l1, n1 * page) || cudaHostAlloc(&l2_, std::max(n2, 1u) * page, cudaHostAllocMapped) ||
            xmem::set_slots(drv, shift, n1, n2, piece, lists_.data(), lists_bus.data()))
            fail(("soft_device: CUDA allocation failed (" + std::to_string(n1) + " L1 and " + std::to_string(n2) + " L2 slots of " +
                  std::to_string(page) + " B): " + cudaGetErrorString(cudaGetLastError())).c_str());
        drv.q = soft_queues(drv.nd * drv.nq, std::move(fds), blk,
                           {{BUS1, n1 * page, nullptr, reinterpret_cast<CUdeviceptr>(c_.l1)},
                            {BUS2, n2 * page, l2_, 0},
                            {BUS3, lists_.size() * 8, reinterpret_cast<uint8_t*>(lists_.data()), 0}}, ctrl_);
        if (!drv.q || cudaHostGetDevicePointer(&c_.l2, l2_, 0) || xmem::alloc_state(c_, pages))
            fail("soft_device: queues or cache state failed");
    }

    soft_device(const soft_device&) = delete;
    soft_device& operator=(const soft_device&) = delete;
    ~soft_device() { release(); }

    const xmem::cache& get() const { return c_; }
    // The same cache under another policy (cache_plain).
    template <class C> C as() const { return C(c_); }
    soft_nvme& controller() { return *ctrl_; }
    static constexpr uint64_t LBA0 = 16;
    static constexpr unsigned QUEUES = 4;  // per drive

private:
    void release()  // the controller stopped first: it reads and writes L1 and L2
    {
        ctrl_.reset();
        xmem::freed(xmem::free_state(c_), "the page table");
        xmem::freed(xmem::free_slots(c_.dev), "the slot table");
        xmem::freed(cudaFree(c_.l1), "L1");
        xmem::freed(cudaFreeHost(l2_), "L2");
        c_.l1 = nullptr, l2_ = nullptr;
    }
    [[noreturn]] void fail(const char* what)  // from the constructor, where the destructor will not run
    {
        release();
        throw std::runtime_error(what);
    }

    // Made-up bus addresses of L1, L2 and the PRP lists.
    static constexpr uint64_t BUS1 = 0x7e0000000000ull, BUS2 = 0x7f0000000000ull, BUS3 = 0x7d0000000000ull;
    xmem::cache c_{};
    std::vector<uint64_t> lists_;  // PRP lists, read by the controller
    uint8_t* l2_ = nullptr;
    std::unique_ptr<soft_nvme> ctrl_;
};
