// A CPU thread that plays the NVMe controller behind xmem::nvme_queue on machines without an
// NVMe SSD: it fetches SQ entries from host RAM when the GPU rings a doorbell page in host RAM,
// serves READ/WRITE (PRP1, PRP2 or one unchained PRP list) from a file or block device and FLUSH with fdatasync
// (several files play several drives: the queues are divided evenly among them, in order; drive d answers only to
// namespace d + 1 and addresses every region at its bus + d * STEP, so a command built with another drive's values fails),
// writes data and completions with cuMemcpy and completes each batch in shuffled order. Timings are the CPU's, not an SSD's.
// Tests can make it fail reads or writes (DATA_ERROR), complete reads without their data, stop answering, run writes late (fetched, held past the GPU's
// timeout, then run with the source as it is then: a controller slow but alive) or send a completion with a bad CID.
// It is strict about the queue protocol and counts every break it sees (kind below), the first few verbatim: raw doorbell
// values out of range, an SQ tail that moves back, an entry fetched before it was (fully) written (each fetched entry is
// overwritten with ones) or out of xmem's order (id = ring position % IDS, so an overrun shows), a bad opcode, an id
// sent again while out, a CQ head that moves back or past the posted tail; it waits while the CQ is full. It sees the
// doorbells by polling, not every store: watch() adds a host thread that polls them all and checks each change it sees.
// Programs must load kernels eagerly (CUDA_MODULE_LOADING=EAGER, checked when the queues are made): lazily loading a
// kernel launched while another runs stalls the CUDA calls this thread needs to finish the running one.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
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
    struct queue {
        uint32_t* sq = nullptr;
        CUdeviceptr cq = 0;
        const volatile uint32_t *sq_db = nullptr, *cq_db = nullptr;
        unsigned head = 0;    // ring index
        uint64_t cq_tail = 0;  // completions posted
    };

    soft_nvme(std::vector<int> fds, unsigned blk, std::vector<soft_region> regions, std::vector<queue> queues, const soft_rings& rings)
        : fds_(std::move(fds)), blk_(blk), regions_(std::move(regions)), queues_(std::move(queues)), rings_(rings),
          fetched_(new std::atomic<uint64_t>[queues_.size()]()), posted_(new std::atomic<uint64_t>[queues_.size()]()),
          seen_(queues_.size()), busy_(queues_.size(), std::vector<bool>(xmem::IDS)), owed_(queues_.size())
    {
        cuCtxGetCurrent(&ctx_);
        cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING);
        thread_ = std::thread([this] { run(); });
    }
    ~soft_nvme()
    {
        stop_ = true;
        thread_.join();
        if (watcher_.joinable())
            watcher_.join();
        if (watching_ || violations())
            report(stderr);
        cuStreamDestroy(stream_);
        rings_.release();
    }

    std::atomic<bool> fail_reads{false}, fail_writes{false}, stalled{false};  // faults for tests
    std::atomic<bool> drop_reads{false};  // READs complete without their data: the buffers keep what they held
    std::atomic<unsigned> late{0};       // writes still to hold for late_ns before running them
    std::atomic<uint64_t> late_ns{0};
    std::atomic<int> wrong_cid{-1};      // the next completion names this CID instead of its own
    std::atomic<unsigned> flushes[xmem::DRIVES]{};  // FLUSH commands each drive got
    std::atomic<uint64_t> read_bytes{0}, write_bytes{0};  // data moved by READs and WRITEs that succeeded
    static constexpr uint64_t STEP = 1ull << 36;    // between the drives' bus addresses of one region

    // Protocol breaks by kind (see the top of this file).
    enum kind : unsigned { SQ_RANGE, SQ_BACK, ENTRY_UNWRITTEN, ENTRY_ORDER, ENTRY_OPCODE, ID_BUSY, CQ_RANGE, CQ_BAD, CQ_FULL, KINDS };
    std::atomic<uint64_t> broken[KINDS]{};
    std::atomic<uint64_t> sq_seen{0}, cq_seen{0}, cq_waits{0};  // doorbell changes the watcher saw; posts that waited for room
    std::atomic<bool> defer{false};  // post a random part of each queue's finished commands per pass, the rest later

    // Starts the doorbell watcher; once, before the GPU uses the queues.
    void watch()
    {
        watching_ = true;
        watcher_ = std::thread([this] { watch_doorbells(); });
    }
    uint64_t violations() const
    {
        uint64_t n = 0;
        for (const auto& k : broken)
            n += k;
        return n;
    }
    void report(FILE* f) const
    {
        static constexpr const char* NAME[KINDS] = {"sq_tail_range", "sq_tail_back", "entry_unwritten", "entry_order",
                                                    "entry_opcode", "id_busy", "cq_head_range", "cq_head_bad", "cq_full"};
        uint64_t fetched = 0;
        for (size_t q = 0; q < queues_.size(); q++)
            fetched += fetched_[q];
        fprintf(f, "soft controller: %llu breaks", (unsigned long long) violations());
        for (unsigned k = 0; k < KINDS; k++)
            if (broken[k])
                fprintf(f, ", %s %llu", NAME[k], (unsigned long long) broken[k]);
        fprintf(f, "; %zu queues, %llu entries fetched, doorbell changes seen by the watcher: SQ %llu, CQ %llu; CQ-full waits %llu\n",
                queues_.size(), (unsigned long long) fetched, (unsigned long long) sq_seen, (unsigned long long) cq_seen,
                (unsigned long long) cq_waits);
        std::lock_guard<std::mutex> g(log_mu_);
        for (const std::string& line : log_)
            fprintf(f, "  %s\n", line.c_str());
    }

private:
    // An observer's last raw doorbell values and the absolute positions they stand for.
    struct view { uint32_t sq = 0, cq = 0; uint64_t tail = 0, acked = 0; };
    static constexpr size_t LOG_LINES = 16;

    __attribute__((format(printf, 4, 5))) void broke(kind k, unsigned qid, const char* fmt, ...)
    {
        broken[k]++;
        std::lock_guard<std::mutex> g(log_mu_);
        if (log_.size() >= LOG_LINES)
            return;
        char line[256];
        const int at = snprintf(line, sizeof line, "%.6f s queue %u: ",
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count(), qid);
        va_list a;
        va_start(a, fmt);
        vsnprintf(line + at, sizeof line - at, fmt, a);
        va_end(a);
        log_.emplace_back(line);
    }

    // Raw SQ tail v of queue qid, read while fetched_ held h: a host that keeps the protocol has its absolute tail in
    // [h, h + QD - 1], so a tail behind the last one w saw is a stale value (or an overrun past the head).
    void check_sq(unsigned qid, uint32_t v, uint64_t h, view& w, const char* who)
    {
        if (v == w.sq)
            return;
        w.sq = v;
        if (v >= xmem::QD)
            return broke(SQ_RANGE, qid, "%s: SQ tail %u >= %u", who, v, xmem::QD);
        const uint64_t t = h + (v - h) % xmem::QD;
        if (t < w.tail)
            broke(SQ_BACK, qid, "%s: SQ tail %u after %llu (head %llu)", who, v, (unsigned long long) (w.tail % xmem::QD),
                  (unsigned long long) (h % xmem::QD));
        w.tail = t;
    }

    // Raw CQ head c of queue qid: it may only move forward, and not past what was posted (read after c).
    void check_cq(unsigned qid, uint32_t c, view& w, const char* who)
    {
        if (c == w.cq)
            return;
        w.cq = c;
        std::atomic_thread_fence(std::memory_order_acquire);  // posted is read after c
        const uint64_t posted = posted_[qid].load(std::memory_order_relaxed);
        if (c >= xmem::QD)
            return broke(CQ_RANGE, qid, "%s: CQ head %u >= %u", who, c, xmem::QD);
        const uint64_t d = (c - w.acked) % xmem::QD;
        if (d > posted - w.acked)
            return broke(CQ_BAD, qid, "%s: CQ head %u after %llu, posted tail %llu", who, c,
                         (unsigned long long) (w.acked % xmem::QD), (unsigned long long) (posted % xmem::QD));
        w.acked += d;
    }

    // Entry e (a copy) taken at queue qid's next position.
    void check_entry(unsigned qid, const uint32_t* e)
    {
        const uint64_t pos = fetched_[qid].load(std::memory_order_relaxed);
        const unsigned id = e[0] >> 16, op = e[0] & 0xff;
        bool unwritten = false;  // a 16-byte piece still all ones
        for (unsigned k = 0; k < 16; k += 4)
            unwritten |= (e[k] & e[k + 1] & e[k + 2] & e[k + 3]) == ~0u;
        if (unwritten)
            broke(ENTRY_UNWRITTEN, qid, "position %llu: entry %08x %08x %08x %08x ... %08x not (fully) written",
                  (unsigned long long) pos, e[0], e[1], e[6], e[10], e[12]);
        else {
            if (id != pos % xmem::IDS)
                broke(ENTRY_ORDER, qid, "position %llu holds id %u, not %llu", (unsigned long long) pos, id,
                      (unsigned long long) (pos % xmem::IDS));
            if (op != xmem::NVME_FLUSH && op != xmem::NVME_WRITE && op != xmem::NVME_READ)
                broke(ENTRY_OPCODE, qid, "position %llu: opcode 0x%x", (unsigned long long) pos, op);
            if (id < xmem::IDS && busy_[qid][id])
                broke(ID_BUSY, qid, "position %llu: id %u sent again while out", (unsigned long long) pos, id);
        }
        if (id < xmem::IDS)
            busy_[qid][id] = true;
        fetched_[qid].store(pos + 1, std::memory_order_release);
    }

    // Polls every doorbell; the fetch count around an SQ tail read is equal on both sides, so no fetch fell in between.
    void watch_doorbells()
    {
        std::vector<view> w(queues_.size());
        while (!stop_)
            for (unsigned qid = 0; qid < queues_.size(); qid++) {
                const queue& q = queues_[qid];
                uint64_t h;
                uint32_t v;
                do {
                    h = fetched_[qid].load(std::memory_order_acquire);
                    v = *q.sq_db;
                } while (h != fetched_[qid].load(std::memory_order_acquire));
                sq_seen += v != w[qid].sq;
                check_sq(qid, v, h, w[qid], "watcher");
                const uint32_t c = *q.cq_db;
                cq_seen += c != w[qid].cq;
                check_cq(qid, c, w[qid], "watcher");
            }
    }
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
        if (op == xmem::NVME_READ && !drop_reads && !move(prp_, len, first, true))
            return DATA_ERROR;
        (op == xmem::NVME_READ ? read_bytes : write_bytes) += len;
        return OK;
    }

    // Posts one completion on queue qid, once the CQ has room (a host that never makes room is a break, after CQ_WAIT).
    void complete(unsigned qid, unsigned id, unsigned status)
    {
        constexpr auto CQ_WAIT = std::chrono::seconds(1);
        queue& q = queues_[qid];
        view& w = seen_[qid];
        check_cq(qid, *q.cq_db, w, "controller");
        if (q.cq_tail - w.acked >= xmem::QD - 1) {
            cq_waits++;
            const auto t = std::chrono::steady_clock::now();
            while (q.cq_tail - w.acked >= xmem::QD - 1 && !stop_ && std::chrono::steady_clock::now() - t < CQ_WAIT)
                check_cq(qid, *q.cq_db, w, "controller");
            if (q.cq_tail - w.acked >= xmem::QD - 1)
                broke(CQ_FULL, qid, "CQ full (head %llu, tail %llu) for %lld ms", (unsigned long long) (w.acked % xmem::QD),
                      (unsigned long long) (q.cq_tail % xmem::QD), (long long) std::chrono::duration_cast<std::chrono::milliseconds>(CQ_WAIT).count());
        }
        if (id < xmem::IDS)
            busy_[qid][id] = false;
        if (const int wrong = wrong_cid.exchange(-1); wrong >= 0)
            id = wrong;
        const unsigned phase = (q.cq_tail / xmem::QD & 1) ^ 1;
        const uint32_t c[4] = {0, 0, q.head | (qid + 1) << 16, id | phase << 16 | status << 17};
        posted_[qid].store(q.cq_tail + 1, std::memory_order_release);  // first: a copy from pageable memory may land before it returns
        cuMemcpyHtoDAsync(q.cq + static_cast<CUdeviceptr>(q.cq_tail++ % xmem::QD) * 16, c, sizeof(c), stream_);
    }

    void run()
    {
        cuCtxSetCurrent(ctx_);
        std::mt19937 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): fixed seed, reproducible completion order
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
                std::vector<std::pair<unsigned, unsigned>>& owed = owed_[qid];  // id, status
                const uint32_t v = *q.sq_db;
                check_sq(qid, v, fetched_[qid], seen_[qid], "controller");
                const unsigned tail = v % xmem::QD;
                std::atomic_thread_fence(std::memory_order_acquire);  // entries are read after the doorbell
                for (; q.head != tail; q.head = (q.head + 1) % xmem::QD) {
                    uint32_t* ring = q.sq + static_cast<size_t>(q.head) * 16;
                    uint32_t e[16];
                    memcpy(e, ring, sizeof e);
                    memset(ring, 0xff, sizeof e);  // fetched: taken again before the host rewrites it, it shows
                    check_entry(qid, e);
                    if ((e[0] & 0xff) == xmem::NVME_WRITE && late) {
                        late--;
                        holding.push_back({(unsigned) qid, {}, std::chrono::steady_clock::now() + std::chrono::nanoseconds(late_ns)});
                        memcpy(holding.back().e, e, sizeof e);
                    } else
                        owed.emplace_back(e[0] >> 16, exec(qid, e));
                }
                std::shuffle(owed.begin(), owed.end(), rng);
                const size_t n = defer ? rng() % (owed.size() + 1) : owed.size();
                for (size_t k = 0; k < n; k++)
                    complete(qid, owed[k].first, owed[k].second);
                owed.erase(owed.begin(), owed.begin() + n);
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
    std::unique_ptr<std::atomic<uint64_t>[]> fetched_, posted_;  // per queue, absolute: entries taken, completions posted
    std::vector<view> seen_;                                     // per queue: the controller's own view
    std::vector<std::vector<bool>> busy_;                        // per queue and id: taken, completion not posted
    std::vector<std::vector<std::pair<unsigned, unsigned>>> owed_;  // per queue: run, completion not posted yet
    const std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
    mutable std::mutex log_mu_;
    std::vector<std::string> log_;  // the first LOG_LINES breaks
    bool watching_ = false;
    std::thread watcher_;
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
    memset(sq, 0xff, n * 4096);  // as fetched entries: one published before it was written shows
    std::vector<xmem::nvme_queue> hq(n);
    std::vector<soft_nvme::queue> sqs;
    for (size_t i = 0; i < n; i++) {
        memset(&hq[i], 0, sizeof(hq[i]));
        hq[i].sq = reinterpret_cast<uint4*>(dsq + i * 4096);
        hq[i].cq = reinterpret_cast<const uint32_t*>(cq + i * xmem::QD * 16);
        hq[i].sq_db = reinterpret_cast<uint32_t*>(ddb + i * 8);
        hq[i].cq_db = reinterpret_cast<uint32_t*>(ddb + i * 8 + 4);
        sqs.push_back({reinterpret_cast<uint32_t*>(sq + i * 4096), reinterpret_cast<CUdeviceptr>(cq + i * xmem::QD * 16),
                       reinterpret_cast<const uint32_t*>(db + i * 8), reinterpret_cast<const uint32_t*>(db + i * 8 + 4)});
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
                uint64_t first = LBA0, unsigned nq = QUEUES)
    {
        xmem::nvme_backend::state& drv = c_.dev;
        c_.shift = shift;
        const size_t page = xmem::page_bytes(c_);
        drv.nd = fds.size(), c_.n1 = n1, c_.n2 = n2, drv.lbas = page / blk, drv.nq = nq;
        if (!drv.lbas || !drv.nd || drv.nd > xmem::DRIVES)
            throw std::runtime_error("soft_device: a page is smaller than a block, or not 1 to 8 drives");
        lists_.resize(xmem::prp_list_bytes(shift, drv.nd, size_t{n1} + n2) / 8);
        const size_t p1 = xmem::pieces(shift, n1), p2 = xmem::pieces(shift, n2), list_pieces = lists_.size() * 8 / xmem::MPS;
        std::vector<uint64_t> piece(drv.nd * (p1 + p2)), lists_bus(drv.nd * list_pieces);
        for (size_t d = 0; d < drv.nd; d++) {  // each drive has its own namespace, first block and addresses
            drv.nsid[d] = d + 1, drv.lba0[d] = d * first, drv.pages[d] = pages ? (pages + drv.nd - 1 - d) / drv.nd : 0;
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
    static constexpr unsigned QUEUES = 4;  // per drive, unless given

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
