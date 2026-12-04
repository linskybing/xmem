// Path "rdma": pages of another host's memory, exported by tools/rdma_export.cpp, moved into slots by one-sided RDMA
// READ (WRITE for placement) on one reliable connection. dest=gpu: slots in that GPU's memory, registered through the
// stock peer-memory path (nvidia_peermem), so the bytes cross the NIC and the GPU's link and no DIMM of this host;
// dest=host: slots in host memory. One polling thread per path (pinned with core=) posts and completes the work
// requests and stamps done(); after a failed round the next round reconnects. Keys: see take_rdma (rdma_core.h).
// Needs libibverbs and the CUDA driver API (-libverbs -lcuda).
#pragma once

#include <cuda.h>
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <cctype>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <thread>

#include "xmem/paths/rdma_verbs.h"

namespace xmem {

class rdma_path : public path, public writable {
public:
    explicit rdma_path(config& c) : o_(take_rdma(c)), dev_(o_.dev, o_.ib_port, o_.gid), wr_(o_.depth), sge_(o_.depth), wc_(o_.depth)
    {
        try {
            if (o_.page > dev_.attr().max_msg_sz)
                throw std::invalid_argument("xmem: rdma: page exceeds the port's largest message (" +
                                            std::to_string(dev_.attr().max_msg_sz) + " bytes)");
            const size_t bytes = size_t(o_.slots) * o_.page;
            o_.dest == dest::gpu ? gpu_slots(bytes) : host_slots(bytes);
            mr_ = dev_.reg(slots_, bytes, IBV_ACCESS_LOCAL_WRITE);
            connect();
            if (remote_.len / o_.page == 0)
                throw std::runtime_error("xmem: rdma: the exported region is smaller than one page");
            caps_ = {o_.page, remote_.len / o_.page, o_.slots, o_.batch, o_.dest,
                     rdma_uses(rdma_pci(o_.dev), o_.dest, gpu_pci_, numa_node())};
            seen_.assign(o_.slots, 0);
            worker_ = std::thread([this] { work(); });
        } catch (...) {
            release();
            throw;
        }
    }
    ~rdma_path() override
    {
        wait();
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
        release();
    }
    rdma_path(const rdma_path&) = delete;
    rdma_path& operator=(const rdma_path&) = delete;

    const caps& capabilities() const override { return caps_; }
    uint8_t* slots() const override { return slots_; }
    void read(const move* m, size_t n) override { start(m, n, false); }
    void write(const move* m, size_t n) override { start(m, n, true); }
    double done() const override { return done_; }

    uint64_t wait() override
    {
        if (!open_)
            return 0;
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return !have_; });
        open_ = false;
        return failed_;
    }

private:
    void start(const move* m, size_t n, bool write)
    {
        if (open_)
            throw std::logic_error("xmem: rdma: a round is in flight; wait() first");
        check_round(caps_, m, n, write, seen_);
        moves_.assign(m, m + n);
        {
            std::lock_guard<std::mutex> l(mu_);
            write_ = write, have_ = true;
        }
        open_ = true;
        cv_.notify_all();
    }

    // The polling thread: one round at a time, handed over under mu_.
    void work()
    {
        if (ctx_)
            cuCtxSetCurrent(ctx_);  // this thread's own context, for the flush
#ifdef __linux__
        if (o_.core >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(o_.core, &set);
            pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        }
#endif
        std::unique_lock<std::mutex> l(mu_);
        for (;;) {
            cv_.wait(l, [&] { return have_ || stop_; });
            if (!have_)
                return;
            l.unlock();
            const uint64_t failed = run();
            l.lock();
            failed_ = failed, have_ = false;
            cv_.notify_all();
        }
    }

    uint64_t run()
    {
        const size_t n = moves_.size();
        uint64_t failed = n;
        try {
            if (broken_ && n)
                connect();
            failed = rdma_round(n, o_.depth, [&](size_t first, size_t k) { return post(first, k); },
                                [&](uint64_t* bad) { return poll(bad); });
            if (n)  // an empty round touched no queue pair: a broken one stays marked
                broken_ = failed > 0;
            if (!failed && flush_ && n && !write_)  // READ data in GPU memory visible to later work (no native ordering)
                failed = cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                    CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER) ? n : 0;
        } catch (const std::exception&) {
            broken_ = true;
        }
        done_ = steady_seconds();
        return failed;
    }

    size_t post(size_t first, size_t k)
    {
        for (size_t j = 0; j < k; j++) {
            const move& m = moves_[first + j];
            sge_[j] = {uint64_t(uintptr_t(slots_)) + uint64_t(m.slot) * o_.page, uint32_t(o_.page), mr_->lkey};
            wr_[j] = {};
            wr_[j].wr_id = first + j, wr_[j].sg_list = &sge_[j], wr_[j].num_sge = 1;
            wr_[j].opcode = write_ ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ, wr_[j].send_flags = IBV_SEND_SIGNALED;
            wr_[j].wr.rdma.remote_addr = remote_.addr + m.page * o_.page, wr_[j].wr.rdma.rkey = remote_.rkey;
            wr_[j].next = j + 1 < k ? &wr_[j + 1] : nullptr;
        }
        ibv_send_wr* bad = nullptr;
        if (!ibv_post_send(qp_->qp(), wr_.data(), &bad))
            return k;
        return bad ? size_t(bad - wr_.data()) : 0;  // the requests before bad were posted
    }

    size_t poll(uint64_t* bad)
    {
        const int got = ibv_poll_cq(qp_->cq(), int(wc_.size()), wc_.data());
        if (got < 0)
            throw std::runtime_error("xmem: rdma: poll the completion queue");
        for (int i = 0; i < got; i++)
            *bad += wc_[i].status != IBV_WC_SUCCESS;
        return size_t(got);
    }

    // A new queue pair and TCP connection to the exporter (also after a failed round: the old pair is in error).
    void connect()
    {
        qp_.reset();
        if (fd_ >= 0)
            ::close(fd_), fd_ = -1;
        fd_ = tcp_socket(o_.peer, false);
        qp_ = std::make_unique<rdma_qp>(dev_, o_.depth);
        remote_ = rdma_exchange(fd_, qp_->local());  // the exporter's region comes with its endpoint
        qp_->connect(remote_, false);
    }

    void gpu_slots(size_t bytes)
    {
        CUdevice dev;
        int ordering = 0, flush = 0, rdma = 0;
        char bus[32];
        if (cuInit(0) || cuDeviceGetByPCIBusId(&dev, o_.gpu.c_str()) || cuDevicePrimaryCtxRetain(&ctx_, dev))
            throw std::runtime_error("xmem: rdma: no CUDA device at " + o_.gpu);
        dev_id_ = dev;
        if (cuDeviceGetPCIBusId(bus, sizeof bus, dev) ||
            cuDeviceGetAttribute(&rdma, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, dev) ||
            cuDeviceGetAttribute(&ordering, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, dev) ||
            cuDeviceGetAttribute(&flush, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, dev))
            throw std::runtime_error("xmem: rdma: cannot read " + o_.gpu + "'s PCI address and GPUDirect RDMA attributes");
        for (char* p = bus; *p; p++)
            *p = char(std::tolower(*p));
        gpu_pci_ = bus;
        flush_ = ordering < CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER;
        if (!rdma || (flush_ && !(flush & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST)))
            throw std::runtime_error("xmem: rdma: " + o_.gpu + " offers no GPUDirect RDMA, or no way to order peer writes (rdma " +
                                     std::to_string(rdma) + ", ordering " + std::to_string(ordering) + ", flush options " +
                                     std::to_string(flush) + ")");
        CUcontext prev;
        CUdeviceptr p = 0;
        const unsigned sync = 1;  // GPUDirect RDMA: memory operations on the buffer are synchronous
        cuCtxPushCurrent(ctx_);
        const bool ok = !cuMemAlloc(&p, bytes) && !cuPointerSetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, p);
        cuCtxPopCurrent(&prev);
        slots_ = (uint8_t*) p;
        if (!ok)
            throw std::runtime_error("xmem: rdma: allocate " + std::to_string(bytes) + " bytes on " + o_.gpu);
    }

    void host_slots(size_t bytes)
    {
        slots_ = (uint8_t*) aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
        if (!slots_)
            throw std::runtime_error("xmem: rdma: allocate host slots");
        std::memset(slots_, 0, bytes);  // first touch: the operator binds the NUMA node (numactl)
    }

    // shortcut: the NIC's node stands for the host slots' node (bind memory there via numactl); topology.h refines it
    int numa_node() const
    {
        std::ifstream f("/sys/class/infiniband/" + o_.dev + "/device/numa_node");
        int node = -1;
        f >> node;
        return std::max(node, 0);
    }

    void release()
    {
        qp_.reset();
        if (fd_ >= 0)
            ::close(fd_), fd_ = -1;
        if (mr_)
            ibv_dereg_mr(mr_), mr_ = nullptr;
        if (ctx_) {
            CUcontext prev;
            cuCtxPushCurrent(ctx_);
            cuMemFree(CUdeviceptr(slots_));
            cuCtxPopCurrent(&prev);
            cuDevicePrimaryCtxRelease(dev_id_);
            ctx_ = nullptr;
        } else
            free(slots_);
        slots_ = nullptr;
    }

    rdma_options o_;
    rdma_device dev_;
    std::unique_ptr<rdma_qp> qp_;
    rdma_endpoint remote_;
    int fd_ = -1;  // TCP to the exporter: its close drops the exporter's queue pair
    ibv_mr* mr_ = nullptr;
    uint8_t* slots_ = nullptr;
    CUcontext ctx_ = nullptr;
    CUdevice dev_id_ = 0;
    std::string gpu_pci_;
    bool flush_ = false, broken_ = false, open_ = false;
    caps caps_;
    std::vector<move> moves_;
    std::vector<uint8_t> seen_;
    std::vector<ibv_send_wr> wr_;
    std::vector<ibv_sge> sge_;
    std::vector<ibv_wc> wc_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool have_ = false, stop_ = false, write_ = false;
    uint64_t failed_ = 0;
    std::atomic<double> done_{0};
    std::thread worker_;
};

XMEM_PATH("rdma", rdma_path);

}  // namespace xmem
