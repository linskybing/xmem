// Arm ii-a, Linux best practice: io_uring O_DIRECT reads of the drives into pinned host RAM, then the staged copy to VRAM
// (host_staging.h). Knobs, so the arm can be tuned to its best: rings (one thread each, a contiguous share of the batch's
// slots), entries per ring, completions by interrupt or polled (IOPOLL: the drive's poll queues), SQPOLL (a kernel thread
// takes the submissions), registered buffer or plain reads (registration falls back to plain reads over RLIMIT_MEMLOCK).
// Several drives: the replicated layout (pages.h drive_of), every drive's file registered in every ring. Reads only: each
// drive opened O_RDONLY (O_EXCL: refused while mounted; a regular file is opened without it, O_EXCL without O_CREAT being
// defined for block devices only). direct = false (VSEARCH_DIRECT=0): buffered reads through the Linux page cache instead,
// readahead off (a block device's default readahead would read 128 KiB per 4 KiB miss) and the files' cached pages
// dropped at open, so every run starts cold.
#pragma once
#include <fcntl.h>
#include <liburing.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cuda_raii.h"
#include "host_staging.h"
#include "reader.h"

namespace vsearch {

class uring_reader : public reader {
public:
    struct knobs { unsigned depth = 256, rings = 1; bool iopoll = false, sqpoll = false, fixed = true, direct = true; };
    struct read_bytes { uint64_t drive, host; };
    // devs: the drives (or one regular file); firsts: the range's first byte on each, the same order
    uring_reader(const std::vector<std::string>& devs, const std::vector<uint64_t>& firsts, size_t pages, const knobs& k, uint32_t chunk,
                 place how, const layout& l)
        : st_(pages, chunk, how, l), first_(firsts), depth_(k.depth)
    {
        if (first_.size() != devs.size()) throw std::invalid_argument("uring: one first byte per drive");
        std::vector<int> fds;  // registered in every ring; fd_ closes them
        fd_.reserve(devs.size());
        fds.reserve(devs.size());
        for (const std::string& d : devs) {
            const int f = open(d.c_str(), O_RDONLY | (k.direct ? O_DIRECT : 0) | (is_block(d) ? O_EXCL : 0));
            if (f < 0) throw std::runtime_error("open " + d + " (O_EXCL): " + strerror(errno));
            fd_.emplace_back(f), fds.push_back(f);
            if (!k.direct && (posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED) || posix_fadvise(f, 0, 0, POSIX_FADV_RANDOM)))
                throw std::runtime_error("posix_fadvise " + d);
        }
        const iovec iov{st_.host(), pages * PAGE};
        for (unsigned r = 0; r < k.rings; r++) {
            rings_.push_back(std::make_unique<ring>(fds, iov, k));
            if (rings_.back()->fixed != rings_[0]->fixed)
                throw std::runtime_error("io_uring buffer registration: mixed effective fixed-buffer modes");
        }
        if (k.rings > 1) {
            CUcontext context = nullptr;
            xmem::arbiter::check_cu(cuCtxGetCurrent(&context), "uring ring worker context");
            if (!context) throw std::runtime_error("uring ring workers require a CUDA context");
            pool_ = std::make_unique<worker_pool>(k.rings, context);
        }
    }
    ~uring_reader() { pool_.reset(); }
    place where() const override { return st_.where(); }
    const char* base() const override { return st_.vram(); }
    char* destination() const { return st_.destination(); }
    void read(const plan& p, const uint64_t*) override
    {
        const auto bytes = read_into(p, destination());
        drive_bytes = bytes.drive;
        host_bytes = bytes.host;
    }

    // Sole read owner. The plan and destination remain live through the CQEs and the H2D barrier.
    read_bytes read_into(const plan& p, char* destination)
    {
        if (rings_.empty()) throw std::logic_error("uring: reader is no longer usable");
        const size_t n = p.page.size(), t = rings_.size();
        try {
            st_.begin(p, destination);
            if (t == 1) {
                slice(*rings_[0], p, 0, n);
            } else {
                pool_->run([&](size_t r) { slice(*rings_[r], p, share(n, r, t), share(n, r + 1, t)); });
            }
            return {n * PAGE, st_.finish()};
        } catch (...) {
            st_.drain_on_error();
            for (const auto& g : rings_) {
                if (g->undrained) {
                    st_.retain_landing_until_exit();
                    break;
                }
            }
            rings_.clear();
            throw;
        }
    }

private:
    struct ring {  // one io_uring with every drive's file and the slots' host buffer registered
        io_uring r{};
        bool fixed;
        bool undrained = false;
        ring(const std::vector<int>& fds, const iovec& iov, const knobs& k) : fixed(k.fixed)
        {
            io_uring_params p{};
            p.flags = (k.sqpoll ? IORING_SETUP_SQPOLL : 0) | (k.iopoll ? IORING_SETUP_IOPOLL : 0);
            const std::string requested = k.fixed ? "on" : "off";
            if (int e = io_uring_queue_init_params(k.depth, &r, &p))
                throw std::runtime_error("io_uring setup fixed_requested=" + requested + " fixed_effective=unavailable: " + strerror(-e));
            int e = io_uring_register_files(&r, fds.data(), unsigned(fds.size()));
            if (e) {
                io_uring_queue_exit(&r);
                throw std::runtime_error("io_uring file registration fixed_requested=" + requested + " fixed_effective=off: " + strerror(-e));
            }
            if (fixed && (e = io_uring_register_buffers(&r, &iov, 1))) {
                if (e == -ENOMEM) {
                    fixed = false;
                    fprintf(stderr, "vsearch: io_uring buffer registration requested_bytes=%zu fixed_effective=off: %s; using plain reads\n",
                            iov.iov_len, strerror(-e));
                } else {
                    io_uring_queue_exit(&r);
                    throw std::runtime_error("io_uring buffer registration requested_bytes=" + std::to_string(iov.iov_len) +
                                             " fixed_effective=off: " + strerror(-e));
                }
            }
        }
        ~ring() { io_uring_queue_exit(&r); }
        ring(const ring&) = delete;
        ring& operator=(const ring&) = delete;
    };
    // Slots [lo, hi) of the plan through ring g, at most depth reads in flight.
    void slice(ring& g, const plan& p, size_t lo, size_t hi)
    {
        unsigned out = 0;
        std::exception_ptr failure;
        const auto remember = [&failure](auto report) {
            if (!failure) {
                try { report(); } catch (...) { failure = std::current_exception(); }
            }
        };
        for (size_t next = lo; (!failure && next < hi) || out;) {
            for (; !failure && next < hi && out < depth_; next++, out++) {
                io_uring_sqe* e = io_uring_get_sqe(&g.r);
                if (!e) {
                    remember([] { throw std::runtime_error("io_uring: submission queue unexpectedly full"); });
                    break;
                }
                const unsigned d = drive_of(p.page[next], fd_.size());
                if (g.fixed) io_uring_prep_read_fixed(e, int(d), st_.host() + next * PAGE, PAGE, first_[d] + p.page[next] * PAGE, 0);
                else io_uring_prep_read(e, int(d), st_.host() + next * PAGE, PAGE, first_[d] + p.page[next] * PAGE);
                e->flags |= IOSQE_FIXED_FILE;
                io_uring_sqe_set_data64(e, next);
            }
            if (!out) break;
            int submitted;
            do { submitted = io_uring_submit_and_wait(&g.r, 1); } while (submitted == -EINTR);
            if (submitted < 0) {
                g.undrained = true;
                remember([&] { throw std::runtime_error(std::string("io_uring submit or wait: ") + strerror(-submitted)); });
                break;
            }
            io_uring_cqe* c[64];
            for (unsigned got; (got = io_uring_peek_batch_cqe(&g.r, c, 64)) > 0;) {
                if (got > out) {
                    g.undrained = true;
                    remember([] { throw std::logic_error("io_uring: too many completions"); });
                    std::rethrow_exception(failure);
                }
                for (unsigned i = 0; i < got; i++) {
                    const auto slot = io_uring_cqe_get_data64(c[i]);
                    if (c[i]->res != int(PAGE) || slot < lo || slot >= next) {
                        remember([&] {
                            throw std::runtime_error("io_uring: page read completion slot=" + std::to_string(slot) +
                                                     " result=" + std::to_string(c[i]->res) + " expected_bytes=" + std::to_string(PAGE));
                        });
                    } else if (!failure) {
                        remember([&] { st_.landed(slot); });
                    }
                }
                io_uring_cq_advance(&g.r, got);
                out -= got;
            }
        }
        if (failure) std::rethrow_exception(failure);
    }
    class worker_pool {
    public:
        explicit worker_pool(size_t n, CUcontext context) : err_(n)
        {
            th_.reserve(n);
            try {
                for (size_t r = 0; r < n; r++) th_.emplace_back([this, r, context] {
                    uint64_t seen = 0;
                    for (;;) {
                        const std::function<void(size_t)>* fn;
                        {
                            std::unique_lock<std::mutex> lk(mu_);
                            cv_work_.wait(lk, [&] { return stop_ || gen_ != seen; });
                            if (stop_) return;
                            seen = gen_;
                            fn = fn_;
                        }
                        std::exception_ptr ex;
                        try {
                            xmem::arbiter::check_cu(cuCtxSetCurrent(context), "bind CUDA context on uring ring worker");
                            (*fn)(r);
                        } catch (...) { ex = std::current_exception(); }
                        {
                            std::lock_guard<std::mutex> lk(mu_);
                            if (ex) err_[r] = ex;
                            if (--pending_ == 0) cv_done_.notify_one();
                        }
                    }
                });
            } catch (...) {
                stop();
                throw;
            }
        }
        ~worker_pool() { stop(); }
        void run(const std::function<void(size_t)>& fn)
        {
            {
                std::lock_guard<std::mutex> lk(mu_);
                err_.assign(err_.size(), nullptr);
                fn_ = &fn;
                pending_ = th_.size();
                gen_++;
                cv_work_.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_done_.wait(lk, [&] { return pending_ == 0; });
            }
            for (const std::exception_ptr& e : err_) if (e) std::rethrow_exception(e);
        }

    private:
        void stop()
        {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                cv_work_.notify_all();
            }
            for (std::thread& t : th_) if (t.joinable()) t.join();
        }

        std::mutex mu_;
        std::condition_variable cv_work_, cv_done_;
        const std::function<void(size_t)>* fn_ = nullptr;  // run() waits for every consumer
        std::vector<std::exception_ptr> err_;
        std::vector<std::thread> th_;
        uint64_t gen_ = 0;
        size_t pending_ = 0;
        bool stop_ = false;
    };

    static bool is_block(const std::string& dev) { struct stat sb; return !stat(dev.c_str(), &sb) && S_ISBLK(sb.st_mode); }
    host_staging st_;
    std::vector<xmem::arbiter::FdGuard> fd_;
    std::vector<std::unique_ptr<ring>> rings_;  // after st_: unregistered before the buffer goes
    std::unique_ptr<worker_pool> pool_;         // destroyed before rings_ in ~uring_reader()
    std::vector<uint64_t> first_;  // per drive
    unsigned depth_;
};

}  // namespace vsearch
