// Arm ii-a, Linux best practice: io_uring O_DIRECT reads of the partition into pinned host RAM, registered file and
// buffer (plain reads when the buffer exceeds RLIMIT_MEMLOCK), completions by interrupt (no poll queues needed),
// sqpoll: a kernel thread takes the submissions; then the staged copy to VRAM (host_staging.h). Reads only: the partition is opened O_RDONLY (O_EXCL: refused while mounted;
// a regular file is opened without it, O_EXCL without O_CREAT being defined for block devices only).
#pragma once
#include <fcntl.h>
#include <liburing.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>

#include "cuda_raii.h"
#include "host_staging.h"
#include "reader.h"

namespace vsearch {

class uring_reader : public reader {
public:
    // dev: the partition; first: the range's first byte; depth: reads in flight
    uring_reader(const std::string& dev, uint64_t first, size_t pages, unsigned depth, bool sqpoll, uint32_t chunk, place how, const layout& l)
        : st_(pages, chunk, how, l), fd_(open(dev.c_str(), O_RDONLY | O_DIRECT | (is_block(dev) ? O_EXCL : 0))), first_(first), depth_(depth)
    {
        if (fd_.fd < 0) throw std::runtime_error("open " + dev + " (O_EXCL): " + strerror(errno));
        io_uring_params p{};
        p.flags = sqpoll ? IORING_SETUP_SQPOLL : 0;
        if (int e = io_uring_queue_init_params(depth, &ring_, &p)) throw std::runtime_error(std::string("io_uring setup: ") + strerror(-e));
        up_ = true;
        const iovec iov{st_.host(), pages * PAGE};
        if (int e = io_uring_register_files(&ring_, &fd_.fd, 1)) throw std::runtime_error(std::string("io_uring files: ") + strerror(-e));
        if (int e = io_uring_register_buffers(&ring_, &iov, 1); e == -ENOMEM) {  // over RLIMIT_MEMLOCK without CAP_IPC_LOCK
            fixed_ = false;
            fprintf(stderr, "vsearch: uring: buffer not registered (RLIMIT_MEMLOCK); plain reads, pages pinned per read\n");
        } else if (e) {
            throw std::runtime_error(std::string("io_uring buffers: ") + strerror(-e));
        }
    }
    ~uring_reader() override { if (up_) io_uring_queue_exit(&ring_); }
    uring_reader(const uring_reader&) = delete;
    uring_reader& operator=(const uring_reader&) = delete;

    place where() const override { return st_.where(); }
    const char* base() const override { return st_.vram(); }
    void read(const plan& p, const uint64_t*) override
    {
        st_.begin(p);
        const size_t n = p.page.size();
        unsigned out = 0;
        for (size_t next = 0, done = 0; done < n;) {
            for (; next < n && out < depth_; next++, out++) {  // out < depth: the SQ has a free entry
                io_uring_sqe* e = io_uring_get_sqe(&ring_);
                if (fixed_) io_uring_prep_read_fixed(e, 0, st_.host() + next * PAGE, PAGE, first_ + p.page[next] * PAGE, 0);
                else io_uring_prep_read(e, 0, st_.host() + next * PAGE, PAGE, first_ + p.page[next] * PAGE);
                e->flags |= IOSQE_FIXED_FILE;
                io_uring_sqe_set_data64(e, next);
            }
            if (int e = io_uring_submit_and_wait(&ring_, 1); e < 0) throw std::runtime_error(std::string("io_uring submit: ") + strerror(-e));
            io_uring_cqe* c[64];
            for (unsigned got; (got = io_uring_peek_batch_cqe(&ring_, c, 64)) > 0;) {
                for (unsigned i = 0; i < got; i++) {
                    if (c[i]->res != int(PAGE)) throw std::runtime_error("io_uring: a page read failed or came back short");
                    st_.landed(io_uring_cqe_get_data64(c[i]));
                }
                io_uring_cq_advance(&ring_, got);
                out -= got, done += got;
            }
        }
        host_bytes = st_.finish();
        drive_bytes = n * PAGE;
    }

private:
    static bool is_block(const std::string& dev) { struct stat sb; return !stat(dev.c_str(), &sb) && S_ISBLK(sb.st_mode); }
    host_staging st_;
    xmem::arbiter::FdGuard fd_;
    uint64_t first_;
    unsigned depth_;
    io_uring ring_{};
    bool up_ = false, fixed_ = true;
};

}  // namespace vsearch
