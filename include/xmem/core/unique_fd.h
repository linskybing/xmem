// Sole owner of a POSIX file descriptor, closed on destruction (std::unique_ptr semantics).
#pragma once
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <utility>

namespace xmem {

class unique_fd {
public:
    unique_fd() = default;
    explicit unique_fd(int fd) : fd_(fd) {}
    ~unique_fd() { reset(); }
    unique_fd(const unique_fd&) = delete;
    unique_fd& operator=(const unique_fd&) = delete;
    unique_fd(unique_fd&& o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
    unique_fd& operator=(unique_fd&& o) noexcept
    {
        if (this != &o)
            reset(std::exchange(o.fd_, -1));
        return *this;
    }
    // Closes the current descriptor unless it is next; returns next, so `if (f.reset(open(...)) < 0)` checks the open.
    int reset(int next = -1) noexcept
    {
        if (fd_ >= 0 && fd_ != next && close(fd_) != 0)
            std::fprintf(stderr, "xmem: close(%d) failed: %s\n", fd_, std::strerror(errno));
        return fd_ = next;
    }
    int get() const { return fd_; }

private:
    int fd_ = -1;
};

}  // namespace xmem
