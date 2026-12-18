// The arms that read nothing per batch. vram (arm i): every vector resident, the packed range loaded into VRAM once
// before the run by pread(O_DIRECT) (read only); the upper bound of this code. skip: the slots' VRAM left as it is,
// so the other stages are timed alone (the re-rank sees stale bytes; recall is not scored).
#pragma once
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "allocation_diagnostics.h"
#include "read/reader.h"
#include "xmem/core/unique_fd.h"

namespace vsearch {

class vram_reader : public reader {
public:
    // bytes of dev from byte first, both multiples of PAGE
    vram_reader(const std::string& dev, uint64_t first, uint64_t bytes)
        : all_(device_buffer<char>("vram_reader::all_ full-vector database allocation", bytes))
    {
        xmem::unique_fd fd(open(dev.c_str(), O_RDONLY | O_DIRECT));
        if (fd.get() < 0) throw std::runtime_error("open " + dev + ": " + strerror(errno));
        const size_t chunk = 64 << 20;
        std::unique_ptr<char, decltype(&free)> buf(static_cast<char*>(aligned_alloc(PAGE, chunk)), &free);
        if (!buf) {
            const int error = errno;
            throw std::runtime_error("vram_reader host staging allocation requested_bytes=" +
                                     std::to_string(chunk) + ": " + strerror(error));
        }
        for (uint64_t at = 0; at < bytes; at += chunk) {
            const size_t n = std::min<uint64_t>(chunk, bytes - at);
            for (size_t got = 0; got < n;) {
                const ssize_t r = pread(fd.get(), buf.get() + got, n - got, off_t(first + at + got));
                if (r <= 0) throw std::runtime_error("load: read of " + dev + " failed");
                got += size_t(r);
            }
            xmem::arbiter::check_rt(cudaMemcpy(all_.ptr + at, buf.get(), n, cudaMemcpyHostToDevice), "load: copy to VRAM");
        }
    }
    place where() const override { return place::packed; }
    void read(const plan&, const uint64_t*) override {}
    const char* base() const override { return all_.ptr; }

private:
    xmem::arbiter::RtDeviceMem<char> all_;
};

class skip_reader : public reader {
public:
    explicit skip_reader(size_t pages) : slots_(pages * PAGE) {}
    void read(const plan&, const uint64_t*) override {}
    const char* base() const override { return slots_.ptr; }

private:
    xmem::arbiter::RtDeviceMem<char> slots_;
};

}  // namespace vsearch
