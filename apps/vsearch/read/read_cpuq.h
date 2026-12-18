// Arm ii-b, the SPDK + copy class: a host thread polls reserved NVMe queues of the drive (the arbiter's CPU issuer over
// a Memory::host extent: submits, rings the doorbells, reaps) that read into pinned host RAM, then the staged copy to
// VRAM (host_staging.h). Root (/dev/xmem). Reads only: every command is a read checked against the range by Extents.
#pragma once
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <memory>
#include <string>

#include "core/clock.h"
#include "issue/cpu_issuer.h"
#include "read/host_staging.h"
#include "read/reader.h"
#include "xmem/core/unique_fd.h"

namespace vsearch {

class cpuq_reader : public reader {
public:
    // ns: the partition; [first, first + len) its range; nq queues from qid0, depth commands each (<= 63)
    cpuq_reader(const xmem::namespace_info& ns, const std::string& dev, uint64_t first, uint64_t len, size_t pages, uint16_t qid0,
                unsigned nq, unsigned depth, uint32_t chunk, place how, const layout& l)
        : blk_(open(dev.c_str(), O_RDONLY | O_EXCL)), ex_(ns.lba_bytes, PAGE, xmem::arbiter::Memory::host), st_(pages, chunk, how, l),
          lbas_(PAGE / ns.lba_bytes)
    {
        if (blk_.get() < 0) throw std::runtime_error("open " + dev + " (O_EXCL): " + strerror(errno));
        if (first % ns.lba_bytes || len % ns.lba_bytes) throw std::runtime_error("the range is not in whole LBAs");
        is_ = std::make_unique<xmem::arbiter::CpuP2P>(ns.bdf, ns.pci, qid0, nq, depth, ns.nsid, ns.lba_bytes, ex_);
        ex_.add({0, pages * PAGE, is_->pin_host(st_.host(), pages * PAGE)});
        ex_.drive(0, {ns.lba0 + first / ns.lba_bytes, len / ns.lba_bytes});
    }
    place where() const override { return st_.where(); }
    const char* base() const override { return st_.vram(); }
    void read(const plan& p, const uint64_t*) override
    {
        st_.begin(p);
        const size_t n = p.page.size();
        xmem::arbiter::Done d[64];
        double last = xmem::arbiter::cli::now_ns();
        for (size_t next = 0, done = 0; done < n;) {
            for (xmem::arbiter::Cmd c; next < n; next++) {
                if (!ex_.command(0, {next, p.page[next] * lbas_, next * PAGE, 0, uint32_t(PAGE), xmem::NVME_READ}, c))
                    throw std::logic_error("cpuq: a page outside the range");
                if (!is_->submit(c, 0)) break;  // every queue full
            }
            is_->kick();
            const unsigned got = is_->reap(d, 64, 0);
            if (got) last = xmem::arbiter::cli::now_ns();
            else if (xmem::arbiter::cli::now_ns() - last > xmem::TIMEOUT_NS) throw std::runtime_error("cpuq: no completion in time");
            for (unsigned i = 0; i < got; i++) {
                if (d[i].status) throw std::runtime_error("cpuq: a read failed, NVMe status " + std::to_string(d[i].status));
                st_.landed(d[i].c.tag);
            }
            done += got;
        }
        host_bytes = st_.finish();
        drive_bytes = n * PAGE;
    }

private:
    xmem::unique_fd blk_;  // held to the end: refused while mounted or in use
    xmem::arbiter::Extents ex_;
    host_staging st_;  // outlives the issuer, whose file holds its pin until the queues are gone
    std::unique_ptr<xmem::arbiter::CpuP2P> is_;
    uint64_t lbas_;
};

}  // namespace vsearch
