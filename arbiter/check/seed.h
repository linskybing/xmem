// The drive content bench_multireader's check expects: lba_magic(block) in the first 8 bytes of every 4 KiB block (the
// rest zero), and the seeder that writes it to a raw partition.
#pragma once
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "sched/extent.h"
#include "xmem/core/drives.h"
#include "xmem/core/unique_fd.h"

namespace xmem::arbiter {

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint64_t lba_magic(uint64_t blk_idx)
{
    return 0xd6e8feb86659fd93ULL ^ (blk_idx * 0x9e3779b97f4a7c15ULL) ^ ((blk_idx >> 16) * 0xbf58476d1ce4e5b9ULL);
}

// Writes lba_magic(global_blk_idx) across the first seed_bytes of raw unmounted partition `/dev/<part>` via O_DIRECT.
inline void seed_nvme_pattern(const std::string& part, uint64_t seed_bytes, size_t drive_idx = 0, size_t num_drives = 1)
{
    xmem::checked_parts({part});
    const std::string path = "/dev/" + part;
    xmem::unique_fd fd(open(path.c_str(), O_RDWR | O_DIRECT | O_EXCL));
    if (fd.get() < 0)
        throw std::runtime_error("seed_nvme_pattern: open " + path + " (O_RDWR|O_DIRECT|O_EXCL): " + std::strerror(errno));

    constexpr size_t CHUNK = 1ULL << 20;
    constexpr size_t BLK = 4096;
    struct AlignedDeleter { void operator()(uint8_t* p) const { std::free(p); } };
    std::unique_ptr<uint8_t, AlignedDeleter> buf(static_cast<uint8_t*>(aligned_alloc(BLK, CHUNK)));
    if (!buf) throw std::runtime_error("seed_nvme_pattern: aligned_alloc");

    for (uint64_t off = 0; off < seed_bytes; off += CHUNK) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(CHUNK, seed_bytes - off));
        std::memset(buf.get(), 0, n);
        for (size_t b = 0; b < n; b += BLK) {
            const uint64_t blk_idx = stripe_local_to_global_4k((off + b) / BLK, drive_idx, num_drives);
            const uint64_t val = lba_magic(blk_idx);
            std::memcpy(buf.get() + b, &val, sizeof(val));
        }
        size_t wrote = 0;
        while (wrote < n) {
            const ssize_t rc = pwrite(fd.get(), buf.get() + wrote, n - wrote, static_cast<off_t>(off + wrote));
            if (rc <= 0) throw std::runtime_error("seed_nvme_pattern: pwrite: " + std::string(std::strerror(errno)));
            wrote += static_cast<size_t>(rc);
        }
    }
    if (fsync(fd.get()) != 0)
        throw std::runtime_error("seed_nvme_pattern: fsync: " + std::string(std::strerror(errno)));
}

}  // namespace xmem::arbiter
