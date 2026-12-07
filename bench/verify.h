// The data check of the read benchmarks, host side: one 64-bit digest per page, and the reference digests of a byte
// range from one of three places: read through Linux, the pattern `ssd fill` writes, or a file of digests (uint64 per
// page, native byte order, as write_digests leaves it). No reference needs a write to the drive.
#pragma once
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace xmem::bench {

constexpr uint64_t POISON = 0xa5a5a5a5a5a5a5a5ull;  // every word of a buffer before its read is sent

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t fill_word(uint64_t page, unsigned w) { return page << 32 | w; }  // word w of a page `ssd fill` wrote

// FNV-1a over 64-bit words. Each step is a bijection of the state, so a change inside one word always changes the
// digest; volatile: on the GPU the words are written by a device, not by the program.
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t digest(const volatile uint64_t* w, size_t words)
{
    constexpr uint64_t BASIS = 0xcbf29ce484222325ull, PRIME = 0x100000001b3ull;
    uint64_t h = BASIS;
    for (size_t i = 0; i < words; i++)
        h = (h ^ w[i]) * PRIME;
    return h;
}

// The digest of each page of [first, first + len) of fd as Linux reads it (fd may be O_DIRECT).
inline std::vector<uint64_t> digests_read(int fd, uint64_t first, uint64_t len, size_t page)
{
    constexpr size_t ALIGN = 4096, CHUNK = size_t{1} << 20;  // pages are powers of two up to 64 KiB: whole pages per chunk
    const std::unique_ptr<void, decltype(&free)> buf(aligned_alloc(ALIGN, CHUNK), &free);
    if (!buf)
        throw std::runtime_error("verify: host memory for the reference read");
    std::vector<uint64_t> ref;
    ref.reserve(len / page);
    for (uint64_t at = 0; at < len; at += CHUNK) {
        const size_t n = static_cast<size_t>(len - at < CHUNK ? len - at : CHUNK);
        const ssize_t got = pread(fd, buf.get(), n, static_cast<off_t>(first + at));
        if (got != static_cast<ssize_t>(n))
            throw std::runtime_error("verify: reference read of " + std::to_string(n) + " B at " + std::to_string(first + at) +
                                     ": " + (got < 0 ? strerror(errno) : "short read"));
        for (size_t p = 0; p < n / page; p++)
            ref.push_back(digest(static_cast<const uint64_t*>(buf.get()) + p * (page / 8), page / 8));
    }
    return ref;
}

// The digests of pages [page0, page0 + pages) as `ssd fill` leaves them.
inline std::vector<uint64_t> digests_fill(uint64_t page0, uint64_t pages, size_t page)
{
    std::vector<uint64_t> ref(pages), w(page / 8);
    for (uint64_t p = 0; p < pages; p++) {
        for (unsigned i = 0; i < w.size(); i++)
            w[i] = fill_word(page0 + p, i);
        ref[p] = digest(w.data(), w.size());
    }
    return ref;
}

// The digests in file path, which must hold exactly pages of them.
inline std::vector<uint64_t> digests_file(const std::string& path, uint64_t pages)
{
    const std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), "rb"), &fclose);
    std::vector<uint64_t> ref(pages);
    if (!f || fread(ref.data(), sizeof(uint64_t), pages, f.get()) != pages || fgetc(f.get()) != EOF)
        throw std::runtime_error("verify: " + path + " is not a file of " + std::to_string(pages) + " page digests (8 B each)");
    return ref;
}

inline void write_digests(FILE* f, const std::vector<uint64_t>& ref)
{
    if (fwrite(ref.data(), sizeof(uint64_t), ref.size(), f) != ref.size() || fflush(f))
        throw std::runtime_error(std::string("verify: writing the digests: ") + strerror(errno));
}

}  // namespace xmem::bench
