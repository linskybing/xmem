// The dataset's layout on the drive and its files. Base vectors: float32 rows of dim, in id order, per_page whole
// vectors to a 4 KiB page and the rest of the page zero, so vector id is at byte offset(id) of the range and one read
// of page_of(id) brings it in (the last page may hold fewer). Queries: .fbin (uint32 n, uint32 dim, float32 rows).
// Ground truth: big-ann .bin (uint32 nq, uint32 k, uint32 ids[nq * k], float32 squared L2 distances[nq * k], each row
// sorted by (distance, id)).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vsearch {

constexpr uint64_t PAGE = 4096;

struct layout {
    uint32_t dim, record, per_page;  // record: bytes of one vector
    explicit layout(uint64_t d) : dim(uint32_t(d)), record(uint32_t(d * 4)), per_page(d && d * 4 <= PAGE ? uint32_t(PAGE / (d * 4)) : 0)
    {
        if (!per_page) throw std::invalid_argument("a vector must fit one 4 KiB page");
    }
    uint64_t page_of(uint64_t id) const { return id / per_page; }
    uint64_t offset(uint64_t id) const { return page_of(id) * PAGE + id % per_page * record; }
    uint64_t pages(uint64_t n) const { return (n + per_page - 1) / per_page; }
};

// Rows of l.dim float32 from in, packed as above into out; returns the vectors written.
inline uint64_t repack(std::FILE* in, std::FILE* out, const layout& l)
{
    std::vector<char> page(PAGE);
    uint64_t n = 0;
    for (size_t got = l.per_page; got == l.per_page;) {
        std::fill(page.begin(), page.end(), 0);
        for (got = 0; got < l.per_page; got++) {
            const size_t r = std::fread(page.data() + got * l.record, 1, l.record, in);
            if (r == 0) break;
            if (r != l.record) throw std::runtime_error("repack: the input ends inside a vector");
        }
        if (got && std::fwrite(page.data(), PAGE, 1, out) != 1) throw std::runtime_error("repack: write failed");
        n += got;
    }
    if (std::ferror(in)) throw std::runtime_error("repack: read failed");
    return n;
}

namespace detail {
using file = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;
inline file open_sized(const std::string& path, long& bytes)
{
    file f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!f || std::fseek(f.get(), 0, SEEK_END) || (bytes = std::ftell(f.get())) < 0 || std::fseek(f.get(), 0, SEEK_SET))
        throw std::runtime_error("cannot read " + path);
    return f;
}
inline void read_exact(std::FILE* f, void* p, size_t n, const std::string& path)
{
    if (n && std::fread(p, 1, n, f) != n) throw std::runtime_error("short read of " + path);
}
}  // namespace detail

struct matrix { uint32_t n = 0, dim = 0; std::vector<float> v; };  // rows of dim

inline matrix read_fbin(const std::string& path)
{
    long bytes;
    detail::file f = detail::open_sized(path, bytes);
    matrix m;
    detail::read_exact(f.get(), &m.n, 4, path), detail::read_exact(f.get(), &m.dim, 4, path);
    if (uint64_t(bytes) != 8 + uint64_t(m.n) * m.dim * 4) throw std::runtime_error(path + ": size does not match its header");
    m.v.resize(uint64_t(m.n) * m.dim);
    detail::read_exact(f.get(), m.v.data(), m.v.size() * 4, path);
    return m;
}

struct truth { uint32_t nq = 0, k = 0; std::vector<uint32_t> id; std::vector<float> dist; };  // row q at q * k

inline truth read_truth(const std::string& path)
{
    long bytes;
    detail::file f = detail::open_sized(path, bytes);
    truth t;
    detail::read_exact(f.get(), &t.nq, 4, path), detail::read_exact(f.get(), &t.k, 4, path);
    if (uint64_t(bytes) != 8 + 8 * uint64_t(t.nq) * t.k) throw std::runtime_error(path + ": size does not match its header");
    t.id.resize(uint64_t(t.nq) * t.k), t.dist.resize(t.id.size());
    detail::read_exact(f.get(), t.id.data(), t.id.size() * 4, path);
    detail::read_exact(f.get(), t.dist.data(), t.dist.size() * 4, path);
    return t;
}

}  // namespace vsearch
