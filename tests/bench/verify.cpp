// The data check's host side (bench/verify.h): the digest sees every one-bit change and a move, and the three
// references (a read through Linux, the fill pattern, a file) agree on a file that holds the pattern.
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../bench/verify.h"
#include "../check.h"
#include "xmem/main.h"

using namespace xmem::bench;

template <class F> static bool throws(F f)
{
    try {
        f();
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

static int run()
{
    constexpr size_t WORDS = 512;
    std::mt19937_64 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): fixed seed, reproducible
    std::vector<uint64_t> w(WORDS);
    for (uint64_t& x : w) x = rng();
    const uint64_t d = digest(w.data(), WORDS);
    for (size_t bit = 0; bit < WORDS * 64; bit++) {
        w[bit / 64] ^= 1ull << bit % 64;
        CK(digest(w.data(), WORDS) != d);
        w[bit / 64] ^= 1ull << bit % 64;
    }
    std::swap(w[3], w[400]);  // the same words elsewhere
    CK(digest(w.data(), WORDS) != d);
    CK(digest(w.data(), WORDS - 1) != digest(w.data(), WORDS));

    std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-verify-XXXXXX", table = path + ".digests";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    constexpr uint64_t PAGES = 300, PAGE0 = 5;  // more than one chunk of 4096 B pages, from a page that is not the first
    for (size_t page : {size_t{512}, size_t{4096}, size_t{16384}}) {
        std::vector<uint64_t> buf(page / 8);
        for (uint64_t p = 0; p < PAGE0 + PAGES; p++) {
            for (unsigned i = 0; i < buf.size(); i++) buf[i] = fill_word(p, i);
            CK(pwrite(fd, buf.data(), page, off_t(p * page)) == ssize_t(page));
        }
        const std::vector<uint64_t> read = digests_read(fd, PAGE0 * page, PAGES * page, page);
        CK(read.size() == PAGES && read == digests_fill(PAGE0, PAGES, page) && read[0] != read[1]);
        CK(throws([&] { digests_read(fd, PAGE0 * page, (PAGES + 1) * page, page); }));  // past the end: no silent short table

        FILE* f = fopen(table.c_str(), "wb");
        CK(f);
        write_digests(f, read);
        CK(fclose(f) == 0);
        CK(digests_file(table, PAGES) == read);
        CK(throws([&] { digests_file(table, PAGES - 1); }) && throws([&] { digests_file(table, PAGES + 1); }));
    }
    CK(throws([&] { digests_file(table + ".none", 1); }));
    close(fd);
    unlink(path.c_str());
    unlink(table.c_str());
    printf("verify ok\n");
    return 0;
}

int main() { return xmem::guarded("verify", run); }
