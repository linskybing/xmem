// Writes or checks the pattern of pattern.h on [OFF, OFF + LEN) MiB of a block device or file, through the kernel
// (O_DIRECT where the platform has it), independent of the arbiter under test.
//   pattern_fill DEV OFF_MiB LEN_MiB write|check     prints: pattern,write|check,DEV,off_MiB,len_MiB,bad_words,GB/s
// Refuses a device that holds a mounted file system. --selftest: write, check, corrupt one byte, check again (a temp file).
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#include "check/pattern.h"
#include "xmem/main.h"
#include "xmem/options.h"

using xmem::arbiter::pattern_word;

namespace {

constexpr uint64_t MiB = 1ull << 20, CHUNK = 16 * MiB;

void refuse_mounted(const std::string& dev)
{
    char real[PATH_MAX];
    if (!realpath(dev.c_str(), real)) throw std::runtime_error("resolve " + dev);
    struct stat st{};
    if (stat(real, &st) || !S_ISBLK(st.st_mode)) return;  // a regular file: nothing mounted on it
    std::ifstream m("/proc/mounts");
    for (std::string src, rest; m >> src && std::getline(m, rest);)
        if (src == real) throw std::runtime_error(std::string(real) + " holds a mounted file system");
}

uint64_t pass(const std::string& dev, uint64_t off, uint64_t len, bool write)
{
    int flags = write ? O_WRONLY : O_RDONLY;
#ifdef O_DIRECT
    flags |= O_DIRECT;
#endif
    const int fd = open(dev.c_str(), flags);
    if (fd < 0) throw std::runtime_error("open " + dev);
    auto* buf = static_cast<uint64_t*>(aligned_alloc(4096, CHUNK));
    if (!buf) throw std::runtime_error("buffer");
    uint64_t bad = 0;
    for (uint64_t at = off; at < off + len; at += CHUNK) {
        const uint64_t n = std::min(CHUNK, off + len - at);
        if (write) {
            for (uint64_t w = 0; w < n / 8; w++) buf[w] = pattern_word(at + w * 8);
            if (pwrite(fd, buf, n, off_t(at)) != ssize_t(n)) throw std::runtime_error("pwrite at " + std::to_string(at));
        } else {
            if (pread(fd, buf, n, off_t(at)) != ssize_t(n)) throw std::runtime_error("pread at " + std::to_string(at));
            for (uint64_t w = 0; w < n / 8; w++) bad += buf[w] != pattern_word(at + w * 8);
        }
    }
    if (write && fsync(fd)) throw std::runtime_error("fsync");
    free(buf);
    close(fd);
    return bad;
}

int selftest()
{
    std::string name = xmem::env_str("TMPDIR", "/tmp") + "/pattern_fill.XXXXXX";
    char* path = name.data();
    const int fd = mkstemp(path);
    if (fd < 0) throw std::runtime_error("mkstemp");
    close(fd);
    pass(path, MiB, 3 * MiB, true);
    const uint64_t clean = pass(path, MiB, 3 * MiB, false);
    const int f = open(path, O_WRONLY);
    const char x = 0x5a;
    if (f < 0 || pwrite(f, &x, 1, off_t(2 * MiB + 77)) != 1) throw std::runtime_error("corrupt");
    close(f);
    const uint64_t dirty = pass(path, MiB, 3 * MiB, false);
    unlink(path);
    const bool ok = clean == 0 && dirty == 1;
    std::printf("  %s pattern written and read back: %llu bad words; one byte changed: %llu bad word\n", ok ? "PASS" : "FAIL",
                (unsigned long long)clean, (unsigned long long)dirty);
    return ok ? 0 : 1;
}

int run(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--selftest") return selftest();
    if (argc != 5) throw std::runtime_error("usage: pattern_fill DEV OFF_MiB LEN_MiB write|check | --selftest");
    const std::string dev = argv[1], mode = argv[4];
    const uint64_t off = xmem::u64_in(argv[2], "OFF_MiB", 0, 1ull << 40) * MiB, len = xmem::u64_in(argv[3], "LEN_MiB", 1, 1ull << 40) * MiB;
    if (mode != "write" && mode != "check") throw std::runtime_error("write|check");
    refuse_mounted(dev);
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t bad = pass(dev, off, len, mode == "write");
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("pattern,%s,%s,%llu,%llu,%llu,%.3f\n", mode.c_str(), dev.c_str(), (unsigned long long)(off / MiB),
                (unsigned long long)(len / MiB), (unsigned long long)bad, len / s / 1e9);
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return xmem::guarded("pattern_fill", run, argc, argv); }
