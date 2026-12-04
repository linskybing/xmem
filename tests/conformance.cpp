// Conformance kit: checks the path contract (xmem/path.h) on every entry of XMEM_PATHS and prints each path's
// throughput over full-batch rounds (its alone rate). Exit 0: every entry conforms.
//   make KIT_PLUGINS=/path/to/plugin.h host       (the plugin is compiled in with -include; xmem is not edited)
//   XMEM_PATHS='emu:write=1;emu:page=16384,slots=64,write=1' build/tests/conformance
// An entry's key write=1 lets it write the first pages of that source (destructive); only then are its contents checked
// against known bytes, else two reads are compared. Entries 0 and 1, 2 and 3, ... also run together on two threads (rule 5).
// A hang fails the run after TIMEOUT_S. Paths with GPU slots need the CUDA build (-DXMEM_KIT_CUDA=1, nvcc -x cu).
// Not checked here: rule 6 and "returns without waiting" (tests/paths on emu), getenv in a plugin (review).
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

#include "xmem/paths/emu.h"
#if XMEM_KIT_CUDA
#include <cuda_runtime.h>
#endif

extern char** environ;

namespace {

constexpr unsigned TIMEOUT_S = 120;  // a round is milliseconds; only a hang takes this long

#define CHECK(cond, what)                                                                                             \
    do {                                                                                                              \
        if (!(cond))                                                                                                  \
            throw std::runtime_error(std::string(what) + " (line " + std::to_string(__LINE__) + ")");                 \
    } while (0)

using bytes = std::vector<uint8_t>;

void copy_slots(const xmem::path& p, uint32_t first, uint32_t n, uint8_t* host, bool to_slots)
{
    const size_t page = p.capabilities().page_bytes, len = size_t(n) * page;
    uint8_t* at = p.slots() + size_t(first) * page;
    if (p.capabilities().dest == xmem::dest::host) {
        std::memcpy(to_slots ? at : host, to_slots ? host : at, len);
        return;
    }
#if XMEM_KIT_CUDA
    CHECK(cudaMemcpy(to_slots ? at : host, to_slots ? host : at, len, cudaMemcpyDefault) == cudaSuccess, "cudaMemcpy");
#else
    throw std::runtime_error("GPU slots: build the kit with nvcc -x cu -DXMEM_KIT_CUDA=1");
#endif
}

bytes get(const xmem::path& p, uint32_t first, uint32_t n)
{
    bytes b(size_t(n) * p.capabilities().page_bytes);
    copy_slots(p, first, n, b.data(), false);
    return b;
}

void put(xmem::path& p, uint32_t first, bytes b)
{
    copy_slots(p, first, uint32_t(b.size() / p.capabilities().page_bytes), b.data(), true);
}

bytes random_bytes(size_t n, unsigned seed)
{
    std::mt19937 g(seed);
    bytes b(n);
    for (auto& x : b)
        x = uint8_t(g());
    return b;
}

// Move i: page page0 + i into slot slot0 + order[i] (identity when order is empty).
std::vector<xmem::move> moves(uint64_t page0, uint32_t slot0, uint32_t n, const std::vector<uint32_t>& order = {})
{
    std::vector<xmem::move> m(n);
    for (uint32_t i = 0; i < n; i++)
        m[i] = {page0 + i, slot0 + (order.empty() ? i : order[i])};
    return m;
}

// i -> (k i + 1) mod n, k the smallest odd number >= 3 coprime to n: a permutation, neither identity nor reversal for n >= 4
std::vector<uint32_t> scrambled(uint32_t n)
{
    uint32_t k = 3;
    while (std::gcd(k, n) != 1)
        k += 2;
    std::vector<uint32_t> o(n);
    for (uint32_t i = 0; i < n; i++)
        o[i] = uint32_t((uint64_t(k) * i + 1) % n);
    return o;
}

std::vector<std::string> environment()
{
    std::vector<std::string> e;
    for (char** v = environ; *v; v++)
        e.emplace_back(*v);
    return e;
}

template <class E, class F> bool throws(F&& f)
{
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

void run_round(xmem::path& p, const std::vector<xmem::move>& m, bool write)
{
    write ? dynamic_cast<xmem::writable&>(p).write(m.data(), m.size()) : p.read(m.data(), m.size());
    CHECK(p.wait() == 0, std::string(write ? "write" : "read") + " round reported failed moves");
}

// Pages [page0, page0 + n): written from known bytes when writing is allowed; read into slots [slot0, slot0 + n) in a
// scrambled order and into [slot0 + n, slot0 + 2n) in order; each slot must hold its page (the known bytes, or the
// same bytes both times). Every other slot holds a sentinel that must survive. Returns whether the pages differ (else a
// read-only run cannot tell one page from another).
bool round_trip(xmem::path& p, uint64_t page0, uint32_t slot0, uint32_t n, bool write, unsigned seed)
{
    const xmem::caps& c = p.capabilities();
    const size_t page = c.page_bytes;
    const bytes sentinel = random_bytes(size_t(c.slots) * page, seed + 1);
    put(p, 0, sentinel);
    bytes want;
    if (write) {
        want = random_bytes(n * page, seed);
        put(p, slot0, want);
        run_round(p, moves(page0, slot0, n), true);
    }
    const auto order = scrambled(n);
    run_round(p, moves(page0, slot0, n, order), false);
    run_round(p, moves(page0, slot0 + n, n), false);
    const bytes got = get(p, 0, c.slots);
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t* in_order = got.data() + (slot0 + n + i) * page;
        CHECK(!memcmp(got.data() + (slot0 + order[i]) * page, in_order, page), "a page read into another slot order differs");
        CHECK(!write || !memcmp(in_order, want.data() + i * page, page), "bytes read differ from bytes written");
    }
    for (uint32_t s = 0; s < c.slots; s++)
        if (s < slot0 || s >= slot0 + 2 * n)
            CHECK(!memcmp(got.data() + s * page, sentinel.data() + s * page, page), "a slot no round named changed");
    for (uint32_t i = 1; i < n; i++)
        if (memcmp(got.data() + (slot0 + n) * page, got.data() + (slot0 + n + i) * page, page) != 0)
            return true;
    return false;
}

uint32_t pages_per_round(const xmem::caps& c) { return std::min<uint64_t>({c.batch, c.slots / 2, c.pages / 2}); }

// The path's alone rate; *tested says how contents were checked.
double check_path(const std::string& name, const xmem::config& cfg, bool allow_write, const char** tested)
{
    const auto env0 = environment();
    auto p = xmem::open_path(name, cfg);
    const xmem::caps c = p->capabilities();

    // 1. constant, valid capabilities
    const xmem::caps& again = p->capabilities();
    bool same = again.page_bytes == c.page_bytes && again.pages == c.pages && again.slots == c.slots &&
                again.batch == c.batch && again.dest == c.dest && again.uses.size() == c.uses.size();
    for (size_t i = 0; same && i < c.uses.size(); i++)
        same = again.uses[i].resource == c.uses[i].resource && again.uses[i].per_byte == c.uses[i].per_byte;
    CHECK(same, "capabilities changed");
    CHECK(c.page_bytes && c.pages && c.slots && c.batch, "page_bytes, pages, slots and batch must be > 0");
    CHECK(!c.uses.empty(), "uses is empty");
    for (const auto& u : c.uses) {
        const size_t colon = u.resource.find(':');
        CHECK(colon && colon != std::string::npos && colon + 1 < u.resource.size(), "resource id \"" + u.resource + "\" is not kind:instance");
        CHECK(u.per_byte > 0, "use of " + u.resource + " is not > 0");
    }
    const bool write = allow_write && dynamic_cast<xmem::writable*>(p.get());
    const uint32_t n = pages_per_round(c);
    CHECK(n >= 4, "the kit needs batch >= 4, slots >= 8 and pages >= 8");

    // 2. refusals before any I/O: nothing of a refused round lands
    const bytes mark = random_bytes(c.page_bytes, 7);
    put(*p, 0, mark);
    auto refused = [&](auto&& f, const char* what, bool range) {
        CHECK(range ? throws<std::out_of_range>(f) : throws<std::invalid_argument>(f), what);
        CHECK(p->wait() == 0 && get(*p, 0, 1) == mark, std::string(what) + ": part of the round landed");
    };
    if (c.batch < (1u << 20)) {  // larger batches would need a huge probe
        const uint64_t k = uint64_t(c.batch) + 1;
        if (k <= c.slots && k <= c.pages) {
            const auto big = moves(0, 0, k);
            refused([&] { p->read(big.data(), big.size()); }, "a round above batch was not refused", true);
        }
    }
    const xmem::move bad_slot[2] = {{0, 0}, {1, c.slots}}, bad_page[2] = {{0, 0}, {c.pages, 1}}, twice[2] = {{0, 0}, {1, 0}};
    refused([&] { p->read(bad_slot, 2); }, "a slot past the slots was not refused", true);
    refused([&] { p->read(bad_page, 2); }, "a page past the pages was not refused", true);
    refused([&] { p->read(twice, 2); }, "a slot twice in one round was not refused", false);
    if (write) {
        const xmem::move page_twice[2] = {{0, 0}, {0, 1}};
        refused([&] { dynamic_cast<xmem::writable&>(*p).write(page_twice, 2); }, "a page twice in a write round was not refused", false);
    }
    CHECK(p->wait() == 0, "wait() without a round");
    xmem::config extra = cfg;
    extra["xmem_kit_unknown"] = "1";
    CHECK(throws<std::invalid_argument>([&] { xmem::open_path(name, extra); }), "an unknown config key was not refused");

    // 3, 8. contents; 4. timing, also of an empty round
    const bool distinct = round_trip(*p, 0, 0, n, write, 11);
    *tested = write ? "contents checked" : distinct ? "read only: reads compared" : "read only, pages identical: contents not tested";
    const auto r = moves(0, 0, n);
    const double t1 = xmem::steady_seconds();
    p->read(r.data(), n);
    CHECK(p->wait() == 0, "read round reported failed moves");
    const double t2 = xmem::steady_seconds();
    CHECK(t1 <= p->done() && p->done() <= t2, "done() outside [read called, wait returned]");
    const double t3 = xmem::steady_seconds();
    p->read(nullptr, 0);
    CHECK(p->wait() == 0, "empty round reported failed moves");
    CHECK(t3 <= p->done() && p->done() <= xmem::steady_seconds(), "empty round: done() outside [read called, wait returned]");

    // 5. one round in flight
    p->read(r.data(), n);
    CHECK(throws<std::logic_error>([&] { p->read(r.data(), n); }), "a second round before wait() was not refused");
    CHECK(p->wait() == 0, "read round reported failed moves");

    // 6. the destructor joins a round in flight (after p is closed: exclusive devices allow one instance)
    const uint32_t full = std::min<uint64_t>({c.batch, c.slots, c.pages});
    const auto fm = moves(0, 0, full);
    int rounds = 0;  // first the throughput over full-batch rounds: the alone rate
    const double s0 = xmem::steady_seconds();
    while (rounds < 8 || (xmem::steady_seconds() - s0 < 0.5 && rounds < 4096)) {
        p->read(fm.data(), full);
        CHECK(p->wait() == 0, "read round reported failed moves");
        rounds++;
    }
    const double rate = rounds * double(full) * static_cast<double>(c.page_bytes) / (xmem::steady_seconds() - s0);
    p.reset();
    auto q = xmem::open_path(name, cfg);
    q->read(r.data(), n);
    q.reset();

    // 7. no process-wide state
    CHECK(environment() == env0, "the process environment changed");
    return rate;
}

// 5. two instances (two entries, e.g. two drives) on two threads, interleaved rounds
void check_pair(const std::pair<std::string, xmem::config>& a, const std::pair<std::string, xmem::config>& b, bool wa, bool wb)
{
    std::unique_ptr<xmem::path> p[2] = {xmem::open_path(a.first, a.second), xmem::open_path(b.first, b.second)};
    std::string err[2];
    auto loop = [&](int k) {  // instance k on pages [k n, (k + 1) n): two entries may share one source (one exporter)
        try {
            const xmem::caps& c = p[k]->capabilities();
            const bool w = (k ? wb : wa) && dynamic_cast<xmem::writable*>(p[k].get());
            const uint32_t n = std::min<uint64_t>({c.batch, c.slots / 2, c.pages / 4});
            CHECK(n >= 1, "the two-thread check needs pages >= 4");
            for (int i = 0; i < 20; i++)
                round_trip(*p[k], uint64_t(k) * n, 0, n, w && i == 0, 21 + k);
        } catch (const std::exception& e) {
            err[k] = e.what();
        }
    };
    std::thread t0(loop, 0), t1(loop, 1);
    t0.join(), t1.join();
    CHECK(err[0].empty() && err[1].empty(), "two instances on two threads: " + err[0] + err[1]);
}

}  // namespace

static int run()
{
    signal(SIGALRM, [](int) {
        const char m[] = "conformance: timed out (a round or destructor hangs)\n";
        (void) !write(2, m, sizeof m - 1);
        _exit(2);
    });
    alarm(TIMEOUT_S);
    std::vector<std::pair<std::string, xmem::config>> entries;
    std::vector<bool> allow_write;  // per entry: its write=1 key
    try {
        entries = xmem::paths_from_env();
        for (auto& e : entries) {
            const uint64_t w = xmem::take_u64(e.second, "write", 0);
            if (w > 1)
                throw std::invalid_argument("write must be 0 or 1");
            allow_write.push_back(w);
        }
        std::vector<std::unique_ptr<xmem::path>> all;  // every entry open at once: instances coexist
        for (const auto& e : entries)
            all.push_back(xmem::open_path(e.first, e.second));
    } catch (const std::exception& e) {
        std::printf("conformance: FAIL opening XMEM_PATHS: %s\n", e.what());
        return 1;
    }
    if (entries.empty()) {
        std::printf("conformance: set XMEM_PATHS (registered path types: %s)\n", xmem::path_type_names().c_str());
        return 1;
    }
    int failed = 0;
    for (size_t i = 0; i < entries.size(); i++) {
        try {
            const char* tested = "";
            const double rate = check_path(entries[i].first, entries[i].second, allow_write[i], &tested);
            std::printf("conformance: %zu %s: ok (%s), %.3f GB/s over full-batch reads\n", i, entries[i].first.c_str(), tested,
                        rate / 1e9);
        } catch (const std::exception& e) {
            std::printf("conformance: %zu %s: FAIL: %s\n", i, entries[i].first.c_str(), e.what());
            failed++;
        }
    }
    for (size_t i = 0; i + 1 < entries.size(); i += 2) {
        try {
            check_pair(entries[i], entries[i + 1], allow_write[i], allow_write[i + 1]);
            std::printf("conformance: %zu + %zu on two threads: ok\n", i, i + 1);
        } catch (const std::exception& e) {
            std::printf("conformance: %zu + %zu on two threads: FAIL: %s\n", i, i + 1, e.what());
            failed++;
        }
    }
    if (entries.size() == 1)
        std::printf("conformance: two-thread check skipped (one entry; give two, e.g. two devices)\n");
    return failed ? 1 : 0;
}

int main()
{
    try {
        return run();
    } catch (const std::exception& e) {
        fprintf(stderr, "conformance: %s\n", e.what());
        return 1;
    }
}
