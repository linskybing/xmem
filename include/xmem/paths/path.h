// xmem::path: the contract of a path plugin, a path that moves pages of a source (an SSD, a file, another host's
// memory, ...) into slots where attention runs (GPU or host memory). Controllers never see a path; they see only the
// shared resources it declares (`caps::uses`). Contract (tests/paths/conformance.cpp checks what it can from the host, see there):
//  1. capabilities() is constant; page_bytes, pages, slots, batch (most moves per round) > 0; uses non-empty, ids
//     "kind:instance", per_byte > 0.
//  2. Refused before any I/O: n > batch, a slot >= slots or a page >= pages (std::out_of_range); a slot twice in a
//     round, or a page twice in a write round (std::invalid_argument).
//  3. After wait() returns 0 every named slot holds its page and is visible to the site's next work; others unchanged.
//  4. t(read called) <= done() <= t(wait returned) on std::chrono::steady_clock (CLOCK_MONOTONIC on Linux), also for an
//     empty round; a plugin that sees completion on the GPU stamps it late, never early.
//  5. read/write return without waiting for the device; a second round before wait() throws std::logic_error;
//     instances (e.g. on two devices) are independent, also across threads; wait() with no round returns 0.
//  6. wait() returns the number of failed moves (the caller repeats such a round whole: moves of distinct pages are
//     idempotent); the next round works; the destructor joins a round in flight.
//  7. No process-wide state: no getenv/setenv, no current CUDA device (a "gpu" key instead), no singleton; a config key
//     the plugin does not take makes open() throw.
//  8. writable: a write then a read of the same pages gives the same bytes.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace xmem {

using config = std::map<std::string, std::string>;

// A shared resource the path's bytes cross, id kind[/direction][@host]:instance, e.g. "ssd:0000:c3:00.0", "dimm:0",
// "pcie/down:0000:86:00.0" (the link above that device, toward it); per_byte: use of it per byte moved (2 for a byte
// staged through host memory). Capacities and alone rates are the `resources` entries of XMEM_PATHS (xmem/split/model.h).
struct use {
    std::string resource;
    double per_byte = 1;
};

enum class dest { gpu, host };  // where the slots are: GPU memory (a device pointer) or host memory

struct caps {
    size_t page_bytes = 0;
    uint64_t pages = 0;   // source pages reachable
    uint32_t slots = 0;   // destination pages
    uint32_t batch = 0;   // most moves per round
    xmem::dest dest = xmem::dest::host;
    std::vector<use> uses;
};

struct move {
    uint64_t page;
    uint32_t slot;
};

class path {
public:
    virtual ~path() = default;
    virtual const caps& capabilities() const = 0;
    virtual uint8_t* slots() const = 0;            // slots * page_bytes bytes at dest
    virtual void read(const move* m, size_t n) = 0;  // source page -> slot; starts the round and returns
    virtual uint64_t wait() = 0;                   // joins the round; failed moves
    virtual double done() const = 0;               // steady-clock seconds of the round's last landing
};

class writable {
public:
    virtual ~writable() = default;
    virtual void write(const move* m, size_t n) = 0;  // slot -> source page
};

// Rule 2 for a round, for plugins: seen is scratch of caps.slots zero bytes and is left zero.
inline void check_round(const caps& c, const move* m, size_t n, bool write, std::vector<uint8_t>& seen)
{
    if (n > c.batch)
        throw std::out_of_range("xmem: " + std::to_string(n) + " moves exceed batch " + std::to_string(c.batch));
    for (size_t i = 0; i < n; i++)
        if (m[i].page >= c.pages || m[i].slot >= c.slots)
            throw std::out_of_range("xmem: page or slot out of range");
    size_t i = 0;
    while (i < n && !seen[m[i].slot])
        seen[m[i].slot] = 1, i++;
    for (size_t j = 0; j < i; j++)
        seen[m[j].slot] = 0;
    if (i < n)
        throw std::invalid_argument("xmem: slot " + std::to_string(m[i].slot) + " twice in one round");
    if (write) {  // placement rounds only: a copy is fine
        std::vector<uint64_t> pages(n);
        for (size_t j = 0; j < n; j++)
            pages[j] = m[j].page;
        std::sort(pages.begin(), pages.end());
        if (std::adjacent_find(pages.begin(), pages.end()) != pages.end())
            throw std::invalid_argument("xmem: a page twice in one write round");
    }
}

// The clock of done(); not now(), which ptx.cuh defines for the GPU.
inline double steady_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace xmem
