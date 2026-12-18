// The Level A ring's pump (xmem/paths/ring_pump.h) with host threads as the GPU lanes and the path emulator as the plugin:
// reads land the right page in each lane's slot, writes reach the path, rounds take several moves. No GPU; run under
// ThreadSanitizer via `CXXFLAGS="-O2 -std=c++17 -Wall -Wextra -pthread -fsanitize=thread" make check-host`.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../check.h"
#include "xmem/main.h"
#include "xmem/paths/emu.h"
#include "xmem/paths/ring_pump.h"

using namespace xmem;

constexpr uint32_t LANES = 8, MOVES = 200, ENTRIES = 16;
constexpr uint64_t PAGES = 256, PAGE = 4096;

static uint64_t word(uint64_t page, uint64_t w) { return page * 1000003 + w + 1; }

static uint64_t read_slot_word(const std::vector<uint8_t>& mem, size_t slot, size_t w)
{
    uint64_t v = 0;
    std::memcpy(&v, mem.data() + slot * PAGE + w * sizeof(uint64_t), sizeof(v));
    return v;
}

struct host_slots : ring_copier {  // the "cache": one slot per lane, in host memory
    std::vector<uint8_t> mem = std::vector<uint8_t>(LANES * PAGE);
    void into_cache(const uint32_t* slots, size_t n, const uint8_t* p, dest) override
    {
        for (size_t k = 0; k < n; k++)
            std::memcpy(&mem[slots[k] * PAGE], p + k * PAGE, PAGE);
    }
    void from_cache(const uint32_t* slots, size_t n, uint8_t* p, dest) override
    {
        for (size_t k = 0; k < n; k++)
            std::memcpy(p + k * PAGE, &mem[slots[k] * PAGE], PAGE);
    }
};

// What a GPU lane does in ring_backend (ring.cuh), with host atomics: take a ticket, wait for the entry, publish, wait
// for the done word, free the entry.
static unsigned move_page(std::vector<ring_entry>& ring, std::atomic<unsigned long long>& tickets, uint32_t op, uint64_t page,
                          uint32_t slot)
{
    const unsigned long long t = tickets.fetch_add(1);
    ring_entry& e = ring[t % ENTRIES];
    while (__atomic_load_n(&e.seq, __ATOMIC_ACQUIRE) != t)
        std::this_thread::yield();
    e.page = page, e.slot = slot, e.op = op;
    __atomic_store_n(&e.seq, t + 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&e.done, __ATOMIC_ACQUIRE) != t)
        std::this_thread::yield();
    const unsigned status = e.status;
    __atomic_store_n(&e.seq, t + ENTRIES, __ATOMIC_RELEASE);
    return status;
}

static int run()
{
    config cfg = {{"pages", std::to_string(PAGES)}, {"page", std::to_string(PAGE)}, {"slots", "64"}, {"batch", "32"}};
    emu_path p(cfg);
    std::vector<move> m(PAGES);
    for (uint64_t page = 0; page < PAGES; page += 32) {  // fill the source
        for (uint32_t k = 0; k < 32; k++) {
            m[k] = {page + k, k};
            for (uint64_t w = 0; w < PAGE / 8; w++) {
                const uint64_t v = word(page + k, w);
                std::memcpy(p.slots() + k * PAGE + w * 8, &v, sizeof(v));
            }
        }
        p.write(m.data(), 32);
        CK(p.wait() == 0);
    }
    std::vector<ring_entry> ring(ENTRIES);
    for (uint32_t i = 0; i < ENTRIES; i++)
        ring[i] = ring_entry{i, RING_NONE, 0, 0, 0, 0};
    std::atomic<unsigned long long> tickets{0};
    std::atomic<uint64_t> wrong{0};
    host_slots slots;
    {
        ring_pump pump(p, &p, ring.data(), ENTRIES, slots);
        std::vector<std::thread> lanes;
        for (uint32_t l = 0; l < LANES; l++)
            lanes.emplace_back([&, l] {
                for (uint32_t i = 0; i < MOVES; i++) {
                    const uint64_t page = (l * 7919 + i * 104729) % PAGES;
                    const bool write = page % LANES == l;  // a lane writes only pages no other lane writes
                    const unsigned status = move_page(ring, tickets, RING_READ, page, l);
                    if (status != 0 || read_slot_word(slots.mem, l, 0) != word(page, 0) ||
                        read_slot_word(slots.mem, l, PAGE / 8 - 1) != word(page, PAGE / 8 - 1))
                        wrong++;
                    if (write) {  // the page written back as it is: reads stay checkable
                        if (move_page(ring, tickets, RING_WRITE, page, l) != 0)
                            wrong++;
                    }
                }
            });
        for (std::thread& t : lanes)
            t.join();
        const std::vector<uint64_t> h = pump.rounds_by_size();
        uint64_t rounds = 0, moves = 0, multi = 0;
        for (size_t k = 0; k < h.size(); k++)
            rounds += h[k], moves += h[k] * k, multi += k > 1 ? h[k] : 0;
        std::printf("ring_pump: %llu moves in %llu rounds (%llu of several moves), batch %u\n", (unsigned long long) moves,
                    (unsigned long long) rounds, (unsigned long long) multi, pump.batch());
        CK(pump.error().empty() && moves == tickets.load() && multi > 0);
    }
    CK(wrong.load() == 0);
    std::puts("ring_pump ok");
    return 0;
}

int main() { return xmem::guarded("ring_pump", run); }
