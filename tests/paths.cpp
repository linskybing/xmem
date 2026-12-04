// The path registry and configuration parsing (xmem/registry.h) and the emu path's faults and pacing; no device.
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "xmem/drives.h"
#include "xmem/paths/emu.h"

template <class E, class F> static bool throws(F&& f, const char* text = "")
{
    try {
        f();
    } catch (const E& e) {
        return std::string(e.what()).find(text) != std::string::npos;
    }
    return false;
}

int main()
{
    // XMEM_PART and XMEM_QUEUES: no partition, an empty item, too many, no queue and more than 16 over all are refused;
    // so are more per-SSD values than SSDs
    for (const char* bad : {"", ",b", "a,,b", "a,", "a,b,c,d,e,f,g,h,i"}) {
        setenv("XMEM_PART", bad, 1);
        assert(throws<std::runtime_error>([] { xmem::parts(); }, "XMEM_PART"));
    }
    unsetenv("XMEM_PART");
    assert(throws<std::runtime_error>([] { xmem::parts(); }, "XMEM_PART"));
    setenv("XMEM_PART", "a,b,c", 1);
    assert(xmem::parts() == std::vector<std::string>({"a", "b", "c"}) && xmem::env_list("XMEM_NVME").empty());
    setenv("XMEM_QID", "9,9", 1);
    assert(xmem::env_list("XMEM_QID", 2).size() == 2);
    assert(throws<std::runtime_error>([] { xmem::env_list("XMEM_QID", 1); }, "XMEM_QID"));
    unsetenv("XMEM_QID");
    unsetenv("XMEM_QUEUES");
    assert(xmem::queues_per_drive(1) == 8 && xmem::queues_per_drive(2) == 8 && xmem::queues_per_drive(3) == 5);
    for (const char* bad : {"0", "9", "2147483652", "x", "", " 4", "+4", "-1", "4x", "0x", "010", "18446744073709551616"}) {
        setenv("XMEM_QUEUES", bad, 1);
        assert(throws<std::runtime_error>([] { xmem::queues_per_drive(2); }, "XMEM_QUEUES"));
    }
    setenv("XMEM_QUEUES", "8", 1);
    assert(xmem::queues_per_drive(2) == 8);
    uint64_t x = 0;
    assert(xmem::to_u64("0X10", x) && x == 16 && xmem::to_u64("18446744073709551615", x) && x == ~0ull);
    setenv("XMEM_QUEUES", "0x4", 1);
    assert(xmem::queues_per_drive(2) == 4);  // decimal or 0x, as XMEM_PATHS numbers; 010 above is ten, not octal 8
    for (const char* bad : {"a/b", "..", ".", "../nvme0n1"}) {  // names leave /sys/class/block and /dev
        setenv("XMEM_PART", bad, 1);
        assert(throws<std::runtime_error>([] { xmem::parts(); }, "XMEM_PART"));
    }
    uint32_t id = 0;
    assert(xmem::pci_id("0000:03:00.0", id) && id == 3u << 8 && xmem::pci_id("10000", id) == false);
    for (const char* bad : {"0000:03:00.0/../x", "0000:03:00", "0000:03:20.0", "0000:03:00.8", "0000:100:00.0", "", " 0:3:0.0", "-1:3:0.0"})
        assert(!xmem::pci_id(bad, id));
    unsetenv("XMEM_QUEUES"), unsetenv("XMEM_PART");
    // drive_options: what device reads, for callers that set no variables; unset numbers stay unset (the defaults)
    setenv("XMEM_PART", "p1,p2", 1), setenv("XMEM_QUEUES", "0", 1);
    const xmem::drive_options o = xmem::drive_options::from_env();
    assert(o.parts.size() == 2 && o.queues == 0u && !o.page && o.nvme.empty());
    assert(throws<std::runtime_error>([&] { xmem::checked_queues(o.queues, 2); }, "XMEM_QUEUES"));  // 0 set is refused
    assert(xmem::checked_queues(std::nullopt, 2) == 8);
    assert(throws<std::runtime_error>([] { xmem::checked_parts({"a", ""}); }, "XMEM_PART"));
    unsetenv("XMEM_QUEUES"), unsetenv("XMEM_PART");

    auto p = xmem::parse_paths("emu:page=8192,slots=16;;other");
    assert(p.size() == 2 && p[0].first == "emu" && p[0].second.at("page") == "8192" && p[0].second.size() == 2);
    assert(p[1].first == "other" && p[1].second.empty());
    assert(xmem::parse_paths("").empty() && xmem::parse_paths(";;").empty());
    for (const char* bad : {":page=1", "emu:page", "emu:=1", "emu:page=1,page=2"})
        assert(throws<std::invalid_argument>([&] { xmem::parse_paths(bad); }));

    assert(throws<std::invalid_argument>([] { xmem::open_path("nvme9", {}); }, "registered: ") &&
           xmem::path_type_names().find("emu") != std::string::npos);
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"pgae", "4096"}}); }, "unknown key(s) pgae"));
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", "4k"}}); }));
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", "-1"}}); }));
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"slots", "0"}}); }));
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"slots", "4294967296"}}); }));

    auto u = xmem::parse_uses("ssd:emu+dimm:0*2");
    assert(u.size() == 2 && u[0].resource == "ssd:emu" && u[0].per_byte == 1 && u[1].resource == "dimm:0" && u[1].per_byte == 2);
    assert(throws<std::invalid_argument>([] { xmem::parse_uses("dimm:0*0"); }));
    assert(throws<std::invalid_argument>([] { xmem::parse_uses("dimm:0*x"); }));
    for (const char* bad : {"a++b", "+a", "a+", "*2", ""})
        assert(throws<std::invalid_argument>([&] { xmem::parse_uses(bad); }));
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", ""}}); }));
    xmem::config num = {{"a", "010"}, {"b", "0x10"}};
    assert(xmem::take_u64(num, "a", 0) == 10 && xmem::take_u64(num, "b", 0) == 16);  // decimal or 0x, never octal
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", " 1"}}); }));
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", "18446744073709551616"}}); }));
    assert(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"pages", "0x8000000000000"}, {"page", "65536"}}); }));

    // every fail_every-th move of the instance fails and leaves its slot alone; the next round still works
    auto e = xmem::open_path("emu", {{"pages", "64"}, {"slots", "16"}, {"batch", "10"}, {"fail_every", "3"}});
    assert(e->wait() == 0);
    std::vector<xmem::move> m;
    for (uint32_t i = 0; i < 10; i++)
        m.push_back({i, i});
    e->slots()[2 * 4096] = 0x5a;  // move 3 (slot 2) fails: stays 0x5a; slot 0 reads page 0 (zeros)
    e->slots()[0] = 0x5a;
    e->read(m.data(), m.size());
    assert(e->wait() == 3 && e->slots()[2 * 4096] == 0x5a && e->slots()[0] == 0);
    e->read(m.data(), m.size());
    assert(e->wait() == 3);  // moves 12, 15, 18 of the instance

    // a written page twice in one round is refused; read twice into two slots is fine
    const xmem::move dup[2] = {{5, 0}, {5, 1}};
    assert(throws<std::invalid_argument>([&] { dynamic_cast<xmem::writable&>(*e).write(dup, 2); }));
    e->read(dup, 2);
    e->wait();

    // latency, then the bandwidth limit: 32 pages of 4 KiB at 100 MB/s take 1.31 ms more
    auto slow = xmem::open_path("emu", {{"pages", "64"}, {"batch", "32"}, {"lat_ns", "20000000"}, {"mbps", "100"}});
    std::vector<xmem::move> s;
    for (uint32_t i = 0; i < 32; i++)
        s.push_back({i, i});
    const double t0 = xmem::steady_seconds();
    slow->read(s.data(), s.size());
    assert(xmem::steady_seconds() - t0 < 0.010);  // returned without waiting for the round
    assert(slow->wait() == 0);
    assert(slow->done() - t0 >= 0.020 + 32 * 4096 / 100e6 && slow->done() - t0 < 1.0);
    std::puts("paths ok");
}
