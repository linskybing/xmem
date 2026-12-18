// The path registry and configuration parsing (xmem/paths/registry.h, xmem/options.h) and the emu path's faults and pacing; no device.
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

#include "../check.h"
#include "../fake_sysfs.h"
#include "xmem/options.h"
#include "xmem/paths/emu.h"
#include "xmem/main.h"

constexpr size_t SLOT = 4096;  // emu path's page size by default

// options::parse over a table of variables.
static xmem::options parsed(const std::map<std::string, std::string>& vars)
{
    return xmem::options::parse([&](const char* name) {
        const auto it = vars.find(name);
        return it == vars.end() ? std::nullopt : std::optional<std::string>(it->second);
    });
}

template <class E, class F> static bool throws(F&& f, const char* text = "")
{
    try {
        f();
    } catch (const E& e) {
        return std::string(e.what()).find(text) != std::string::npos;
    }
    return false;
}

static int run()
{
    // options: every variable checked by name when parsed (from a table here: the test's environment is not changed)
    for (const char* bad : {"", ",b", "a,,b", "a,", "a,b,c,d,e,f,g,h,i"})
        CK(throws<std::runtime_error>([&] { parsed({{"XMEM_PART", bad}}); }, "XMEM_PART"));
    CK(parsed({}).drives.parts.empty() && !parsed({}).emu && parsed({}).paths.empty());  // no SSD
    CK(throws<std::runtime_error>([] { xmem::checked_parts({}); }, "XMEM_PART"));
    CK(parsed({{"XMEM_PART", "a,b,c"}}).drives.parts == std::vector<std::string>({"a", "b", "c"}) &&
       parsed({{"XMEM_PART", "a,b,c"}}).drives.nvme.empty());
    CK(xmem::items("XMEM_QID", "9,9", 2).size() == 2);
    CK(throws<std::runtime_error>([] { xmem::items("XMEM_QID", "9,9", 1); }, "XMEM_QID"));
    CK(xmem::checked_queues(std::nullopt, 1) == 8 && xmem::checked_queues(std::nullopt, 2) == 8 &&
       xmem::checked_queues(std::nullopt, 3) == 5 && xmem::checked_queues(32, 1) == 32 && xmem::checked_queues(4, 8) == 4);
    CK(throws<std::runtime_error>([] { xmem::checked_queues(33, 1); }, "1 to 32"));
    for (const char* bad : {"0", "17", "2147483652", "x", "", " 4", "+4", "-1", "4x", "0x", "017", "18446744073709551616"})
        CK(throws<std::runtime_error>([&] { parsed({{"XMEM_PART", "a,b"}, {"XMEM_QUEUES", bad}}); }, "XMEM_QUEUES"));
    CK(parsed({{"XMEM_PART", "a,b"}, {"XMEM_QUEUES", "8"}}).drives.queues == 8u);
    CK(!parsed({}).drives.stream_queues);
    CK(parsed({{"XMEM_PART", "a,b"}, {"XMEM_STREAM_QUEUES", "2"}}).drives.stream_queues == 2u);
    CK(xmem::checked_stream_queues(std::nullopt, 8) == 0 && xmem::checked_stream_queues(3, 8) == 3);
    for (const char* bad : {"x", "", "-1", "65536"})
        CK(throws<std::runtime_error>([&] { parsed({{"XMEM_PART", "a"}, {"XMEM_QUEUES", "1"}, {"XMEM_STREAM_QUEUES", bad}}); },
                                      "XMEM_STREAM_QUEUES"));
    uint64_t x = 0;
    CK(xmem::to_u64("0X10", x) && x == 16 && xmem::to_u64("18446744073709551615", x) && x == ~0ull);
    CK(parsed({{"XMEM_PART", "a,b"}, {"XMEM_QUEUES", "0x4"}}).drives.queues == 4u);  // decimal or 0x; 017 above is seventeen
    for (const char* bad : {"a/b", "..", ".", "../nvme0n1"})  // names leave /sys/class/block and /dev
        CK(throws<std::runtime_error>([&] { parsed({{"XMEM_PART", bad}}); }, "XMEM_PART"));
    CK(throws<std::runtime_error>([] { parsed({{"XMEM_PART", "a"}, {"XMEM_EMU", "1"}}); }, "not both"));
    CK(parsed({{"XMEM_EMU", "1"}}).emu && !parsed({{"XMEM_EMU", "0"}}).emu);
    for (const char* bad : {"2", "yes", ""})
        CK(throws<std::runtime_error>([&] { parsed({{"XMEM_EMU", bad}}); }, "XMEM_EMU"));
    for (const char* bad : {"1000", "256", "131072", "x"})
        CK(throws<std::runtime_error>([&] { parsed({{"XMEM_PAGE", bad}}); }, "XMEM_PAGE"));
    CK(parsed({{"XMEM_PAGE", "8192"}}).drives.page == 8192u && xmem::page_shift_of(8192) == 13 &&
       xmem::page_shift_of(std::nullopt) == 12);
    CK(parsed({{"XMEM_PATHS", "emu:page=8192"}}).paths == "emu:page=8192");
    // drive_options: what device takes; unset numbers stay unset (the defaults); a set 0 is refused by name
    const xmem::drive_options o = parsed({{"XMEM_PART", "p1,p2"}}).drives;
    CK(o.parts.size() == 2 && !o.queues && !o.page && o.nvme.empty() && o.dev.empty());
    CK(parsed({{"XMEM_DEV", "/dev/xmem-a"}}).drives.dev == "/dev/xmem-a");
    CK(throws<std::runtime_error>([] { parsed({{"XMEM_PART", "p1,p2"}, {"XMEM_QUEUES", "0"}}); }, "XMEM_QUEUES"));
    CK(throws<std::runtime_error>([] { xmem::checked_parts({"a", ""}); }, "XMEM_PART"));
    uint32_t id = 0;
    CK(xmem::pci_id("0000:03:00.0", id) && id == 3u << 8 && xmem::pci_id("10000", id) == false);
    for (const char* bad : {"0000:03:00.0/../x", "0000:03:00", "0000:03:20.0", "0000:03:00.8", "0000:100:00.0", "", " 0:3:0.0", "-1:3:0.0",
                            "0:1:0.0", "0000: 01:00.0", "0000:+1:00.0", "0000:0x1:00.0", "0000:01:00.0 "})
        CK(!xmem::pci_id(bad, id));
    {  // probe: a namespace, its partition, a multipath head; the controller must be the namespace's
        namespace fs = std::filesystem;
        fake_sysfs s;
        const fs::path r = s.root();
        const auto put = [&](const fs::path& f, const std::string& v) { fs::create_directories(f.parent_path()); std::ofstream(f) << v << "\n"; };
        const auto disk = [&](const fs::path& d, const char* nsid) {
            put(d / "size", "2097152"), put(d / "nsid", nsid), put(d / "queue/logical_block_size", "512");
            put(d / "queue/max_hw_sectors_kb", "128");
        };
        for (const char* c : {"0000:01:00.0", "0000:02:00.0"}) {
            const fs::path ctl = r / "devices/pci0000:00" / c / "nvme" / (c[6] == '1' ? "nvme0" : "nvme1");
            s.device(std::string("pci0000:00/") + c);
            put(ctl / "subsysnqn", c[6] == '1' ? "nqn.a" : "nqn.b");
            fs::create_directory_symlink("../..", ctl / "device");
        }
        const fs::path ns = r / "devices/pci0000:00/0000:01:00.0/nvme/nvme0/nvme0n1";
        disk(ns, "1"), put(ns / "mq/0/x", ""), put(ns / "mq/1/x", ""), fs::create_directory_symlink("..", ns / "device");
        put(ns / "nvme0n1p3/partition", "3"), put(ns / "nvme0n1p3/start", "4096"), put(ns / "nvme0n1p3/size", "1024");
        const fs::path head = r / "devices/virtual/nvme-subsystem/nvme-subsys0";
        put(head / "subsysnqn", "nqn.a"), disk(head / "nvme1n2", "2"), fs::create_directory_symlink("..", head / "nvme1n2/device");
        fs::create_directories(r / "class/block");
        fs::create_directory_symlink(ns, r / "class/block/nvme0n1");
        fs::create_directory_symlink(ns / "nvme0n1p3", r / "class/block/nvme0n1p3");
        fs::create_directory_symlink(head / "nvme1n2", r / "class/block/nvme1n2");
        const std::string sys = r.string();
        auto n = xmem::probe(sys, "nvme0n1", "");
        CK(n.bdf == "0000:01:00.0" && n.pci == 1u << 8 && n.nsid == 1 && n.lba0 == 0 && n.bytes == 2097152ull * 512 &&
               n.lba_bytes == 512 && n.max_transfer == 131072 && n.linux_queues == 2);
        n = xmem::probe(sys, "nvme0n1p3", "0000:01:00.0");
        CK(n.lba0 == 4096 && n.bytes == 1024ull * 512 && n.linux_queues == 2);
        CK(throws<std::runtime_error>([&] { xmem::probe(sys, "nvme0n1p3", "0000:02:00.0"); }, "not its controller"));
        CK(throws<std::runtime_error>([&] { xmem::probe(sys, "nvme1n2", ""); }, "names no controller"));
        CK(throws<std::runtime_error>([&] { xmem::probe(sys, "nvme1n2", "0000:02:00.0"); }, "names no controller"));  // other subsystem
        n = xmem::probe(sys, "nvme1n2", "0000:01:00.0");
        CK(n.bdf == "0000:01:00.0" && n.nsid == 2 && n.linux_queues == -1);
        CK(throws<std::runtime_error>([&] { xmem::probe(sys, "nvme9n9", ""); }, "cannot read"));
    }
    CK(xmem::u64_in("7", "x", 1, 9) == 7 && throws<std::runtime_error>([] { xmem::u64_in("10", "COUNT", 1, 9); }, "COUNT"));
    CK(xmem::f64_in("0.5", "s", 0) == 0.5 && throws<std::runtime_error>([] { xmem::f64_in("-1", "SECONDS", 0); }, "SECONDS"));
    {
        char a0[] = "prog", a1[] = "12", a2[] = "x";
        char* av[] = {a0, a1, a2};
        CK(xmem::arg_u64(3, av, 1, 5, 1, 99) == 12 && xmem::arg_u64(2, av, 2, 5) == 5);  // absent: the default
        CK(throws<std::runtime_error>([&] { xmem::arg_u64(3, av, 2, 5); }, "argument 2"));
    }
    double f = 0;
    CK(xmem::to_f64("2.5", f) && f == 2.5 && xmem::to_f64("1e3", f) && f == 1000);
    for (const char* bad : {"", " 1", "1 ", "1x", "inf", "nan", "1e999"})
        CK(!xmem::to_f64(bad, f));

    auto p = xmem::parse_paths("emu:page=8192,slots=16;;other");
    CK(p.size() == 2 && p[0].first == "emu" && p[0].second.at("page") == "8192" && p[0].second.size() == 2);
    CK(p[1].first == "other" && p[1].second.empty());
    CK(xmem::parse_paths("").empty() && xmem::parse_paths(";;").empty());
    for (const char* bad : {":page=1", "emu:page", "emu:=1", "emu:page=1,page=2"})
        CK(throws<std::invalid_argument>([&] { xmem::parse_paths(bad); }));

    CK(throws<std::invalid_argument>([] { xmem::open_path("nvme9", {}); }, "registered: ") &&
           xmem::path_type_names().find("emu") != std::string::npos);
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"pgae", "4096"}}); }, "unknown key(s) pgae"));
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", "4k"}}); }));
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", "-1"}}); }));
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"slots", "0"}}); }));
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"slots", "4294967296"}}); }));

    auto u = xmem::parse_uses("ssd:emu+dimm:0*2");
    CK(u.size() == 2 && u[0].resource == "ssd:emu" && u[0].per_byte == 1 && u[1].resource == "dimm:0" && u[1].per_byte == 2);
    CK(throws<std::invalid_argument>([] { xmem::parse_uses("dimm:0*0"); }));
    CK(throws<std::invalid_argument>([] { xmem::parse_uses("dimm:0*x"); }));
    CK(throws<std::invalid_argument>([] { xmem::parse_uses("dimm:0*inf"); }));
    for (const char* bad : {"a++b", "+a", "a+", "*2", ""})
        CK(throws<std::invalid_argument>([&] { xmem::parse_uses(bad); }));
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", ""}}); }));
    xmem::config num = {{"a", "010"}, {"b", "0x10"}};
    CK(xmem::take_u64(num, "a", 0) == 10 && xmem::take_u64(num, "b", 0) == 16);  // decimal or 0x, never octal
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", " 1"}}); }));
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"page", "18446744073709551616"}}); }));
    CK(throws<std::invalid_argument>([] { xmem::open_path("emu", {{"pages", "0x8000000000000"}, {"page", "65536"}}); }));

    // every fail_every-th move of the instance fails and leaves its slot alone; the next round still works
    auto e = xmem::open_path("emu", {{"pages", "64"}, {"slots", "16"}, {"batch", "10"}, {"fail_every", "3"}});
    CK(e->wait() == 0);
    std::vector<xmem::move> m;
    for (uint32_t i = 0; i < 10; i++)
        m.push_back({i, i});
    e->slots()[2 * SLOT] = 0x5a;  // move 3 (slot 2) fails: stays 0x5a; slot 0 reads page 0 (zeros)
    e->slots()[0] = 0x5a;
    e->read(m.data(), m.size());
    CK(e->wait() == 3 && e->slots()[2 * SLOT] == 0x5a && e->slots()[0] == 0);
    e->read(m.data(), m.size());
    CK(e->wait() == 3);  // moves 12, 15, 18 of the instance

    // a written page twice in one round is refused; read twice into two slots is fine
    const xmem::move dup[2] = {{5, 0}, {5, 1}};
    CK(throws<std::invalid_argument>([&] { dynamic_cast<xmem::writable&>(*e).write(dup, 2); }));
    e->read(dup, 2);
    e->wait();

    // latency, then the bandwidth limit: 32 pages of 4 KiB at 100 MB/s take 1.31 ms more
    auto slow = xmem::open_path("emu", {{"pages", "64"}, {"batch", "32"}, {"lat_ns", "20000000"}, {"mbps", "100"}});
    std::vector<xmem::move> s;
    for (uint32_t i = 0; i < 32; i++)
        s.push_back({i, i});
    const double t0 = xmem::steady_seconds();
    slow->read(s.data(), s.size());
    CK(xmem::steady_seconds() - t0 < 0.010);  // returned without waiting for the round
    CK(slow->wait() == 0);
    CK(slow->done() - t0 >= 0.020 + 32 * 4096 / 100e6 && slow->done() - t0 < 1.0);

    // partition LBA bounds: valid boundaries, upper out-of-bounds, signed-negative/wraparound, and uninitialized
    {
        constexpr xmem::lba_extent ext{4096, 100, 8};
        CK(ext.contains(0) && ext.contains(99) && ext.lba(0) == 4096 && ext.lba(99) == 4096 + 99ull * 8);
        CK(!ext.contains(100) && !ext.contains(101) && !ext.contains(UINT64_MAX) &&
           !ext.contains(static_cast<uint64_t>(-1LL)));
        constexpr xmem::lba_extent empty{}, no_lbas{4096, 100, 0};
        CK(!empty.contains(0) && !no_lbas.contains(0));
    }
    std::puts("paths ok");
    return 0;
}

int main() { return xmem::guarded("paths", run); }
