// The resource model (xmem/split/model.h) on synthetic hosts built from measured rates; no device. Each case must name
// the resource the research measured as binding. Rates and capacities in bytes per second, one unit = one byte.
#include <cassert>
#include <cstdio>
#include <string>

#include "fake_sysfs.h"
#include "xmem/split/model.h"

using namespace xmem;
using ids = std::vector<std::string>;

template <class F> static bool throws(F&& f, const char* text)
{
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(text) != std::string::npos;
    }
    return false;
}

static split::pair reader(const char* name, int gpu, std::vector<use> uses) { return {name, gpu, std::move(uses)}; }

static std::vector<use> joined(std::vector<use> a, const std::vector<use>& b)
{
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

constexpr long B = 1'000'000'000;

static void single_dimm()  // one DIMM, CPU in place + GPU link: the DIMM binds (28.5 + 23.7 alone, 34.3 together)
{
    fake_sysfs s;
    s.device("pci0000:16/0000:16:01.0/0000:17:00.0");
    split::model m;
    m.pairs = {reader("link", 0, split::link_uses(s.root(), 0, "0000:17:00.0")), reader("cpu", 0, split::cpu_uses(0))};
    split::apply_resources(m, "emu:page=1;resources:dimm:0=34.3e9,cores:0=23.7e9,pcie/down:0000:17:00.0=57e9;"
                              "resources:id=link,rate=28.5e9;resources:id=cpu,rate=23.7e9");
    const split::plan p = split::make_plan(m, 0, B);
    assert(p.binds == ids{"dimm:0"} && p.units[0] + p.units[1] == B);
    assert(std::abs(p.seconds - B / 34.3e9) < 1e-12);
    assert(p.units[0] <= 28.5e9 * p.seconds && p.units[1] <= 23.7e9 * p.seconds);
    // optimal splits run from link = B - 23.7e9 T to 28.5e9 T; the middle is taken
    assert(std::abs(p.units[0] - (B - 23.7e9 * p.seconds + 28.5e9 * p.seconds) / 2) <= 1);
}

static void shared_gpu_link()  // narrow GPU link: the SSD's bytes enter through the GPU's link too, so it adds nothing to the link reader
{
    fake_sysfs s;
    s.device("pci0000:00/0000:00:01.1/0000:01:00.0");  // GPU
    s.device("pci0000:00/0000:00:01.4/0000:02:00.0");  // SSD
    split::model m;
    m.pairs = {reader("link", 0, split::link_uses(s.root(), 0, "0000:01:00.0")),
               reader("ssd", 0, joined({{"ssd:0000:02:00.0", 1}}, topology::route(s.root(), "0000:02:00.0", "0000:01:00.0")))};
    split::apply_resources(m, "resources:dimm:0=50.8e9,pcie/down:0000:01:00.0=13.4e9,pcie/up:0000:02:00.0=7e9,"
                              "ssd:0000:02:00.0=6.64e9;resources:id=link,rate=13.4e9;resources:id=ssd,rate=6.64e9");
    const split::plan p = split::make_plan(m, 0, B);
    assert(p.binds == ids{"pcie/down:0000:01:00.0"});
    assert(std::abs(p.seconds - B / 13.4e9) < 1e-12);  // no gain over the link reader alone
}

static void nic_and_link_reader_on_one_gpu()  // a NIC writing into GPU 2 beside a link reader on GPU2: GPU2's link binds
{
    fake_sysfs s;
    s.device("pci0000:80/0000:80:01.0/0000:86:00.0");  // GPU2
    s.device("pci0000:80/0000:80:03.0/0000:87:00.0");  // GPU3
    s.device("pci0000:80/0000:80:05.0/0000:88:00.0");  // NIC
    split::model m;
    m.pairs = {reader("link2", 2, split::link_uses(s.root(), 1, "0000:86:00.0")),
               reader("rdma2", 2, joined({{"dimm@peer:0", 1}, {"nic:0000:88:00.0", 1}}, topology::route(s.root(), "0000:88:00.0", "0000:86:00.0"))),
               reader("link3", 3, split::link_uses(s.root(), 1, "0000:87:00.0")),
               reader("rdma3", 3, joined({{"dimm@peer:0", 1}, {"nic:0000:88:00.0", 1}}, topology::route(s.root(), "0000:88:00.0", "0000:87:00.0")))};
    split::apply_resources(m, "resources:dimm:1=59e9,dimm@peer:0=59e9,nic:0000:88:00.0=10.3e9,pcie/up:0000:88:00.0=12.5e9,"
                              "pcie/down:0000:86:00.0=12.2e9,pcie/down:0000:87:00.0=12.2e9;"
                              "resources:id=link2,rate=12.2e9;resources:id=rdma2,rate=10.29e9;"
                              "resources:id=link3,rate=12.2e9;resources:id=rdma3,rate=10.29e9");
    const split::plan p = split::make_plan(m, 2, B);
    assert(p.binds == ids{"pcie/down:0000:86:00.0"} && p.units[2] == 0 && p.units[3] == 0);  // GPU3's pairs are untouched
    assert(std::abs(p.seconds - B / 12.2e9) < 1e-12);
    assert(split::make_plan(m, 3, B).binds == ids{"pcie/down:0000:87:00.0"});  // the same pairs, asked per GPU
}

static void limits_and_errors()
{
    split::model m;
    m.pairs = {reader("a", 0, {{"x:0", 1}}), reader("b", 0, {{"y:0", 1}})};
    m.pairs[0].rate = 10, m.pairs[1].rate = 5;
    m.capacity = {{"x:0", 10}, {"y:0", 5}};
    split::plan p = split::make_plan(m, 0, 150);  // independent resources: both full, rates add
    assert(p.units == (std::vector<long>{100, 50}) && p.binds.size() == 2 && std::abs(p.seconds - 10) < 1e-9);
    m.pairs[0].hi = 60;  // a holds 60 units: b takes the rest, the step is longer
    p = split::make_plan(m, 0, 150);
    assert(p.units == (std::vector<long>{60, 90}) && std::abs(p.seconds - 18) < 1e-9 && p.binds == ids{"y:0"});
    m.pairs[0].hi = LONG_MAX, m.pairs[0].grain = 8;
    assert(split::make_plan(m, 0, 150).units[0] % 8 == 0);
    std::swap(m.pairs[0], m.pairs[1]);  // the grain follows the pair, not its place
    assert(split::make_plan(m, 0, 150).units[1] % 8 == 0);
    std::swap(m.pairs[0], m.pairs[1]);
    m.pairs[0].lo = 3, m.pairs[0].hi = 6;  // no whole grain in [3, 6]: the bound nearer the optimum
    assert(split::make_plan(m, 0, 150).units == (std::vector<long>{6, 144}));
    m.pairs[0].lo = 0, m.pairs[0].hi = LONG_MAX;
    m.capacity = {{"x:0", 1e9}, {"y:0", 1e9}};  // only the alone rates limit: nothing binds
    assert(split::make_plan(m, 0, 150).binds.empty());
    m.capacity = {{"x:0", 10}, {"y:0", 5}};
    m.pairs[1].grain = 8;
    assert(throws([&] { split::make_plan(m, 0, 150); }, "grain of 1"));
    m.pairs[1].grain = 1;
    assert(split::make_plan(m, 0, 0).units == (std::vector<long>{0, 0}));

    assert(throws([&] { split::make_plan(m, 1, 10); }, "has 0 pairs"));
    m.pairs[0].hi = 10, m.pairs[1].hi = 10;
    assert(throws([&] { split::make_plan(m, 0, 30); }, "cannot hold"));
    m.pairs[1].hi = LONG_MAX;
    m.capacity.erase("y:0");
    assert(throws([&] { split::make_plan(m, 0, 30); }, "no capacity for y:0"));
    m.capacity["y:0"] = 5, m.pairs[1].rate = 0;
    assert(throws([&] { split::make_plan(m, 0, 30); }, "no alone rate"));
    assert(throws([&] { split::apply_resources(m, "resources:id=zz,rate=1"); }, "no reader"));
    assert(throws([&] { split::apply_resources(m, "resources:id=a,rate=-1"); }, "rate="));
    assert(throws([&] { split::apply_resources(m, "resources:id=a,rate=1,x=2"); }, "rate="));
    assert(throws([&] { split::apply_resources(m, "resources:x:0=5"); }, "repeated"));
    assert(throws([&] { split::apply_resources(m, "resources:z:0=fast"); }, "not a number"));
}

static void entry_skips_resources()
{
    setenv("XMEM_PATHS", "emu:page=8192;resources:dimm:0=1e9;emu", 1);
    const auto e = paths_from_env();
    assert(e.size() == 2 && e[0].first == "emu" && e[1].first == "emu" && paths_spec().find("resources") != std::string::npos);
}

int main()
{
    single_dimm();
    shared_gpu_link();
    nic_and_link_reader_on_one_gpu();
    limits_and_errors();
    entry_skips_resources();
    std::puts("model ok");
}
