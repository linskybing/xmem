// PCIe routes and resource ids (xmem/topology.h) on fake sysfs trees; no device.
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "fake_sysfs.h"
#include "xmem/topology.h"

using ids = std::vector<std::string>;

static ids route(const fake_sysfs& s, const std::string& from, const std::string& to)
{
    ids out;
    for (const auto& u : xmem::topology::route(s.root(), from, to))
        out.push_back(u.resource);
    return out;
}

static int run()
{
    // a GPU and an SSD on two root ports (one host bridge)
    fake_sysfs flat;
    flat.device("pci0000:00/0000:00:01.1/0000:01:00.0");
    flat.device("pci0000:00/0000:00:01.4/0000:02:00.0");
    CK((route(flat, "0000:02:00.0", "0000:01:00.0") == ids{"pcie/up:0000:02:00.0", "pcie/down:0000:01:00.0"}));
    CK((route(flat, "", "0000:01:00.0") == ids{"pcie/down:0000:01:00.0"}));
    CK((route(flat, "0000:01:00.0", "") == ids{"pcie/up:0000:01:00.0"}));
    CK(route(flat, "0000:01:00.0", "0000:01:00.0").empty());
    CK((route(flat, "0000:00:01.1", "0000:01:00.0") == ids{"pcie/down:0000:01:00.0"}));  // from the root port itself
    CK(route(flat, "0000:00:01.1", "").empty());                                          // a root port has no link
    CK(xmem::topology::chain(flat.root(), "0000:01:00.0").size() == 2);

    // two devices under one switch (their route skips the switch's upstream link), a device under another root port
    fake_sysfs sw;
    const std::string rp = "pci0000:40/0000:40:01.1/0000:41:00.0/";
    sw.device(rp + "0000:42:00.0/0000:43:00.0");  // GPU
    sw.device(rp + "0000:42:01.0/0000:44:00.0");  // SSD
    sw.device("pci0000:40/0000:40:01.2/0000:45:00.0");  // NIC
    CK((route(sw, "0000:44:00.0", "0000:43:00.0") ==
            ids{"pcie/up:0000:44:00.0", "pcie/up:0000:42:01.0", "pcie/down:0000:42:00.0", "pcie/down:0000:43:00.0"}));
    CK((route(sw, "0000:45:00.0", "0000:43:00.0") ==
            ids{"pcie/up:0000:45:00.0", "pcie/down:0000:41:00.0", "pcie/down:0000:42:00.0", "pcie/down:0000:43:00.0"}));
    CK((route(sw, "", "0000:44:00.0") == ids{"pcie/down:0000:41:00.0", "pcie/down:0000:42:01.0", "pcie/down:0000:44:00.0"}));
    CK((route(sw, "0000:42:00.0", "0000:43:00.0") == ids{"pcie/down:0000:43:00.0"}));  // a port to its child

    for (const char* bad : {"0000:99:00.0", "gpu", "0000:41:00.00"}) {
        bool threw = false;
        try {
            route(sw, bad, "");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CK(threw);
    }
    std::puts("topology ok");
    return 0;
}

int main()
{
    try {
        return run();
    } catch (const std::exception& e) {
        fprintf(stderr, "topology: %s\n", e.what());
        return 1;
    }
}
