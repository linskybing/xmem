// xmem::topology: the PCIe links a byte crosses, from a sysfs tree. The sysfs root is an argument (the real one is
// "/sys"; tests pass a fake tree). A device's link is the one between its parent bridge and it; a root port has none.
// Resource ids: "pcie/up:<bdf>" (that link, toward the root complex) and "pcie/down:<bdf>" (toward the device).
#pragma once

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/paths/path.h"

namespace xmem::topology {

inline bool is_bdf(const std::string& s)  // dddd:bb:dd.f
{
    if (s.size() != 12 || s[4] != ':' || s[7] != ':' || s[10] != '.')
        return false;
    for (size_t i = 0; i < s.size(); i++)
        if (i != 4 && i != 7 && i != 10 && !std::isxdigit(static_cast<unsigned char>(s[i])))
            return false;
    return true;
}

// The PCI devices from the root port down to bdf.
inline std::vector<std::string> chain(const std::filesystem::path& sysfs, const std::string& bdf)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path devices = fs::canonical(sysfs / "devices", ec), real = fs::canonical(sysfs / "bus/pci/devices" / bdf, ec);
    std::vector<std::string> c;
    if (!ec)
        for (const auto& part : real.lexically_relative(devices))
            if (is_bdf(part.string()))
                c.push_back(part.string());
    if (ec || c.empty() || c.back() != bdf)
        throw std::invalid_argument("xmem: no PCI device \"" + bdf + "\" under " + sysfs.string());
    return c;
}

// Every link once, in order, from `from` up to the lowest common ancestor and down to `to`; "" is the root complex
// (host memory). Two devices under one switch never reach the root port's link.
inline std::vector<use> route(const std::filesystem::path& sysfs, const std::string& from, const std::string& to)
{
    const auto a = from.empty() ? std::vector<std::string>{} : chain(sysfs, from);
    const auto b = to.empty() ? std::vector<std::string>{} : chain(sysfs, to);
    size_t common = 0;
    while (common < a.size() && common < b.size() && a[common] == b[common])
        common++;
    const size_t first = std::max<size_t>(common, 1);  // index 0 is a root port: no link above it
    std::vector<use> links;
    for (size_t i = a.size(); i > first;)
        links.push_back({"pcie/up:" + a[--i], 1});
    for (size_t i = first; i < b.size(); i++)
        links.push_back({"pcie/down:" + b[i], 1});
    return links;
}

}  // namespace xmem::topology
