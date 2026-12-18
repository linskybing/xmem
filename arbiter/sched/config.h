// Arbiter configuration from a text file: one setting per line, '#' starts a comment.
//   depth N | bytes_only 0|1 | lending 0|1 | static_partition 0|1 | reserve 0|1 | reserve_inflight 0|1 | window_ns X | device_rate X | calibrate 0|1 |
//   ewma_alpha X | max_ratio X | charge_to_cause 0|1 | fifo 0|1 | inflight_budget_us X
//   class read|write MAX_BYTES C0_NS NS_PER_BYTE     (repeat; the first class matching op and size wins)
#pragma once
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include "sched/wfq.h"

namespace xmem::arbiter {

inline Config parse_config(std::istream& in)
{
    Config c;
    std::string line;
    for (unsigned n = 1; std::getline(in, line); n++) {
        if (auto h = line.find('#'); h != std::string::npos)
            line.erase(h);
        std::istringstream f(line);
        std::string key;
        if (!(f >> key))
            continue;
        auto bad = [&] { throw std::invalid_argument("arbiter config line " + std::to_string(n) + ": " + line); };
        auto flag = [&](bool& b) { int v; if (!(f >> v) || (v != 0 && v != 1)) bad(); b = v; };
        if (key == "depth") { if (!(f >> c.depth) || !c.depth) bad(); }
        else if (key == "bytes_only") flag(c.bytes_only);
        else if (key == "lending") flag(c.lending);
        else if (key == "static_partition") flag(c.static_partition);
        else if (key == "reserve") flag(c.reserve);
        else if (key == "reserve_inflight") flag(c.reserve_inflight);
        else if (key == "calibrate") flag(c.calibrate);
        else if (key == "charge_to_cause") flag(c.charge_to_cause);
        else if (key == "fifo") flag(c.fifo);
        else if (key == "inflight_budget_us") { if (!(f >> c.inflight_budget_ns) || c.inflight_budget_ns < 0) bad(); c.inflight_budget_ns *= 1e3; }
        else if (key == "ewma_alpha") { if (!(f >> c.ewma_alpha) || !(c.ewma_alpha > 0 && c.ewma_alpha <= 1)) bad(); }
        else if (key == "max_ratio") { if (!(f >> c.max_ratio) || !(c.max_ratio == 0 || (c.max_ratio >= 1.0 && std::isfinite(c.max_ratio)))) bad(); }
        else if (key == "window_ns") { if (!(f >> c.window_ns) || !(c.window_ns > 0)) bad(); }
        else if (key == "device_rate") { if (!(f >> c.device_rate) || !(c.device_rate > 0)) bad(); }
        else if (key == "class") {
            std::string op;
            Class k{};
            if (!(f >> op >> k.max_bytes >> k.c0_ns >> k.ns_per_byte) || (op != "read" && op != "write") ||
                k.c0_ns < 0 || k.ns_per_byte < 0)
                bad();
            k.op = op == "read" ? xmem::NVME_READ : xmem::NVME_WRITE;
            c.classes.push_back(k);
        } else
            bad();
        std::string extra;
        if (f >> extra)
            bad();
    }
    if (c.classes.empty())
        throw std::invalid_argument("arbiter config: no class");
    return c;
}

}  // namespace xmem::arbiter
