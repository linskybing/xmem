// What the arbiter's programs share beyond xmem/options.h's checked numbers: a clock and CPU pinning.
#pragma once
#include <pthread.h>
#include <sched.h>

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/options.h"

namespace xmem::arbiter::cli {

inline double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Pacing as arb_tenant's ARB_RATE_GBPS: item k is not sent before t0 + k x gap_ns (gap_ns 0: unpaced).
inline bool not_yet(double now, double t0, uint64_t k, double gap_ns) { return gap_ns > 0 && now < t0 + double(k) * gap_ns; }

#ifdef __linux__  // CPU affinity is Linux's; the clock also serves the host-only benchmark elsewhere
// The calling thread on cpu.
inline void pin_to(unsigned cpu)
{
    cpu_set_t m;
    CPU_ZERO(&m);
    CPU_SET(cpu, &m);
    if (cpu >= CPU_SETSIZE || pthread_setaffinity_np(pthread_self(), sizeof m, &m))
        throw std::runtime_error("cannot pin a thread to CPU " + std::to_string(cpu));
}

// CPUs for n pinned threads: the comma-separated list in env name, else the last n CPUs this process may run on.
inline std::vector<unsigned> cpus(const char* name, size_t n)
{
    std::vector<unsigned> v;
    if (!env_str(name).empty()) {
        for (const std::string& s : env_list(name))
            v.push_back(u64_in(s, name, 0, CPU_SETSIZE - 1));
    } else {
        cpu_set_t m;
        CPU_ZERO(&m);
        if (sched_getaffinity(0, sizeof m, &m))
            throw std::runtime_error("sched_getaffinity");
        for (int c = CPU_SETSIZE - 1; c >= 0 && v.size() < n; c--)
            if (CPU_ISSET(c, &m))
                v.insert(v.begin(), c);
    }
    if (v.size() < n)
        throw std::runtime_error(std::string(name) + ": " + std::to_string(n) + " CPUs needed, " + std::to_string(v.size()) +
                                 " given or allowed");
    return v;
}
#endif

}  // namespace xmem::arbiter::cli
