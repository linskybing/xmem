// What the arbiter's programs share: a clock, checked numbers from the environment and the command line, CPU pinning.
#pragma once
#include <pthread.h>
#include <sched.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "xmem/drives.h"

namespace xmem::arbiter::cli {

inline const char* prog = "arbiter";  // the program's name, for messages
[[noreturn]] inline void die(const std::string& s) { fprintf(stderr, "%s: %s\n", prog, s.c_str()); exit(1); }
inline double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// s as an unsigned number in [lo, hi], else the program stops naming what.
inline uint64_t u64_in(const std::string& s, const char* what, uint64_t lo, uint64_t hi)
{
    uint64_t v;
    if (!to_u64(s, v) || v < lo || v > hi)
        die(std::string(what) + " must be a number from " + std::to_string(lo) + " to " + std::to_string(hi) + ": " + s);
    return v;
}
// s as a finite number >= lo.
inline double f64_from(const std::string& s, const char* what, double lo)
{
    double v;
    if (!to_f64(s, v) || v < lo)
        die(std::string(what) + " must be a number >= " + std::to_string(lo) + ": " + s);
    return v;
}
inline uint64_t env_in(const char* name, uint64_t def, uint64_t lo, uint64_t hi)
{
    const char* s = getenv(name);
    return s ? u64_in(s, name, lo, hi) : def;
}
inline double env_f64(const char* name, double def, double lo)
{
    const char* s = getenv(name);
    return s ? f64_from(s, name, lo) : def;
}

// The calling thread on cpu, or the program stops.
inline void pin_to(unsigned cpu)
{
    cpu_set_t m;
    CPU_ZERO(&m);
    CPU_SET(cpu, &m);
    if (cpu >= CPU_SETSIZE || pthread_setaffinity_np(pthread_self(), sizeof m, &m))
        die("cannot pin a thread to CPU " + std::to_string(cpu));
}
// CPUs for n pinned threads: the comma-separated list in env name, else the last n CPUs this process may run on.
inline std::vector<unsigned> cpus(const char* name, size_t n)
{
    std::vector<unsigned> v;
    if (getenv(name)) {
        for (const std::string& s : env_list(name))
            v.push_back(u64_in(s, name, 0, CPU_SETSIZE - 1));
    } else {
        cpu_set_t m;
        CPU_ZERO(&m);
        if (sched_getaffinity(0, sizeof m, &m))
            die("sched_getaffinity");
        for (int c = CPU_SETSIZE - 1; c >= 0 && v.size() < n; c--)
            if (CPU_ISSET(c, &m))
                v.insert(v.begin(), c);
    }
    if (v.size() < n)
        die(std::string(name) + ": " + std::to_string(n) + " CPUs needed, " + std::to_string(v.size()) + " given or allowed");
    return v;
}

}  // namespace xmem::arbiter::cli
