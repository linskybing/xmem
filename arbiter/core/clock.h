// The arbiter programs' clocks, and pacing by them.
#pragma once
#include <time.h>

#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace xmem::arbiter::cli {

inline double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline uint64_t mono_ns()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// CPU time of a thread (CLOCK_THREAD_CPUTIME_ID: the caller; pthread_getcpuclockid: another thread).
inline double thread_cpu_s(clockid_t c)
{
    timespec ts{};
    if (clock_gettime(c, &ts)) throw std::runtime_error("clock_gettime(thread CPU clock) failed");
    return static_cast<double>(ts.tv_sec) + ts.tv_nsec / 1e9;
}

// Pacing as arb_tenant's ARB_RATE_GBPS: item k is not sent before t0 + k x gap_ns (gap_ns 0: unpaced).
inline bool not_yet(double now, double t0, uint64_t k, double gap_ns) { return gap_ns > 0 && now < t0 + double(k) * gap_ns; }

}  // namespace xmem::arbiter::cli
