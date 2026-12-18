// What the arbiter's programs share beyond xmem/options.h's checked numbers: a clock, pacing, an idle wait and CPU pinning.
#pragma once
#include <pthread.h>
#include <sched.h>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xmem/options.h"

namespace xmem::arbiter::cli {

inline double now_ns() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Pacing as arb_tenant's ARB_RATE_GBPS: item k is not sent before t0 + k x gap_ns (gap_ns 0: unpaced).
inline bool not_yet(double now, double t0, uint64_t k, double gap_ns) { return gap_ns > 0 && now < t0 + double(k) * gap_ns; }

// A polling thread's idle wait for rings no host event announces (GPU stream writes): after spin_ns of polls without
// work it sleeps at most nap_ns per poll, never past the caller's deadline; work restarts the spin. nap_ns 0: off.
// Construct it on the thread that polls (it sets that thread's timer slack).
class IdleWait {
public:
    static constexpr unsigned long NAP_TIMER_SLACK_NS = 1000;
    IdleWait(double nap_ns, double spin_ns) : nap_ns_(nap_ns), spin_ns_(spin_ns), last_work_(now_ns())
    {
#ifdef __linux__
        if (nap_ns_ > 0) prctl(PR_SET_TIMERSLACK, NAP_TIMER_SLACK_NS, 0UL, 0UL, 0UL);  // the default 50 us would outlast short naps
#endif
    }
    bool on() const { return nap_ns_ > 0; }
    // ns to sleep after a poll at now_ns (0: none); deadline() is called only when a nap is due.
    template <class Deadline>
    double nap(bool worked, double now_ns, Deadline&& deadline)
    {
        if (nap_ns_ <= 0) return 0;
        if (worked) {
            last_work_ = now_ns;
            return 0;
        }
        return now_ns - last_work_ < spin_ns_ ? 0 : std::max(0.0, std::min(nap_ns_, deadline() - now_ns));
    }
    // Sleeps as nap() says; true if it slept.
    template <class Deadline>
    bool after_poll(bool worked, double now_ns, Deadline&& deadline)
    {
        const double ns = nap(worked, now_ns, deadline);
        if (ns <= 0) return false;
        std::this_thread::sleep_for(std::chrono::duration<double, std::nano>(ns));
        return true;
    }

private:
    double nap_ns_, spin_ns_, last_work_;
};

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
