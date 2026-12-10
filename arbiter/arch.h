// Architecture-specific bitwise primitives, CPU hints, and a low-overhead hardware monotonic clock with startup cost gating.
#pragma once
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace xmem::arbiter::arch {

inline unsigned ctz64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_ctzll(x)); }

inline unsigned clz32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_clz(x)); }

inline constexpr uint64_t blsr64(uint64_t x) noexcept { return x & (x - 1ull); }

inline constexpr size_t next_pow2(size_t n) noexcept
{
    if (n <= 1) return 1;
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

inline void cpu_relax() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

inline void prefetch_r(const void* p) noexcept { __builtin_prefetch(p, 0, 3); }

class FastClock {
public:
    static const FastClock& instance() noexcept
    {
        static const FastClock clk;
        return clk;
    }

    bool hw() const noexcept { return use_hw_; }
    double hw_call_ns() const noexcept { return hw_call_ns_; }
    double steady_call_ns() const noexcept { return steady_call_ns_; }

    uint64_t ticks() const noexcept { return use_hw_ ? read_raw_ticks() : steady_ns_u64(); }

    uint64_t ns_to_ticks(double ns) const noexcept
    {
        if (ns <= 0.0) return 0;
        const double raw = use_hw_ ? (ns * ticks_per_ns_) : ns;
        return raw >= double(UINT64_MAX) ? UINT64_MAX : static_cast<uint64_t>(raw);
    }

    double ticks_to_ns_delta(uint64_t dt) const noexcept { return use_hw_ ? static_cast<double>(dt) * ns_per_tick_ : static_cast<double>(dt); }

    double to_ns(uint64_t t) const noexcept
    {
        if (!use_hw_) return static_cast<double>(t);
        if (t >= t0_ticks_) return t0_ns_ + static_cast<double>(t - t0_ticks_) * ns_per_tick_;
        return t0_ns_ - static_cast<double>(t0_ticks_ - t) * ns_per_tick_;
    }

    double now_ns() const noexcept { return to_ns(ticks()); }

private:
    static uint64_t steady_ns_u64() noexcept
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static uint64_t read_raw_ticks() noexcept
    {
#if defined(__aarch64__) || defined(_M_ARM64)
        uint64_t v = 0;
        asm volatile("mrs %0, cntvct_el0" : "=r"(v) :: "memory");
        return v;
#elif defined(__x86_64__) || defined(_M_X64)
        uint32_t lo = 0, hi = 0;
        asm volatile("rdtsc" : "=a"(lo), "=d"(hi) :: "memory");
        return (static_cast<uint64_t>(hi) << 32) | lo;
#else
        return steady_ns_u64();
#endif
    }

    FastClock() noexcept
    {
        static constexpr unsigned BENCH_ITERS = 10000;
        uint64_t acc = 0;
        const uint64_t s_a = steady_ns_u64();
        for (unsigned i = 0; i < BENCH_ITERS; ++i) acc += steady_ns_u64();
        const uint64_t s_b = steady_ns_u64();
        steady_call_ns_ = static_cast<double>(s_b > s_a ? (s_b - s_a) : 1) / BENCH_ITERS;

#if defined(__aarch64__) || defined(_M_ARM64)
        uint64_t freq = 0;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
        const uint64_t h_a = steady_ns_u64();
        for (unsigned i = 0; i < BENCH_ITERS; ++i) acc += read_raw_ticks();
        const uint64_t h_b = steady_ns_u64();
        hw_call_ns_ = static_cast<double>(h_b > h_a ? (h_b - h_a) : 1) / BENCH_ITERS;
        if (freq > 0) {
            ns_per_tick_ = 1e9 / static_cast<double>(freq);
            ticks_per_ns_ = static_cast<double>(freq) / 1e9;
            t0_ticks_ = read_raw_ticks();
            t0_ns_ = static_cast<double>(steady_ns_u64());
            use_hw_ = true;
        }
#elif defined(__x86_64__) || defined(_M_X64)
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        const unsigned max_ext = __get_cpuid_max(0x80000000u, nullptr);
        bool inv_tsc = false;
        if (max_ext >= 0x80000007u && __get_cpuid(0x80000007u, &eax, &ebx, &ecx, &edx))
            inv_tsc = (edx & (1u << 8)) != 0;
        const bool hypervisor = __get_cpuid(1u, &eax, &ebx, &ecx, &edx) && ((ecx & (1u << 31)) != 0);

        const uint64_t h_a = steady_ns_u64();
        for (unsigned i = 0; i < BENCH_ITERS; ++i) acc += read_raw_ticks();
        const uint64_t h_b = steady_ns_u64();
        hw_call_ns_ = static_cast<double>(h_b > h_a ? (h_b - h_a) : 1) / BENCH_ITERS;

        if ((inv_tsc || hypervisor) && hw_call_ns_ < steady_call_ns_) {
            const uint64_t s0 = steady_ns_u64();
            const uint64_t r0 = read_raw_ticks();
            uint64_t s1 = 0;
            while ((s1 = steady_ns_u64()) - s0 < 2500000ull) cpu_relax();
            const uint64_t r1 = read_raw_ticks();
            uint64_t s2 = 0;
            while ((s2 = steady_ns_u64()) - s1 < 2500000ull) cpu_relax();
            const uint64_t r2 = read_raw_ticks();
            if (s1 > s0 && s2 > s1 && r1 > r0 && r2 > r1) {
                const double rate1 = static_cast<double>(s1 - s0) / static_cast<double>(r1 - r0);
                const double rate2 = static_cast<double>(s2 - s1) / static_cast<double>(r2 - r1);
                const double min_r = rate1 < rate2 ? rate1 : rate2;
                if (min_r > 0.0 && std::abs(rate1 - rate2) <= 0.02 * min_r) {
                    ns_per_tick_ = static_cast<double>(s2 - s0) / static_cast<double>(r2 - r0);
                    ticks_per_ns_ = 1.0 / ns_per_tick_;
                    t0_ticks_ = r2;
                    t0_ns_ = static_cast<double>(s2);
                    use_hw_ = true;
                }
            }
        }
#endif
        asm volatile("" : "+r"(acc));
    }

    bool use_hw_ = false;
    double ns_per_tick_ = 1.0;
    double ticks_per_ns_ = 1.0;
    double hw_call_ns_ = 0.0;
    double steady_call_ns_ = 0.0;
    uint64_t t0_ticks_ = 0;
    double t0_ns_ = 0.0;
};

}  // namespace xmem::arbiter::arch
