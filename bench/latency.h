// Per-request latency of the benchmarks: samples in microseconds, kept in a store sized before the timed window (so
// nothing grows inside it), summarised as p50 / p99 / p99.9 and optionally written raw. Every benchmark here runs a
// closed loop (a request goes out when an earlier one completes), so a stall delays the requests behind it instead of
// adding to their latency: the percentiles understate the tail an open-loop client would see (coordinated omission).
//   XMEM_LAT_SAMPLES   room for one run's samples (default 2^24: 64 MiB); a run that offers more gets nan percentiles
//   XMEM_LAT_DUMP      file for the samples: float32 microseconds, native byte order, in the order recorded (unset: none)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "xmem/options.h"

namespace xmem::bench {

// The sample of rank floor(n * num / den) of v (0-based, at most n - 1; the rule the programs used before), 0 for none;
// reorders v.
template <class T> double quantile(std::vector<T>& v, uint64_t num, uint64_t den)
{
    if (v.empty()) return 0;
    const auto at = v.begin() + std::min<uint64_t>(v.size() - 1, v.size() * num / den);
    std::nth_element(v.begin(), at, v.end());
    return double(*at);
}

inline size_t sample_room() { return env_u64("XMEM_LAT_SAMPLES", size_t{1} << 24, 1, size_t{1} << 32); }

// One run's samples: room fixed at construction, filled in order; n counts every sample offered, kept or not.
struct samples {
    std::vector<float> v;
    uint64_t n = 0;
    explicit samples(size_t room) : v(room) {}  // zero-filled now: no page is first touched in the timed window
    void add(float us) { if (n < v.size()) v[n] = us; n++; }
    bool full() const { return n > v.size(); }
};

struct pct { double p50, p99, p999; };

// s's samples written raw to path, float32 in the order recorded; false, and nothing written, when s overflowed (the kept
// samples are only the start of the run).
inline bool write_raw(samples& s, const std::string& path)
{
    if (s.full()) return false;
    s.v.resize(s.n);
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot open " + path);
    const bool ok = fwrite(s.v.data(), sizeof(float), s.v.size(), f) == s.v.size();
    if (fclose(f) || !ok) throw std::runtime_error("cannot write " + path);
    return true;
}

// The percentiles of s, after its samples are written raw to dump unless it is empty. When s overflowed they are nan and
// nothing is written; the rest of a program's line stays valid.
inline pct summarize(samples& s, const std::string& dump)
{
    if (s.full()) {
        fprintf(stderr, "latency store full: %llu samples for room %zu; percentiles nan, raise XMEM_LAT_SAMPLES\n",
                (unsigned long long) s.n, s.v.size());
        return {NAN, NAN, NAN};
    }
    s.v.resize(s.n);
    if (!dump.empty()) write_raw(s, dump);
    return {quantile(s.v, 1, 2), quantile(s.v, 99, 100), quantile(s.v, 999, 1000)};
}

}  // namespace xmem::bench
