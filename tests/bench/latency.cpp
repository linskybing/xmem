// The benchmarks' latency summary (bench/latency.h): quantile ranks, a full store gives nan, the raw dump in order.
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../../bench/latency.h"
#include "../check.h"
#include "xmem/main.h"

using xmem::bench::quantile;

static int run()
{
    std::vector<float> v(1000);
    for (size_t i = 0; i < v.size(); i++) v[i] = float(i + 1);
    std::shuffle(v.begin(), v.end(), std::mt19937(1));
    CK(quantile(v, 1, 2) == 501 && quantile(v, 99, 100) == 991 && quantile(v, 999, 1000) == 1000);
    std::vector<float> ten{10, 9, 8, 7, 6, 5, 4, 3, 2, 1}, one{7}, none;
    CK(quantile(ten, 1, 2) == 6 && quantile(ten, 99, 100) == 10 && quantile(ten, 999, 1000) == 10);
    CK(quantile(one, 1, 2) == 7 && quantile(one, 999, 1000) == 7 && quantile(none, 1, 2) == 0);

    xmem::bench::samples full(2);
    full.add(1), full.add(2), full.add(3);
    CK(full.n == 3 && full.v[1] == 2 && full.full());
    const xmem::bench::pct none_kept = xmem::bench::summarize(full, "");
    CK(std::isnan(none_kept.p50) && std::isnan(none_kept.p99) && std::isnan(none_kept.p999));

    std::string path = xmem::env_str("TMPDIR", "/tmp") + "/xmem-latency-XXXXXX";
    const int fd = mkstemp(path.data());
    CK(fd >= 0);
    close(fd);
    xmem::bench::samples s(8);
    for (float us : {5.f, 1.f, 9.f}) s.add(us);
    const xmem::bench::pct p = xmem::bench::summarize(s, path);
    CK(p.p50 == 5 && p.p99 == 9 && p.p999 == 9 && s.v.size() == 3);
    float raw[4] = {};
    FILE* f = fopen(path.c_str(), "rb");
    CK(f && fread(raw, sizeof(float), 4, f) == 3);  // in the order recorded, only the samples taken
    fclose(f);
    unlink(path.c_str());
    CK(raw[0] == 5 && raw[1] == 1 && raw[2] == 9);
    CK(!xmem::bench::write_raw(full, path) && access(path.c_str(), F_OK) != 0);  // overflowed: nothing written
    xmem::bench::samples t(4);
    for (float ms : {0.5f, 0.25f}) t.add(ms);
    CK(xmem::bench::write_raw(t, path));
    f = fopen(path.c_str(), "rb");
    CK(f && fread(raw, sizeof(float), 4, f) == 2);
    fclose(f);
    unlink(path.c_str());
    CK(raw[0] == 0.5f && raw[1] == 0.25f);
    printf("latency ok\n");
    return 0;
}

int main() { return xmem::guarded("latency", run); }
