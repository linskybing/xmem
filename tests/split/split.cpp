// xmem::split policies on synthetic steps (no GPU work): fixed counts, finish-order balancing, the fastest of several.
#include <cstdio>
#include <random>

#include "../check.h"
#include "xmem/split/split.h"
#include "xmem/main.h"

using namespace xmem::split;

static step one(int key, std::vector<long> counts, double first_done, double seconds) {
    return {key, counts, first_done, seconds, {}};
}

static int run() {
    const long H = 8192, G = 64;
    CK((fixed(-1, G).choose(1, H) == std::vector<long>{H, 0}));
    CK((fixed(5000, G).choose(1, H) == std::vector<long>{4992, H - 4992}));
    fixed moved(-1, G);
    moved.set(2048);  // the caller's split for the next step
    CK((moved.choose(1, H) == std::vector<long>{2048, H - 2048}));

    finish_order p(4096, false, G);  // reader 0 finishes first below 3000 units: the balance is near 3000
    long first = 0;
    for (int i = 0; i < 40; i++) {
        first = p.choose(1, H)[0];
        p.observe(one(1, {first, H - first}, first < 3000 ? 1.0 : 0.0, 0.01));
    }
    CK(std::abs(first - 3000) <= 2 * G);
    int steps = 0;  // the balance moves to 6000 (a neighbour slowed reader 1): followed in a few steps, not one grain a step
    for (; steps < 40 && std::abs(first - 6000) > 2 * G; steps++) {
        first = p.choose(1, H)[0];
        p.observe(one(1, {first, H - first}, first < 6000 ? 1.0 : 0.0, 0.01));
    }
    CK(steps <= 12);
    for (int i = 0; i < 30; i++) {  // and it settles there again
        first = p.choose(1, H)[0];
        p.observe(one(1, {first, H - first}, first < 6000 ? 1.0 : 0.0, 0.01));
    }
    CK(std::abs(first - 6000) <= 2 * G);
    for (int i = 0; i < 30; i++) {  // back to 3000 for the key test below
        first = p.choose(1, H)[0];
        p.observe(one(1, {first, H - first}, first < 3000 ? 1.0 : 0.0, 0.01));
    }
    p.choose(8, H);  // a new key starts from the tuned one
    CK(std::abs(p.at().at(8) - p.at().at(1)) <= G);
    CK(finish_order(4096, true, G).choose(8, H)[0] == 4096);
    finish_order t(4096, false, G);  // a share tuned on H units, then a step with half of them (another reader took more)
    for (int i = 0; i < 6; i++) {
        first = t.choose(1, H)[0];
        t.observe(one(1, {first, H - first}, 1.0, 0.01));
    }
    CK(t.choose(1, H)[0] > H / 2 && (t.choose(1, H / 2) == std::vector<long>{H / 2, 0}));

    {  // rate_shift: one jump to the balance, a lone outlier and 2 % noise move nothing, a real change in two steps
        rate_shift q(H / 2, G);
        std::mt19937_64 g(5);
        std::uniform_real_distribution<double> u(0.98, 1.02);
        double r0 = 1.0, r1 = 3.0;  // units per second: the balance is H / 4
        const auto step_at = [&](double noise0) {
            const std::vector<long> c = q.choose(1, H);
            const double t0 = double(c[0]) / (r0 * noise0), t1 = double(c[1]) / (r1 * u(g));
            step st = one(1, c, t0 < t1 ? 1.0 : 0.0, std::max(t0, t1));
            st.done = {t0, t1};
            q.observe(st);
            return c[0];
        };
        for (int i = 0; i < 200; i++) first = step_at(u(g));
        CK(std::abs(first - H / 4) <= 2 * G && q.changes(1) == 0);
        step_at(3.0);  // one outlier (a hiccup): no change
        first = step_at(u(g));
        CK(std::abs(first - H / 4) <= 2 * G && q.changes(1) == 0);
        r0 = 3.0;  // reader 1 slowed relative to reader 0: the balance is H / 2
        int k = 0;
        for (; k < 10 && std::abs(first - H / 2) > 2 * G; k++) first = step_at(u(g));
        CK(k <= 3 && q.changes(1) == 1);
    }

    // fastest of several: the fastest wins, losers are measured ever more rarely, a change is still found
    std::vector<long> firsts = {1024, -1, 0, 2048};
    std::vector<std::shared_ptr<policy>> c;
    for (long f : firsts) c.push_back(std::make_shared<fixed>(f, G));
    fastest_of b(c);
    auto index = [&](long f) { return f == 1024 ? 0 : f == H ? 1 : f == 0 ? 2 : 3; };
    std::vector<int> picks;
    auto steer = [&](const std::vector<double>& ms, int steps) {
        for (int i = 0; i < steps; i++) {
            long f = b.choose(8, H)[0];
            picks.push_back(index(f));
            b.observe(one(8, {f, H - f}, 0.5, ms[picks.back()] / 1e3));
        }
    };
    steer({10, 7, 20, 9}, 600);
    for (int i = 0; i < 15; i++) CK(picks[i] == 0);
    CK(picks[15] == 1 && picks[16] == 2 && picks[17] == 3);
    int ones = 0, twos = 0;
    for (int i = 18; i < 600; i++) ones += picks[i] == 1, twos += picks[i] == 2;
    CK(ones >= 0.97 * 582 && twos <= 5);
    steer({10, 7, 20, 3}, 400);  // candidate 3 becomes the fastest
    int threes = 0;
    for (int i = 900; i < 1000; i++) threes += picks[i] == 3;
    CK(threes >= 90);

    // a key with no measurements borrows the ranking of the nearest key, scaled once it measures one candidate
    fastest_of n({std::make_shared<fixed>(1024, G), std::make_shared<fixed>(-1, G), std::make_shared<fixed>(0, G)});
    for (int i = 0; i < 40; i++) {
        long f = n.choose(8, H)[0];
        n.observe(one(8, {f, H - f}, 0.5, (f == 1024 ? 10.0 : f == H ? 7.0 : 20.0) / 1e3));
    }
    CK(n.choose(3, H)[0] == H);
    n.observe(one(3, {H, 0}, 0.5, 0.0035));
    CK(std::abs(n.costs(3).at(0) - 0.005) < 1e-12 && n.costs(3).at(1) == 0.0035);
    std::puts("split ok");
    return 0;
}

int main() { return xmem::guarded("split", run); }
