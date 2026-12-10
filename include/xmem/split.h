// xmem::split: how `total` units of work over data that several readers can process (reader 0 takes the first units,
// reader 1 the next, ..., e.g. a GPU over PCIe and CPU threads over pinned host RAM) are divided at each step, per
// context `key` (any small integer whose steps behave alike). After a step the runner reports what it measured.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <vector>

namespace xmem::split {

struct step {
    int key = 0;
    std::vector<long> counts;   // units per reader
    double first_done = 0;      // share of the step's sync points at which reader 0 had finished before reader 1
    double seconds = 0;         // wall time of the whole step
    std::vector<double> done;   // per reader: seconds from a sync point's start to its finish (the step's second sync
                                // point, or its only one; NaN: not known)
};

constexpr double KEEP = 0.8;  // weight of the old value in the policies' moving averages

class policy {
public:
    virtual ~policy() = default;
    virtual std::vector<long> choose(int key, long total) = 0;
    virtual void observe(const step& s) = 0;
    virtual bool timed() const { return false; }  // observe() reads step.done: the runner times readers at sync points
};

inline long grains(long units, long total, long grain) { return std::clamp(units, 0L, total) / grain * grain; }

inline std::vector<long> two(long first, long total) { return {first, total - first}; }

// Two readers. Reader 0 gets `first` units at every step (negative: all of them).
class fixed : public policy {
public:
    explicit fixed(long first, long grain = 1) : first_(first), grain_(grain) {}
    void set(long first) { first_ = first; }  // for a caller that decides the split itself before each step
    std::vector<long> choose(int, long total) override {
        return two(first_ < 0 ? total : grains(first_, total, grain_), total);
    }
    void observe(const step&) override {}

private:
    long first_, grain_;
};

// Two readers. Per key (shared: one for every key), units move toward the reader that finished later, the move
// halving whenever its direction flips and doubling (up to a quarter of the units) from the third step in one direction, so both
// finish together and a moved balance is followed in a few steps; a new key starts on the line through the two nearest
// tuned keys.
class finish_order : public policy {
public:
    explicit finish_order(long start, bool shared = false, long grain = 1) : start_(start), shared_(shared), grain_(grain) {}

    std::vector<long> choose(int key, long total) override {
        key = shared_ ? 0 : key;
        total_ = total;
        if (!at_.count(key) && !order_.empty()) {
            std::vector<int> near = order_;
            std::stable_sort(near.begin(), near.end(), [&](int a, int b) { return std::abs(a - key) < std::abs(b - key); });
            int a = near[0], b = near.size() > 1 ? near[1] : near[0];
            const double base = static_cast<double>(at_[a]), span = static_cast<double>(at_[b] - at_[a]);
            const double guess = a == b ? base : base + span * (key - a) / (b - a);
            at_[key] = grains(static_cast<long>(guess), total, grain_);
            moves_[key] = {std::max(grain_, grains(total / 32, total, grain_)), -1, 0};
            order_.push_back(key);
        }
        auto it = at_.find(key);
        return two(grains(it == at_.end() ? start_ : it->second, total, grain_), total);  // total may be below the tuned share
    }

    void observe(const step& s) override {
        int key = shared_ ? 0 : s.key;
        long first = s.counts[0];
        int more = first < total_ && s.first_done > 0.5;  // with nothing for reader 1 it waits: give it units back
        auto [move, last, run] = moves_.count(key) ? moves_[key] : walk{std::max(grain_, grains(total_ / 8, total_, grain_)), -1, 0};
        run = last == more ? run + 1 : 0;
        if (last != -1 && last != more) move = std::max(grain_, grains(move / 2, total_, grain_));
        else if (run >= 2) move = std::max(grain_, grains(std::min(move * 2, total_ / 4), total_, grain_));  // the balance moved
        if (!at_.count(key)) order_.push_back(key);
        at_[key] = grains(first + (more ? move : -move), total_, grain_);
        moves_[key] = {move, more, run};
    }

    const std::map<int, long>& at() const { return at_; }

private:
    long start_, total_ = 0;
    bool shared_;
    long grain_;
    std::map<int, long> at_;
    struct walk {
        long move;
        int last;  // last direction (-1: none yet)
        int run;   // steps in a row in that direction after the first
    };
    std::map<int, walk> moves_;
    std::vector<int> order_;                     // keys in the order they were first tuned
};

// Per key, the candidate with the lowest measured step time. Each other candidate is measured again EVERY steps with
// that key, twice as late after each time it measures slower (at most LATEST), so a loser costs little and a change is
// still found; a probe replaces its old time. A candidate not measured at this key takes its time relative to the others
// from the nearest key that measured more candidates (neighbouring keys behave alike). Only
// the candidate that chose a step observes it.
// Two readers. The share at which both finish together follows from their measured rates (units / own time); it is
// estimated as the mean log rate ratio of every step since the last change, not a moving average, and replaced at once
// when two steps in a row lie more than SIGMAS standard deviations (at least FLOOR) from it: a lone outlier moves nothing,
// a real change is followed after two steps.
class rate_shift : public policy {
public:
    static constexpr double SIGMAS = 4, FLOOR = 0.03;  // FLOOR: the least deviation of the log ratio taken as a change

    explicit rate_shift(long start, long grain = 1) : start_(start), grain_(grain) {}

    std::vector<long> choose(int key, long total) override {
        total_ = total;
        const auto it = st_.find(key);
        if (it == st_.end() || !it->second.n) return two(grains(start_, total, grain_), total);
        const double r = std::exp(it->second.mean);  // reader 0's rate over reader 1's
        return two(grains(std::lround(double(total) * r / (1 + r)), total, grain_), total);
    }

    void observe(const step& s) override {
        if (s.counts.size() != 2 || s.done.size() != 2 || s.counts[0] <= 0 || s.counts[1] <= 0) return;
        const double t0 = s.done[0], t1 = s.done[1];
        if (!(t0 > 0) || !(t1 > 0)) return;  // NaN or zero: not timed
        const double x = std::log((double(s.counts[0]) / t0) / (double(s.counts[1]) / t1));
        stats& k = st_[s.key];
        const double sd = k.n > 1 ? std::sqrt(k.m2 / double(k.n - 1)) : 0;
        const bool off = k.n >= 3 && std::abs(x - k.mean) > std::max(SIGMAS * sd, FLOOR);
        if (off && k.pending) {  // second outlier in a row: a new regime, from these two steps
            const double first = k.held;
            const long changes = k.changes + 1;
            k = stats{};
            k.changes = changes;
            add(k, first), add(k, x);
            return;
        }
        if (off) { k.pending = true, k.held = x; return; }
        k.pending = false;
        add(k, x);
    }

    bool timed() const override { return true; }
    long changes(int key) const { const auto it = st_.find(key); return it == st_.end() ? 0 : it->second.changes; }

private:
    struct stats {
        long n = 0, changes = 0;
        double mean = 0, m2 = 0, held = 0;
        bool pending = false;
    };
    static void add(stats& k, double x) {  // Welford
        k.n++;
        const double d = x - k.mean;
        k.mean += d / double(k.n), k.m2 += d * (x - k.mean);
    }
    long start_, grain_, total_ = 0;
    std::map<int, stats> st_;
};

class fastest_of : public policy {
public:
    static constexpr long FIRST = 16, EVERY = 64, LATEST = 256;

    explicit fastest_of(std::vector<std::shared_ptr<policy>> candidates) : candidates_(std::move(candidates)) {}

    std::vector<long> choose(int key, long total) override {
        auto [it, fresh] = state_.try_emplace(key);
        auto& s = it->second;
        if (fresh)
            for (int i = 1; i < int(candidates_.size()); i++) s.due[i] = FIRST + i - 1;
        s.seen++;
        const int chosen = argmin(costs(key));
        last_ = chosen, probe_ = false;
        for (auto [i, at] : s.due)
            if (at <= s.seen && i != chosen) { last_ = i, probe_ = true; break; }
        return candidates_[last_]->choose(key, total);
    }

    void observe(const step& st) override {
        auto& s = state_[st.key];
        int i = last_;
        bool fresh = probe_ || !s.cost.count(i);
        s.cost[i] = fresh ? st.seconds : KEEP * s.cost[i] + (1 - KEEP) * st.seconds;
        const int chosen = argmin(costs(st.key));
        if (probe_) s.gap[i] = chosen != i ? std::min(LATEST, (s.gap.count(i) ? s.gap[i] : EVERY / 2) * 2) : EVERY;
        for (int j = 0; j < int(candidates_.size()); j++)
            if (j != chosen && (j == i || !s.due.count(j))) s.due[j] = s.seen + (s.gap.count(j) ? s.gap[j] : EVERY);
        candidates_[i]->observe(st);
    }

    // This key's step times, completed from the nearest key with more candidates measured, scaled on a shared one.
    std::map<int, double> costs(int key) const {
        const auto& own = state_.at(key).cost;
        const std::map<int, double>* other = nullptr;
        int dist = 0;
        for (const auto& [j, s] : state_)
            if (j != key && s.cost.size() > own.size() && (!other || std::abs(j - key) < dist)) other = &s.cost, dist = std::abs(j - key);
        if (!other) return own;
        double scale = 1;
        for (const auto& [i, t] : own)
            if (other->count(i)) { scale = t / other->at(i); break; }
        std::map<int, double> c;
        for (const auto& [i, t] : *other) c[i] = t * scale;
        for (const auto& [i, t] : own) c[i] = t;
        return c;
    }

    std::map<int, int> best() const {
        std::map<int, int> b;
        for (const auto& [k, s] : state_)
            if (!s.cost.empty()) b[k] = argmin(costs(k));
        return b;
    }

    const policy& candidate(int i) const { return *candidates_[i]; }
    bool timed() const override
    {
        for (const auto& c : candidates_)
            if (c->timed())
                return true;
        return false;
    }

private:
    struct key_state {
        long seen = 0;
        std::map<int, double> cost;
        std::map<int, long> gap, due;
    };
    static int argmin(const std::map<int, double>& c) {
        int best = 0;
        double t = -1;
        for (auto [i, v] : c)
            if (t < 0 || v < t) best = i, t = v;
        return best;
    }
    std::vector<std::shared_ptr<policy>> candidates_;
    std::map<int, key_state> state_;
    int last_ = 0;
    bool probe_ = false;
};

}  // namespace xmem::split
