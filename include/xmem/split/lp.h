// A small dense linear program solver for the split planner: minimise c.x subject to rows a.x <= / = / >= b, x >= 0.
// Two-phase simplex with Bland's rule (no cycling); meant for a few dozen rows and columns, once per plan.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace xmem::split::lp {

enum class rel { le, eq, ge };

struct row {
    std::vector<double> a;
    rel r = rel::le;
    double b = 0;
};

constexpr double PIVOT_EPS = 1e-11;     // coefficients and reduced costs below this are zero
constexpr double RATIO_EPS = 1e-12;     // relative ratio ties within this use Bland's rule
constexpr double FEASIBLE_EPS = 1e-7;   // phase 1's least infeasibility above this: no solution
constexpr size_t PIVOTS_PER_SIZE = 64;  // a run of more than this times (rows + columns) pivots is a bug

namespace detail {

// Tableau: m constraint rows over n columns plus the right-hand side; basis[i] is row i's basic column.
struct tableau {
    std::vector<std::vector<double>> t;
    std::vector<size_t> basis;
    size_t n = 0;

    void pivot(size_t r, size_t c)
    {
        const double p = t[r][c];
        for (double& v : t[r])
            v /= p;
        for (size_t i = 0; i < t.size(); i++)
            if (i != r && std::abs(t[i][c]) > 0) {
                const double f = t[i][c];
                for (size_t j = 0; j <= n; j++)
                    t[i][j] -= f * t[r][j];
            }
        basis[r] = c;
    }

    // Minimises cost.x over the columns allowed (cost has n entries); false if unbounded.
    bool minimise(const std::vector<double>& cost, const std::vector<bool>& allowed)
    {
        for (size_t pivots = 0;; pivots++) {
            if (pivots > PIVOTS_PER_SIZE * (t.size() + n))
                throw std::logic_error("xmem: lp: the simplex does not end (cycling)");
            // reduced costs: cost_j - sum_i cost_basis(i) t[i][j]; Bland: the lowest improving column
            size_t enter = n;
            for (size_t j = 0; j < n && enter == n; j++) {
                if (!allowed[j])
                    continue;
                double d = cost[j];
                for (size_t i = 0; i < t.size(); i++)
                    d -= cost[basis[i]] * t[i][j];
                if (d < -PIVOT_EPS)
                    enter = j;
            }
            if (enter == n)
                return true;
            size_t leave = t.size();
            double min_ratio = 0;
            for (size_t i = 0; i < t.size(); i++)
                if (t[i][enter] > PIVOT_EPS) {
                    const double ratio = std::max(0.0, t[i][n]) / t[i][enter];
                    if (leave == t.size() || ratio < min_ratio)
                        leave = i, min_ratio = ratio;
                }
            if (leave == t.size())
                return false;
            // Break ties strictly against fixed min_ratio (relative tolerance so 0 never ties with > 0).
            const double limit = min_ratio * (1.0 + RATIO_EPS);
            for (size_t i = 0; i < t.size(); i++)
                if (t[i][enter] > PIVOT_EPS) {
                    const double ratio = std::max(0.0, t[i][n]) / t[i][enter];
                    if (ratio <= limit && basis[i] < basis[leave])
                        leave = i;
                }
            pivot(leave, enter);
        }
    }
};

// Each row with b >= 0 (a feasible start for the artificials).
inline void normalise(std::vector<row>& rows, size_t nx)
{
    for (row& w : rows) {
        if (w.a.size() != nx)
            throw std::invalid_argument("xmem: lp: a row's width differs from the cost's");
        if (!std::isfinite(w.b))
            throw std::invalid_argument("xmem: lp: row bound must be finite");
        for (double v : w.a)
            if (!std::isfinite(v))
                throw std::invalid_argument("xmem: lp: row coefficients must be finite");
        if (w.b < 0) {
            for (double& v : w.a)
                v = -v;
            w.b = -w.b, w.r = w.r == rel::le ? rel::ge : w.r == rel::ge ? rel::le : rel::eq;
        }
    }
}

// Columns: x, one slack or surplus per inequality, one artificial per >= or = row (marked in art).
inline tableau initial(const std::vector<row>& rows, size_t nx, std::vector<bool>& art)
{
    size_t slacks = 0, artificials = 0;
    for (const row& w : rows)
        slacks += w.r != rel::eq, artificials += w.r != rel::le;
    tableau tb;
    tb.n = nx + slacks + artificials;
    tb.t.assign(rows.size(), std::vector<double>(tb.n + 1, 0));
    tb.basis.assign(rows.size(), 0);
    art.assign(tb.n, false);
    size_t s = nx, a = nx + slacks;
    for (size_t i = 0; i < rows.size(); i++) {
        std::copy(rows[i].a.begin(), rows[i].a.end(), tb.t[i].begin());
        tb.t[i][tb.n] = rows[i].b;
        if (rows[i].r == rel::le) {
            tb.t[i][s] = 1, tb.basis[i] = s++;
            continue;
        }
        if (rows[i].r == rel::ge)
            tb.t[i][s++] = -1;
        tb.t[i][a] = 1, art[a] = true, tb.basis[i] = a++;
    }
    return tb;
}

// Phase 1: false if no x satisfies the rows; artificials left basic at zero are pivoted out where a real column can enter.
inline bool feasible(tableau& tb, const std::vector<bool>& art)
{
    std::vector<double> cost(tb.n, 0);
    for (size_t j = 0; j < tb.n; j++)
        cost[j] = art[j] ? 1 : 0;
    if (!tb.minimise(cost, std::vector<bool>(tb.n, true)))
        throw std::logic_error("xmem: lp: phase 1 unbounded");
    double infeasibility = 0;
    for (size_t i = 0; i < tb.t.size(); i++)
        if (art[tb.basis[i]])
            infeasibility += std::abs(tb.t[i][tb.n]);
    if (infeasibility > FEASIBLE_EPS)
        return false;
    for (size_t i = 0; i < tb.t.size(); i++) {
        if (!art[tb.basis[i]])
            continue;
        tb.t[i][tb.n] = 0;  // accepted zero artificial before pivoting out
        size_t enter = tb.n;
        double mag = PIVOT_EPS;
        for (size_t j = 0; j < tb.n; j++)
            if (!art[j] && std::abs(tb.t[i][j]) > mag)
                mag = std::abs(tb.t[i][j]), enter = j;
        if (enter < tb.n)
            tb.pivot(i, enter);
    }
    return true;
}

}  // namespace detail

// The x >= 0 that minimises c.x subject to rows; nullopt if infeasible. Throws if unbounded (a planner bug).
inline std::optional<std::vector<double>> minimise(const std::vector<double>& c, std::vector<row> rows)
{
    const size_t nx = c.size();
    for (double v : c)
        if (!std::isfinite(v))
            throw std::invalid_argument("xmem: lp: objective coefficients must be finite");
    detail::normalise(rows, nx);
    std::vector<bool> art;
    detail::tableau tb = detail::initial(rows, nx, art);
    if (!detail::feasible(tb, art))
        return std::nullopt;
    std::vector<double> cost(tb.n, 0);
    std::copy(c.begin(), c.end(), cost.begin());
    std::vector<bool> real(tb.n);
    for (size_t j = 0; j < tb.n; j++)
        real[j] = !art[j];
    if (!tb.minimise(cost, real))
        throw std::logic_error("xmem: lp: unbounded");
    std::vector<double> x(nx, 0);
    for (size_t i = 0; i < tb.t.size(); i++)
        if (tb.basis[i] < nx)
            x[tb.basis[i]] = std::max(0.0, tb.t[i][tb.n]);
    return x;
}

}  // namespace xmem::split::lp
