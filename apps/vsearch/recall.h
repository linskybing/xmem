// recall@k of one query against its ground-truth row: by id, |returned top k ∩ true top k| / k; with ties, a returned
// neighbour also counts when its distance is within tol (relative) of the true k-th distance, so a duplicate of a
// boundary vector counts. The returned distances are float32 sums of dim squares, off by at most about dim * 2^-24
// relative (96: 6e-6); the ground truth's were computed in float64 and stored as float32: tol must cover the gap.
#pragma once
#include <algorithm>
#include <cstdint>

namespace vsearch {

struct score { double by_id = 0, with_ties = 0; };

inline score recall_at(const int64_t* got, const float* got_dist, const uint32_t* true_id, float true_kth, unsigned k, double tol)
{
    unsigned id = 0, tie = 0;
    for (unsigned i = 0; i < k; i++) {
        if (got[i] < 0) continue;
        const bool hit = std::find(true_id, true_id + k, uint64_t(got[i])) != true_id + k;
        id += hit;
        tie += hit || got_dist[i] <= true_kth * (1 + tol);
    }
    return {double(id) / k, double(tie) / k};
}

}  // namespace vsearch
