#pragma once

#include <cmath>
#include <vector>

namespace nvichip {

// SPP uses a tag-weighted mean of per-contig strand correlations. Comparing
// two lags on each contig cancels differences in the background signal.
struct LagCurve {
    double tags;
    std::vector<double> correlation;
};

// Only for a full-depth recheck of an ambiguous diagnostic sample.
// Keep a supported sampled lag for compatibility with the original caller.
// When the sample is contradicted but the full curve is still ambiguous,
// use the long end of the contiguous, statistically unresolved maximum
// to avoid prematurely truncating the fragment pileup.
inline int supported_lag(const std::vector<LagCurve>& curves,
                         const std::vector<double>& mean, double total_tags,
                         int sampled, int best, double tolerance, bool near_tie) {
    if (curves.size() < 2 || total_tags <= 0 || tolerance <= 0) return best;
    double weight_sq = 0;
    for (const auto& curve : curves) {
        const double w = curve.tags / total_tags;
        weight_sq += w * w;
    }
    // Require at least two effective independent contigs.
    if (weight_sq > 0.5) return best;
    auto supported = [&](int lag) {
        const double loss = mean[best] - mean[lag];
        if (loss > tolerance) return false;
        double variance = 0;
        for (const auto& curve : curves) {
            const double delta = curve.correlation[best] - curve.correlation[lag];
            const double residual = (curve.tags / total_tags) * (delta - loss);
            variance += residual * residual;
        }
        return loss <= std::sqrt(variance / (1.0 - weight_sq));
    };
    if (sampled > 0 && sampled + 1 < int(mean.size()) && supported(sampled)) return sampled;
    if (!near_tie) return best;

    int upper = best;
    while (upper + 2 < int(mean.size()) && mean[upper + 1] <= mean[upper] && supported(upper + 1))
        ++upper;
    return upper;
}

} // namespace nvichip
