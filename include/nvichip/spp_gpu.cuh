#pragma once

#include "nvichip/types.hpp"
#include <vector>

namespace nvichip {

struct DeviceLibrary;

// GPU-accelerated SPP strand cross-correlation fragment length estimator
// following phantompeakqualtools 1.2.2 run_spp.R.
SppResult estimate_fragment_length_gpu(
    const std::vector<AlignedFragment>& calling_fragments,
    uint32_t n_contigs,
    const SppConfig& cfg,
    uint64_t seed = 42,
    const DeviceLibrary* unique_se = nullptr,
    int32_t sampled_lag_bp = 0
);

} // namespace nvichip
