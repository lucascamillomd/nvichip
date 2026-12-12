#pragma once

#include "nvichip/types.hpp"
#include <vector>

namespace nvichip {

class FragmentStore;
struct DeviceLibrary;

// Coordinate-sort, mark PCR duplicates across the whole library before
// MAPQ filtering, filter by MAPQ/contigs/duplicate policy, compute
// ENCODE library complexity metrics (NRF, PBC1, PBC2), and return calling fragments.
void dedup_and_filter_gpu(
    std::vector<AlignedFragment>& all_fragments, // Sorted + marked when copy_back is true
    const std::vector<ContigInfo>& contigs,
    bool paired,
    const FilterConfig& cfg,
    std::vector<AlignedFragment>& calling_fragments,
    FilterStats& stats,
    bool copy_back = true,
    const std::vector<uint32_t>* duplicate_scores = nullptr,
    FragmentStore* device = nullptr,
    DeviceLibrary* resident = nullptr
);

} // namespace nvichip
