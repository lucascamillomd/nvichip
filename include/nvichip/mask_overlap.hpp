#pragma once

#include "nvichip/types.hpp"
#include <string>
#include <vector>

namespace nvichip {

struct DeviceLibrary;

struct BedRegion {
    int32_t tid = -1;
    int32_t start = 0;
    int32_t end = 0;
};

// Load 3+ column BED mask (plain or .gz) and map contig names using contigs
std::vector<BedRegion> load_mask_bed(
    const std::string& path,
    const std::vector<ContigInfo>& contigs
);

// Remove peaks overlapping any mask interval whole (never trimmed), preserving order
void apply_artefact_mask(
    const std::vector<Peak>& called,
    const std::vector<BedRegion>& mask,
    std::vector<Peak>& kept,
    std::vector<Peak>& removed
);

// Exact per-peak fragment & duplicate overlap scan + FRiP (matches tolc.preprocessing.peaks.overlap_scan)
void count_peak_overlaps(
    const std::vector<AlignedFragment>& calling_fragments,
    const std::vector<ContigInfo>& contigs,
    bool paired,
    int32_t se_extension_bp,
    std::vector<Peak>& peaks,
    PeakCallStats& stats,
    int32_t shift_bp = 0,
    const DeviceLibrary* resident = nullptr
);

} // namespace nvichip
