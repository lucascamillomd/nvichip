#pragma once

#include "nvichip/types.hpp"
#include <string>
#include <vector>

namespace nvichip {

// Write ENCODE narrowPeak (10 columns) or broadPeak (9 columns), matching MACS3 exact format
void write_peaks_file(
    const std::string& path,
    const std::vector<Peak>& peaks,
    const std::vector<ContigInfo>& contigs,
    MarkClass mark_class,
    const std::string& name_prefix = "peaks", bool trackline = false
);

// Write tolc-compatible per_peak_counts.tsv
void write_per_peak_counts(
    const std::string& path,
    const std::vector<Peak>& peaks,
    const std::vector<ContigInfo>& contigs
);

// Write structured pipeline metrics JSON
void write_metrics_json(
    const std::string& path,
    const AlignConfig& align_cfg,
    const FilterConfig& filter_cfg,
    const PeakConfig& peak_cfg,
    const AlignStats& align_stats,
    const FilterStats& filter_stats,
    const SppResult& spp_res,
    const PeakCallStats& peak_stats,
    double index_load_s,
    double total_wall_s
);

// Direct binary fragment I/O (.cgf) for ultra-fast standalone align -> callpeaks
void write_fragments_bin(
    const std::string& path,
    const std::vector<AlignedFragment>& frags,
    const std::vector<ContigInfo>& contigs,
    bool paired
);

void read_fragments_bin(
    const std::string& path,
    std::vector<AlignedFragment>& frags,
    std::vector<ContigInfo>& contigs,
    bool& paired
);

// Read Tree of Life calling.npz and fragments.npz files with zlib.
void read_tolc_npz(
    const std::string& path,
    std::vector<AlignedFragment>& frags,
    std::vector<ContigInfo>& contigs
);

} // namespace nvichip
