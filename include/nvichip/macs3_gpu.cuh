#pragma once

#include "nvichip/types.hpp"
#include <vector>

namespace nvichip {

struct DeviceLibrary;

// Device-accurate MACS3 upper-tail Poisson pscore (-log10 P(X > k | lam), rounded to 5 decimals)
// Exposed on host as well for unit testing.
float macs3_poisson_pscore_host(uint32_t k, double lam);

// GPU-accelerated MACS3-compatible peak caller supporting:
//   - Narrow Paired-End (BAMPE)
//   - Narrow Single-End (BAM --nomodel --extsize d --shift 0)
//   - Broad Marks (SE or PE read-1 tags, genome --nolambda or local lambda, 2-tier linking)
//   - Control-free AND matched-control modes
void call_peaks_gpu(
    const std::vector<AlignedFragment>& treat_fragments,
    const std::vector<AlignedFragment>* ctrl_fragments, // nullptr for control-free
    const std::vector<ContigInfo>& contigs,
    bool paired,
    const PeakConfig& cfg,
    std::vector<Peak>& out_peaks,
    PeakCallStats& stats,
    const DeviceLibrary* device_treat = nullptr,
    const DeviceLibrary* device_ctrl = nullptr,
    bool compute_span_median = false // opt in for final paired-end QC
);

} // namespace nvichip
