#pragma once

#include "nvichip/bt2_index.hpp"
#include "nvichip/fastq_reader.hpp"
#include "nvichip/types.hpp"
#include <span>
#include <string>
#include <vector>

namespace nvichip {

class FragmentStore;

// Align from an already opened stream, optionally prefetching while the
// reference index loads. The path-based entry points below use this method.
void align_fastq_gpu(const Bt2Index& index, FastqPipeline& input, const AlignConfig& cfg,
                     std::vector<AlignedFragment>& out_fragments, AlignStats& stats,
                     std::vector<uint32_t>* duplicate_scores = nullptr, FragmentStore* device = nullptr);

// Align single-end FASTQ(.gz) file(s) on GPU directly into AlignedFragment vector.
// Optionally writes SAM records to cfg.sam_path if cfg.emit_sam is true.
void align_single_end_gpu(
    const Bt2Index& index,
    const std::vector<std::string>& fastq_paths,
    const AlignConfig& cfg,
    std::vector<AlignedFragment>& out_fragments,
    AlignStats& stats,
    std::vector<uint32_t>* duplicate_scores = nullptr
);

// Align paired-end FASTQ(.gz) file(s) on GPU directly into AlignedFragment vector.
// Each accepted pair produces one fragment. Optional SAM emits both mates.
void align_paired_end_gpu(
    const Bt2Index& index,
    const std::vector<std::string>& r1_paths,
    const std::vector<std::string>& r2_paths,
    const AlignConfig& cfg,
    std::vector<AlignedFragment>& out_fragments,
    AlignStats& stats,
    std::vector<uint32_t>* duplicate_scores = nullptr
);

// Recheck competing placements for selected first-pass pairs. Preserve
// input ordinals for repeat sampling and update those rows in place.
void realign_pairs_gpu(const Bt2Index& index, const std::vector<std::string>& r1_paths,
                       const std::vector<std::string>& r2_paths, const AlignConfig& cfg,
                       std::span<const uint32_t> selected, std::vector<AlignedFragment>& rows,
                       AlignStats& stats);

} // namespace nvichip
