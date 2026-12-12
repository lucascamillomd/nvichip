#pragma once

#include "nvichip/bt2_index.hpp"
#include "nvichip/fastq_reader.hpp"

namespace nvichip {

struct SamTrace {
    std::string cigar;
    int score;
    std::string md;
    int mismatches = 0, gap_opens = 0, gap_bases = 0;
    int edit_distance() const { return mismatches + gap_bases; }
};

SamTrace trace_sam(const Bt2Index& index, const AlignConfig& config, const ReadBatch& reads,
                   uint32_t id, const AlignedFragment& fragment);

} // namespace nvichip
