#pragma once

#include "cli.hpp"
#include "nvichip/dedup_filter_gpu.cuh"

namespace nvichip {

class Bt2Index;

// Realign selected pairs in input order. The caller repeats duplicate
// selection and peak calling on the entire updated library.
void refine_pairs(const CliArgs& args, bool control, const Bt2Index& index,
                  const std::vector<Peak>& peaks, InputPairs& input, AlignStats& stats);

} // namespace nvichip
