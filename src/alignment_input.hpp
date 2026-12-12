#pragma once

#include "nvichip/types.hpp"

namespace nvichip {

// The caller accepts prefiltered CGF/NPZ fragments and alignment records.
// In AUTO mode a CGF header is authoritative. SAM/BAM use single tags
// unless the caller explicitly requests paired fragments.
void load_peak_input(const std::vector<std::string>& files, const std::string& format,
                     int threads, bool& paired, std::vector<AlignedFragment>& fragments,
                     std::vector<ContigInfo>& contigs);

uint32_t automatic_duplicate_limit(size_t n, int64_t genome);
void limit_duplicates(std::vector<AlignedFragment>& fragments, bool paired, uint32_t limit);

} // namespace nvichip
