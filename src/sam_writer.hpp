#pragma once

#include "nvichip/bt2_index.hpp"
#include "nvichip/fastq_reader.hpp"
#include <cstdio>
#include <memory>

namespace nvichip {

// The fragment already stores the 5' coordinates. Only SAM output needs
// the individual reference spans and alignment scores of the two mates.
struct PairTrace {
    int16_t span1, span2, score1, score2;
};

class SamWriter {
public:
    SamWriter(const Bt2Index& index, const AlignConfig& config);
    ~SamWriter();
    void write(const ReadBatch& first, const std::vector<AlignedFragment>& fragments,
               const ReadBatch* second = nullptr, const PairTrace* details = nullptr);
    void close();

private:
    struct BamOutput;
    std::unique_ptr<BamOutput> bam;
    const Bt2Index& index;
    const AlignConfig& cfg;
    std::unique_ptr<FILE, decltype(&std::fclose)> output{nullptr, &std::fclose};
};

} // namespace nvichip
