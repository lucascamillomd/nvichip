#pragma once

#include "fastp.hpp"
#include "nvichip/fastq_reader.hpp"
#include <memory>
#include <string>
#include <vector>

namespace nvichip {

// Native in-process fastp 1.3.6-compatible FASTQ trimmer, validator and QC reporter.
// Eliminates external fastp subprocess overhead, pipe serialization, intermediate FASTQ
// compression and the redundant raw-input validation pass while matching fastp 1.3.6
// read retention, trimming, filtering, singleton counts and insert-size statistics.
// Supports multiple comma-separated runs per mate, trimming each file or pair as its
// own independent fastp run before streaming all retained reads as one library.
class NativeTrimStream {
public:
    NativeTrimStream(const FastpOptions& options, const AlignConfig& config,
                     const std::vector<std::string>& first,
                     const std::vector<std::string>& second = {});
    ~NativeTrimStream();
    NativeTrimStream(const NativeTrimStream&) = delete;
    NativeTrimStream& operator=(const NativeTrimStream&) = delete;

    uint32_t read(ReadBatch& a, ReadBatch& b, uint32_t limit);
    void finish();
    void cancel() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nvichip
