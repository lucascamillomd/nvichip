#pragma once

#include "fastp.hpp"
#include "nvichip/fastq_reader.hpp"
#include <memory>
#include <string>

namespace nvichip {

// Native in-process fastp 1.3.6-compatible FASTQ trimmer, validator and QC reporter.
// Eliminates external fastp subprocess overhead, pipe serialization, intermediate FASTQ
// compression and the redundant raw-input validation pass while matching fastp 1.3.6
// read retention, trimming, filtering, singleton counts and insert-size statistics.
class NativeTrimStream {
public:
    NativeTrimStream(const FastpOptions& options, const AlignConfig& config,
                     const std::string& first, const std::string& second);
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
