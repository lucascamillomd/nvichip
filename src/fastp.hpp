#pragma once

#include "nvichip/fastq_reader.hpp"
#include <filesystem>
#include <optional>

namespace nvichip {

struct FastpOptions {
    bool builtin = false;
    std::string executable;
    std::string adapter = "auto", adapter2;
    std::vector<std::string> poly_g = {"auto"};
    std::optional<std::vector<std::string>> control_poly_g;
    std::string prefix;
    std::optional<int> front1, front2, min_length;
    std::filesystem::path report, html;
};

// fastp owns trimming and QC. The producer reads one ordered stream while
// the consumer owns process shutdown, including on index or CUDA errors.
class FastpStream {
public:
    FastpStream(const FastpOptions& options, const AlignConfig& config,
                const std::string& first, const std::string& second);
    ~FastpStream();
    uint32_t read(ReadBatch& a, ReadBatch& b, uint32_t limit);
    void finish();
    void cancel() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nvichip
