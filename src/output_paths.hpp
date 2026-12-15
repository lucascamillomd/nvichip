#pragma once

#include "cli.hpp"

#include <filesystem>
#include <span>

namespace nvichip {

// Empty paths identify reports disabled by the selected command and options.
struct OutputPaths {
    explicit OutputPaths(const CliArgs& args);

    std::filesystem::path peaks, masked, counts, summits, metrics;
};

void check_output_paths(std::span<const CliArgs> libraries);
std::optional<FastpOptions> fastp_options(const CliArgs& args, bool control);

} // namespace nvichip
