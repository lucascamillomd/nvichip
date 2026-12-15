#pragma once

#include "nvichip/types.hpp"
#include "fastp.hpp"

namespace nvichip {

struct CliArgs {
    std::string subcmd;
    std::string index_prefix;
    std::string manifest_path;
    std::vector<std::string> contig_files;
    std::vector<std::string> se_files, r1_files, r2_files;
    std::vector<std::string> ctrl_se, ctrl_r1, ctrl_r2;
    std::vector<std::string> treat_files, control_files;
    std::string format = "AUTO";
    bool macs = false;
    bool peaks_only = false;
    bool refine_peaks = false;
    bool quiet = false;
    bool automatic_duplicates = false;
    uint32_t keep_dup = 0;
    std::string outdir = ".";
    std::string name = "peaks";
    std::string emit_cgf;
    bool paired_flag = false;
    bool build_12mer = true;
    bool no_spp = false;
    bool explicit_spp_cap = false;
    int32_t frip_extsize = 0;
    std::string assay;
    std::optional<FastpOptions> fastp;
    bool span_set = false, policy_set = false, force_broad = false;

    AlignConfig align;
    FilterConfig filter;
    SppConfig spp;
    PeakConfig peak;
};

std::vector<std::string> split_csv(const std::string& s);
void resolve_presets(CliArgs& args);
void validate_fastp(const CliArgs& args);
CliArgs parse_cli(int argc, char** argv);

} // namespace nvichip
