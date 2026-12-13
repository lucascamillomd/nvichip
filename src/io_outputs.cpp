#include "nvichip/io_outputs.hpp"

#include "nvichip/mapped_file.hpp"
#include <unordered_set>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace nvichip {

namespace {
void finish_output(FILE* file, const std::string& path) {
    const bool error = std::ferror(file);
    if (std::fclose(file) || error) throw std::runtime_error("Failed writing " + path);
}

void validate_contigs(const std::vector<ContigInfo>& contigs) {
    std::unordered_set<std::string> seen;
    for (const auto& c : contigs) {
        if (c.name.empty() || !seen.insert(c.name).second || c.length <= 0 || c.length > INT32_MAX)
            throw std::runtime_error("Invalid or duplicate contig: " + c.name);
    }
}
} // namespace

void write_peaks_file(
    const std::string& path,
    const std::vector<Peak>& peaks,
    const std::vector<ContigInfo>& contigs,
    MarkClass mark_class,
    const std::string& name_prefix, bool trackline
) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("Cannot open peak output file: " + path);
    const bool narrow = (mark_class == MarkClass::Narrow);
    if (trackline) {
        std::fprintf(f, "track type=%s name=\"%s\" description=\"%s\" nextItemButton=on\n",
                     narrow ? "narrowPeak" : "broadPeak", name_prefix.c_str(), name_prefix.c_str());
    }
    for (size_t i = 0; i < peaks.size(); ++i) {
        const Peak& pk = peaks[i];
        const char* chr = contigs[static_cast<size_t>(pk.tid)].name.c_str();
        const size_t id = pk.source_ordinal ? pk.source_ordinal : i + 1;
        if (narrow) {
            std::fprintf(f, "%s\t%d\t%d\t%s_peak_%zu\t%d\t.\t%.6g\t%.6g\t%.6g\t%d\n",
                         chr, pk.start, pk.end, name_prefix.c_str(), id,
                         pk.score, pk.fold_enrichment, pk.neg_log10_p, pk.neg_log10_q,
                         pk.summit_offset);
        } else {
            std::fprintf(f, "%s\t%d\t%d\t%s_peak_%zu\t%d\t.\t%.6g\t%.6g\t%.6g\n",
                         chr, pk.start, pk.end, name_prefix.c_str(), id,
                         pk.score, pk.fold_enrichment, pk.neg_log10_p, pk.neg_log10_q);
        }
    }
    finish_output(f, path);
}

void write_per_peak_counts(
    const std::string& path,
    const std::vector<Peak>& peaks,
    const std::vector<ContigInfo>& contigs
) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("Cannot open per_peak_counts output: " + path);
    std::fprintf(f, "source_row\tcontig\tstart\tend\ttotal_fragments\tduplicate_marked_fragments\n");
    for (size_t i = 0; i < peaks.size(); ++i) {
        const Peak& pk = peaks[i];
        std::fprintf(f, "%zu\t%s\t%d\t%d\t%lld\t%lld\n",
                     i + 1,
                     contigs[static_cast<size_t>(pk.tid)].name.c_str(),
                     pk.start, pk.end,
                     static_cast<long long>(pk.total_fragments),
                     static_cast<long long>(pk.duplicate_fragments));
    }
    finish_output(f, path);
}

void write_metrics_json(
    const std::string& path,
    const AlignConfig& align_cfg,
    const FilterConfig& filter_cfg,
    const PeakConfig& peak_cfg,
    const AlignStats& align_stats,
    const FilterStats& filter_stats,
    const SppResult& spp_res,
    const PeakCallStats& peak_stats,
    double index_load_s,
    double total_wall_s
) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("Cannot open metrics JSON output: " + path);

    double aln_rate = (align_stats.total_input > 0)
                      ? (100.0 * static_cast<double>(align_stats.mapped_fragments) / static_cast<double>(align_stats.total_input))
                      : 0.0;

    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"tool\": \"nvichip\",\n");
    std::fprintf(f, "  \"layout\": \"%s\",\n", align_cfg.paired ? "paired" : "single");
    std::fprintf(f, "  \"mark_class\": \"%s\",\n", peak_cfg.mark_class == MarkClass::Broad ? "broad" : "narrow");
    std::fprintf(f, "  \"duplicate_policy\": \"%s\",\n", filter_cfg.duplicate_policy == DuplicatePolicy::Remove ? "remove" : "retain_marked");
    std::fprintf(f, "  \"alignment\": {\n");
    std::fprintf(f, "    \"input_fragments\": %lld,\n", static_cast<long long>(align_stats.total_input));
    std::fprintf(f, "    \"mapped_fragments\": %lld,\n", static_cast<long long>(align_stats.mapped_fragments));
    std::fprintf(f, "    \"alignment_rate_pct\": %.3f,\n", aln_rate);
    std::fprintf(f, "    \"unique_exact_fast\": %lld,\n", static_cast<long long>(align_stats.unique_exact_fast));
    std::fprintf(f, "    \"multi_exact_fast\": %lld,\n", static_cast<long long>(align_stats.multi_exact_fast));
    std::fprintf(f, "    \"seed_dp_mapped\": %lld,\n", static_cast<long long>(align_stats.seed_dp_mapped));
    std::fprintf(f, "    \"mate_rescued\": %lld,\n", static_cast<long long>(align_stats.mate_rescued));
    if (align_stats.refinement_time_s > 0) {
        std::fprintf(f, "    \"refinement_backend\": \"bowtie2\",\n");
        std::fprintf(f, "    \"rechecked_pairs\": %lld,\n", static_cast<long long>(align_stats.rechecked_pairs));
        std::fprintf(f, "    \"rechecked_control_pairs\": %lld,\n",
                     static_cast<long long>(align_stats.rechecked_control_pairs));
        std::fprintf(f, "    \"refinement_s\": %.4f,\n", align_stats.refinement_time_s);
    }
    std::fprintf(f, "    \"unmapped\": %lld,\n", static_cast<long long>(align_stats.unmapped));
    std::fprintf(f, "    \"elapsed_s\": %.4f,\n", align_stats.align_time_s);
    std::fprintf(f, "    \"io_time_s\": %.4f\n", align_stats.io_time_s);
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"filter\": {\n");
    std::fprintf(f, "    \"min_mapq\": %d,\n", filter_cfg.min_mapq);
    std::fprintf(f, "    \"examined\": %lld,\n", static_cast<long long>(filter_stats.examined));
    std::fprintf(f, "    \"excluded_low_mapq\": %lld,\n", static_cast<long long>(filter_stats.excl_low_mapq));
    std::fprintf(f, "    \"excluded_outside_contigs\": %lld,\n", static_cast<long long>(filter_stats.excl_outside_contigs));
    std::fprintf(f, "    \"qualified\": %lld,\n", static_cast<long long>(filter_stats.qualified));
    std::fprintf(f, "    \"duplicates\": %lld,\n", static_cast<long long>(filter_stats.duplicates));
    std::fprintf(f, "    \"usable\": %lld,\n", static_cast<long long>(filter_stats.usable));
    std::fprintf(f, "    \"selected\": %lld,\n", static_cast<long long>(filter_stats.selected));
    std::fprintf(f, "    \"nrf\": %.6f,\n", filter_stats.nrf);
    std::fprintf(f, "    \"pbc1\": %.6f,\n", filter_stats.pbc1);
    std::fprintf(f, "    \"pbc2\": %.6f,\n", filter_stats.pbc2);
    std::fprintf(f, "    \"elapsed_s\": %.4f\n", filter_stats.dedup_filter_time_s);
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"spp\": {\n");
    std::fprintf(f, "    \"valid\": %s,\n", spp_res.valid ? "true" : "false");
    std::fprintf(f, "    \"fragment_length_bp\": %d,\n", spp_res.fragment_length_bp);
    std::fprintf(f, "    \"initial_estimate_bp\": %d,\n", spp_res.initial_estimate_bp);
    std::fprintf(f, "    \"near_tie\": %s,\n", spp_res.near_tie ? "true" : "false");
    std::fprintf(f, "    \"reads_used\": %lld,\n", static_cast<long long>(spp_res.reads_used));
    std::fprintf(f, "    \"estimates_bp\": [%d, %d, %d],\n",
                 spp_res.estimates[0], spp_res.estimates[1], spp_res.estimates[2]);
    std::fprintf(f, "    \"correlations\": [%.10g, %.10g, %.10g],\n",
                 spp_res.correlations[0], spp_res.correlations[1], spp_res.correlations[2]);
    std::fprintf(f, "    \"read_length_bp\": %d,\n", spp_res.read_length_bp);
    std::fprintf(f, "    \"phantom_peak\": %d,\n", spp_res.phantom_peak);
    std::fprintf(f, "    \"nsc\": %.5f,\n", spp_res.nsc);
    std::fprintf(f, "    \"rsc\": %.5f,\n", spp_res.rsc);
    std::fprintf(f, "    \"quality_tag\": %d,\n", spp_res.quality_tag);
    std::fprintf(f, "    \"elapsed_s\": %.4f\n", spp_res.elapsed_s);
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"peaks\": {\n");
    std::fprintf(f, "    \"treatment_fragments\": %lld,\n", static_cast<long long>(peak_stats.treatment_fragments));
    std::fprintf(f, "    \"control_fragments\": %lld,\n", static_cast<long long>(peak_stats.control_fragments));
    std::fprintf(f, "    \"effective_genome_size\": %lld,\n", static_cast<long long>(peak_stats.effective_genome_size));
    std::fprintf(f, "    \"%s\": %.12g,\n", peak_cfg.use_pvalue ? "pvalue" : "qvalue", peak_cfg.qvalue);
    std::fprintf(f, "    \"lambda_bg\": %.6f,\n", peak_stats.lambda_bg);
    std::fprintf(f, "    \"d_used\": %d,\n", peak_stats.d_used);
    std::fprintf(f, "    \"overlap_extension_bp\": %d,\n", peak_stats.overlap_extension_bp);
    std::fprintf(f, "    \"tsize_used\": %d,\n", peak_stats.tsize_used);
    if (align_cfg.paired && peak_stats.median_span_bp > 0)
        std::fprintf(f, "    \"median_span_bp\": %d,\n", peak_stats.median_span_bp);
    std::fprintf(f, "    \"minlen_used\": %d,\n", peak_stats.minlen_used);
    std::fprintf(f, "    \"maxgap_used\": %d,\n", peak_stats.maxgap_used);
    std::fprintf(f, "    \"called\": %lld,\n", static_cast<long long>(peak_stats.peaks_called));
    std::fprintf(f, "    \"masked\": %lld,\n", static_cast<long long>(peak_stats.peaks_masked));
    std::fprintf(f, "    \"retained\": %lld,\n", static_cast<long long>(peak_stats.peaks_retained));
    std::fprintf(f, "    \"overlapping_fragments\": %lld,\n", static_cast<long long>(peak_stats.overlapping_fragments));
    std::fprintf(f, "    \"frip\": %.6f,\n", peak_stats.frip);
    std::fprintf(f, "    \"elapsed_s\": %.4f\n", peak_stats.elapsed_s);
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"timing\": {\n");
    std::fprintf(f, "    \"index_load_s\": %.4f,\n", index_load_s);
    std::fprintf(f, "    \"total_wall_s\": %.4f\n", total_wall_s);
    std::fprintf(f, "  }\n");
    std::fprintf(f, "}\n");
    finish_output(f, path);
}

void write_fragments_bin(
    const std::string& path,
    const std::vector<AlignedFragment>& frags,
    const std::vector<ContigInfo>& contigs,
    bool paired
) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open binary fragment output: " + path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const char magic[8] = {'C', 'G', 'F', 'R', 'A', 'G', '0', '1'};
    uint32_t flags = paired ? 1u : 0u;
    uint32_t n_contigs = static_cast<uint32_t>(contigs.size());
    uint64_t n_frags = frags.size();
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(&flags), 4);
    out.write(reinterpret_cast<const char*>(&n_contigs), 4);
    out.write(reinterpret_cast<const char*>(&n_frags), 8);
    for (const auto& c : contigs) {
        uint32_t nlen = static_cast<uint32_t>(c.name.size());
        out.write(reinterpret_cast<const char*>(&nlen), 4);
        out.write(c.name.data(), nlen);
        out.write(reinterpret_cast<const char*>(&c.length), 8);
    }
    if (!frags.empty()) {
        out.write(reinterpret_cast<const char*>(frags.data()),
                  static_cast<std::streamsize>(frags.size() * sizeof(AlignedFragment)));
    }
    out.close();
}

void read_fragments_bin(
    const std::string& path,
    std::vector<AlignedFragment>& frags,
    std::vector<ContigInfo>& contigs,
    bool& paired
) {
    const MappedFile file(path);
    size_t pos = 0;
    auto take = [&](size_t n) {
        auto data = file.range(pos, n);
        pos += n;
        return data;
    };
    auto read = [&](auto& value) { std::memcpy(&value, take(sizeof(value)), sizeof(value)); };
    if (std::memcmp(take(8), "CGFRAG01", 8)) throw std::runtime_error("Invalid CGF magic: " + path);
    uint32_t flags, n_contigs;
    uint64_t n_frags;
    read(flags);
    read(n_contigs);
    read(n_frags);
    if (flags > 1 || n_contigs > (file.size() - pos) / 12 || n_frags > file.size() / sizeof(AlignedFragment))
        throw std::runtime_error("Invalid CGF header: " + path);
    paired = flags;
    contigs.resize(n_contigs);
    for (auto& c : contigs) {
        uint32_t nlen;
        read(nlen);
        c.name.assign(reinterpret_cast<const char*>(take(nlen)), nlen);
        read(c.length);
    }
    validate_contigs(contigs);
    if (file.size() - pos != n_frags * sizeof(AlignedFragment))
        throw std::runtime_error("Incorrect CGF record count: " + path);
    frags.resize(n_frags);
    if (n_frags) std::memcpy(frags.data(), file.data() + pos, file.size() - pos);
    for (const auto& f : frags) {
        if (uint32_t(f.tid) >= n_contigs || f.start < 0 || f.span <= 0 ||
            int64_t(f.start) + f.span > contigs[f.tid].length || int64_t(f.span) + f.extra <= 0 ||
            int64_t(f.span) + f.extra > INT32_MAX)
            throw std::runtime_error("Invalid CGF fragment: " + path);
    }
}

} // namespace nvichip
