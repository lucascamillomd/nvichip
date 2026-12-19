#include "nvichip/aligner_gpu.cuh"
#include "nvichip/fragment_store.cuh"
#include "alignment_input.hpp"
#include "cli.hpp"
#include "output_paths.hpp"
#include "refine_peaks.hpp"
#include "nvichip/bt2_index.hpp"
#include "nvichip/dedup_filter_gpu.cuh"
#include "nvichip/io_outputs.hpp"
#include "nvichip/macs3_gpu.cuh"
#include "nvichip/mask_overlap.hpp"
#include "nvichip/spp_gpu.cuh"
#include "nvichip/types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace nvichip;

namespace {

int run_spp_subcmd(CliArgs& a) {
    if (a.treat_files.empty()) throw std::runtime_error("spp requires -t <file.cgf>");
    std::vector<AlignedFragment> frags;
    std::vector<ContigInfo> contigs;
    bool paired = false;
    load_peak_input(a.treat_files, a.format, a.align.threads, paired, frags, contigs);
    if (paired || a.paired_flag) throw std::runtime_error("spp requires single-end fragments");
    SppResult res = estimate_fragment_length_gpu(frags, static_cast<uint32_t>(contigs.size()), a.spp, a.filter.seed);
    std::printf("valid=%d reads=%lld read_len=%d frag_len=%d est=%d,%d,%d phantom=%d nsc=%.4f rsc=%.4f qtag=%d elapsed_s=%.4f\n",
                res.valid ? 1 : 0, static_cast<long long>(res.reads_used), res.read_length_bp,
                res.fragment_length_bp, res.estimates[0], res.estimates[1], res.estimates[2],
                res.phantom_peak, res.nsc, res.rsc, res.quality_tag, res.elapsed_s);
    return 0;
}

using Clock = std::chrono::steady_clock;
using Fragments = std::vector<AlignedFragment>;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

SppResult estimate_length(const CliArgs& a, const Fragments& treatment, uint32_t n_contigs, const DeviceLibrary* device) {
    const size_t total_reads = device ? device->count : treatment.size();
    auto sample = estimate_fragment_length_gpu(treatment, n_contigs, a.spp, a.filter.seed, device);
    // Preserve the recorded sampling procedure for standalone fragment
    // analysis. Small alignment differences can change a FASTQ sample's
    // membership throughout the genome, including the winning lag.
    const bool from_reads = a.subcmd == "run" || a.subcmd == "batch";
    if (!from_reads || a.peak.mark_class != MarkClass::Narrow || a.explicit_spp_cap ||
        !sample.near_tie || a.spp.diagnostic_cap <= 0 ||
        total_reads <= size_t(a.spp.diagnostic_cap)) return sample;

    auto config = a.spp;
    config.diagnostic_cap = 0;
    auto full = estimate_fragment_length_gpu(treatment, n_contigs, config, a.filter.seed, device, sample.fragment_length_bp);
    const double total = sample.elapsed_s + full.elapsed_s;
    if (!full.valid) full = sample;
    full.initial_estimate_bp = sample.fragment_length_bp;
    full.elapsed_s = total;
    if (!a.quiet) std::fprintf(stderr, "[nvichip spp] Near-tied estimates in %lld sampled reads. Rechecked %zu fragments, "
                         "initial=%d bp full_mode=%d bp selected=%d bp\n",
                 static_cast<long long>(sample.reads_used), total_reads,
                 full.initial_estimate_bp, full.estimates[0], full.fragment_length_bp);
    return full;
}

void call_and_write(CliArgs& a, const std::vector<ContigInfo>& contigs,
                    const Fragments& treatment, const Fragments* control,
                    const std::vector<BedRegion>& mask, SppResult& spp, PeakCallStats& stats,
                    const DeviceLibrary* device_treat = nullptr, const DeviceLibrary* device_ctrl = nullptr) {
    const bool paired = a.align.paired;
    const bool broad = a.peak.mark_class == MarkClass::Broad;
    // A single-end broad domain uses fixed smoothing, but QC counts the
    // library's measured fragments, just as for a narrow mark.
    int32_t overlap_length = 0;
    if (!paired && (!broad || a.macs || !a.peaks_only)) {
        int32_t length = broad ? a.frip_extsize : a.peak.extsize;
        if (a.macs && broad && !length) length = a.peak.extsize;
        if (!length) {
            if (!a.no_spp) spp = estimate_length(a, treatment, contigs.size(), device_treat);
            length = spp.valid ? spp.fragment_length_bp : 200;
        }
        if (!broad) a.peak.extsize = length;
        else if (a.macs && !a.peak.extsize) a.peak.broad_extension_bp = length;
        overlap_length = a.frip_extsize ? a.frip_extsize : length;
    }

    if (a.macs && control) {
        const double length = paired ? a.peak.template_mean_bp
                                     : broad ? a.peak.broad_extension_bp : a.peak.extsize;
        if ((a.peak.slocal && a.peak.slocal < length) || (a.peak.llocal && a.peak.llocal < length))
            throw std::runtime_error("Each nonzero background window (--slocal, --llocal) must be at least the fragment length");
    }
    std::vector<Peak> called, kept, removed;
    call_peaks_gpu(treatment, control, contigs, paired, a.peak, called, stats, device_treat, device_ctrl,
                   !a.peaks_only);
    for (size_t i = 0; i < called.size(); ++i) called[i].source_ordinal = i + 1;
    if (mask.empty()) kept = std::move(called);
    else apply_artefact_mask(called, mask, kept, removed);
    stats.peaks_masked = removed.size();
    stats.peaks_retained = kept.size();
    if (!a.peaks_only)
        count_peak_overlaps(treatment, contigs, paired, overlap_length, kept, stats, a.peak.shift, device_treat);

    const OutputPaths files(a);
    write_peaks_file(files.peaks, kept, contigs, a.peak.mark_class, a.name, a.peak.trackline);
    if (a.peaks_only) return;
    if (!a.peak.mask_bed_path.empty() || fs::exists(files.masked))
        write_peaks_file(files.masked, removed, contigs, a.peak.mark_class, a.name, a.peak.trackline);
    write_per_peak_counts(files.counts, kept, contigs);
    if (!files.summits.empty()) {
        std::ofstream out(files.summits);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        if (a.peak.trackline)
            out << "track name=\"" << a.name << " (summits)\" description=\"Summits for " << a.name << "\" visibility=1\n";
        for (const auto& peak : kept) {
            int pos = peak.start + peak.summit_offset;
            out << contigs.at(peak.tid).name << '\t' << pos << '\t' << pos + 1 << '\t'
                << a.name << "_peak_" << peak.source_ordinal << '\t'
                << (a.peak.use_pvalue ? peak.neg_log10_p : peak.neg_log10_q) << '\n';
        }
        out.close();
    }
}

void validate_shift(const CliArgs& a) {
    if (a.align.paired && a.peak.shift && (a.peak.mark_class == MarkClass::Narrow || a.peak.broad_paired_spans))
        throw std::runtime_error("--shift must be zero for paired fragment pileups");
}

int run_callpeaks_subcmd(CliArgs& a) {
    const auto start = Clock::now();
    if (a.treat_files.empty()) throw std::runtime_error("Peak calling requires treatment input (-t)");
    check_output_paths({&a, 1});
    Fragments treat, ctrl;
    std::vector<ContigInfo> contigs;
    a.align.paired = a.paired_flag;
    load_peak_input(a.treat_files, a.format, a.align.threads, a.align.paired, treat, contigs);
    validate_shift(a);
    const bool has_ctrl = !a.control_files.empty();
    if (has_ctrl) {
        bool paired = a.align.paired;
        load_peak_input(a.control_files, a.format, a.align.threads, paired, ctrl, contigs);
    }
    if (!a.peak.effective_genome_size && !contigs.empty() && contigs.front().length == INT32_MAX)
        a.peak.effective_genome_size = 2913022398LL; // MACS3 hs default when BED lacks a dictionary
    if (a.automatic_duplicates) {
        int64_t genome = a.peak.effective_genome_size;
        if (!genome) for (const auto& c : contigs) genome += c.length;
        // Pinned MACS3 applies the treatment limit to both pooled tracks.
        a.keep_dup = automatic_duplicate_limit(treat.size(), genome);
    }
    if (a.macs && a.align.paired) a.peak.tsize = 0;
    if (a.align.paired && !treat.empty() && (a.macs || a.keep_dup)) {
        // MACS3 sizes paired windows from the mean template it parsed, before
        // any duplicate limit. Its BEDPE parser divides in single precision.
        int64_t bases = 0;
        for (const auto& f : treat) bases += int64_t(f.span) + f.extra;
        const bool bed = contigs.front().length == INT32_MAX;
        a.peak.template_mean_bp = bed ? float(bases) / float(treat.size()) : float(double(bases) / treat.size());
        a.peak.duplicates_limited = a.keep_dup != 0;
    }
    limit_duplicates(treat, a.align.paired, a.keep_dup);
    limit_duplicates(ctrl, a.align.paired, a.keep_dup);
    fs::create_directories(a.outdir);
    std::vector<BedRegion> mask;
    if (!a.peak.mask_bed_path.empty()) mask = load_mask_bed(a.peak.mask_bed_path, contigs);
    SppResult spp{};
    PeakCallStats stats{};
    call_and_write(a, contigs, treat, has_ctrl ? &ctrl : nullptr, mask, spp, stats);
    const double wall = seconds_since(start);
    if (!a.peaks_only) write_metrics_json(OutputPaths(a).metrics, a.align, a.filter, a.peak,
                       {}, {}, spp, stats, 0.0, wall);
    if (a.quiet) return 0;
    if (a.peaks_only) {
        std::fprintf(stderr, "[nvichip callpeaks] fragments=%zu peaks=%zu d=%d total=%.3fs\n",
                     treat.size(), size_t(stats.peaks_retained), stats.d_used, wall);
        return 0;
    }
    std::fprintf(stderr, "[nvichip callpeaks] fragments=%zu peaks=%lld (masked=%lld) d=%d FRiP=%.4f gpu_call=%.3fs total=%.3fs\n",
                 treat.size(), static_cast<long long>(stats.peaks_retained),
                 static_cast<long long>(stats.peaks_masked), stats.d_used, stats.frip, stats.elapsed_s, wall);
    return 0;
}

void validate_library(const CliArgs& a) {
    validate_shift(a);
    int pipes = 0;
    for (const auto* paths : {&a.se_files, &a.r1_files, &a.r2_files, &a.ctrl_se, &a.ctrl_r1, &a.ctrl_r2})
        pipes += std::count(paths->begin(), paths->end(), "-");
    if (pipes > 1) throw std::runtime_error("Only one FASTQ input can use stdin");
    if (a.refine_peaks) {
        if (!a.align.paired) throw std::runtime_error("--refine-peaks requires paired-end reads");
        for (const auto* paths : {&a.r1_files, &a.r2_files, &a.ctrl_r1, &a.ctrl_r2})
            for (const auto& path : *paths)
                if (path == "-" || !fs::is_regular_file(path))
                    throw std::runtime_error("--refine-peaks needs regular FASTQ files for a second pass");
    }
    if (a.align.paired) {
        if (!a.se_files.empty() || a.r1_files.empty() || a.r1_files.size() != a.r2_files.size())
            throw std::runtime_error("Use either -U or matching -1 and -2 file lists");
        if (!a.ctrl_se.empty() || a.ctrl_r1.size() != a.ctrl_r2.size())
            throw std::runtime_error("Paired treatment requires paired controls with matching file counts");
    } else {
        if (a.se_files.empty()) throw std::runtime_error("Missing single-end reads (-U)");
        if (!a.ctrl_r1.empty() || !a.ctrl_r2.empty())
            throw std::runtime_error("Single-end treatment requires single-end controls (--control-u)");
    }
    validate_fastp(a);
}

std::unique_ptr<FastqPipeline> open_library(const CliArgs& a, bool control = false) {
    auto cfg = a.align;
    if (control) cfg.emit_sam = false;
    const auto& first = control ? (cfg.paired ? a.ctrl_r1 : a.ctrl_se) : (cfg.paired ? a.r1_files : a.se_files);
    const auto opt = fastp_options(a, control);
    return std::make_unique<FastqPipeline>(cfg, first, control ? a.ctrl_r2 : a.r2_files, opt ? &*opt : nullptr);
}

void process_library(CliArgs& a, Bt2Index& index, std::unique_ptr<FastqPipeline> input,
                     const std::vector<BedRegion>& mask,
                     Clock::time_point start, bool batch) {
    const auto& contigs = index.contigs();
    fs::create_directories(a.outdir);
    const bool narrow = a.peak.mark_class == MarkClass::Narrow;
    const bool needs_spp = !a.align.paired && !a.no_spp &&
                           (narrow ? !a.peak.extsize : !a.peaks_only && !a.frip_extsize);
    // Depth sampling and CGF export use host rows. Peak calling and QC
    // can share the filtered GPU rows, including after refinement.
    const bool resident = a.filter.usable_cap <= 0;
    InputPairs original, original_ctrl;
    DeviceLibrary device_treatment, device_control;
    const bool can_bin = a.filter.duplicate_policy == DuplicatePolicy::Remove;
    auto* dt = resident && a.emit_cgf.empty() && (!needs_spp || can_bin) ? &device_treatment : nullptr;
    auto* dc = resident ? &device_control : nullptr;
    // Only treatment NRF and PBC are reported. Skip the extra full-library
    // sort for controls, including after peak refinement.
    auto control_filter = a.filter;
    control_filter.complexity = false;
    auto align_filter = [&](bool control, AlignStats& alignment, FilterStats& filter) {
        AlignConfig cfg = a.align;
        if (control) cfg.emit_sam = false;
        Fragments raw, calling;
        FragmentStore device;
        if (control) input = open_library(a, true);
        align_fastq_gpu(index, *input, cfg, raw, alignment, nullptr, &device);
        input.reset();
        dedup_and_filter_gpu(raw, contigs, cfg.paired, control ? control_filter : a.filter,
                             calling, filter, false, nullptr, &device,
                             control ? dc : dt, a.refine_peaks ? (control ? &original_ctrl : &original) : nullptr);
        alignment.duplicate_fragments = filter.duplicates;
        return calling;
    };

    AlignStats alignment{}, ctrl_alignment{};
    FilterStats filter{}, ctrl_filter{};
    auto treatment = align_filter(false, alignment, filter);
    const bool has_ctrl = !a.ctrl_se.empty() || !a.ctrl_r1.empty();
    Fragments ctrl;
    if (has_ctrl) ctrl = align_filter(true, ctrl_alignment, ctrl_filter);
    if (!batch) index.release_gpu();

    if (a.refine_peaks) {
        auto refine_start = Clock::now();
        std::vector<Peak> preliminary;
        PeakCallStats preliminary_stats;
        call_peaks_gpu(treatment, has_ctrl ? &ctrl : nullptr, contigs, true, a.peak, preliminary,
                       preliminary_stats, dt, has_ctrl ? dc : nullptr, false);
        auto recheck = [&](bool control, InputPairs& pairs, Fragments& calling, AlignStats& aln,
                           FilterStats& filtered, DeviceLibrary* resident_library) {
            refine_pairs(a, control, contigs, preliminary, pairs, aln);
            if (aln.rechecked_pairs) {
                // A changed placement can change the duplicate winner away from
                // the initial peak too. Recompute eligibility genome-wide.
                if (resident_library) resident_library->rows.allocate(0);
                dedup_and_filter_gpu(pairs.rows, contigs, true, control ? control_filter : a.filter,
                                     calling, filtered, false, &pairs.quality, nullptr, resident_library);
                aln.duplicate_fragments = filtered.duplicates;
            }
            pairs = {};
        };
        recheck(false, original, treatment, alignment, filter, dt);
        if (has_ctrl) recheck(true, original_ctrl, ctrl, ctrl_alignment, ctrl_filter, dc);
        alignment.rechecked_control_pairs = ctrl_alignment.rechecked_pairs;
        alignment.refinement_time_s = seconds_since(refine_start);
        if (!a.quiet) std::fprintf(stderr, "[nvichip refine] preliminary=%zu treatment_pairs=%lld "
                                  "control_pairs=%lld time=%.3fs\n", preliminary.size(),
                                  static_cast<long long>(alignment.rechecked_pairs),
                                  static_cast<long long>(ctrl_alignment.rechecked_pairs), alignment.refinement_time_s);
    }
    if (!a.emit_cgf.empty()) write_fragments_bin(a.emit_cgf, treatment, contigs, a.align.paired);

    SppResult spp{};
    PeakCallStats stats{};
    if (a.subcmd != "align")
        call_and_write(a, contigs, treatment, has_ctrl ? &ctrl : nullptr, mask, spp, stats, dt, has_ctrl ? dc : nullptr);
    const double wall = seconds_since(start);
    if (!a.peaks_only) write_metrics_json(OutputPaths(a).metrics, a.align, a.filter, a.peak,
                       alignment, filter, spp, stats, batch ? 0 : index.load_time_s(), wall);
    if (a.quiet) return;
    if (a.peaks_only) {
        std::fprintf(stderr, "[nvichip %s] %s in=%zu usable=%zu peaks=%zu d=%d "
                     "align=%.3fs io=%.3fs dedup=%.3fs spp=%.3fs peaks=%.3fs total=%.3fs\n",
                     a.subcmd.c_str(), a.align.sample_id.c_str(), size_t(alignment.total_input), size_t(filter.selected),
                     size_t(stats.peaks_retained), stats.d_used, alignment.align_time_s, alignment.io_time_s,
                     filter.dedup_filter_time_s, spp.elapsed_s, stats.elapsed_s, wall);
        return;
    }
    std::fprintf(stderr, "[nvichip %s] %s in=%lld mapped=%lld usable=%lld dup=%lld NRF=%.3f | "
                 "align=%.2fs dedup=%.2fs spp=%.2fs peaks=%.2fs (%lld peaks, FRiP=%.4f) | total=%.2fs\n",
                 a.subcmd.c_str(), a.align.sample_id.c_str(), static_cast<long long>(alignment.total_input),
                 static_cast<long long>(alignment.mapped_fragments), static_cast<long long>(filter.usable),
                 static_cast<long long>(filter.duplicates), filter.nrf, alignment.align_time_s,
                 filter.dedup_filter_time_s, spp.elapsed_s, stats.elapsed_s,
                 static_cast<long long>(stats.peaks_retained), stats.frip, wall);
}

std::vector<CliArgs> read_manifest(const CliArgs& base) {
    std::ifstream manifest(base.manifest_path);
    if (!manifest) throw std::runtime_error("Cannot open batch manifest: " + base.manifest_path);
    std::vector<CliArgs> rows;
    std::unordered_set<std::string> outputs;
    std::string line;
    int line_no = 0;
    while (std::getline(manifest, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::istringstream stream(line);
        std::vector<std::string> cols;
        for (std::string col; std::getline(stream, col, '\t'); ) cols.push_back(col == "-" ? "" : col);
        if (cols.size() >= 2 && cols[0] == "sample_id" && cols[1] == "assay") continue;
        try {
            if (cols.size() < 6 || cols.size() > 9 || cols[0].empty() || cols[2].empty())
                throw std::runtime_error("Expected 6 to 9 tab-separated fields including sample ID and peak type");
            if (line.find('\0') != std::string::npos)
                throw std::runtime_error("Unexpected NUL byte");
            cols.resize(9);
            auto a = base;
            a.align.sample_id = cols[0];
            a.assay = cols[1];
            if (cols[2] != "narrow" && cols[2] != "broad")
                throw std::runtime_error("Peak type must be narrow or broad");
            a.force_broad = cols[2] == "broad";
            if (a.assay.empty()) throw std::runtime_error("Missing assay");
            resolve_presets(a);
            a.align.paired = cols[3] == "pe" || cols[3] == "paired";
            if (!a.align.paired && cols[3] != "se" && cols[3] != "single")
                throw std::runtime_error("Layout must be se or pe");
            if (a.align.paired) {
                a.r1_files = split_csv(cols[4]);
                a.r2_files = split_csv(cols[5]);
                if (!cols[6].empty()) a.ctrl_r1 = split_csv(cols[6]);
                if (!cols[7].empty()) a.ctrl_r2 = split_csv(cols[7]);
            } else {
                if (!cols[5].empty() || !cols[7].empty()) throw std::runtime_error("Unexpected mate for SE sample");
                a.se_files = split_csv(cols[4]);
                if (!cols[6].empty()) a.ctrl_se = split_csv(cols[6]);
            }
            validate_library(a);
            if (cols[8].empty()) {
                const fs::path sample(cols[0]);
                if (sample.is_absolute() || sample.lexically_normal() == "." ||
                    std::find(sample.begin(), sample.end(), "..") != sample.end())
                    throw std::runtime_error("Use a relative sample ID without '..' or specify the output directory in column 9");
                a.outdir = (fs::path(base.outdir) / sample).string();
            } else a.outdir = cols[8];
            if (!outputs.emplace(fs::absolute(a.outdir).lexically_normal().string()).second)
                throw std::runtime_error("Repeated output directory: " + a.outdir);
            rows.push_back(std::move(a));
        } catch (const std::exception& e) {
            throw std::runtime_error("Manifest line " + std::to_string(line_no) + ": " + e.what());
        }
    }
    if (manifest.bad() || rows.empty()) throw std::runtime_error("Unreadable or empty manifest");
    if (std::none_of(rows.begin(), rows.end(), [](const CliArgs& r) { return !r.ctrl_se.empty() || !r.ctrl_r1.empty(); })) {
        if (base.peak.ratio != 1) throw std::runtime_error("--ratio requires a control");
        if (base.fastp && base.fastp->control_poly_g)
            throw std::runtime_error("--control-trim-poly-g requires control FASTQ inputs");
    }
    return rows;
}

int run_alignment(CliArgs& a) {
    const auto start = Clock::now();
    const bool batch = a.subcmd == "batch";
    if (a.index_prefix.empty()) throw std::runtime_error("Missing Bowtie2 index prefix (-x)");
    std::vector<CliArgs> rows;
    if (batch) rows = read_manifest(a);
    else {
        validate_library(a);
        rows.push_back(a);
    }
    check_output_paths(rows);
    // Regular input files can be decoded while CUDA loads the index.
    auto input = open_library(rows.front());
    Bt2Index index;
    index.load(a.index_prefix, a.build_12mer);
    if (!a.quiet) std::fprintf(stderr, "[nvichip] Loaded Bowtie2 index (%u contigs, %.2f Mb ACGT) in %.3fs\n",
                 index.n_contigs(), index.length() / 1e6, index.load_time_s());
    if (a.align.sam_only) {
        AlignStats stats{};
        Fragments unused;
        align_fastq_gpu(index, *input, a.align, unused, stats);
        if (!a.quiet) std::fprintf(stderr, "[nvichip bowtie2] %lld of %lld %s mapped (%.2f%%) in %.2fs\n",
                     static_cast<long long>(stats.mapped_fragments), static_cast<long long>(stats.total_input),
                     a.align.paired ? "pairs" : "reads",
                     stats.total_input ? 100.0 * stats.mapped_fragments / stats.total_input : 0.0, seconds_since(start));
        return 0;
    }
    for (const auto& name : a.filter.calling_contigs)
        if (index.contig_id(name) < 0) throw std::runtime_error("Unknown calling contig: " + name);
    const auto gsize = index.effective_acgt_size(a.filter.calling_contigs);
    std::vector<BedRegion> mask;
    if (!a.peak.mask_bed_path.empty()) mask = load_mask_bed(a.peak.mask_bed_path, index.contigs());
    for (auto& row : rows) {
        if (!row.peak.effective_genome_size) row.peak.effective_genome_size = gsize;
        const auto row_start = batch ? Clock::now() : start;
        if (!input) input = open_library(row);
        process_library(row, index, std::move(input), mask, row_start, batch);
    }
    if (batch && !a.quiet) std::fprintf(stderr, "[nvichip batch] Completed %zu libraries in %.2fs\n", rows.size(), seconds_since(start));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        CliArgs a = parse_cli(argc, argv);
        if (a.align.sam_only || a.subcmd == "run" || a.subcmd == "batch" || a.subcmd == "align") return run_alignment(a);
        if (a.subcmd == "callpeaks") return run_callpeaks_subcmd(a);
        if (a.subcmd == "spp") return run_spp_subcmd(a);
        throw std::runtime_error("Unknown subcommand: " + a.subcmd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[nvichip ERROR] %s\n", e.what());
        return 1;
    }
}
