#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace nvichip {

// Fragment bitflags matching tree-of-life-clock (tolc.preprocessing.fragments)
constexpr uint8_t FRAG_REVERSE    = 1u << 0; // SE read strand or PE read 1 strand is '-'
constexpr uint8_t FRAG_DUPLICATE  = 1u << 1; // Marked PCR/optical duplicate
constexpr uint8_t FRAG_QCFAIL     = 1u << 2; // QC-fail record
constexpr uint8_t FRAG_DISCORDANT = 1u << 3; // PE discordant / improper pair
constexpr uint8_t FRAG_MAPPED     = 1u << 4; // Internal: mapped primary fragment
constexpr uint8_t FRAG_R2_REVERSE = 1u << 5; // Internal: PE mate 2 is reverse strand

enum class AlignPreset {
    VeryFast,
    Fast,
    Sensitive,
    VerySensitive
};

enum class AlignMode {
    EndToEnd,
    Local
};

enum class DuplicatePolicy {
    Remove,
    RetainMarked
};

enum class MarkClass {
    Narrow,
    Broad
};

enum class BroadBackground {
    Genome, // --nolambda (tolc default for broad histone marks)
    Local   // MACS3 local lambda
};

enum class AssayType {
    Custom,
    ChipSeq,
    CutAndRun,
    CutAndTag,
    MintChip
};

struct ReadOptions {
    uint64_t skip = 0, upto = UINT64_MAX;
    uint32_t trim5 = 0, trim3 = 0;
    bool phred64 = false, ignore_quals = false;
};

struct AlignConfig {
    ReadOptions input;
    bool emit_bam = false;
    AlignPreset preset = AlignPreset::Sensitive;
    AlignMode mode = AlignMode::EndToEnd;

    // Pairing settings (--fr orientation throughout, matching tolc)
    bool paired = false;
    int32_t min_pe_span_bp = 0;
    int32_t max_pe_span_bp = 500;   // 500 for ChIP-seq/Mint-ChIP, 1000 for CUT&RUN/CUT&Tag
    bool dovetail = false;          // true for CUT&RUN / CUT&Tag
    bool no_mixed = true;
    bool no_discordant = true;

    // Bowtie2 scoring parameters (exact defaults)
    int32_t match_bonus = 0;        // 0 for end-to-end, 2 for local
    int32_t mismatch_max = 6;       // --mp MX,MN
    int32_t mismatch_min = 2;
    int32_t np_penalty = 1;         // --np
    int32_t rdg_open = 5;           // --rdg 5,3
    int32_t rdg_ext = 3;
    int32_t rfg_open = 5;           // --rfg 5,3
    int32_t rfg_ext = 3;
    int32_t gbar = 4;               // --gbar 4 (forbid gaps within 4bp of read ends)

    // Seed parameters (set automatically from preset if <= 0)
    bool one_mismatch_seed = false;
    bool no_fw = false, no_rc = false;
    char n_function = 0;
    float n_intercept = 0, n_slope = 0;
    int32_t seed_len = 0;           // 22 for sensitive/fast/very-fast, 20 for very-sensitive
    double seed_ival_const = 1.0;   // S,1,1.15 for sensitive
    double seed_ival_coeff = 1.15;
    int32_t max_cands_per_read = 0; // Effort cap per read (from preset)
    int32_t max_rescue_anchors = 0; // Paired-end mate rescue budget

    // GPU batching
    int32_t batch_size = 524288;    // Reads (SE) or pairs (PE) per GPU batch
    int32_t threads = 8;
    bool emit_sam = false;
    bool sam_only = false;
    bool no_unal = false;
    bool xeq = false;
    bool no_header = false;
    bool no_sq = false;
    bool no_overlap = false;
    bool no_contain = false;
    bool profile = false;
    std::string rg_fields;
    char score_function = 0;
    double score_intercept = 0, score_slope = 0;
    uint32_t tie_seed = 0;
    std::string sam_path;
    std::string read_group_id = "RUN1";
    std::string sample_id = "SAMPLE";

    void apply_preset(AlignPreset p, AlignMode m) {
        preset = p;
        mode = m;
        match_bonus = (m == AlignMode::Local) ? 2 : 0;
        switch (p) {
            case AlignPreset::VeryFast:
                seed_len = 22;
                seed_ival_const = 0.0;
                seed_ival_coeff = 2.50;
                max_cands_per_read = 16;
                max_rescue_anchors = 4;
                break;
            case AlignPreset::Fast:
                seed_len = 22;
                seed_ival_const = 0.0;
                seed_ival_coeff = 2.50;
                max_cands_per_read = 24;
                max_rescue_anchors = 8;
                break;
            case AlignPreset::Sensitive:
                seed_len = 22;
                seed_ival_const = 1.0;
                seed_ival_coeff = 1.15;
                max_cands_per_read = 40;
                max_rescue_anchors = 12;
                break;
            case AlignPreset::VerySensitive:
                seed_len = 20;
                seed_ival_const = 1.0;
                seed_ival_coeff = 0.50;
                max_cands_per_read = 64;
                max_rescue_anchors = 20;
                break;
        }
        if (m == AlignMode::Local) {
            seed_ival_const = 1.0;
            switch (p) {
                case AlignPreset::VeryFast:      seed_len = 25; seed_ival_coeff = 2.00; break;
                case AlignPreset::Fast:          seed_len = 22; seed_ival_coeff = 1.75; break;
                case AlignPreset::Sensitive:     seed_len = 20; seed_ival_coeff = 0.75; break;
                case AlignPreset::VerySensitive: seed_len = 20; seed_ival_coeff = 0.50; break;
            }
        }
    }
};

struct FilterConfig {
    bool complexity = true;
    int32_t min_mapq = 30;
    bool require_both_mates = true;
    DuplicatePolicy duplicate_policy = DuplicatePolicy::Remove;
    int64_t usable_cap = -1; // -1 = no cap (tolc default: null)
    uint64_t seed = 42;
    std::vector<std::string> calling_contigs; // empty = all contigs
};

struct SppConfig {
    int32_t truncate_bp = 50;
    int32_t shift_start = -500;
    int32_t shift_step = 5;
    int32_t shift_end = 1500;
    int32_t exclusion_lower_bp = -500;
    int32_t exclusion_upper_offset_bp = 10;
    int32_t exclusion_upper_floor_bp = 100;
    int64_t diagnostic_cap = 15000000;
};

struct PeakConfig {
    MarkClass mark_class = MarkClass::Narrow;
    double qvalue = 0.01;
    bool use_pvalue = false;
    bool trackline = false;
    double ratio = 1.0;
    float fe_cutoff = 1.0f;
    bool broad_paired_spans = true;  // Use observed templates unless fixed R1 extension is requested
    double broad_cutoff = 0.10;
    BroadBackground broad_background = BroadBackground::Genome;
    int32_t broad_extension_bp = 2000;
    int32_t extsize = 0;           // 0 = auto (PE: BAMPE actual span; SE: SPP estimate; broad: 2000)
    int32_t shift = 0;             // MACS3 --shift 0
    int32_t tsize = 0;             // 0 = auto from reads (first 10 SE reads or mean PE span)
    float template_mean_bp = 0;    // PE mean template as MACS3 parsed it, before --keep-dup (0 = calling library)
    bool duplicates_limited = false; // PE: --keep-dup other than all recomputed the mean of the kept templates
    int32_t minlen = 0;            // 0 = auto (d)
    int32_t maxgap = 0;            // 0 = auto (tsize)
    int32_t slocal = 1000;
    int32_t llocal = 10000;
    int64_t effective_genome_size = 0; // 0 = auto (sum of ACGT bases in index on calling contigs)
    bool nolambda = false;         // auto-true for broad+genome
    bool use_control = false;
    bool scale_to_large = false;   // MACS3 default: scale larger to smaller (tocontrol if treat > ctrl)
    std::string mask_bed_path;
    std::string peak_name_prefix = "peaks";
};

// Compact 32-byte aligned fragment record (fits cleanly in GPU & host RAM)
// For SE: start = ref_start, span = ref_footprint, extra = read_len - footprint,
//         r1_5p = (reverse ? ref_end : ref_start), score = alignment score
// For PE: start = min(start1, start2), span = max(end1, end2) - start,
//         extra = |tlen| - span, r1_5p = 5' end of mate1, r2_5p = 5' end of mate2
struct alignas(8) AlignedFragment {
    int32_t tid;       // Contig index (-1 if unmapped)
    int32_t start;     // 0-based start (PE: smaller mate start)
    int32_t span;      // SE alignment footprint; PE larger mate end - start
    int32_t extra;     // SE read_len - span; PE |tlen| - span
    int32_t r1_5p;     // 5' coordinate of read 1 (for markdup & broad read_1 tags)
    int32_t r2_5p;     // 5' coordinate of read 2 (for PE markdup; 0 for SE)
    int16_t score;     // Primary alignment score (or pair score) for markdup tie-breaking
    uint8_t mapq_min;  // SE: mapq; PE: min(mapq1, mapq2)
    uint8_t mapq_max;  // SE: mapq; PE: max(mapq1, mapq2)
    uint8_t flags;     // FRAG_* bits
    uint8_t pad0;
    uint16_t read_len; // SE: read length; PE: read1 length
};
static_assert(sizeof(AlignedFragment) == 32, "AlignedFragment must be 32 bytes");

struct ContigInfo {
    std::string name;
    int64_t length = 0;
};

struct AlignStats {
    int64_t total_input = 0;            // SE reads or PE pairs
    int64_t mapped_fragments = 0;       // Aligned SE reads or concordant PE pairs
    int64_t unique_exact_fast = 0;      // Finalized in Stage 1 exact unique fast path
    int64_t multi_exact_fast = 0;       // Finalized in Stage 1 exact multi-hit fast path
    int64_t seed_dp_mapped = 0;         // Mapped via Stage 2-4 seed + DP
    int64_t mate_rescued = 0;           // PE pairs rescued via anchored mate DP
    int64_t rechecked_pairs = 0;        // Pairs realigned after preliminary peak calling
    int64_t rechecked_control_pairs = 0;
    double refinement_time_s = 0.0;
    int64_t unmapped = 0;
    int64_t duplicate_fragments = 0;
    int64_t high_mapq_fragments = 0;    // MAPQ >= min_mapq before dedup
    double align_time_s = 0.0;
    double io_time_s = 0.0;
};

struct FilterStats {
    int64_t examined = 0;
    int64_t excl_qcfail = 0;
    int64_t excl_discordant = 0;
    int64_t excl_low_mapq = 0;
    int64_t excl_outside_contigs = 0;
    int64_t qualified = 0;
    int64_t duplicates = 0;
    int64_t unique_qualified = 0;
    int64_t usable = 0;
    int64_t selected = 0;
    int64_t selected_duplicates = 0;

    // Complexity metrics (NRF, PBC1, PBC2) on qualified fragments
    int64_t distinct_locations = 0;
    int64_t once_locations = 0;
    int64_t twice_locations = 0;
    double nrf = 0.0;
    double pbc1 = 0.0;
    double pbc2 = 0.0;
    double dedup_filter_time_s = 0.0;
};

struct SppResult {
    bool valid = false;
    int64_t reads_used = 0;
    int32_t read_length_bp = 0;
    int32_t fragment_length_bp = 0;
    int32_t initial_estimate_bp = 0; // nonzero when a near tie triggered full-library estimation
    bool near_tie = false;
    int32_t estimates[3] = {0, 0, 0};
    double correlations[3] = {0.0, 0.0, 0.0};
    int32_t phantom_peak = 0;
    double phantom_correlation = 0.0;
    int32_t minimum_shift = 0;
    double minimum_correlation = 0.0;
    double nsc = 0.0;
    double rsc = 0.0;
    int32_t quality_tag = 0;
    double elapsed_s = 0.0;
};

struct Peak {
    int32_t tid = 0;
    int32_t start = 0;
    int32_t end = 0;
    int32_t summit_offset = -1; // offset from start (-1 for broadPeak)
    int32_t score = 0;          // MACS3 uses int(10 * qscore)
    float pileup = 0.0f;
    float fold_enrichment = 0.0f;
    float neg_log10_p = 0.0f;
    float neg_log10_q = 0.0f;
    // Populated by overlap scan
    int64_t total_fragments = 0;
    int64_t duplicate_fragments = 0;
    uint64_t source_ordinal = 0; // 1-based ID before the artefact mask
};

struct PeakCallStats {
    int64_t treatment_fragments = 0;
    int64_t control_fragments = 0;
    int64_t effective_genome_size = 0;
    double lambda_bg = 0.0;
    int32_t d_used = 0;
    int32_t overlap_extension_bp = 0; // SE length for counts and FRiP, zero for PE
    int32_t tsize_used = 0;
    int32_t median_span_bp = 0; // Lower median of selected PE treatment spans, zero if unavailable
    int32_t minlen_used = 0;
    int32_t maxgap_used = 0;
    int64_t peaks_called = 0;
    int64_t peaks_masked = 0;
    int64_t peaks_retained = 0;
    int64_t overlapping_fragments = 0;
    int64_t overlapping_duplicates = 0;
    double frip = 0.0;
    double elapsed_s = 0.0;
};

// Apply tree-of-life-clock assay & histone mark presets
inline void apply_tolc_assay(AssayType assay, AlignConfig& align, FilterConfig& filter) {
    switch (assay) {
        case AssayType::ChipSeq:
        case AssayType::MintChip:
            align.max_pe_span_bp = 500;
            align.dovetail = false;
            align.no_mixed = true;
            align.no_discordant = true;
            filter.duplicate_policy = DuplicatePolicy::Remove;
            break;
        case AssayType::CutAndRun:
            align.max_pe_span_bp = 1000;
            align.dovetail = true;
            align.no_mixed = true;
            align.no_discordant = true;
            filter.duplicate_policy = DuplicatePolicy::Remove;
            break;
        case AssayType::CutAndTag:
            align.max_pe_span_bp = 1000;
            align.dovetail = true;
            align.no_mixed = true;
            align.no_discordant = true;
            filter.duplicate_policy = DuplicatePolicy::RetainMarked;
            break;
        case AssayType::Custom:
            break;
    }
}

inline bool is_tolc_broad_mark(const std::string& mark) {
    static const char* kBroad[] = {
        "H3K27me3", "H3K36me3", "H3K4me1", "H3K79me2", "H3K79me3",
        "H3K9me1", "H3K9me2", "H3K9me3", "H4K16ac", "H4K20me1"
    };
    for (const char* b : kBroad) {
        if (mark == b) return true;
    }
    return false;
}

inline void apply_tolc_mark(const std::string& mark, PeakConfig& peak) {
    if (is_tolc_broad_mark(mark)) {
        peak.mark_class = MarkClass::Broad;
        peak.qvalue = 0.01;
        peak.broad_cutoff = 0.10;
        peak.broad_background = BroadBackground::Genome;
        peak.broad_extension_bp = 2000;
        peak.nolambda = true;
    } else {
        peak.mark_class = MarkClass::Narrow;
        peak.qvalue = 0.01;
        peak.nolambda = false;
    }
}

} // namespace nvichip
