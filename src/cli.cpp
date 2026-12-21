#include "cli.hpp"
#include "version.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;
namespace nvichip {

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    if (s.empty() || s.back() == ',') throw std::runtime_error("Empty entry in file or contig list");
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) throw std::runtime_error("Empty entry in file or contig list");
        out.push_back(item);
    }
    return out;
}

void print_usage() {
    std::fprintf(stderr,
R"(nvichip | GPU alignment and peak calling for ChIP-seq
Usage:
  nvichip --version            Print the nvichip version and exit
  nvichip bowtie2 -x INDEX (-U reads.fq.gz | -1 r1.fq.gz -2 r2.fq.gz) [-S out.sam]
  nvichip macs3 callpeak -t FILE... [-c FILE...] [-f BAM|BAMPE|SAM|BED|BEDPE|CGF] [-n NAME]
  nvichip run       [options]   Align FASTQ reads, filter fragments and call peaks
  nvichip batch     [options]   Process multiple libraries with one index load
  nvichip align     [options]   Align and filter reads with optional CGF, SAM or BAM output
  nvichip callpeaks [options]   Call peaks from filtered alignments or fragments
  nvichip spp       [options]   GPU SPP strand cross-correlation fragment length from .cgf

Inputs and outputs
  -x <prefix>               Bowtie2 index prefix (<prefix>.1.bt2 .. .4.bt2)
  --manifest <file.tsv>     Batch TSV: sample_id, assay, peaks(narrow|broad), layout(se|pe), r1, r2(-), ctrl_r1(-), ctrl_r2(-), outdir
  -U <fq1[,fq2,...]>        Single-end FASTQ / FASTQ.GZ input(s), - for stdin
  -1 <fq1[,...]>            Paired-end Read 1 FASTQ / FASTQ.GZ input(s)
  -2 <fq2[,...]>            Paired-end Read 2 FASTQ / FASTQ.GZ input(s)
  --control-u <fq,...>      Optional matched control SE FASTQ(.gz)
  --control-1 <fq,...>      Optional matched control PE R1 FASTQ(.gz)
  --control-2 <fq,...>      Optional matched control PE R2 FASTQ(.gz)
                            Repeat any FASTQ input flag to append files in order.
  -t, --treatment FILE...   Treatment fragments or alignments (callpeak, callpeaks, spp)
  -f, --format FORMAT       AUTO (default), SAM, BAM, BAMPE, BED, BEDPE, CGF. BAMPE uses actual spans.
  -c, --control FILE...     Optional pooled control fragments or alignments
  -o, --outdir <dir>        Output directory (default: .)
  -n, --name <prefix>       Output prefix (NA in callpeak, peaks in run/callpeaks)
  -S, --emit-sam FILE       SE or PE SAM output, - for stdout (default in bowtie2 mode)
  --emit-bam FILE           Unsorted BAM instead of SAM, - for stdout (requires HTSlib)
  --peaks-only              Write only the retained peak file and any explicitly requested export
  --refine-peaks            Realign every mapped pair near preliminary peaks with Bowtie2, then call again
                            Paired end-to-end run or batch. Requires HTSlib and bowtie2 on PATH
  --quiet                   Suppress progress and summary messages
  --xeq                     Use = and X for matches and substitutions in CIGAR
  --no-unal --no-hd --no-sq Suppress unmapped records, the header, or reference lines
  --rg-id ID --rg TAG:VAL   Read group ID and repeatable extra fields
  --emit-cgf <path>         Save filtered calling fragments to compact .cgf binary

Raw reads (optional, run and batch only)
  --trim                    Built-in fastp 1.3.6-compatible trimming, validation and QC reports.
                            Regular files per mate (comma-separated supported), Phred+33, Q15, 40%% unqualified, <=5 Ns
  --fastp EXE               Stream external fastp 1.3.6 into alignment (eight fastp workers, one file per mate)
  --trim-length, --fastp-length N      Minimum retained length (35, or 20 for CUT&RUN and CUT&Tag)
  --trim-adapter, --fastp-adapter VAL  auto (default), none or an explicit read 1 adapter
  --trim-adapter2, --fastp-adapter2 S  Read 2 adapter with explicit read 1 adapter
  --trim-poly-g, --fastp-poly-g MODE   auto (header, default), on or off; comma-separated per file with --trim
  --control-trim-poly-g MODE[,...]     Separate poly-G mode(s) for control FASTQ file(s)
  --trim-prefix SEQ                    Required SE treatment prefix (ACGT); fail with record number if missing, else strip first
  --trim-front1/--trim-front2 N        Required mate prefixes for paired Mint-ChIP (or --fastp-front1/2)

Assay defaults
  --assay <name>            chip-seq | cut-and-run | cut-and-tag | mint-chip
                            chip-seq, mint-chip: 500 bp span, no dovetail, remove duplicates
                            cut-and-run: 1000 bp span and dovetail (tethered cleavage), remove duplicates
                            cut-and-tag: as cut-and-run, keep and mark duplicates (Tn5 bias, low input)

Alignment options
  --very-fast | --fast | --sensitive (default) | --very-sensitive
  --end-to-end (default) | --local | --very-sensitive-local (also other -local presets)
  -p, --threads N           Host FASTQ/BAM decoding threads (default 8)
  -q --reorder              FASTQ in input order (alignment commands)
  --phred33 | --phred64     Input quality encoding (default Phred+33)
  --ignore-quals            Use the maximum mismatch penalty regardless of quality
  -5, --trim5 N  -3, --trim3 N    Trim bases from each end before aligning
  -s, --skip N  -u, --upto N      Skip N reads/pairs or limit the number after skipping
  -N 0|1 -L N -i S,A,B      Seed mismatches, length 12..32, spacing floor(A+B*sqrt(length))
  --n-ceil F,A,B            Maximum ambiguous bases per read (default L,0,0.15)
  --score-min F,A,B         Minimum score, F is C, L, S or G
  --mp MX,MN --np N --ma N  Mismatch, ambiguous-base penalty and local match bonus
  --rdg O,E --rfg O,E --gbar N
  --nofw | --norc           Restrict the read or first mate to reverse or forward strand
  --fr --no-mixed --no-discordant   Only concordant FR pairs are reported
  --no-overlap --no-contain         Restrict acceptable PE geometry
  -I, --minins N            Minimum PE fragment span (default 0)
  -X, --maxins N            Max PE fragment span (default: 500; 1000 for CUT&RUN/CUT&Tag)
  --dovetail                Allow dovetailing PE mates (default: off; on for CUT&RUN/CUT&Tag)
  --batch-size <int>        Reads/pairs per GPU batch (default: 524288 SE / 262144 PE)
  --no-12mer-lut            Use Bowtie2 10-mer ftab directly instead of building a longer GPU lookup table

Filtering and duplicate selection
  --min-mapq <int>          Minimum MAPQ (default: 30)
  --require-both-mates      Apply MAPQ to both PE mates (default: true)
  --duplicate-policy <pol>  remove (default) | retain_marked (CUT&Tag)
  --calling-contigs <c,...> Comma-separated nuclear calling contigs (or path to 1-per-line file)
  --usable-cap <int>        Optional seeded cap on usable fragments
  --seed <int>              Seed for the calling and SPP sampling streams (default: 42)

Peak calling options
  --paired                  Treat SAM/BAM input in `callpeaks` as paired-end (BAMPE)
  -g, --gsize N|hs|mm|ce|dm         Effective genome size (default: auto ACGT bases on calling contigs)
  -q, --qvalue <float>      FDR cutoff (callpeak defaults to 0.05, run, batch and callpeaks to 0.01)
  -p, --pvalue FLOAT        Use unadjusted p-values (short -p only for peak commands)
  --keep-dup all|auto|N     Limit identical tags or templates after pooling
  --fe-cutoff FLOAT         Minimum fold enrichment (default 1)
  --trackline               Include UCSC track headers on peak files and summits
  --ratio FLOAT             Treatment to control scaling ratio (1 means automatic)
  --slocal N --llocal N     Small and large background windows (1000 and 10000)
  --scale-to small|large    Scale to smaller or larger library (--to-large selects large)
  --verbose 0..3            Suppress callpeak summary at levels 0 and 1
  --nomodel                 Use --extsize or 200 bp for single-end callpeak
  --broad                   Call broad peaks. In run, batch and callpeaks: genome background,
                            cutoff 0.10, 2 kb extension. In callpeak: local background
  --broad-cutoff <float>    Level-2 broad q-value cutoff (default: 0.10)
  --broad-pileup <mode>     Paired broad peaks: native (default) | fixed (extend mate 1)
  --broad-bg <mode>         genome (--nolambda, default) | local
  --nolambda                Disable local lambda (use genome-wide background)
  --extsize <int>           SE or fixed pileup extension (default: auto via GPU SPP; 2000 for broad)
  --frip-extsize <int>      SE fragment length for counts and FRiP (default: SPP for broad)
  --shift <int>             Read 5' shift (default: 0)
  -s, --tsize <int>         Tag size override (ignored for paired callpeak input)
  --min-length <int>        Minimum peak length override (default: d)
  --max-gap <int>           Maximum gap merge override (default: tsize)
  --mask <file.bed[.gz]>    Artefact/blacklist mask BED (removes overlapping peaks whole)
  --spp-cap N               Set a fixed diagnostic cap (0 uses all, disables automatic recheck)
  --no-spp                  Skip GPU SPP estimation (use --extsize or 200 fallback)
  --profile                 Report GPU alignment stage timings (adds synchronization)

Narrow SE FASTQ runs recheck near-tied estimates on all reads after a 15M sample.
Use nvichip -x ... or nvichip callpeak ... as shorthand. callpeak uses MACS-style
output names, local background, --keep-dup 1, and native spans for broad BAMPE.
run, batch and callpeaks call at q <= 0.01, a stricter cutoff for calling directly
from FASTQ; callpeak matches MACS3 at q <= 0.05. SAM/BAM input needs HTSlib.
)");
}

template<typename T>
T number(const std::string& value, const char* option) {
    T result;
    auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (ec != std::errc{} || end != value.data() + value.size())
        throw std::runtime_error(std::string("Invalid value for ") + option + ": " + value);
    return result;
}

AssayType assay_type(const std::string& v) {
    if (v == "chip-seq" || v == "ChIP-seq") return AssayType::ChipSeq;
    if (v == "cut-and-run" || v == "CUT&RUN") return AssayType::CutAndRun;
    if (v == "cut-and-tag" || v == "CUT&Tag") return AssayType::CutAndTag;
    if (v == "mint-chip" || v == "mint-chip-seq" || v == "Mint-ChIP-seq") return AssayType::MintChip;
    throw std::runtime_error("Unknown assay: " + v);
}

// Resolve per-library defaults only after parsing explicit options. The same
// rules apply to manifest rows and individual invocations, in any flag order.
void resolve_presets(CliArgs& a) {
    if (!a.assay.empty()) {
        AlignConfig align;
        FilterConfig filter;
        apply_assay_preset(assay_type(a.assay), align, filter);
        if (!a.span_set) a.align.max_pe_span_bp = align.max_pe_span_bp;
        if (!a.policy_set) a.filter.duplicate_policy = filter.duplicate_policy;
        a.align.dovetail |= align.dovetail;
    }
    if (a.fastp && !a.fastp->min_length) {
        const auto type = a.assay.empty() ? AssayType::Custom : assay_type(a.assay);
        a.fastp->min_length = type == AssayType::CutAndRun || type == AssayType::CutAndTag ? 20 : 35;
    }
    if (a.align.min_pe_span_bp < 0 || a.align.min_pe_span_bp > a.align.max_pe_span_bp ||
        a.align.max_pe_span_bp > 1000000) throw std::runtime_error("Invalid -I or -X fragment limits");
    if (a.force_broad) {
        a.peak.mark_class = MarkClass::Broad;
        if (a.peak.extsize) a.peak.broad_extension_bp = a.peak.extsize;
        if (a.peak.qvalue > a.peak.broad_cutoff)
            throw std::runtime_error("--broad-cutoff must be at least --qvalue");
    }
}

void validate_fastp(const CliArgs& a) {
    if (!a.fastp) return;
    const auto& f = *a.fastp;
    const auto& in = a.align.input;
    const std::string mode = f.builtin ? "--trim" : "--fastp";
    if (a.refine_peaks || a.peaks_only || in.phred64 || in.skip || in.upto != UINT64_MAX || in.trim5 || in.trim3)
        throw std::runtime_error(mode + " requires full Phred+33 input without additional trimming, refinement or --peaks-only");
    const bool mint = !a.assay.empty() && assay_type(a.assay) == AssayType::MintChip;
    if (mint || f.front1 || f.front2) {
        if (!mint || !a.align.paired || !f.front1 || !f.front2 || *f.front1 < 0 || *f.front2 < 0)
            throw std::runtime_error("Mint-ChIP trimming requires paired reads and nonnegative values for " +
                                     mode + "-front1 and " + mode + "-front2");
    }
    if (!f.prefix.empty()) {
        if (!f.builtin) throw std::runtime_error("--trim-prefix requires --trim");
        if (a.align.paired) throw std::runtime_error("--trim-prefix requires single-end reads");
    }
    if (!f.adapter2.empty() && (!a.align.paired || f.adapter == "auto" || f.adapter == "none"))
        throw std::runtime_error(mode + "-adapter2 requires paired reads with an explicit first adapter");
    if (f.builtin) {
        for (const auto* group : {&a.se_files, &a.r1_files, &a.r2_files, &a.ctrl_se, &a.ctrl_r1, &a.ctrl_r2}) {
            for (const auto& path : *group) {
                if (path == "-" || !fs::is_regular_file(path))
                    throw std::runtime_error("--trim requires regular FASTQ files: " + path);
            }
        }
    } else {
        for (const auto* group : {&a.se_files, &a.r1_files, &a.r2_files, &a.ctrl_se, &a.ctrl_r1, &a.ctrl_r2}) {
            if (group->size() > 1 || (!group->empty() && (group->front() == "-" || !fs::is_regular_file(group->front()))))
                throw std::runtime_error("--fastp requires one regular FASTQ file per mate. Pretrim split or piped input separately");
        }
        if (f.poly_g.size() > 1 || (f.control_poly_g && f.control_poly_g->size() > 1))
            throw std::runtime_error("--fastp requires a single poly-G mode (auto, on or off)");
    }
    auto check_mates = [&](const auto& first, const auto& second) {
        for (size_t i = 0; i < first.size(); ++i)
            if (fs::equivalent(first[i], second[i]))
                throw std::runtime_error(mode + " requires distinct R1 and R2 files");
    };
    check_mates(a.r1_files, a.r2_files);
    check_mates(a.ctrl_r1, a.ctrl_r2);

    auto check_modes = [](std::string option, const char* library, size_t files, size_t modes) {
        if (modes == 1 || modes == files) return;
        const auto extra = files > 1 ? " or " + std::to_string(files) + " values" : "";
        throw std::runtime_error(option + " expects 1 value" + extra + " for " + library +
                                 ", got " + std::to_string(modes));
    };
    const size_t n_treat = a.align.paired ? a.r1_files.size() : a.se_files.size();
    const size_t n_ctrl = a.align.paired ? a.ctrl_r1.size() : a.ctrl_se.size();
    check_modes("--trim-poly-g", "treatment", n_treat, f.poly_g.size());
    if (f.control_poly_g) {
        if (n_ctrl) check_modes("--control-trim-poly-g", "control", n_ctrl, f.control_poly_g->size());
        else if (a.subcmd != "batch")
            throw std::runtime_error("--control-trim-poly-g requires control FASTQ inputs");
    } else if (n_ctrl > 0 && f.poly_g.size() > 1) {
        throw std::runtime_error("Per-file --trim-poly-g requires --control-trim-poly-g when control FASTQ inputs are provided");
    }
}

CliArgs parse_cli(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        std::exit(1);
    }
    CliArgs a;
    int first = 2;
    a.subcmd = argv[1];
    if ((argc == 2 && a.subcmd == "--version") ||
        (argc == 3 && (a.subcmd == "bowtie2" || a.subcmd == "macs3") &&
         std::string_view(argv[2]) == "--version")) {
        std::printf("nvichip %s\n", version);
        std::exit(0);
    }
    if (a.subcmd == "-h" || a.subcmd == "--help") {
        print_usage();
        std::exit(0);
    }
    if (a.subcmd.starts_with("-")) { a.subcmd = "bowtie2"; first = 1; }
    if (a.subcmd == "macs3") {
        if (argc == 3 && std::string_view(argv[2]) == "--help") { print_usage(); std::exit(0); }
        if (argc < 3 || std::string_view(argv[2]) != "callpeak")
            throw std::runtime_error("Expected macs3 callpeak");
        a.subcmd = "callpeak";
        first = 3;
    }
    if (a.subcmd == "callpeak") {
        a.macs = true;
        a.subcmd = "callpeaks";
        a.name = "NA";
        a.keep_dup = 1;
        a.peak.qvalue = 0.05;
        a.peak.broad_background = BroadBackground::Local;
        a.peak.broad_extension_bp = 200;
    }
    if (a.subcmd == "bowtie2") {
        a.align.sam_only = a.align.emit_sam = true;
        a.align.sam_path = "-";
    }
    const bool calling = a.subcmd == "callpeaks";
    const bool align_only = a.subcmd == "bowtie2" || a.subcmd == "align";
    bool q_set = false, output_set = false;
    int seed_len = 0, match_bonus = -1;
    std::optional<std::pair<float, float>> spacing;
    AlignPreset preset = AlignPreset::Sensitive;
    AlignMode mode = AlignMode::EndToEnd;

    for (int i = first; i < argc; ++i) {
        std::string arg = argv[i];
        std::optional<std::string> attached;
        if (auto eq = arg.find('='); arg.starts_with("--") && eq != std::string::npos) {
            attached = arg.substr(eq + 1);
            arg.resize(eq);
        }
        if (arg.size() > 2 && arg[0] == '-' && arg[1] != '-' &&
            (std::string_view("xU12S53supNLiIX").find(arg[1]) != std::string_view::npos ||
             (!align_only && arg[1] == 'q') || (calling && std::string_view("tcfgn").find(arg[1]) != std::string_view::npos))) {
            attached = arg.substr(2);
            arg.resize(2);
        }
        if (arg.ends_with("-local") && (arg.starts_with("--very-") || arg.starts_with("--fast-") ||
                                        arg.starts_with("--sensitive-"))) {
            mode = AlignMode::Local;
            arg.resize(arg.size() - 6);
        }
        auto need = [&](const char* name) -> std::string {
            if (attached) return *std::exchange(attached, std::nullopt);
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };
        auto integer = [&]() { return number<int32_t>(need(arg.c_str()), arg.c_str()); };
        auto append_fastq = [&](std::vector<std::string>& files) {
            for (auto& path : split_csv(need(arg.c_str()))) files.push_back(std::move(path));
        };
        auto pool = [&](std::vector<std::string>& files) {
            files.push_back(need(arg.c_str()));
            if (files.back().empty() || (files.back().size() > 1 && files.back()[0] == '-'))
                throw std::runtime_error("Missing file for " + arg);
            while (i + 1 < argc && argv[i + 1][0] != '-') files.emplace_back(argv[++i]);
        };
        if (arg == "-h" || arg == "--help") { print_usage(); std::exit(0); }
        else if (arg == "--assay") a.assay = need("--assay");
        else if (arg == "--trim" || arg == "--fastp" || arg.starts_with("--fastp-") ||
                 arg == "--trim-length" || arg == "--trim-front1" || arg == "--trim-front2" ||
                 arg == "--trim-poly-g" || arg == "--control-trim-poly-g" ||
                 arg == "--trim-prefix" || arg == "--trim-adapter" || arg == "--trim-adapter2") {
            if (a.subcmd != "run" && a.subcmd != "batch")
                throw std::runtime_error(arg + " requires run or batch");
            if (!a.fastp) a.fastp.emplace();
            auto& f = *a.fastp;
            if (arg == "--trim") f.builtin = true;
            else if (arg == "--fastp") f.executable = need("--fastp");
            else if (arg == "--fastp-length" || arg == "--trim-length") {
                f.min_length = integer();
                if (*f.min_length < 1 || *f.min_length > 512) throw std::runtime_error("Invalid " + arg);
            } else if (arg == "--fastp-front1" || arg == "--trim-front1") f.front1 = integer();
            else if (arg == "--fastp-front2" || arg == "--trim-front2") f.front2 = integer();
            else if (arg == "--fastp-poly-g" || arg == "--trim-poly-g" || arg == "--control-trim-poly-g") {
                auto modes = split_csv(need(arg.c_str()));
                for (const auto& m : modes) {
                    if (m != "auto" && m != "on" && m != "off")
                        throw std::runtime_error(arg + " expects auto, on or off");
                }
                if (arg == "--control-trim-poly-g") f.control_poly_g = std::move(modes);
                else f.poly_g = std::move(modes);
            } else if (arg == "--trim-prefix") {
                f.prefix = need("--trim-prefix");
                if (f.prefix.empty() || f.prefix.size() >= 512 || f.prefix.find_first_not_of("ACGT") != std::string::npos)
                    throw std::runtime_error("Invalid sequence for --trim-prefix");
            } else if (arg == "--fastp-adapter" || arg == "--fastp-adapter2" ||
                       arg == "--trim-adapter" || arg == "--trim-adapter2") {
                const bool is_r1 = arg == "--fastp-adapter" || arg == "--trim-adapter";
                auto& adapter = is_r1 ? f.adapter : f.adapter2;
                adapter = need(arg.c_str());
                if (!(is_r1 && (adapter == "none" || adapter == "auto")) &&
                    (adapter.size() < 4 || adapter.find_first_not_of("ACGT") != std::string::npos))
                    throw std::runtime_error("Invalid adapter sequence for " + arg);
            } else throw std::runtime_error("Unknown argument: " + arg);
        }
        else if (arg == "-x") a.index_prefix = need("-x");
        else if (arg == "--peaks-only" || arg == "--peak-only") {
            if (!calling && a.subcmd != "run" && a.subcmd != "batch")
                throw std::runtime_error("--peaks-only requires a peak command");
            a.peaks_only = true;
            a.filter.complexity = false;
        }
        else if (arg == "--refine-peaks") {
            if (a.subcmd != "run" && a.subcmd != "batch")
                throw std::runtime_error("--refine-peaks requires run or batch");
            a.refine_peaks = true;
        }
        else if (arg == "--quiet") a.quiet = true;
        else if (arg == "--profile") a.align.profile = true;
        else if (arg == "--manifest") a.manifest_path = need("--manifest");
        else if (arg == "-U") append_fastq(a.se_files);
        else if (arg == "-1") append_fastq(a.r1_files);
        else if (arg == "-2") append_fastq(a.r2_files);
        else if (arg == "--control-u") append_fastq(a.ctrl_se);
        else if (arg == "--control-1") append_fastq(a.ctrl_r1);
        else if (arg == "--control-2") append_fastq(a.ctrl_r2);
        else if (arg == "-t" || arg == "--treatment") pool(a.treat_files);
        else if (arg == "-c" || arg == "--control") pool(a.control_files);
        else if (arg == "-f" || arg == "--format") {
            a.format = need("--format");
            if (a.format != "CGF" && a.format != "BAM" && a.format != "BAMPE" &&
                a.format != "BED" && a.format != "BEDPE" && a.format != "SAM" && a.format != "AUTO") throw std::runtime_error("Unsupported format: " + a.format);
            if (!calling && a.subcmd != "spp") throw std::runtime_error("Alignment reads must be Phred+33 FASTQ");
        }
        else if (arg == "-o" || arg == "--outdir") a.outdir = need("--outdir");
        else if (arg == "-n" || arg == "--name") { a.name = need("--name"); a.peak.peak_name_prefix = a.name; }
        else if (arg == "--emit-sam" || arg == "-S" || arg == "--emit-bam") {
            if (output_set) throw std::runtime_error("Choose one SAM or BAM output");
            output_set = a.align.emit_sam = true;
            a.align.emit_bam = arg == "--emit-bam";
            a.align.sam_path = need(arg.c_str());
            if (a.align.sam_path.empty()) throw std::runtime_error("Missing alignment output path");
#ifndef NVICHIP_HTS
            if (a.align.emit_bam) throw std::runtime_error("--emit-bam requires a build with HTSlib");
#endif
        }
        else if (arg == "--emit-cgf") a.emit_cgf = need("--emit-cgf");
        else if (arg == "--very-fast") { preset = AlignPreset::VeryFast; }
        else if (arg == "--fast") { preset = AlignPreset::Fast; }
        else if (arg == "--sensitive") { preset = AlignPreset::Sensitive; }
        else if (arg == "--very-sensitive") { preset = AlignPreset::VerySensitive; }
        else if (arg == "--end-to-end") { mode = AlignMode::EndToEnd; }
        else if (arg == "--local") { mode = AlignMode::Local; }
        else if (arg == "--tempdir" && calling) {
            // MACS3 uses this for temporary pileups. GPU pileups are in memory.
            if (need("--tempdir").empty()) throw std::runtime_error("Missing --tempdir");
        }
        else if (arg == "--threads" || (arg == "-p" && !calling)) a.align.threads = integer();
        else if (arg == "--trim5" || arg == "-5" || arg == "--trim3" || arg == "-3" ||
                 arg == "--skip" || (arg == "-s" && !calling) || arg == "--upto" || arg == "-u" ||
                 arg == "--ignore-quals" || arg == "--phred33" || arg == "--phred64") {
            if (calling || a.subcmd == "spp") throw std::runtime_error(arg + " requires FASTQ alignment");
            auto& input = a.align.input;
            if (arg == "--phred33" || arg == "--phred64") input.phred64 = arg == "--phred64";
            else if (arg == "--ignore-quals") input.ignore_quals = true;
            else if (arg == "--skip" || arg == "-s") input.skip = number<uint64_t>(need(arg.c_str()), arg.c_str());
            else if (arg == "--upto" || arg == "-u") {
                input.upto = number<uint64_t>(need(arg.c_str()), arg.c_str());
                if (!input.upto) throw std::runtime_error("--upto must be positive");
            } else {
                auto& amount = (arg == "--trim5" || arg == "-5") ? input.trim5 : input.trim3;
                amount = number<uint32_t>(need(arg.c_str()), arg.c_str());
            }
        }
        else if ((arg == "-q" && align_only) || arg == "--reorder" || arg == "--fr") {
            if (calling || a.subcmd == "spp") throw std::runtime_error(arg + " requires FASTQ alignment");
            // These are the only input encoding, ordering and orientation supported.
        }
        else if (arg == "-N") {
            const int n = integer();
            if (n < 0 || n > 1) throw std::runtime_error("-N requires 0 or 1");
            a.align.one_mismatch_seed = n == 1;
        }
        else if (arg == "-L") {
            seed_len = integer();
            if (seed_len < 12 || seed_len > 32) throw std::runtime_error("-L must be between 12 and 32");
        }
        else if (arg == "-i" || arg == "--score-min" || arg == "--n-ceil") {
            const auto fields = split_csv(need(arg.c_str()));
            if (fields.size() != 3 || fields[0].size() != 1 || fields[0].find_first_of("CLSG") == std::string::npos)
                throw std::runtime_error("Expected F,A,B for " + arg);
            const double base = number<double>(fields[1], arg.c_str());
            const double slope = number<double>(fields[2], arg.c_str());
            if (!(std::abs(base) <= 10000 && std::abs(slope) <= 10000))
                throw std::runtime_error("Invalid function coefficients for " + arg);
            if (arg == "-i") {
                if (fields[0] != "S" || base < 0 || slope < 0 || base + slope <= 0)
                    throw std::runtime_error("Seed spacing requires -i S,A,B with nonnegative coefficients");
                spacing = {float(base), float(slope)};
            } else if (arg == "--n-ceil") {
                a.align.n_function = fields[0][0];
                a.align.n_intercept = float(base);
                a.align.n_slope = float(slope);
            } else {
                a.align.score_function = fields[0][0];
                a.align.score_intercept = base;
                a.align.score_slope = slope;
            }
        }
        else if (arg == "--mp" || arg == "--rdg" || arg == "--rfg") {
            const auto parts = split_csv(need(arg.c_str()));
            if (parts.size() != 2 && !(arg == "--mp" && parts.size() == 1))
                throw std::runtime_error("Expected two comma-separated values for " + arg);
            const int x = number<int>(parts.front(), arg.c_str()), y = number<int>(parts.back(), arg.c_str());
            if (x < 0 || y < 0 || x > 63 || y > 63 || (arg == "--mp" ? x < y : x + y == 0))
                throw std::runtime_error("Invalid scoring penalties for " + arg);
            if (arg == "--mp") { a.align.mismatch_max = x; a.align.mismatch_min = y; }
            else if (arg == "--rdg") { a.align.rdg_open = x; a.align.rdg_ext = y; }
            else { a.align.rfg_open = x; a.align.rfg_ext = y; }
        }
        else if (arg == "--np") a.align.np_penalty = integer();
        else if (arg == "--ma") {
            match_bonus = integer();
            if (match_bonus < 0 || match_bonus > 30) throw std::runtime_error("Invalid --ma");
        }
        else if (arg == "--gbar") a.align.gbar = integer();
        else if (arg == "--rg-id" || arg == "--rg") {
            auto field = need(arg.c_str());
            if (field.empty() || field.find_first_of("\t\r\n") != std::string::npos)
                throw std::runtime_error("Invalid read group field");
            if (arg == "--rg-id") a.align.read_group_id = field;
            else {
                if (field.size() < 4 || field[2] != ':' || field.starts_with("ID:"))
                    throw std::runtime_error("Use --rg TAG:VALUE and --rg-id ID");
                a.align.rg_fields += "\t" + field;
            }
        }
        else if (arg == "--xeq") a.align.xeq = true;
        else if (arg == "--no-unal") a.align.no_unal = true;
        else if (arg == "--no-hd" || arg == "--no-head") a.align.no_header = true;
        else if (arg == "--no-sq") a.align.no_sq = true;
        else if (arg == "--nofw" || arg == "--norc") {
            if (calling || a.subcmd == "spp") throw std::runtime_error(arg + " requires FASTQ alignment");
            if (arg == "--nofw") a.align.no_fw = true;
            else a.align.no_rc = true;
            if (a.align.no_fw && a.align.no_rc) throw std::runtime_error("Cannot combine --nofw and --norc");
        }
        else if (arg == "--no-overlap") a.align.no_overlap = true;
        else if (arg == "--no-contain") a.align.no_contain = true;
        else if (arg == "-I" || arg == "--minins") a.align.min_pe_span_bp = integer();
        else if (arg == "-X" || arg == "--maxins") { a.align.max_pe_span_bp = number<int32_t>(need("-X"), "-X"); a.span_set = true; }
        else if (arg == "--dovetail") a.align.dovetail = true;
        else if (arg == "--no-mixed") a.align.no_mixed = true;
        else if (arg == "--no-discordant") a.align.no_discordant = true;
        else if (arg == "--batch-size") a.align.batch_size = number<int32_t>(need("--batch-size"), "--batch-size");
        else if (arg == "--no-12mer-lut") a.build_12mer = false;
        else if (arg == "--min-mapq") a.filter.min_mapq = number<int32_t>(need("--min-mapq"), "--min-mapq");
        else if (arg == "--require-both-mates") a.filter.require_both_mates = true;
        else if (arg == "--duplicate-policy") {
            a.policy_set = true;
            std::string p = need("--duplicate-policy");
            if (p == "remove") a.filter.duplicate_policy = DuplicatePolicy::Remove;
            else if (p == "retain_marked") a.filter.duplicate_policy = DuplicatePolicy::RetainMarked;
            else throw std::runtime_error("Unknown --duplicate-policy: " + p);
        } else if (arg == "--calling-contigs") {
            std::string val = need("--calling-contigs");
            if (val.find(',') == std::string::npos && fs::is_regular_file(val)) {
                std::ifstream cf(val);
                if (!cf) throw std::runtime_error("Cannot read calling contigs: " + val);
                a.contig_files.push_back(val);
                std::string line;
                while (std::getline(cf, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (!line.empty()) a.filter.calling_contigs.push_back(line);
                }
                if (cf.bad()) throw std::runtime_error("Cannot read calling contigs: " + val);
            } else {
                a.filter.calling_contigs = split_csv(val);
            }
            if (a.filter.calling_contigs.empty()) throw std::runtime_error("Empty calling contig list");
        } else if (arg == "--usable-cap") a.filter.usable_cap = number<int64_t>(need("--usable-cap"), "--usable-cap");
        else if (arg == "--seed") {
            a.filter.seed = number<uint64_t>(need("--seed"), "--seed");
            a.align.tie_seed = uint32_t(a.filter.seed);
        }
        else if (arg == "--paired") a.paired_flag = true;
        else if (arg == "-g" || arg == "--gsize") {
            auto size = need("--gsize");
            if (size == "hs") a.peak.effective_genome_size = 2913022398;
            else if (size == "mm") a.peak.effective_genome_size = 2652783500;
            else if (size == "ce") a.peak.effective_genome_size = 100286401;
            else if (size == "dm") a.peak.effective_genome_size = 142573017;
            else {
                const double n = number<double>(size, "--gsize");
                if (!(n >= 1 && n <= 9007199254740991. && n == std::floor(n)))
                    throw std::runtime_error("Invalid effective genome size");
                a.peak.effective_genome_size = int64_t(n);
            }
        }
        else if (arg == "-q" || arg == "--qvalue" || arg == "-p" || arg == "--pvalue") {
            if (align_only || a.subcmd == "spp") throw std::runtime_error("Peak cutoffs require a peak command");
            const bool pvalue = arg == "-p" || arg == "--pvalue";
            if (q_set && pvalue != a.peak.use_pvalue) throw std::runtime_error("--pvalue and --qvalue are mutually exclusive");
            q_set = true;
            a.peak.use_pvalue = pvalue;
            a.peak.qvalue = number<double>(need(arg.c_str()), arg.c_str());
        }
        else if (arg == "--keep-dup" && calling) {
            auto val = need("--keep-dup");
            a.automatic_duplicates = val == "auto";
            a.keep_dup = (a.automatic_duplicates || val == "all") ? 0 : number<uint32_t>(val, "--keep-dup");
            if (!a.keep_dup && val != "all" && !a.automatic_duplicates)
                throw std::runtime_error("--keep-dup expects auto, all or a positive count");
        }
        else if (arg == "--slocal") a.peak.slocal = integer();
        else if (arg == "--llocal") a.peak.llocal = integer();
        else if (arg == "--trackline") a.peak.trackline = true;
        else if (arg == "--fe-cutoff") {
            a.peak.fe_cutoff = number<float>(need("--fe-cutoff"), "--fe-cutoff");
            if (!std::isfinite(a.peak.fe_cutoff) || a.peak.fe_cutoff < 0)
                throw std::runtime_error("Invalid --fe-cutoff");
        }
        else if (arg == "--ratio") {
            const auto ratio = number<double>(need("--ratio"), "--ratio");
            if (!std::isfinite(ratio) || ratio <= 0 || ratio > 1e20 || ratio < 1e-20)
                throw std::runtime_error("Invalid --ratio");
            a.peak.ratio = ratio;
        }
        else if (arg == "--verbose" && calling) {
            const int level = integer();
            if (level < 0 || level > 3) throw std::runtime_error("--verbose expects 0 through 3");
            a.quiet = level < 2;
        }
        else if (arg == "--to-large") a.peak.scale_to_large = true;
        else if (arg == "--scale-to") {
            auto v = need("--scale-to");
            if (v != "large" && v != "small") throw std::runtime_error("--scale-to expects large or small");
            a.peak.scale_to_large = v == "large";
        }
        else if (arg == "--broad") a.force_broad = true;
        else if (arg == "--broad-cutoff") a.peak.broad_cutoff = number<double>(need("--broad-cutoff"), "--broad-cutoff");
        else if (arg == "--broad-pileup") {
            auto mode = need("--broad-pileup");
            if (mode != "native" && mode != "fixed")
                throw std::runtime_error("--broad-pileup expects native or fixed");
            if (a.macs && mode == "fixed")
                throw std::runtime_error("callpeak requires native paired spans");
            a.peak.broad_paired_spans = mode == "native";
        }
        else if (arg == "--broad-bg") {
            std::string b = need("--broad-bg");
            if (b == "genome") { a.peak.broad_background = BroadBackground::Genome; a.peak.nolambda = true; }
            else if (b == "local") { a.peak.broad_background = BroadBackground::Local; a.peak.nolambda = false; }
            else throw std::runtime_error("Unknown --broad-bg: " + b);
        } else if (arg == "--nolambda") a.peak.nolambda = true;
        else if (arg == "--frip-extsize") {
            a.frip_extsize = number<int32_t>(need("--frip-extsize"), "--frip-extsize");
            if (a.frip_extsize <= 0) throw std::runtime_error("--frip-extsize must be positive");
        }
        else if (arg == "--extsize") {
            int32_t ex = number<int32_t>(need("--extsize"), "--extsize");
            a.peak.extsize = ex;
            if (ex <= 0) throw std::runtime_error("--extsize must be positive");
        }
        else if (arg == "--shift") a.peak.shift = number<int32_t>(need("--shift"), "--shift");
        else if (arg == "--tsize" || arg == "-s") a.peak.tsize = number<int32_t>(need("--tsize"), "--tsize");
        else if (arg == "--minlen" || arg == "--min-length") a.peak.minlen = number<int32_t>(need("--minlen"), "--minlen");
        else if (arg == "--maxgap" || arg == "--max-gap") a.peak.maxgap = number<int32_t>(need("--maxgap"), "--maxgap");
        else if (arg == "--mask") a.peak.mask_bed_path = need("--mask");
        else if (arg == "--spp-cap") {
            a.explicit_spp_cap = true;
            a.spp.diagnostic_cap = number<int64_t>(need("--spp-cap"), "--spp-cap");
            if (a.spp.diagnostic_cap < 0) throw std::runtime_error("Invalid --spp-cap");
        }
        else if (arg == "--no-spp" || arg == "--nomodel") a.no_spp = true;
        else throw std::runtime_error("Unknown argument: " + arg);
        if (attached) throw std::runtime_error("Unexpected value for " + arg);
    }

    a.align.apply_preset(preset, mode);
    if (seed_len) a.align.seed_len = seed_len;
    if (spacing) std::tie(a.align.seed_ival_const, a.align.seed_ival_coeff) = *spacing;
    if (match_bonus >= 0) a.align.match_bonus = match_bonus;
    if ((mode == AlignMode::EndToEnd && a.align.match_bonus) || (mode == AlignMode::Local && !a.align.match_bonus))
        throw std::runtime_error("Use --ma 0 for end-to-end alignment and a positive --ma for local");
    if (a.align.score_function) {
        const auto& c = a.align;
        for (double len : {1., 512.}) {
            const double x = c.score_function == 'C' ? 0 : c.score_function == 'S' ? std::sqrt(len) :
                             c.score_function == 'G' ? std::log(len) : len;
            const double score = c.score_intercept + c.score_slope * x;
            if (std::abs(score) > 15000 || (mode == AlignMode::EndToEnd ? score > 0 : score < 0))
                throw std::runtime_error("Invalid --score-min for alignment mode");
        }
    }
    if (a.align.xeq && !a.align.emit_sam) throw std::runtime_error("--xeq requires SAM or BAM output");
    if (a.align.emit_bam && (a.align.no_header || a.align.no_sq))
        throw std::runtime_error("BAM output requires the reference header");
    if (a.align.gbar < 1 || a.align.gbar > 512 || a.align.np_penalty < 0 || a.align.np_penalty > 63)
        throw std::runtime_error("Invalid --np or --gbar");
    if (a.align.threads < 1 || a.align.threads > 256) throw std::runtime_error("--threads must be between 1 and 256");
    // Without a control, MACS3 estimates background from --llocal alone.
    const bool check_both = !a.macs || !a.control_files.empty();
    if (a.peak.slocal < 0 || a.peak.llocal < 0 || (check_both && a.peak.llocal && a.peak.slocal > a.peak.llocal))
        throw std::runtime_error("Invalid --slocal/--llocal windows");
    if (a.align.sam_only && (a.filter.min_mapq != 30 || !a.filter.calling_contigs.empty() ||
                             a.filter.usable_cap != -1 || a.policy_set))
        throw std::runtime_error("SAM is unfiltered. Use align or run for filtering and duplicate selection");
    if (a.align.sam_only && !a.emit_cgf.empty()) throw std::runtime_error("Use align or run for --emit-cgf");
    if (a.peak.trackline && a.name.find('"') != std::string::npos)
        throw std::runtime_error("Track name must not contain quotes");
    if (a.name.empty() || a.name.find_first_of("/\t\r\n") != std::string::npos)
        throw std::runtime_error("Invalid output name, use --outdir for the directory");
    a.align.paired = !a.r1_files.empty() || !a.r2_files.empty();
    if (a.refine_peaks) {
        if ((a.subcmd == "run" && !a.align.paired) || mode != AlignMode::EndToEnd)
            throw std::runtime_error("--refine-peaks requires paired-end reads in end-to-end mode");
        if (a.align.emit_sam)
            throw std::runtime_error("--refine-peaks cannot export first-pass SAM or BAM. Use --emit-cgf for refined fragments");
#ifndef NVICHIP_HTS
        throw std::runtime_error("--refine-peaks requires HTSlib and bowtie2 on PATH");
#endif
    }
    if (a.subcmd != "batch") resolve_presets(a);
    if (!(a.peak.qvalue > 0 && a.peak.qvalue <= 1 && a.peak.broad_cutoff > 0 && a.peak.broad_cutoff <= 1))
        throw std::runtime_error("Peak cutoffs must be in (0, 1]");
    if (a.filter.min_mapq < 0 || a.filter.min_mapq > 255)
        throw std::runtime_error("--min-mapq must be between 0 and 255");
    if (a.align.max_pe_span_bp < 1 || a.align.batch_size <= 0 || a.align.batch_size > INT32_MAX / 512)
        throw std::runtime_error("Invalid -X or --batch-size");
    if (a.peak.effective_genome_size < 0 || a.peak.tsize < 0 || a.peak.minlen < 0 ||
        a.peak.maxgap < 0 || a.peak.maxgap > INT32_MAX / 4 || a.filter.usable_cap < -1)
        throw std::runtime_error("Invalid size or depth limit");
    const bool fragments = a.subcmd == "callpeaks" || a.subcmd == "spp";
    if ((fragments || a.subcmd == "batch") && (a.align.emit_sam || !a.emit_cgf.empty()))
        throw std::runtime_error("Use run or align for --emit-sam, --emit-bam or --emit-cgf");
    if (fragments && (!a.se_files.empty() || a.align.paired || !a.index_prefix.empty()))
        throw std::runtime_error("Use -t for fragment input. FASTQ and -x require run, align or batch");
    if (fragments && (std::count(a.treat_files.begin(), a.treat_files.end(), "-") +
                      std::count(a.control_files.begin(), a.control_files.end(), "-") > 1))
        throw std::runtime_error("Only one alignment input can use stdin");
    if (fragments && !a.filter.calling_contigs.empty())
        throw std::runtime_error("Apply --calling-contigs during alignment before supplying filtered fragments");
    if (!fragments && (!a.treat_files.empty() || a.paired_flag))
        throw std::runtime_error("Use -t and --paired for fragment input. For paired FASTQ use -1 and -2");
    if (a.subcmd != "batch" && !a.manifest_path.empty())
        throw std::runtime_error("--manifest requires batch");
    if (a.subcmd != "callpeaks" && !a.control_files.empty())
        throw std::runtime_error("-c is for callpeaks. For FASTQ use --control-u or --control-1 and --control-2");
    const bool ctrl_reads = !a.ctrl_se.empty() || !a.ctrl_r1.empty() || !a.ctrl_r2.empty();
    if (a.peak.ratio != 1 && !ctrl_reads && a.control_files.empty() && a.subcmd != "batch")
        throw std::runtime_error("--ratio requires a control");
    if (ctrl_reads && a.subcmd != "run")
        throw std::runtime_error("Control FASTQ options require run");
    if (a.subcmd == "batch" && (!a.se_files.empty() || a.align.paired || !a.assay.empty() || a.force_broad))
        throw std::runtime_error("Provide reads, assay and peak type in the batch manifest");
    if (a.fastp) {
        if (a.fastp->builtin && !a.fastp->executable.empty())
            throw std::runtime_error("Choose either --trim or --fastp EXE");
        if (!a.fastp->builtin && a.fastp->executable.empty())
            throw std::runtime_error("Trimming options require --fastp EXE or --trim");
    }
    return a;
}

} // namespace nvichip
