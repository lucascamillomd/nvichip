#include "refine_peaks.hpp"
#include "nvichip/aligner_gpu.cuh"
#include "nvichip/fastq_reader.hpp"

#include <algorithm>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

#ifdef NVICHIP_HTS
#include <htslib/sam.h>
#include <cerrno>
#include <future>
#include <iomanip>
#include <spawn.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#endif

namespace nvichip {
namespace {

// The pileup and the local background both affect where a peak ends.
// Merge padded intervals per contig before scanning the unsorted pairs.
std::vector<uint32_t> select_pairs(const CliArgs& a, const std::vector<Peak>& peaks,
                                   const std::vector<AlignedFragment>& rows, size_t n_contigs) {
    using Window = std::pair<int64_t, int64_t>;
    std::vector<std::vector<Window>> windows(n_contigs);
    const auto& cfg = a.peak;
    const bool broad = cfg.mark_class == MarkClass::Broad;
    const bool local = !cfg.nolambda && (!broad || cfg.broad_background == BroadBackground::Local);
    const int64_t background = local ? (std::max(cfg.llocal, cfg.slocal) + 1LL) / 2 : 0;
    const int64_t pad = std::max<int64_t>({a.align.max_pe_span_bp, cfg.maxgap, background,
                                           broad ? cfg.broad_extension_bp : 0});
    for (auto& p : peaks) windows.at(p.tid).emplace_back(p.start - pad, p.end + pad);
    for (auto& regions : windows) {
        std::sort(regions.begin(), regions.end());
        size_t n = 0;
        for (auto [left, right] : regions) {
            if (n && left <= regions[n - 1].second)
                regions[n - 1].second = std::max(regions[n - 1].second, right);
            else regions[n++] = {left, right};
        }
        regions.resize(n);
    }

    std::vector<uint32_t> selected;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& f = rows[i];
        if (f.tid < 0) continue;
        // Revisit passing pairs and plausible near misses, including exact
        // ties in repeats. Below the cutoff, skip discarded PCR copies.
        const auto mapq = a.filter.require_both_mates ? f.mapq_min : f.mapq_max;
        if (a.refinement != PeakRefinement::All && mapq < a.filter.min_mapq) {
            if (a.filter.duplicate_policy == DuplicatePolicy::Remove && (f.flags & FRAG_DUPLICATE)) continue;
            if (mapq < 10 && f.score < -a.align.mismatch_max) continue;
        }
        const auto& regions = windows[f.tid];
        auto it = std::lower_bound(regions.begin(), regions.end(), int64_t(f.start) + f.span,
                                   [](const Window& r, int64_t end) { return r.first < end; });
        if (it != regions.begin() && (it - 1)->second > f.start) selected.push_back(i);
    }
    return selected;
}

#ifdef NVICHIP_HTS
// Anonymous buffers are inherited only for the duration of a local Bowtie2
// invocation. No named FASTQ or SAM intermediate is created on disk.
struct Buffer {
    std::unique_ptr<FILE, decltype(&std::fclose)> file{nullptr, std::fclose};
    Buffer() {
        int fd = memfd_create("nvichip-refine", 0);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "memfd_create");
        file.reset(fdopen(fd, "w+"));
        if (!file) {
            const int error = errno;
            close(fd);
            throw std::system_error(error, std::generic_category(), "fdopen");
        }
    }
    std::string path() const { return "/proc/self/fd/" + std::to_string(fileno(file.get())); }
};

std::vector<std::string> bowtie_args(const CliArgs& a) {
    const auto& c = a.align;
    const auto& in = c.input;
    const char* preset = c.preset == AlignPreset::VerySensitive ? "--very-sensitive" :
                         c.preset == AlignPreset::Sensitive ? "--sensitive" :
                         c.preset == AlignPreset::Fast ? "--fast" : "--very-fast";
    using std::to_string;
    auto penalties = [](int x, int y) { return std::to_string(x) + "," + std::to_string(y); };
    auto function = [](char name, double x, double y) {
        std::ostringstream out;
        out << std::setprecision(17) << name << ',' << x << ',' << y;
        return out.str();
    };
    std::vector<std::string> args = {
        "bowtie2", "--quiet", "--mm", "--reorder", preset, "--end-to-end", "--fr", "--no-mixed",
        "--no-discordant", "-p", to_string(c.threads), "-x", a.index_prefix,
        "-I", to_string(c.min_pe_span_bp), "-X", to_string(c.max_pe_span_bp), "--seed", to_string(c.tie_seed),
        "-N", to_string(c.one_mismatch_seed), "-L", to_string(c.seed_len),
        "-i", function('S', c.seed_ival_const, c.seed_ival_coeff),
        "--mp", penalties(c.mismatch_max, c.mismatch_min), "--np", to_string(c.np_penalty),
        "--rdg", penalties(c.rdg_open, c.rdg_ext), "--rfg", penalties(c.rfg_open, c.rfg_ext),
        "--gbar", to_string(c.gbar), "-5", to_string(in.trim5), "-3", to_string(in.trim3)
    };
    if (c.score_function)
        args.insert(args.end(), {"--score-min", function(c.score_function, c.score_intercept, c.score_slope)});
    if (c.n_function) args.insert(args.end(), {"--n-ceil", function(c.n_function, c.n_intercept, c.n_slope)});
    if (c.dovetail) args.emplace_back("--dovetail");
    if (c.no_overlap) args.emplace_back("--no-overlap");
    if (c.no_contain) args.emplace_back("--no-contain");
    if (c.no_fw) args.emplace_back("--nofw");
    if (c.no_rc) args.emplace_back("--norc");
    if (in.phred64) args.emplace_back("--phred64");
    if (in.ignore_quals) args.emplace_back("--ignore-quals");
    return args;
}

void run_bowtie(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t pid;
    int err = posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ);
    if (err) throw std::system_error(err, std::generic_category(), "--refine-peaks requires bowtie2 on PATH");
    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "waiting for bowtie2");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status))
        throw std::runtime_error("Bowtie2 failed during peak refinement");
}

void apply_pairs(const Buffer& output, const std::vector<ContigInfo>& contigs, std::span<const uint32_t> ids,
                 const std::vector<std::string>& names, InputPairs& input, AlignStats& stats) {
    std::unique_ptr<htsFile, decltype(&hts_close)> sam(hts_open(output.path().c_str(), "r"), hts_close);
    if (!sam) throw std::runtime_error("Cannot read Bowtie2 refinement output");
    std::unique_ptr<sam_hdr_t, decltype(&sam_hdr_destroy)> header(sam_hdr_read(sam.get()), sam_hdr_destroy);
    if (!header || sam_hdr_nref(header.get()) != int(contigs.size()))
        throw std::runtime_error("Missing or mismatched Bowtie2 reference dictionary");
    for (size_t i = 0; i < contigs.size(); ++i) {
        if (contigs[i].name != sam_hdr_tid2name(header.get(), i) ||
            contigs[i].length != sam_hdr_tid2len(header.get(), i))
            throw std::runtime_error("Bowtie2 reference differs at " + contigs[i].name);
    }
    using Record = std::unique_ptr<bam1_t, decltype(&bam_destroy1)>;
    Record first(bam_init1(), bam_destroy1), second(bam_init1(), bam_destroy1);
    if (!first || !second) throw std::bad_alloc();
    auto score = [](bam1_t* row) {
        auto* as = bam_aux_get(row, "AS");
        if (!as) throw std::runtime_error("Missing Bowtie2 alignment score");
        return bam_aux2i(as);
    };
    for (size_t i = 0; i < ids.size(); ++i) {
        for (auto* row : {first.get(), second.get()}) {
            const int mate = row == first.get() ? BAM_FREAD1 : BAM_FREAD2;
            constexpr int mask = BAM_FPAIRED | BAM_FREAD1 | BAM_FREAD2 | BAM_FSECONDARY | BAM_FSUPPLEMENTARY;
            if (sam_read1(sam.get(), header.get(), row) < 0 || (row->core.flag & mask) != (BAM_FPAIRED | mate) ||
                names[i] != bam_get_qname(row))
                throw std::runtime_error("Missing or out-of-order Bowtie2 pair during peak refinement");
        }
        const auto& a = first->core;
        const auto& b = second->core;
        auto& f = input.rows[ids[i]];
        if ((a.flag & BAM_FUNMAP) && (b.flag & BAM_FUNMAP)) {
            f.tid = -1;
            f.flags = 0;
            ++stats.unmapped;
            --stats.mapped_fragments;
            continue;
        }
        auto proper = [](int flag) { return (flag & (BAM_FPROPER_PAIR | BAM_FUNMAP | BAM_FMUNMAP)) == BAM_FPROPER_PAIR; };
        if (!proper(a.flag) || !proper(b.flag) || a.tid != b.tid || a.tid < 0 || size_t(a.tid) >= contigs.size() ||
            a.pos < 0 || b.pos < 0 || a.mpos != b.pos || b.mpos != a.pos || !((a.flag ^ b.flag) & BAM_FREVERSE))
            throw std::runtime_error("Invalid Bowtie2 pair during peak refinement");
        const int64_t end1 = bam_endpos(first.get()), end2 = bam_endpos(second.get());
        if (std::max(end1, end2) > contigs[a.tid].length || end1 <= a.pos || end2 <= b.pos)
            throw std::runtime_error("Invalid Bowtie2 alignment span");
        const bool rev1 = a.flag & BAM_FREVERSE, rev2 = b.flag & BAM_FREVERSE;
        f.tid = a.tid;
        f.start = std::min(a.pos, b.pos);
        f.span = std::max(end1, end2) - f.start;
        f.r1_5p = rev1 ? end1 : a.pos;
        f.r2_5p = rev2 ? end2 : b.pos;
        f.extra = std::abs(f.r1_5p - f.r2_5p) - f.span;
        f.mapq_min = std::min(a.qual, b.qual);
        f.mapq_max = std::max(a.qual, b.qual);
        f.score = std::clamp<int64_t>(score(first.get()) + score(second.get()), INT16_MIN, INT16_MAX);
        f.flags = FRAG_MAPPED | (rev1 ? FRAG_REVERSE : 0) | (rev2 ? FRAG_R2_REVERSE : 0);
    }
    if (sam_read1(sam.get(), header.get(), first.get()) != -1)
        throw std::runtime_error("Unexpected trailing Bowtie2 records during peak refinement");
}

#endif
} // namespace

void refine_pairs(const CliArgs& a, bool control, const Bt2Index& index,
                  const std::vector<Peak>& peaks, InputPairs& input, AlignStats& stats) {
    if (peaks.empty()) return;
    const auto& contigs = index.contigs();
    auto selected = select_pairs(a, peaks, input.rows, contigs.size());
    if (selected.empty()) return;
    const auto& cfg = a.align;
    const auto& first = control ? a.ctrl_r1 : a.r1_files;
    const auto& second = control ? a.ctrl_r2 : a.r2_files;
    if (a.refinement == PeakRefinement::Gpu) {
        realign_pairs_gpu(index, first, second, cfg, selected, input.rows, stats);
        stats.rechecked_pairs = selected.size();
        return;
    }
#ifdef NVICHIP_HTS
    const int threads = std::max(1, cfg.threads / 2);
    FastqReader r1(first, 6, 2, false, threads, cfg.input);
    FastqReader r2(second, 6, 2, false, threads, cfg.input);
    // Bound the size of both in-memory FASTQ buffers and the SAM response.
    auto remaining = std::span<const uint32_t>(selected);
    while (!remaining.empty()) {
        auto ids = remaining.first(std::min<size_t>(remaining.size(), 65536));
        Buffer left, right, output;
        auto one = std::async(cfg.threads > 1 ? std::launch::async : std::launch::deferred,
                              [&] { return r1.copy_selected(ids, left.file.get()); });
        auto names = r2.copy_selected(ids, right.file.get());
        if (one.get() != names) throw std::runtime_error("Paired FASTQ names changed during peak refinement");
        auto args = bowtie_args(a);
        args.insert(args.end(), {"-1", left.path(), "-2", right.path(), "-S", output.path()});
        run_bowtie(std::move(args));
        apply_pairs(output, contigs, ids, names, input, stats);
        remaining = remaining.subspan(ids.size());
    }
    stats.rechecked_pairs = selected.size();
#else
    throw std::runtime_error("--refine-peaks requires HTSlib");
#endif
}
} // namespace nvichip
