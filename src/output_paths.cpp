#include "output_paths.hpp"

#include <cerrno>
#include <stdexcept>
#include <sys/stat.h>
#include <system_error>
#include <unordered_map>
#include <unistd.h>
#include <utility>

namespace nvichip {
namespace fs = std::filesystem;

std::optional<FastpOptions> fastp_options(const CliArgs& a, bool control) {
    auto options = a.fastp;
    if (options) {
        const fs::path dir(a.outdir);
        options->report = dir / (control ? "control.fastp.json" : "fastp.json");
        options->html = dir / (control ? "control.fastp.html" : "fastp.html");
        if (control) {
            options->prefix.clear();
            if (options->control_poly_g) options->poly_g = *options->control_poly_g;
            options->control_poly_g.reset();
        }
    }
    return options;
}

OutputPaths::OutputPaths(const CliArgs& a) {
    if (a.align.sam_only) return;
    const fs::path dir(a.outdir);
    const std::string prefix = a.macs ? a.name + "_" : "";
    if (!a.peaks_only) metrics = dir / (prefix + "metrics.json");
    if (a.subcmd == "align") return;

    const bool broad = a.peak.mark_class == MarkClass::Broad;
    const std::string file = a.name + (a.macs ? "_peaks" : "") + (broad ? ".broadPeak" : ".narrowPeak");
    peaks = dir / file;
    if (a.peaks_only) return;
    masked = dir / ("masked_" + file);
    counts = dir / (prefix + "per_peak_counts.tsv");
    if (a.macs && !broad) summits = dir / (prefix + "summits.bed");
}

namespace {

// stat follows symlinks and identifies hard links. For a new file, resolve
// existing parent directories so aliases such as "out" and "./out" agree.
std::string file_key(const fs::path& path, int stream_fd = -1) {
    struct stat st{};
    auto inode = [&] {
        return std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino);
    };
    if (path == "-" && stream_fd >= 0) {
        // Redirected regular files can alias named inputs and outputs. A
        // shared terminal or pipe does not indicate a file overwrite.
        if (::fstat(stream_fd, &st) != 0)
            throw std::system_error(errno, std::generic_category(), "Cannot inspect redirected stream");
        return S_ISREG(st.st_mode) ? inode() : std::string{};
    }
    if (::stat(path.c_str(), &st) == 0) return inode();
    if (errno != ENOENT && errno != ENOTDIR)
        throw std::system_error(errno, std::generic_category(), path.string());
    // weakly_canonical stops at a dangling symlink. A writer would instead
    // create the target, which might also be the name of another new output.
    fs::path target = fs::absolute(path);
    while (fs::is_symlink(target))
        target = target.parent_path() / fs::read_symlink(target);
    const auto resolved = fs::weakly_canonical(target);
    // A missing component followed by ".." can resolve to an existing file
    // once the output directory is created. Check hard links there too.
    if (resolved != target && ::stat(resolved.c_str(), &st) == 0) return inode();
    return resolved.string();
}

} // namespace

void check_output_paths(std::span<const CliArgs> libraries) {
    // Register every input first. The first batch row must not truncate an
    // alignment, mask or FASTQ that a later row still needs.
    std::unordered_map<std::string, std::string> used;
    auto input = [&](const std::string& path, const char* kind, int stream_fd = -1) {
        if (path.empty()) return;
        auto key = file_key(path, stream_fd);
        if (!key.empty()) used.try_emplace(std::move(key), kind);
    };
    for (const auto& a : libraries) {
        for (const auto* files : {&a.se_files, &a.r1_files, &a.r2_files, &a.ctrl_se, &a.ctrl_r1, &a.ctrl_r2})
            for (const auto& path : *files) input(path, "an input FASTQ", STDIN_FILENO);
        for (const auto* files : {&a.treat_files, &a.control_files})
            for (const auto& path : *files)
                input(path, "a treatment or control file", a.format == "CGF" ? -1 : STDIN_FILENO);
    }
    if (libraries.empty()) return;
    const auto& base = libraries.front();
    if (base.fastp && !base.fastp->builtin) input(base.fastp->executable, "the fastp executable");
    input(base.manifest_path, "the batch manifest");
    input(base.peak.mask_bed_path, "the mask");
    for (const auto& path : base.contig_files) input(path, "a calling contig list");
    if (!base.index_prefix.empty()) {
        for (const char* suffix : {".1.bt2", ".2.bt2", ".3.bt2", ".4.bt2", ".rev.1.bt2", ".rev.2.bt2"})
            input(base.index_prefix + suffix, "the Bowtie2 index");
    }

    auto output = [&](const fs::path& path, const char* kind, int stream_fd = -1) {
        if (path.empty()) return;
        auto key = file_key(path, stream_fd);
        if (key.empty()) return;
        const auto [it, inserted] = used.try_emplace(std::move(key), kind);
        if (!inserted)
            throw std::runtime_error("Output would overwrite " + it->second + ": " + path.string() +
                                     ". Choose different output paths");
    };
    for (const auto& a : libraries) {
        const OutputPaths reports(a);
        for (bool control : {false, true}) {
            if (control && a.ctrl_se.empty() && a.ctrl_r1.empty()) continue;
            if (auto opt = fastp_options(a, control)) {
                output(opt->report, "a fastp report");
                output(opt->html, "a fastp report");
            }
        }
        for (const auto& path : {reports.peaks, reports.masked, reports.counts, reports.summits, reports.metrics})
            output(path, "a pipeline output");
        if (a.align.emit_sam) output(a.align.sam_path, "an alignment export", STDOUT_FILENO);
        output(a.emit_cgf, "a fragment export");
    }
}

} // namespace nvichip
