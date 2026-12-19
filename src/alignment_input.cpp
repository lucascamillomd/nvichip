#include "alignment_input.hpp"
#include "nvichip/io_outputs.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <unistd.h>
#include <zlib.h>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#ifdef NVICHIP_HTS
#include <htslib/sam.h>
#endif

namespace nvichip {
namespace {
using Fragments = std::vector<AlignedFragment>;
using Reference = std::vector<ContigInfo>;

void read_alignments(const std::string& path, bool paired, int threads,
                     Fragments& fragments, Reference& contigs) {
#ifdef NVICHIP_HTS
    std::unique_ptr<htsFile, decltype(&hts_close)> file(hts_open(path.c_str(), "r"), hts_close);
    if (!file) throw std::runtime_error("Cannot open alignments: " + path);
    const auto kind = hts_get_format(file.get())->format;
    if (kind != sam && kind != bam) throw std::runtime_error("Expected SAM or BAM: " + path);
    if (kind == bam && threads > 1 && hts_set_threads(file.get(), threads) < 0)
        throw std::runtime_error("Cannot start BAM decoder: " + path);
    std::unique_ptr<sam_hdr_t, decltype(&sam_hdr_destroy)> header(sam_hdr_read(file.get()), sam_hdr_destroy);
    if (!header || sam_hdr_nref(header.get()) <= 0)
        throw std::runtime_error("SAM/BAM input requires a reference dictionary: " + path);
    for (int i = 0; i < sam_hdr_nref(header.get()); ++i) {
        const auto len = sam_hdr_tid2len(header.get(), i);
        if (len < 1 || len > INT32_MAX) throw std::runtime_error("Unsupported reference length: " + path);
        contigs.push_back({sam_hdr_tid2name(header.get(), i), len});
    }
    std::unique_ptr<bam1_t, decltype(&bam_destroy1)> record(bam_init1(), bam_destroy1);
    if (!record) throw std::bad_alloc();
    int status;
    while ((status = sam_read1(file.get(), header.get(), record.get())) >= 0) {
        const auto& r = record->core;
        if (r.flag & (BAM_FUNMAP | BAM_FSECONDARY | BAM_FSUPPLEMENTARY | BAM_FQCFAIL | BAM_FREAD2)) continue;
        if ((r.flag & BAM_FPAIRED) && (!(r.flag & BAM_FPROPER_PAIR) || (r.flag & BAM_FMUNMAP))) continue;
        if (paired && (!(r.flag & BAM_FPAIRED) || !(r.flag & BAM_FREAD1) || r.tid != r.mtid || !r.isize)) continue;

        const auto end = bam_endpos(record.get());
        if (r.tid < 0 || size_t(r.tid) >= contigs.size() || r.pos < 0 || end <= r.pos ||
            end > contigs[r.tid].length || r.l_qseq < 0 || r.l_qseq > UINT16_MAX)
            throw std::runtime_error("Invalid alignment coordinate or length: " + path);
        const bool reverse = r.flag & BAM_FREVERSE;
        AlignedFragment f{};
        f.tid = r.tid;
        f.read_len = r.l_qseq;
        f.flags = FRAG_MAPPED | (reverse ? FRAG_REVERSE : 0) |
                  (r.flag & BAM_FDUP ? FRAG_DUPLICATE : 0);
        f.mapq_min = f.mapq_max = r.qual;
        f.r1_5p = reverse ? end : r.pos;
        if (paired) {
            if (r.mpos < 0 || r.mpos >= contigs[r.tid].length || r.isize < -INT32_MAX || r.isize > INT32_MAX)
                throw std::runtime_error("Invalid mate coordinate or template length: " + path);
            f.start = std::min(r.pos, r.mpos);
            f.span = std::abs(r.isize);
            if (int64_t(f.start) + f.span > contigs[r.tid].length)
                throw std::runtime_error("Template extends past reference: " + path);
            if (r.flag & BAM_FMREVERSE) f.flags |= FRAG_R2_REVERSE;
            f.r2_5p = r.flag & BAM_FMREVERSE ? f.start + f.span : r.mpos;
        } else {
            f.start = r.pos;
            f.span = end - r.pos;
            f.extra = r.l_qseq ? r.l_qseq - f.span : 0;
        }
        fragments.push_back(f);
    }
    if (status != -1) throw std::runtime_error("Error decoding alignment records: " + path);
    if (kind == bam && hts_check_EOF(file.get()) == 0)
        throw std::runtime_error("Missing BAM EOF marker: " + path);
    if (fragments.empty()) throw std::runtime_error(paired ? "No proper paired templates in " + path
                                                         : "No mapped primary tags in " + path);
#else
    throw std::runtime_error("SAM/BAM input requires HTSlib. Rebuild with HTS_PREFIX or use CGF, BED or BEDPE.");
#endif
}

// BED inputs have no reference dictionary. Share an extensible name map
// across pooled libraries and controls. Effective size sets the background,
// while the coordinate ceiling keeps extensions from clipping to the last tag.
void read_bed(const std::string& path, bool paired, Fragments& out, Reference& contigs) {
    int fd = path == "-" ? dup(STDIN_FILENO) : -1;
    std::unique_ptr<gzFile_s, decltype(&gzclose)> input(
        path == "-" ? (fd >= 0 ? gzdopen(fd, "rb") : nullptr) : gzopen(path.c_str(), "rb"), gzclose);
    if (!input) {
        if (fd >= 0) close(fd);
        throw std::runtime_error("Cannot open BED input: " + path);
    }
    gzbuffer(input.get(), 1 << 20);
    std::unordered_map<std::string, int32_t> ids;
    for (size_t i = 0; i < contigs.size(); ++i) ids.emplace(contigs[i].name, i);
    size_t line_no = 0, initial = out.size();
    auto parse = [&](std::string_view row) {
        ++line_no;
        auto invalid = [&] {
            throw std::runtime_error("Invalid " + std::string(paired ? "three-column BEDPE" : "BED") +
                                     " record in " + path + " line " + std::to_string(line_no));
        };
        auto field = [&] {
            auto first = row.find_first_not_of(" \t\r\n");
            if (first == row.npos) return std::string_view{};
            row.remove_prefix(first);
            auto token = row.substr(0, row.find_first_of(" \t\r\n"));
            row.remove_prefix(token.size());
            return token;
        };
        const auto chrom = field();
        if (chrom.empty() || chrom.front() == '#' || chrom == "track" || chrom == "browser") return;
        auto coordinate = [&] {
            auto token = field();
            if (token.empty()) invalid();
            int32_t v = 0;
            auto [end, error] = std::from_chars(token.begin(), token.end(), v);
            if (error != std::errc{} || end != token.end() || v < 0) invalid();
            return v;
        };
        const int32_t start = coordinate(), end = coordinate();
        if (end <= start) invalid();
        bool reverse = false;
        if (paired) {
            if (!field().empty()) invalid(); // MACS3 fragments, not BEDTools' two-locus format.
        } else {
            field();
            field();
            const auto strand = field();
            if (!strand.empty() && strand != "+" && strand != "-") invalid();
            reverse = strand == "-";
        }
        auto [it, inserted] = ids.try_emplace(std::string(chrom), contigs.size());
        if (inserted) contigs.push_back({it->first, INT32_MAX});
        AlignedFragment f{};
        f.tid = it->second;
        f.start = start;
        f.span = end - start;
        f.r1_5p = reverse ? end : start;
        f.r2_5p = paired ? end : 0;
        f.read_len = std::min<int32_t>(f.span, UINT16_MAX);
        f.flags = FRAG_MAPPED | (reverse ? FRAG_REVERSE : 0) | (paired ? FRAG_R2_REVERSE : 0);
        out.push_back(f);
    };
    char buffer[8192];
    std::string line;
    while (gzgets(input.get(), buffer, sizeof(buffer))) {
        line += buffer;
        if (line.size() > (1u << 22)) throw std::runtime_error("BED row too long: " + path);
        if (!line.empty() && line.back() == '\n') {
            parse(line);
            line.clear();
        }
    }
    bool complete = gzeof(input.get());
    if (gzclose(input.release()) != Z_OK || !complete) throw std::runtime_error("Error reading BED input: " + path);
    if (!line.empty()) parse(line);
    if (out.size() == initial) throw std::runtime_error("No BED records in " + path);
}

void match_reference(const Reference& treatment, const Reference& control, Fragments& fragments) {
    if (control.size() != treatment.size()) throw std::runtime_error("Control reference contig count differs");
    std::unordered_map<std::string, int32_t> ids;
    for (size_t i = 0; i < treatment.size(); ++i) ids.emplace(treatment[i].name, i);
    std::vector<int32_t> remap;
    bool identity = true;
    for (const auto& c : control) {
        auto it = ids.find(c.name);
        if (it == ids.end() || treatment[it->second].length != c.length)
            throw std::runtime_error("Control reference differs at contig " + c.name);
        identity &= static_cast<size_t>(it->second) == remap.size();
        remap.push_back(it->second);
        ids.erase(it);
    }
    if (!identity) for (auto& f : fragments) f.tid = remap.at(f.tid);
}
} // namespace

void load_peak_input(const std::vector<std::string>& files, const std::string& format, int threads,
                     bool& paired, Fragments& fragments, Reference& contigs) {
    for (const auto& path : files) {
        const bool pooled = !contigs.empty();
        const bool expected = paired;
        const bool first = fragments.empty();
        Fragments next;
        Reference reference;
        auto& out = first ? fragments : next;
        std::string type = format;
        if (type == "AUTO") {
            if (path.ends_with(".npz"))
                throw std::runtime_error("Unsupported input: " + path + " (use CGF, SAM, BAM, BED or BEDPE)");
            if (path.ends_with(".bedpe") || path.ends_with(".bedpe.gz")) type = "BEDPE";
            else if (path.ends_with(".bed") || path.ends_with(".bed.gz")) type = "BED";
            else if (path == "-" || path.ends_with(".sam") || path.ends_with(".sam.gz") ||
                     path.ends_with(".bam")) type = paired ? "BAMPE" : "BAM";
            else type = "CGF";
        }
        if (type == "BED" || type == "BEDPE") {
            paired = type == "BEDPE";
            if ((pooled && expected != paired) || (expected && !paired))
                throw std::runtime_error("BED library layouts differ");
            if (pooled && contigs.front().length != INT32_MAX)
                throw std::runtime_error("Cannot pool BED with a reference dictionary");
            read_bed(path, paired, fragments, contigs);
            continue;
        }
        if (type == "CGF") read_fragments_bin(path, out, reference, paired);
        else {
            paired = type == "BAMPE";
            read_alignments(path, paired, threads, out, reference);
        }
        if (pooled && paired != expected) throw std::runtime_error("Control or pooled library layouts differ");
        if (!pooled && expected && !paired) throw std::runtime_error("--paired conflicts with single-end input");
        if (pooled) match_reference(contigs, reference, out);
        else contigs = std::move(reference);
        if (!first) fragments.insert(fragments.end(), next.begin(), next.end());
    }
}

uint32_t automatic_duplicate_limit(size_t n, int64_t genome) {
    if (!n || genome <= 0 || n > UINT32_MAX)
        throw std::runtime_error("Invalid library or genome size for --keep-dup auto");
    if (genome == 1) return n;
    // MACS3 takes the first k with BinomialCDF(k; n, 1/g) > 1 - 1e-5.
    // Start in the lower tail for very dense libraries to avoid underflow.
    const long double p = 1.L / genome, mean = n * p;
    size_t k = size_t(std::max(0.L, mean - 16 * std::sqrt(mean) - 16));
    long double mass = std::exp(std::lgamma(n + 1.L) - std::lgamma(k + 1.L) - std::lgamma(n - k + 1.L)
                                + k * std::log(p) + (n - k) * std::log1p(-p));
    long double cdf = mass;
    while (cdf <= 0.99999L && k < n) {
        mass *= (n - k) * p / ((k + 1) * (1 - p));
        ++k;
        cdf += mass;
    }
    return std::max<size_t>(k, 1); // the first tag at a new position always survives
}

void limit_duplicates(Fragments& fragments, bool paired, uint32_t limit) {
    if (!limit || fragments.size() <= limit) return;
    // Positional duplicate limits are applied after pooling each condition.
    // Retain input order for tag-size estimation and diagnostic sampling.
    auto key = [paired](const AlignedFragment& f) {
        const bool reverse = f.flags & FRAG_REVERSE;
        return std::tuple(f.tid, paired || !reverse ? f.start : f.start + f.span,
                          paired ? f.span + f.extra : int(reverse));
    };
    // Sorted input needs no index array. If the row 'limit' places back
    // has the same key, the entire retained suffix already matches.
    if (std::ranges::is_sorted(fragments, {}, key)) {
        size_t kept = limit;
        for (size_t i = limit; i < fragments.size(); ++i) {
            if (key(fragments[kept - limit]) == key(fragments[i])) continue;
            if (kept != i) fragments[kept] = fragments[i];
            ++kept;
        }
        fragments.resize(kept);
        return;
    }
    std::vector<size_t> order(fragments.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return std::pair(key(fragments[a]), a) < std::pair(key(fragments[b]), b);
    });
    for (size_t i = 0; i < order.size();) {
        size_t end = i + 1;
        while (end < order.size() && key(fragments[order[i]]) == key(fragments[order[end]])) ++end;
        for (size_t j = i + limit; j < end; ++j) fragments[order[j]].tid = -1;
        i = end;
    }
    std::erase_if(fragments, [](const auto& f) { return f.tid < 0; });
}

} // namespace nvichip
