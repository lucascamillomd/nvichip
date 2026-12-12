#include "nvichip/io_outputs.hpp"

#include "nvichip/mapped_file.hpp"
#include <zlib.h>
#include <charconv>
#include <future>
#include <unordered_set>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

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

// ============================================================================
// Pure C++ ZIP + NPY reader for tree-of-life-clock's calling.npz / fragments.npz
// ============================================================================
namespace {

template <typename T>
T read_le(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

// Keep each inflated column in its native width. Expanding every value to
// int64 before materializing fragments costs another 40+ bytes per row.
struct NpyArray {
    std::string descr;
    size_t count, offset;
    std::vector<uint8_t> raw;

    const uint8_t* data() const { return raw.data() + offset; }
    int64_t operator[](size_t i) const {
        const auto* p = data();
        bool sign = descr[1] == 'i';
        switch (descr[2]) {
            case '1': return sign ? int64_t(int8_t(p[i])) : int64_t(p[i]);
            case '2': return sign ? int64_t(read_le<int16_t>(p+2*i)) : int64_t(read_le<uint16_t>(p+2*i));
            case '4': return sign ? int64_t(read_le<int32_t>(p+4*i)) : int64_t(read_le<uint32_t>(p+4*i));
            default: return read_le<int64_t>(p+8*i);
        }
    }
};

NpyArray parse_npy(std::vector<uint8_t> raw, bool names) {
    if (raw.size() < 12 || std::memcmp(raw.data(), "\x93NUMPY", 6) || raw[6] < 1 || raw[6] > 3)
        throw std::runtime_error("Invalid NPY header");
    size_t base = raw[6] == 1 ? 10 : 12;
    size_t size = base == 10 ? read_le<uint16_t>(&raw[8]) : read_le<uint32_t>(&raw[8]);
    if (size > raw.size() - base) throw std::runtime_error("Truncated NPY header");
    std::string hdr(reinterpret_cast<const char*>(raw.data() + base), size);
    auto field = [&](const char* key, char begin, char end) {
        auto p = hdr.find(key);
        if (p != std::string::npos) p = hdr.find(begin, p + std::strlen(key));
        auto q = p == std::string::npos ? p : hdr.find(end, p + 1);
        if (q == std::string::npos) throw std::runtime_error("Invalid NPY metadata");
        return hdr.substr(p + 1, q - p - 1);
    };
    auto descr = field("'descr'", '\'', '\'');
    auto shape = field("'shape'", '(', ')');
    size_t count = 0;
    auto [end, ec] = std::from_chars(shape.data(), shape.data() + shape.size(), count);
    if (ec != std::errc{} || std::string_view(end, shape.data()+shape.size()) != ",")
        throw std::runtime_error("Expected a one-dimensional NPY column");
    if (descr.size() < 3 || (descr[0] != '<' && descr[0] != '|'))
        throw std::runtime_error("Expected little-endian NPY column");
    size_t width = 0;
    if (names && (descr[1] == 'U' || descr[1] == 'S')) {
        width = std::stoull(descr.substr(2));
        if (width > SIZE_MAX / 4) throw std::runtime_error("Invalid NPY string width");
        if (descr[1] == 'U') width *= 4;
    } else if (!names && descr.size() == 3 && (descr[1] == 'i' || descr[1] == 'u') &&
               std::string_view("1248").find(descr[2]) != std::string_view::npos) {
        width = descr[2] - '0';
    }
    size_t payload = raw.size() - base - size;
    if (!width || payload % width || payload / width != count)
        throw std::runtime_error("Unsupported dtype or inconsistent NPY shape: " + descr);
    return {descr, count, base + size, std::move(raw)};
}

std::vector<std::string> npy_to_strings(const NpyArray& arr) {
    std::vector<std::string> out(arr.count);
    if (arr.descr.size() >= 3 && (arr.descr[1] == 'U' || arr.descr[1] == 'S')) {
        bool is_ucs4 = (arr.descr[1] == 'U');
        size_t chars = std::stoull(arr.descr.substr(2));
        size_t stride = is_ucs4 ? (chars * 4) : chars;
        for (size_t i = 0; i < arr.count; ++i) {
            const uint8_t* p = arr.data() + i * stride;
            std::string s;
            for (size_t j = 0; j < chars; ++j) {
                uint32_t ch = is_ucs4 ? read_le<uint32_t>(p + 4 * j) : p[j];
                if (ch == 0) break;
                if (ch > 127) throw std::runtime_error("Expected ASCII reference names");
                s.push_back(static_cast<char>(ch));
            }
            out[i] = std::move(s);
        }
    } else {
        throw std::runtime_error("Unsupported NPY string dtype: " + arr.descr);
    }
    return out;
}

std::vector<uint8_t> inflate_raw(const uint8_t* src, size_t src_len, size_t expected_out) {
    if (src_len > UINT32_MAX || expected_out > UINT32_MAX)
        throw std::runtime_error("A single compressed NPZ column exceeds the 4 GiB limit");
    std::vector<uint8_t> dst(expected_out);
    z_stream stream{};
    stream.next_in = const_cast<Bytef*>(src);
    stream.avail_in = static_cast<uInt>(src_len);
    stream.next_out = dst.data();
    stream.avail_out = static_cast<uInt>(expected_out);
    if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) throw std::runtime_error("Cannot initialize zlib");
    const int ret = inflate(&stream, Z_FINISH);
    inflateEnd(&stream);
    if (ret != Z_STREAM_END || stream.total_out != expected_out || stream.total_in != src_len)
        throw std::runtime_error("Corrupt or truncated NPZ compressed data");
    return dst;
}

std::unordered_map<std::string, NpyArray> load_npz_file(const std::string& path) {
    MappedFile buf(path);
    const size_t fsz = buf.size();
    if (fsz < 22) throw std::runtime_error("Truncated NPZ file: " + path);

    // Locate Central Directory via EOCD (search from end)
    size_t eocd = std::string::npos;
    size_t min_pos = (fsz > 65557) ? (fsz - 65557) : 0;
    for (size_t p = fsz - 22; ; --p) {
        if (read_le<uint32_t>(buf.data() + p) == 0x06054b50u) {
            eocd = p;
            break;
        }
        if (p == min_pos) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("ZIP EOCD not found in " + path);

    uint64_t cd_entries = read_le<uint16_t>(buf.data() + eocd + 10);
    uint64_t cd_offset  = read_le<uint32_t>(buf.data() + eocd + 16);

    // Check ZIP64 EOCD locator right before EOCD
    if ((cd_offset == 0xFFFFFFFFu || cd_entries == 0xFFFFu) && eocd >= 20 &&
        read_le<uint32_t>(buf.data() + eocd - 20) == 0x07064b50u) {
        uint64_t z64_off = read_le<uint64_t>(buf.data() + eocd - 12);
        if (fsz >= 56 && z64_off <= fsz - 56 && read_le<uint32_t>(buf.data() + z64_off) == 0x06064b50u) {
            cd_entries = read_le<uint64_t>(buf.data() + z64_off + 32);
            cd_offset  = read_le<uint64_t>(buf.data() + z64_off + 48);
        }
    }

    std::unordered_map<std::string, NpyArray> members;
    std::unordered_map<std::string, std::future<NpyArray>> tasks;
    const std::unordered_set<std::string> columns{
        "contig_names", "contig_lengths", "tid", "start", "span", "extra", "flags", "mapq", "mapq_min", "mapq_max"
    };
    size_t cur = static_cast<size_t>(cd_offset);
    for (uint64_t e = 0; e < cd_entries; ++e) {
        if (cur > fsz || fsz - cur < 46 || read_le<uint32_t>(buf.data() + cur) != 0x02014b50u) {
            throw std::runtime_error("Corrupt ZIP central directory in " + path);
        }
        uint16_t method    = read_le<uint16_t>(buf.data() + cur + 10);
        uint64_t comp_sz   = read_le<uint32_t>(buf.data() + cur + 20);
        uint64_t uncomp_sz = read_le<uint32_t>(buf.data() + cur + 24);
        uint16_t name_len  = read_le<uint16_t>(buf.data() + cur + 28);
        uint16_t extra_len = read_le<uint16_t>(buf.data() + cur + 30);
        uint16_t comm_len  = read_le<uint16_t>(buf.data() + cur + 32);
        uint64_t lfh_off   = read_le<uint32_t>(buf.data() + cur + 42);

        buf.range(cur + 46, name_len + extra_len + comm_len);
        const auto crc = read_le<uint32_t>(buf.data() + cur + 16);
        std::string name(reinterpret_cast<const char*>(buf.data() + cur + 46), name_len);
        // Parse ZIP64 extra field if needed
        const uint8_t* ep = buf.data() + cur + 46 + name_len;
        size_t erem = extra_len;
        while (erem >= 4) {
            uint16_t tag = read_le<uint16_t>(ep);
            uint16_t sz  = read_le<uint16_t>(ep + 2);
            if (sz > erem - 4) throw std::runtime_error("Corrupt ZIP extra field");
            if (tag == 0x0001) {
                size_t xo = 4;
                if (uncomp_sz == 0xFFFFFFFFu && xo + 8 <= 4u + sz) { uncomp_sz = read_le<uint64_t>(ep + xo); xo += 8; }
                if (comp_sz   == 0xFFFFFFFFu && xo + 8 <= 4u + sz) { comp_sz   = read_le<uint64_t>(ep + xo); xo += 8; }
                if (lfh_off   == 0xFFFFFFFFu && xo + 8 <= 4u + sz) { lfh_off   = read_le<uint64_t>(ep + xo); xo += 8; }
            }
            ep += 4 + sz;
            erem -= (erem >= 4u + sz) ? (4u + sz) : erem;
        }

        // Read from local file header
        if (lfh_off > fsz || fsz - lfh_off < 30 || read_le<uint32_t>(buf.data() + lfh_off) != 0x04034b50u) {
            throw std::runtime_error("Corrupt ZIP local header in " + path);
        }
        uint16_t lname = read_le<uint16_t>(buf.data() + lfh_off + 26);
        uint16_t lextra = read_le<uint16_t>(buf.data() + lfh_off + 28);
        size_t payload_off = static_cast<size_t>(lfh_off) + 30 + lname + lextra;

        cur += 46 + name_len + extra_len + comm_len;
        if (!name.ends_with(".npy")) continue;
        name.resize(name.size() - 4);
        if (!columns.count(name)) continue;
        if (tasks.count(name)) throw std::runtime_error("Duplicate NPZ column: " + name);
        const auto* payload = buf.range(payload_off, comp_sz);
        if ((method != 0 && method != 8) || (!method && comp_sz != uncomp_sz) ||
            uncomp_sz < 12 || !comp_sz || uncomp_sz / comp_sz > 1032)
            throw std::runtime_error("Invalid NPZ column compression or size: " + name);
        tasks.emplace(name, std::async(std::launch::async, [=]() {
            auto raw = method == 0 ? std::vector<uint8_t>(payload, payload + comp_sz)
                                   : inflate_raw(payload, comp_sz, uncomp_sz);
            if (crc32_z(0, raw.data(), raw.size()) != crc)
                throw std::runtime_error("CRC mismatch in NPZ column: " + name);
            return parse_npy(std::move(raw), name == "contig_names");
        }));
    }
    for (auto& [name, task] : tasks) members.emplace(name, task.get());
    return members;
}

} // namespace

void read_tolc_npz(
    const std::string& path,
    std::vector<AlignedFragment>& frags,
    std::vector<ContigInfo>& contigs
) {
    auto members = load_npz_file(path);
    auto column = [&](const char* name) -> const NpyArray& {
        auto it = members.find(name);
        if (it == members.end()) throw std::runtime_error(std::string("Missing NPZ column: ") + name);
        return it->second;
    };
    auto names = npy_to_strings(column("contig_names"));
    const auto& lengths = column("contig_lengths");
    if (names.size() != lengths.count) throw std::runtime_error("Inconsistent NPZ contig metadata");
    contigs.resize(names.size());
    for (size_t i = 0; i < names.size(); ++i) contigs[i] = {names[i], lengths[i]};
    validate_contigs(contigs);

    const auto& tid = column("tid");
    const auto& delta = column("start");
    const auto& span = column("span");
    const auto& extra = column("extra");
    const auto& flags = column("flags");
    const NpyArray* mq_min = nullptr;
    const NpyArray* mq_max = nullptr;
    if (members.count("mapq_min") || members.count("mapq_max")) {
        mq_min = &column("mapq_min");
        mq_max = &column("mapq_max");
    } else if (members.count("mapq")) {
        mq_min = mq_max = &column("mapq");
    }
    for (const auto& [name, array] : members) {
        if (!name.starts_with("contig_") && array.count != tid.count)
            throw std::runtime_error("Wrong NPZ column length: " + name);
    }
    frags.clear();
    frags.reserve(tid.count);
    int64_t cur_tid = -1, cur_start = 0;
    for (size_t i = 0; i < tid.count; ++i) {
        auto t = tid[i], step = delta[i], width = span[i], adjustment = extra[i], bits = flags[i];
        const auto lo = mq_min ? (*mq_min)[i] : 42, hi = mq_max ? (*mq_max)[i] : 42;
        if (t < 0 || size_t(t) >= contigs.size() || step < 0 || step > INT32_MAX ||
            width <= 0 || width > INT32_MAX || adjustment <= -width || adjustment > INT32_MAX - width ||
            bits < 0 || bits > 15 || lo < 0 || hi > 255 || lo > hi)
            throw std::runtime_error("Invalid NPZ fragment at row " + std::to_string(i));
        cur_start = (t == cur_tid ? cur_start : 0) + step;
        cur_tid = t;
        if (cur_start + width > contigs[t].length)
            throw std::runtime_error("NPZ fragment extends beyond contig at row " + std::to_string(i));
        AlignedFragment f{};
        f.tid = t;
        f.start = cur_start;
        f.span = width;
        f.extra = adjustment;
        f.flags = bits | FRAG_MAPPED;
        f.r1_5p = (f.flags & FRAG_REVERSE) ? (f.start + f.span) : f.start;
        f.mapq_min = lo;
        f.mapq_max = hi;
        f.read_len = std::min<int64_t>(UINT16_MAX, width + adjustment);
        frags.push_back(f);
    }
}

} // namespace nvichip
