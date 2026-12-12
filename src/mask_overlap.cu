#include "nvichip/mask_overlap.hpp"
#include "nvichip/fragment_store.cuh"

#include <zlib.h>
#include <algorithm>
#include <cstdint>
#include <charconv>
#include <memory>
#include <string_view>
#include <stdexcept>
#include <unordered_map>

namespace nvichip {

namespace {

__host__ __device__ inline uint64_t sort_key(int32_t tid, int32_t pos) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(tid)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(pos));
}

} // namespace

std::vector<BedRegion> load_mask_bed(
    const std::string& path,
    const std::vector<ContigInfo>& contigs
) {
    std::unordered_map<std::string, int32_t> cmap;
    for (size_t i = 0; i < contigs.size(); ++i) {
        cmap[contigs[i].name] = static_cast<int32_t>(i);
    }

    std::unique_ptr<gzFile_s, decltype(&gzclose)> gz(gzopen(path.c_str(), "rb"), gzclose);
    if (!gz) throw std::runtime_error("Cannot open mask BED file: " + path);

    std::vector<BedRegion> regions;
    size_t line_no = 0;
    auto parse_line = [&](std::string_view line) {
        ++line_no;
        auto field = [&]() {
            size_t start = line.find_first_not_of(" \t\r\n");
            if (start == line.npos) return std::string_view{};
            line.remove_prefix(start);
            auto value = line.substr(0, line.find_first_of(" \t\r\n"));
            line.remove_prefix(value.size());
            return value;
        };
        auto chrom = field();
        if (chrom.empty() || chrom.front() == '#' || chrom == "track" || chrom == "browser") return;
        auto coordinate = [&](int32_t& value) {
            auto token = field();
            if (token.empty()) return false;
            auto [end, ec] = std::from_chars(token.begin(), token.end(), value);
            return ec == std::errc{} && end == token.end();
        };
        int32_t start, end;
        if (!coordinate(start) || !coordinate(end) || start < 0 || end <= start)
            throw std::runtime_error("Invalid BED interval in " + path + " line " + std::to_string(line_no));
        auto it = cmap.find(std::string(chrom));
        if (it != cmap.end()) regions.push_back({it->second, start, end});
    };

    // An annotation can extend past a buffer boundary. Parse each row once.
    std::string row;
    char buf[8192];
    while (gzgets(gz.get(), buf, sizeof(buf))) {
        row.append(buf);
        if (!row.empty() && row.back() == '\n') {
            parse_line(row);
            row.clear();
        }
    }
    const bool complete = gzeof(gz.get());
    if (gzclose(gz.release()) != Z_OK || !complete) throw std::runtime_error("Error reading mask: " + path);
    if (!row.empty()) parse_line(row);
    return regions;
}

void apply_artefact_mask(
    const std::vector<Peak>& called,
    const std::vector<BedRegion>& mask,
    std::vector<Peak>& kept,
    std::vector<Peak>& removed
) {
    kept.clear();
    removed.clear();
    if (mask.empty()) {
        kept = called;
        return;
    }

    std::vector<BedRegion> sorted_mask = mask;
    std::sort(sorted_mask.begin(), sorted_mask.end(), [](const BedRegion& a, const BedRegion& b) {
        return (a.tid != b.tid) ? (a.tid < b.tid) : (a.start < b.start);
    });

    std::vector<uint64_t> m_starts(sorted_mask.size());
    std::vector<uint64_t> m_reach(sorted_mask.size());
    uint64_t cur_max = 0;
    for (size_t i = 0; i < sorted_mask.size(); ++i) {
        m_starts[i] = sort_key(sorted_mask[i].tid, sorted_mask[i].start);
        uint64_t e = sort_key(sorted_mask[i].tid, sorted_mask[i].end);
        if (i == 0 || e > cur_max) cur_max = e;
        m_reach[i] = cur_max;
    }

    kept.reserve(called.size());
    for (const auto& pk : called) {
        uint64_t q_start = sort_key(pk.tid, pk.start);
        uint64_t q_end   = sort_key(pk.tid, pk.end);
        // Number of mask intervals with start < q_end
        auto it = std::lower_bound(m_starts.begin(), m_starts.end(), q_end);
        size_t before = static_cast<size_t>(it - m_starts.begin());
        bool hit = (before > 0 && m_reach[before - 1] > q_start);
        if (hit) removed.push_back(pk);
        else kept.push_back(pk);
    }
}

namespace {

// Use the same clipped, half-open fragment on the host and the GPU.
__host__ __device__ bool fragment_range(const AlignedFragment& f, int64_t length, bool paired,
                                        int32_t extension, int32_t shift, uint64_t& start, uint64_t& end) {
    int64_t s = f.start, e = s + f.span;
    if (!paired) {
        if (f.flags & FRAG_REVERSE) {
            e -= shift;
            s = e - extension;
        } else {
            s += shift;
            e = s + extension;
        }
    }
    if (s < 0) s = 0;
    if (e > length) e = length;
    if (s >= e) return false;
    start = sort_key(f.tid, s);
    end = sort_key(f.tid, e);
    return true;
}

__device__ size_t lower_bound_index(const uint64_t* keys, size_t lo, size_t hi, uint64_t target) {
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (keys[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// One fragment contributes once to FRiP and once to each peak it overlaps.
// CUB limits the library to INT_MAX rows, so each signed delta fits in int.
__global__ void overlap_kernel(const AlignedFragment* rows, uint32_t n, const int64_t* lengths,
                               size_t n_contigs, bool paired, int32_t extension, int32_t shift,
                               const uint64_t* starts, const uint64_t* ends, size_t count, int2* delta) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto& f = rows[i];
    if (f.tid < 0 || size_t(f.tid) >= n_contigs) return;
    uint64_t s, e;
    if (!fragment_range(f, lengths[f.tid], paired, extension, shift, s, e)) return;
    const size_t first = lower_bound_index(ends, 0, count, s + 1);
    if (first == count || starts[first] >= e) return;
    size_t after = first + 1;
    if (after < count && starts[after] < e)
        after = lower_bound_index(starts, after, count, e);
    atomicAdd(&delta[first].x, 1);
    atomicSub(&delta[after].x, 1);
    atomicAdd(&delta[count + 1].x, 1);
    if (f.flags & FRAG_DUPLICATE) {
        atomicAdd(&delta[first].y, 1);
        atomicSub(&delta[after].y, 1);
        atomicAdd(&delta[count + 1].y, 1);
    }
}

} // namespace

void count_peak_overlaps(
    const std::vector<AlignedFragment>& calling_fragments,
    const std::vector<ContigInfo>& contigs,
    bool paired,
    int32_t se_extension_bp,
    std::vector<Peak>& peaks,
    PeakCallStats& stats,
    int32_t shift_bp,
    const DeviceLibrary* resident
) {
    stats.overlap_extension_bp = paired ? 0 : se_extension_bp;
    stats.overlapping_fragments = 0;
    stats.overlapping_duplicates = 0;
    stats.frip = 0.0;
    for (auto& pk : peaks) pk.total_fragments = pk.duplicate_fragments = 0;
    const size_t n = resident ? resident->count : calling_fragments.size();
    if (peaks.empty() || !n || contigs.empty()) return;

    // Sort disjoint peak indices by (tid, start) for O(log P) binary search + diff-array counting
    const size_t P = peaks.size();
    std::vector<size_t> order(P);
    for (size_t i = 0; i < P; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return sort_key(peaks[a].tid, peaks[a].start) < sort_key(peaks[b].tid, peaks[b].start);
    });

    std::vector<uint64_t> p_starts(P), p_ends(P);
    for (size_t i = 0; i < P; ++i) {
        p_starts[i] = sort_key(peaks[order[i]].tid, peaks[order[i]].start);
        p_ends[i]   = sort_key(peaks[order[i]].tid, peaks[order[i]].end);
    }

    std::vector<int64_t> diff_tot(P + 1, 0);
    std::vector<int64_t> diff_dup(P + 1, 0);
    int64_t ov_tot = 0;
    int64_t ov_dup = 0;

    if (resident) {
        std::vector<int64_t> lengths;
        for (const auto& c : contigs) lengths.push_back(c.length);
        DeviceBuffer<int64_t> d_lengths(lengths.size());
        DeviceBuffer<uint64_t> starts(P), ends(P);
        d_lengths.upload(lengths.data(), lengths.size());
        starts.upload(p_starts.data(), P);
        ends.upload(p_ends.data(), P);
        // P+1 difference entries followed by the two library totals.
        std::vector<int2> delta(P + 2);
        DeviceBuffer<int2> d_delta(delta.size());
        const size_t bytes = delta.size() * sizeof(int2);
        cuda_check(cudaMemset(d_delta, 0, bytes), "clear peak counts");
        overlap_kernel<<<(n + 255) / 256, 256>>>(resident->rows, resident->count, d_lengths, lengths.size(),
            paired, se_extension_bp, shift_bp, starts, ends, P, d_delta);
        cuda_check(cudaGetLastError(), "count peak overlaps");
        cuda_check(cudaMemcpy(delta.data(), d_delta, bytes, cudaMemcpyDeviceToHost), "download peak counts");
        ov_tot = delta.back().x;
        ov_dup = delta.back().y;
        for (size_t i = 0; i < P; ++i) {
            diff_tot[i] = delta[i].x;
            diff_dup[i] = delta[i].y;
        }
    } else {
        // Sorted fragments usually hit the same pair of neighboring peaks.
        // Allow a few steps in either direction for reverse-strand extensions.
        // Random input and large jumps fall back to binary search.
        size_t first = 0;
        for (const auto& f : calling_fragments) {
            if (f.tid < 0 || static_cast<size_t>(f.tid) >= contigs.size()) continue;
            uint64_t fs, fe;
            if (!fragment_range(f, contigs[f.tid].length, paired, se_extension_bp, shift_bp, fs, fe)) continue;
            if (first && fs < p_ends[first - 1]) --first;
            if (first < P && fs >= p_ends[first]) ++first;
            if ((first && fs < p_ends[first - 1]) || (first < P && fs >= p_ends[first]))
                first = std::upper_bound(p_ends.begin(), p_ends.end(), fs) - p_ends.begin();
            if (first == P || p_starts[first] >= fe) continue;
            size_t after = first + 1;
            if (after < P && p_starts[after] < fe)
                after = std::lower_bound(p_starts.begin() + after, p_starts.end(), fe) - p_starts.begin();
            ++ov_tot;
            diff_tot[first] += 1;
            diff_tot[after] -= 1;
            if (f.flags & FRAG_DUPLICATE) {
                ++ov_dup;
                diff_dup[first] += 1;
                diff_dup[after] -= 1;
            }
        }
    }

    int64_t acc_t = 0, acc_d = 0;
    for (size_t i = 0; i < P; ++i) {
        acc_t += diff_tot[i];
        acc_d += diff_dup[i];
        peaks[order[i]].total_fragments = acc_t;
        peaks[order[i]].duplicate_fragments = acc_d;
    }

    stats.overlapping_fragments = ov_tot;
    stats.overlapping_duplicates = ov_dup;
    stats.frip = static_cast<double>(ov_tot) / static_cast<double>(n);
}

} // namespace nvichip
