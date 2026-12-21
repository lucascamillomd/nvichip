#include "nvichip/spp_gpu.cuh"

#include "nvichip/cuda_support.cuh"
#include "nvichip/fragment_store.cuh"
#include <bit>
#include <cub/device/device_radix_sort.cuh>
#include <memory>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include "selection.hpp"
#include "lag_support.hpp"
#include <stdexcept>
#include <vector>

namespace nvichip {

namespace {

// GPU sparse binned strand cross-correlation kernel:
// For each positive-strand bin p_bin[i], binary searches negative-strand bins in
// [p_bin[i] + bmin, p_bin[i] + bmax] and accumulates p_cnt[i] * n_cnt[j] in shared memory.
__global__ void spp_cross_corr_kernel(
    const int32_t* __restrict__ p_bin,
    const float*   __restrict__ p_cnt,
    uint32_t n_pos,
    const int32_t* __restrict__ n_bin,
    const float*   __restrict__ n_cnt,
    uint32_t n_neg,
    int32_t b_min,
    int32_t n_shifts,
    double* __restrict__ g_dots
) {
    extern __shared__ double s_dots[];
    for (int32_t s = threadIdx.x; s < n_shifts; s += blockDim.x) {
        s_dots[s] = 0.0;
    }
    __syncthreads();

    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_pos && n_neg > 0u) {
        int32_t pb = p_bin[i];
        double pv = p_cnt ? double(p_cnt[i]) : 1.0;
        int32_t target_lo = pb + b_min;
        int32_t target_hi = target_lo + n_shifts - 1;

        // Binary search first n_bin >= target_lo
        uint32_t lo = 0u, hi = n_neg;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (n_bin[mid] < target_lo) lo = mid + 1u;
            else hi = mid;
        }
        for (uint32_t j = lo; j < n_neg; ++j) {
            int32_t nb = n_bin[j];
            if (nb > target_hi) break;
            int32_t slot = nb - target_lo;
            atomicAdd(&s_dots[slot], pv * (n_cnt ? double(n_cnt[j]) : 1.0));
        }
    }
    __syncthreads();

    for (int32_t s = threadIdx.x; s < n_shifts; s += blockDim.x) {
        if (s_dots[s] != 0.0) {
            atomicAdd(&g_dots[s], s_dots[s]);
        }
    }
}

// For deduplicated SE alignments each signed endpoint occurs at most once.
// At 5 bp per bin there can be at most five observations. Neither the
// single-base anomaly filter nor the 10x bin threshold can discard a tag.
// Sorting the individual bins preserves multiplicity in the dot product.
struct StrandStats {
    uint32_t begin = UINT32_MAX, count = 0, zero = 0, unique = 0;
    uint32_t low = UINT32_MAX, high = 0;
    unsigned long long square_sum = 0;
};

__global__ void make_bins(const AlignedFragment* rows, const uint32_t* selected, uint32_t n,
                          int truncate, uint64_t* keys, uint32_t* histogram) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto f = rows[selected ? selected[i] : i];
    const uint32_t strand = 2u * f.tid + ((f.flags & FRAG_REVERSE) != 0);
    const uint32_t bin = (uint32_t(f.r1_5p) + 2) / 5;
    keys[i] = (uint64_t(strand) << 32) | bin;
    atomicAdd(histogram + min(int(f.read_len), truncate), 1u);
}

__global__ void summarize_bins(const uint64_t* sorted, uint32_t n, int32_t* bins, StrandStats* by_strand) {
    // Nearly every block lies within one strand. Its bins are totalled in
    // shared memory to keep thousands of blocks off the same few counters.
    __shared__ StrandStats block;
    const uint32_t first = blockIdx.x * blockDim.x, i = first + threadIdx.x;
    const uint32_t block_strand = sorted[first] >> 32;
    if (!threadIdx.x) {
        block.begin = block.low = UINT32_MAX;
        block.count = block.unique = block.high = 0;
        block.square_sum = 0;
    }
    __syncthreads();
    auto add = [](StrandStats& s, uint32_t begin, uint32_t count, uint32_t unique,
                  uint32_t low, uint32_t high, unsigned long long square_sum) {
        atomicMin(&s.begin, begin);
        atomicAdd(&s.count, count);
        atomicAdd(&s.unique, unique);
        atomicMin(&s.low, low);
        atomicMax(&s.high, high);
        atomicAdd(&s.square_sum, square_sum);
    };
    if (i < n) {
        const auto key = sorted[i];
        const uint32_t bin = uint32_t(key), strand = key >> 32;
        bins[i] = bin;
        if (!i || key != sorted[i - 1]) {
            uint32_t end = i + 1;
            while (end < n && key == sorted[end]) ++end;
            const uint32_t k = end - i;
            if (!bin) by_strand[strand].zero = k;
            else if (strand == block_strand) add(block, i, k, 1, bin, bin, uint64_t(k) * k);
            else add(by_strand[strand], i, k, 1, bin, bin, uint64_t(k) * k);
        }
    }
    __syncthreads();
    if (!threadIdx.x && block.count)
        add(by_strand[block_strand], block.begin, block.count, block.unique, block.low, block.high, block.square_sum);
}

struct DeviceBins {
    DeviceBuffer<int32_t> values;
    std::vector<StrandStats> strands;

    DeviceBins(const DeviceLibrary& lib, uint32_t contigs, const SppConfig& cfg, uint64_t seed, SppResult& res)
        : strands(size_t(contigs) * 2) {
        const uint32_t n = cfg.diagnostic_cap > 0 ? std::min<int64_t>(cfg.diagnostic_cap, lib.count) : lib.count;
        DeviceBuffer<uint32_t> selected;
        if (n != lib.count) {
            // Preserve the coordinate-ordered Python selection stream. Only
            // the selected row indices cross PCIe, never the fragment array.
            SelectionRandom rng(seed, SamplingStream::Diagnostic);
            auto indices = std::make_unique_for_overwrite<uint32_t[]>(n);
            rng.select(lib.count, n, indices.get());
            selected.allocate(n);
            selected.upload(indices.get(), n);
        }
        DeviceBuffer<uint64_t> keys(n), sorted(n);
        DeviceBuffer<uint32_t> histogram(513);
        cuda_check(cudaMemset(histogram, 0, 513 * sizeof(uint32_t)), "SPP length histogram");
        make_bins<<<(n + 255) / 256, 256>>>(lib.rows, selected, n, cfg.truncate_bp, keys, histogram);
        cuda_check(cudaGetLastError(), "SPP bin keys");
        const int bits = 32 + std::bit_width(2u * contigs - 1);
        size_t bytes = 0;
        cuda_check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys.get(), sorted.get(), n, 0, bits), "size SPP sort");
        DeviceBuffer<char> storage(bytes);
        cuda_check(cub::DeviceRadixSort::SortKeys(storage.get(), bytes, keys.get(), sorted.get(), n, 0, bits), "sort SPP bins");
        values.allocate(n);
        DeviceBuffer<StrandStats> stats(strands.size());
        stats.upload(strands.data(), strands.size());
        summarize_bins<<<(n + 255) / 256, 256>>>(sorted, n, values, stats);
        cuda_check(cudaGetLastError(), "SPP strand statistics");
        cuda_check(cudaMemcpy(strands.data(), stats, strands.size() * sizeof(StrandStats), cudaMemcpyDeviceToHost),
                   "download SPP statistics");
        uint32_t lengths[513];
        cuda_check(cudaMemcpy(lengths, histogram, sizeof(lengths), cudaMemcpyDeviceToHost), "SPP length counts");
        res.reads_used = n;
        uint32_t cumulative = 0;
        for (int i = 0; i <= 512; ++i) {
            cumulative += lengths[i];
            if (cumulative > (n - 1) / 2) { res.read_length_bp = i; break; }
        }
    }
};

// Anomaly removal matching spp:::remove.tag.anomalies (bin=1, trim=0.001, z=5, zo=15, var.base=0.1)
std::vector<int32_t> remove_tag_anomalies(std::vector<int32_t> tags) {
    if (tags.empty()) return {};
    std::sort(tags.begin(), tags.end());
    if (std::adjacent_find(tags.begin(), tags.end()) == tags.end()) return tags;

    struct Entry { int32_t pos; uint32_t cnt; };
    std::vector<Entry> tbl;
    tbl.reserve(tags.size() / 2 + 1);
    for (size_t i = 0; i < tags.size(); ) {
        int32_t p = tags[i];
        size_t j = i + 1;
        while (j < tags.size() && tags[j] == p) ++j;
        tbl.push_back({p, static_cast<uint32_t>(j - i)});
        i = j;
    }

    size_t keep_n = static_cast<size_t>(std::floor(static_cast<double>(tbl.size()) * 0.999));
    if (keep_n <= 1) return tags;
    if (keep_n > tbl.size()) keep_n = tbl.size();

    std::vector<uint32_t> stt;
    stt.reserve(tbl.size());
    for (const auto& e : tbl) stt.push_back(e.cnt);
    std::nth_element(stt.begin(), stt.begin() + keep_n, stt.end());

    double sum = 0.0;
    for (size_t i = 0; i < keep_n; ++i) sum += static_cast<double>(stt[i]);
    double mtc = sum / static_cast<double>(keep_n);
    double vsum = 0.0;
    for (size_t i = 0; i < keep_n; ++i) {
        double d = static_cast<double>(stt[i]) - mtc;
        vsum += d * d;
    }
    double tcd = std::sqrt(vsum / static_cast<double>(keep_n - 1) + 0.1);
    double thr   = std::max(1.0, std::ceil(mtc + 5.0 * tcd));
    double thr_o = std::max(1.0, std::ceil(mtc + 15.0 * tcd));

    std::vector<int32_t> pos_gt, neg_gt, extreme;
    for (const auto& e : tbl) {
        if (static_cast<double>(e.cnt) > thr) {
            if (e.pos > 0) pos_gt.push_back(e.pos);
            else neg_gt.push_back(-e.pos);
            if (static_cast<double>(e.cnt) > thr_o) extreme.push_back(e.pos);
        }
    }
    std::sort(pos_gt.begin(), pos_gt.end());
    std::sort(neg_gt.begin(), neg_gt.end());

    std::vector<int32_t> bad;
    size_t ia = 0, ib = 0;
    while (ia < pos_gt.size() && ib < neg_gt.size()) {
        if (pos_gt[ia] < neg_gt[ib]) ++ia;
        else if (pos_gt[ia] > neg_gt[ib]) ++ib;
        else {
            bad.push_back(pos_gt[ia]);
            bad.push_back(-pos_gt[ia]);
            ++ia; ++ib;
        }
    }
    for (int32_t v : extreme) {
        bad.push_back(v);
        bad.push_back(-v);
    }
    if (bad.empty()) return tags;
    std::sort(bad.begin(), bad.end());
    bad.erase(std::unique(bad.begin(), bad.end()), bad.end());

    std::vector<int32_t> out;
    out.reserve(tags.size());
    size_t bi = 0;
    for (int32_t v : tags) {
        while (bi < bad.size() && bad[bi] < v) ++bi;
        if (bi < bad.size() && bad[bi] == v) continue;
        out.push_back(v);
    }
    return out;
}

} // namespace

SppResult estimate_fragment_length_gpu(
    const std::vector<AlignedFragment>& calling_fragments,
    uint32_t n_contigs,
    const SppConfig& cfg,
    uint64_t seed, const DeviceLibrary* unique_se, int32_t sampled_lag_bp
) {
    auto t0 = std::chrono::steady_clock::now();
    SppResult res{};
    if ((unique_se ? !unique_se->count : calling_fragments.empty()) || n_contigs == 0u) {
        res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    if (cfg.shift_step != 5 || cfg.shift_start % 5 || cfg.shift_end % 5 ||
        int64_t(cfg.shift_end) - cfg.shift_start < 10 ||
        int64_t(cfg.shift_end) - cfg.shift_start > 5 * 4095 || cfg.truncate_bp <= 0)
        throw std::invalid_argument("SPP needs 3 to 4096 shifts on a 5 bp grid and positive truncation");

    const int32_t bin = cfg.shift_step;
    const int32_t b_min = cfg.shift_start / bin;
    const int32_t b_max = cfg.shift_end / bin;
    const int32_t n_shifts = b_max - b_min + 1;

    struct BinnedContig {
        size_t n_tags = 0;
        std::vector<int32_t> p_bin, n_bin;
        std::vector<float>   p_cnt, n_cnt;
        double sum_p = 0.0, sum_n = 0.0, sq_p = 0.0, sq_n = 0.0, span_L = 0.0;
    };
    std::vector<BinnedContig> binned(n_contigs);

    std::unique_ptr<DeviceBins> gpu;
    if (unique_se) {
        gpu = std::make_unique<DeviceBins>(*unique_se, n_contigs, cfg, seed, res);
        for (uint32_t c = 0; c < n_contigs; ++c) {
            const auto& pos = gpu->strands[2*c];
            const auto& neg = gpu->strands[2*c+1];
            auto& bc = binned[c];
            bc.n_tags = pos.count + neg.count + pos.zero + neg.zero;
            if (!pos.count || !neg.count) continue;
            bc.sum_p = pos.count;
            bc.sum_n = neg.count;
            bc.sq_p = pos.square_sum;
            bc.sq_n = neg.square_sum;
            bc.span_L = std::max(pos.high, neg.high) - std::min(pos.low, neg.low) + 1.0;
        }
    } else {
        // Subsample if above diagnostic_cap
        const size_t total = calling_fragments.size();
        const bool subsample = (cfg.diagnostic_cap > 0 && static_cast<int64_t>(total) > cfg.diagnostic_cap);
        std::vector<std::vector<int32_t>> chr_tags(n_contigs);
        std::vector<int32_t> trunc_lens;
        trunc_lens.reserve(std::min<size_t>(total, subsample ? static_cast<size_t>(cfg.diagnostic_cap) : total));

        SelectionRandom rng(seed, SamplingStream::Diagnostic);
        uint64_t needed = subsample ? static_cast<uint64_t>(cfg.diagnostic_cap) : static_cast<uint64_t>(total);
        uint64_t rem = static_cast<uint64_t>(total);

        for (size_t i = 0; i < total && needed > 0; ++i) {
            if (subsample) {
                if (rng.below(rem) >= needed) {
                    --rem;
                    continue;
                }
                --rem;
            }
            --needed;
            const AlignedFragment& f = calling_fragments[i];
            if (f.tid < 0 || static_cast<uint32_t>(f.tid) >= n_contigs) continue;
            int32_t w = std::min<int32_t>(cfg.truncate_bp, f.span);
            if (w <= 0) continue;
            bool rev = (f.flags & FRAG_REVERSE) != 0u;
            int32_t signed_pos = rev ? -(f.start + f.span) : f.start;
            chr_tags[static_cast<size_t>(f.tid)].push_back(signed_pos);
            trunc_lens.push_back(std::min<int32_t>(cfg.truncate_bp, f.span + f.extra));
        }

        if (trunc_lens.empty()) {
            res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        res.reads_used = static_cast<int64_t>(trunc_lens.size());
        size_t mid = (trunc_lens.size() - 1) / 2;
        std::nth_element(trunc_lens.begin(), trunc_lens.begin() + mid, trunc_lens.end());
        res.read_length_bp = trunc_lens[mid];

        #pragma omp parallel for schedule(dynamic)
        for (int32_t c = 0; c < static_cast<int32_t>(n_contigs); ++c) {
            auto& raw = chr_tags[static_cast<size_t>(c)];
            auto clean = remove_tag_anomalies(std::move(raw));
            if (clean.empty()) continue;

            BinnedContig bc;
            bc.n_tags = clean.size();

            // Anomaly removal returns sorted tags. Rounding to the nearest
            // signed bin is monotonic, so a second per-chromosome sort is redundant.
            for (auto& tag : clean)
                tag = static_cast<int32_t>((int64_t(tag) + (tag < 0 ? -bin/2 : bin/2)) / bin);
            const auto& bvals = clean;

            struct BC { int32_t b; uint32_t c; };
            std::vector<BC> tt;
            tt.reserve(bvals.size() / 2 + 1);
            double sum_c = 0.0;
            for (size_t i = 0; i < bvals.size(); ) {
                int32_t b = bvals[i];
                size_t j = i + 1;
                while (j < bvals.size() && bvals[j] == b) ++j;
                uint32_t cnt = static_cast<uint32_t>(j - i);
                tt.push_back({b, cnt});
                sum_c += static_cast<double>(cnt);
                i = j;
            }
            double l_lim = 10.0 * (sum_c / static_cast<double>(tt.size()));

            for (const auto& e : tt) {
                if (static_cast<double>(e.c) < l_lim) {
                    if (e.b > 0) {
                        bc.p_bin.push_back(e.b);
                        bc.p_cnt.push_back(static_cast<float>(e.c));
                    } else if (e.b < 0) {
                        bc.n_bin.push_back(-e.b);
                        bc.n_cnt.push_back(static_cast<float>(e.c));
                    }
                }
            }
            binned[c].n_tags = bc.n_tags;
            if (bc.p_bin.empty() || bc.n_bin.empty()) continue;
            std::reverse(bc.n_bin.begin(), bc.n_bin.end());
            std::reverse(bc.n_cnt.begin(), bc.n_cnt.end());

            int32_t min_c = std::min(bc.p_bin.front(), bc.n_bin.front());
            int32_t max_c = std::max(bc.p_bin.back(), bc.n_bin.back());
            bc.span_L = static_cast<double>(static_cast<int64_t>(max_c) - static_cast<int64_t>(min_c)) + 1.0;

            for (float v : bc.p_cnt) { bc.sum_p += v; bc.sq_p += static_cast<double>(v) * v; }
            for (float v : bc.n_cnt) { bc.sum_n += v; bc.sq_n += static_cast<double>(v) * v; }
            binned[static_cast<size_t>(c)] = std::move(bc);
        }

    }

    // Run GPU cross-correlation per non-empty contig and accumulate tag-weighted Pearson correlation
    DeviceBuffer<double> d_dots(n_shifts);
    std::vector<double> h_dots(static_cast<size_t>(n_shifts));
    std::vector<double> avg_cc(static_cast<size_t>(n_shifts), 0.0);
    double total_weight = 0.0;
    // The sampled pass and standalone SPP need only the mean curve.
    std::vector<LagCurve> support;

    size_t cap_p = 0, cap_n = 0;
    for (const auto& bc : binned) {
        cap_p = std::max(cap_p, bc.p_bin.size());
        cap_n = std::max(cap_n, bc.n_bin.size());
    }
    DeviceBuffer<int32_t> d_pb(cap_p), d_nb(cap_n);
    DeviceBuffer<float> d_pc(cap_p), d_nc(cap_n);

    for (uint32_t c = 0; c < n_contigs; ++c) {
        const auto& bc = binned[c];
        total_weight += bc.n_tags;
        if (bc.span_L <= 1.0) continue;

        // spp::tag.scc centers by bin * sum / occupied range. Expanding
        // (p-mp)(n-mn) lets the GPU keep computing integer dot products.
        const double mp = bin * bc.sum_p / bc.span_L;
        const double mn = bin * bc.sum_n / bc.span_L;
        const double vp = bc.sq_p - 2 * mp * bc.sum_p + bc.span_L * mp * mp;
        const double vn = bc.sq_n - 2 * mn * bc.sum_n + bc.span_L * mn * mn;
        const double offset = bc.span_L * mp * mn - mn * bc.sum_p - mp * bc.sum_n;
        if (vp <= 0.0 || vn <= 0.0) continue;
        double denom = std::sqrt(vp * vn);

        const int32_t* pb = d_pb.get();
        const int32_t* nb = d_nb.get();
        uint32_t np = bc.p_bin.size(), nn = bc.n_bin.size(), distinct_n = nn;
        if (gpu) {
            const auto& pos = gpu->strands[2*c];
            const auto& neg = gpu->strands[2*c+1];
            pb = gpu->values + pos.begin;
            nb = gpu->values + neg.begin;
            np = pos.count;
            nn = neg.count;
            distinct_n = neg.unique;
        } else {
            d_pb.upload(bc.p_bin.data(), np);
            d_pc.upload(bc.p_cnt.data(), np);
            d_nb.upload(bc.n_bin.data(), nn);
            d_nc.upload(bc.n_cnt.data(), nn);
        }
        cuda_check(cudaMemset(d_dots, 0, static_cast<size_t>(n_shifts) * sizeof(double)), "zero d_dots");

        constexpr uint32_t TPB = 256;
        uint32_t grid = static_cast<uint32_t>((np + TPB - 1) / TPB);
        size_t shmem = static_cast<size_t>(n_shifts) * sizeof(double);
        spp_cross_corr_kernel<<<grid, TPB, shmem>>>(
            pb, d_pc, np, nb, d_nc, nn,
            b_min, n_shifts, d_dots
        );
        cuda_check(cudaMemcpy(h_dots.data(), d_dots, static_cast<size_t>(n_shifts) * sizeof(double), cudaMemcpyDeviceToHost), "D2H dots");

        double w = static_cast<double>(bc.n_tags);
        if (sampled_lag_bp > 0) support.push_back({w, std::vector<double>(n_shifts)});
        for (int32_t s = 0; s < n_shifts; ++s) {
            // With no matching bins, R's ntv[-integer(0)] is empty.
            double no_hit = h_dots[s] == 0 ? mp * (bc.sum_n - mn * distinct_n) : 0;
            double r = (h_dots[s] + offset + no_hit) / denom;
            avg_cc[s] += w * r;
            if (sampled_lag_bp > 0) support.back().correlation[s] = r;
        }

    }

    if (total_weight <= 0.0) {
        res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    for (double& v : avg_cc) v /= total_weight;

    // At a 5 bp step the pinned run_spp.R smoothing window is one bin.
    // Exclusion zone: [exclusion_lower_bp, max(read_len + offset, floor)]
    int32_t excl_lo = cfg.exclusion_lower_bp;
    int32_t excl_hi = std::max(res.read_length_bp + cfg.exclusion_upper_offset_bp, cfg.exclusion_upper_floor_bp);

    // The SPP background is the last sampled shift, not the curve minimum.
    res.minimum_shift = cfg.shift_end;
    res.minimum_correlation = avg_cc.back();
    const int32_t excl_ph_low = res.read_length_bp - 2 * bin;
    const int32_t excl_ph_high = res.read_length_bp + 8; // round(1.5 * 5)
    std::vector<int32_t> candidates;
    int32_t phantom = -1;
    for (int32_t i = 0; i < n_shifts; ++i) {
        const int32_t sh = (b_min + i) * bin;
        if (sh >= excl_ph_low && sh <= excl_ph_high && (phantom < 0 || avg_cc[i] > avg_cc[phantom]))
            phantom = i;
        if ((sh >= excl_lo && sh <= excl_hi) || !i || i + 1 == n_shifts) continue;
        if (avg_cc[i] >= avg_cc[i - 1] && avg_cc[i] > avg_cc[i + 1])
            candidates.push_back(i);
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
        return avg_cc[a] > avg_cc[b];
    });
    if (phantom >= 0) {
        res.phantom_peak = (b_min + phantom) * bin;
        res.phantom_correlation = avg_cc[phantom];
    }

    if (phantom >= 0 && !candidates.empty() && avg_cc[candidates[0]] > 0 &&
        (b_min + candidates[0]) * bin > excl_hi) {
        const int best = candidates[0];
        res.valid = true;
        // Compare the two strongest local maxima before the reporting
        // filter drops shorter lags. Use peak height above background so
        // the decision is independent of the absolute correlation offset.
        const double height = avg_cc[best] - res.minimum_correlation;
        res.near_tie = candidates.size() > 1 && height > 0 &&
                       avg_cc[best] - avg_cc[candidates[1]] <= 0.01 * height;
        int selected = best;
        if (sampled_lag_bp > excl_hi && sampled_lag_bp != (b_min + best) * bin)
            selected = supported_lag(support, avg_cc, total_weight, sampled_lag_bp / bin - b_min,
                                     best, 0.01 * height, res.near_tie);
        res.fragment_length_bp = (b_min + selected) * bin;
        // Keep raw SPP modes and their QC statistics separately from the
        // selected extension, which may lie on the shoulder of the peak.
        int k = 0;
        for (int idx : candidates) {
            if (idx < best || avg_cc[idx] < 0.9 * avg_cc[best]) continue;
            res.estimates[k] = (b_min + idx) * bin;
            res.correlations[k++] = avg_cc[idx];
            if (k == 3) break;
        }
        if (std::abs(res.minimum_correlation) > 1e-12)
            res.nsc = avg_cc[best] / res.minimum_correlation;
        const double denom_rsc = res.phantom_correlation - res.minimum_correlation;
        if (std::abs(denom_rsc) > 1e-12)
            res.rsc = (avg_cc[best] - res.minimum_correlation) / denom_rsc;
        if (res.rsc < 0.25) res.quality_tag = -2;
        else if (res.rsc < 0.5) res.quality_tag = -1;
        else if (res.rsc < 1.0) res.quality_tag = 0;
        else if (res.rsc < 1.5) res.quality_tag = 1;
        else res.quality_tag = 2;
    }

    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace nvichip
