#include "nvichip/dedup_filter_gpu.cuh"
#include "nvichip/fragment_store.cuh"

#include "nvichip/cuda_support.cuh"
#include <cub/cub.cuh>
#include <algorithm>
#include <chrono>
#include <bit>
#include <cstdint>
#include "selection.hpp"
#include <stdexcept>
#include <unordered_set>

namespace nvichip {

namespace {

__global__ void sum_scores(const uint16_t* first, const uint16_t* second, uint32_t* dest, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dest[i] = uint32_t(first[i]) + (second ? second[i] : 0);
}

// Reuse the 64-bit buffers across all three stable sorts. The first sort
// orders the right 5' endpoint (PE only), then quality and input order.
// For concordant FR pairs, reversing the mate labels leaves the template
// unchanged. Use both 5' ends, including for overlapping and dovetail pairs.
__global__ void build_score_key_kernel(const AlignedFragment* frags, uint32_t n, bool paired,
                                       const uint32_t* scores, uint64_t* keys, uint32_t* indices) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t right = paired ? uint32_t(max(frags[i].r1_5p, frags[i].r2_5p)) : 0;
    // At most 2 * 512 * 93 quality points per pair. Keep the original
    // alignment score in the output and use input order for exact ties.
    uint32_t rank = scores ? 131071u - scores[i] : uint16_t(INT16_MAX - frags[i].score);
    keys[i] = (right << 17) | rank;
    indices[i] = i;
}

__global__ void build_dup_key_kernel(const AlignedFragment* frags, const uint32_t* perm,
                                     uint32_t n, bool paired, uint64_t* keys) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto& f = frags[perm[i]];
    const uint32_t left = paired ? min(f.r1_5p, f.r2_5p) : f.r1_5p;
    keys[i] = (uint64_t(uint32_t(f.tid)) << 32) | (uint64_t(left) << 1) |
              (!paired && (f.flags & FRAG_REVERSE) != 0);
}

__global__ void mark_duplicates_kernel(AlignedFragment* frags, const uint32_t* perm,
                                       const uint64_t* keys, uint32_t n, bool paired) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // No thread reads a neighboring flags byte while another updates it.
    auto right = [&](uint32_t j) {
        const auto& f = frags[perm[j]];
        return max(f.r1_5p, f.r2_5p);
    };
    bool dup = i && keys[i] == keys[i - 1] && (!paired || right(i) == right(i - 1));
    auto& flags = frags[perm[i]].flags;
    flags = (flags & ~FRAG_DUPLICATE) | (dup ? FRAG_DUPLICATE : 0);
}

__global__ void build_coord_key_kernel(
    const AlignedFragment* __restrict__ frags,
    uint32_t n,
    uint64_t* __restrict__ keys,
    uint32_t* __restrict__ indices
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t tid = static_cast<uint64_t>(frags[i].tid >= 0 ? frags[i].tid : 0x7FFFFFFF);
    uint64_t pos = static_cast<uint64_t>(frags[i].start >= 0 ? frags[i].start : 0);
    keys[i] = (tid << 32) | (pos & 0xFFFFFFFFull);
    indices[i] = i;
}

__global__ void gather_fragments_kernel(
    const AlignedFragment* __restrict__ src,
    const uint32_t* __restrict__ perm,
    uint32_t n,
    AlignedFragment* __restrict__ dst
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = src[perm[i]];
}

// Classify exclusions, build complexity keys for qualified fragments, and mark usable flags
__global__ void filter_classify_kernel(
    const AlignedFragment* __restrict__ frags,
    const uint8_t* __restrict__ calling_mask,
    uint32_t n_contigs,
    uint32_t n,
    int32_t min_mapq,
    bool require_both_mates,
    bool remove_dups,
    uint8_t* __restrict__ usable_flags,
    uint32_t* __restrict__ cplx_keys,
    uint32_t* __restrict__ counts // [0]=qcfail, [1]=disc, [2]=low_mq, [3]=outside, [4]=qual, [5]=qual_dups, [6]=usable
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const AlignedFragment& f = frags[i];
    uint8_t mq = require_both_mates ? f.mapq_min : f.mapq_max;
    bool ok = true;

    // Unmapped rows retained on the device have a sentinel contig, which
    // sorts after every valid key. They never enter the mapped QC totals.
    if (f.tid < 0) {
        atomicAdd(&counts[7], 1u);
        ok = false;
    } else if (f.flags & FRAG_QCFAIL) {
        atomicAdd(&counts[0], 1u);
        ok = false;
    } else if (f.flags & FRAG_DISCORDANT) {
        atomicAdd(&counts[1], 1u);
        ok = false;
    } else if (static_cast<int32_t>(mq) < min_mapq) {
        atomicAdd(&counts[2], 1u);
        ok = false;
    } else if (static_cast<uint32_t>(f.tid) >= n_contigs || !calling_mask[f.tid]) {
        atomicAdd(&counts[3], 1u);
        ok = false;
    }


    if (ok) {
        atomicAdd(&counts[4], 1u);
        bool is_dup = (f.flags & FRAG_DUPLICATE) != 0u;
        if (is_dup) atomicAdd(&counts[5], 1u);
        bool keep = remove_dups ? !is_dup : true;
        usable_flags[i] = keep ? 1u : 0u;
        if (keep) atomicAdd(&counts[6], 1u);
    } else {
        usable_flags[i] = 0u;
    }
    // Stable sort retains coordinate order within each span/strand.
    if (cplx_keys)
        cplx_keys[i] = ok ? (uint32_t(f.span) << 1) | ((f.flags & FRAG_REVERSE) != 0) : UINT32_MAX;
}

// Compute distinct, once, twice from sorted complexity keys
__global__ void complexity_counts_kernel(
    const uint32_t* __restrict__ shape,
    const uint64_t* __restrict__ coord,
    uint32_t n_qual,
    uint32_t* __restrict__ cplx_stats // [0]=distinct, [1]=once, [2]=twice
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_qual) return;

    auto different = [&](uint32_t j) {
        return shape[i] != shape[j] || coord[i] != coord[j];
    };
    bool is_start = (i == 0u) || different(i - 1u);
    if (!is_start) return;

    atomicAdd(&cplx_stats[0], 1u);
    bool is_once = (i + 1u == n_qual) || different(i + 1u);
    if (is_once) {
        atomicAdd(&cplx_stats[1], 1u);
    } else {
        bool is_twice = (i + 2u == n_qual) || different(i + 2u);
        if (is_twice) {
            atomicAdd(&cplx_stats[2], 1u);
        }
    }
}

} // namespace

void FragmentStore::consume(AlignedFragment* rows, uint32_t* scores) {
    size_t offset = 0;
    for (auto& chunk : chunks) {
        cuda_check(cudaMemcpy(rows + offset, chunk.rows, chunk.used * sizeof(*rows), cudaMemcpyDeviceToDevice),
                   "assemble alignment chunks");
        sum_scores<<<(chunk.used + 255) / 256, 256>>>(chunk.first, chunk.second, scores + offset, chunk.used);
        cuda_check(cudaGetLastError(), "sum duplicate scores");
        offset += chunk.used;
    }
    chunks.clear();
    total = 0;
}

void dedup_and_filter_gpu(
    std::vector<AlignedFragment>& all_fragments,
    const std::vector<ContigInfo>& contigs,
    bool paired,
    const FilterConfig& cfg,
    std::vector<AlignedFragment>& calling_fragments,
    FilterStats& stats,
    bool copy_back,
    const std::vector<uint32_t>* duplicate_scores, FragmentStore* device, DeviceLibrary* resident,
    InputPairs* original
) {
    auto t0 = std::chrono::steady_clock::now();
    stats = FilterStats{};
    calling_fragments.clear();
    if (resident) resident->count = 0;
    if (original) {
        if (!device || !paired) throw std::invalid_argument("Input pair snapshot requires a paired device library");
        original->rows.clear();
        original->quality.clear();
    }

    if (all_fragments.size() > INT32_MAX) throw std::runtime_error("Too many fragments for CUB sort");
    if (device && (copy_back || duplicate_scores || !all_fragments.empty()))
        throw std::invalid_argument("Device fragment input cannot be mixed with host input or copy-back");
    const uint32_t n = device ? device->size() : all_fragments.size();
    stats.examined = n;
    if (n == 0u) {
        stats.dedup_filter_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    const uint32_t n_contigs = static_cast<uint32_t>(contigs.size());
    std::vector<uint8_t> h_calling_mask(n_contigs, 1u);
    if (!cfg.calling_contigs.empty()) {
        std::fill(h_calling_mask.begin(), h_calling_mask.end(), 0u);
        std::unordered_set<std::string> allowed(cfg.calling_contigs.begin(), cfg.calling_contigs.end());
        for (uint32_t c = 0; c < n_contigs; ++c) {
            if (allowed.count(contigs[c].name)) h_calling_mask[c] = 1u;
        }
    }

    DeviceBuffer<AlignedFragment> d_frags(n);
    DeviceBuffer<uint32_t> d_idx_out(n);
    if (device) device->consume(d_frags, d_idx_out);
    else d_frags.upload(all_fragments.data(), n);
    DeviceBuffer<AlignedFragment> d_frags_sorted(n);
    DeviceBuffer<uint32_t> d_idx_in(n), d_counts(16);
    DeviceBuffer<uint64_t> d_key_in(n), d_key_out(n);
    DeviceBuffer<uint8_t> d_mask(n_contigs), d_usable(n);
    if (n_contigs) d_mask.upload(h_calling_mask.data(), n_contigs);
    cuda_check(cudaMemset(d_counts, 0, 16 * sizeof(uint32_t)), "zero counts");

    constexpr uint32_t TPB = 256;
    uint32_t grid = (n + TPB - 1) / TPB;

    // Allocate reusable CUB temp storage (sized for largest op: 64-bit SortPairs)
    size_t temp_bytes = 0, tmp1 = 0, tmp2 = 0, tmp3 = 0;
    if (cfg.complexity)
        cuda_check(cub::DeviceRadixSort::SortPairs(nullptr, tmp1, d_idx_in.get(), d_idx_out.get(), d_key_out.get(), d_key_in.get(), n), "size complexity sort");
    cuda_check(cub::DeviceRadixSort::SortPairs(nullptr, tmp2, d_key_in.get(), d_key_out.get(), d_idx_in.get(), d_idx_out.get(), n), "size pair sort");
    cuda_check(cub::DeviceSelect::Flagged(nullptr, tmp3, d_frags.get(), d_usable.get(), d_frags_sorted.get(), d_counts.get(), n), "size select");
    temp_bytes = std::max({tmp1, tmp2, tmp3, size_t(1024)});
    DeviceBuffer<uint8_t> storage(temp_bytes);
    void* d_temp = storage.get();

    const int coord_bits = 32 + std::bit_width(n_contigs);
    // The buffers are free until the later complexity sort.
    if (duplicate_scores && duplicate_scores->size() != n)
        throw std::invalid_argument("Duplicate score count must match fragment count");
    if (duplicate_scores) d_idx_out.upload(duplicate_scores->data(), n);
    if (original) {
        original->quality.resize(n);
        cuda_check(cudaMemcpy(original->quality.data(), d_idx_out, size_t(n) * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost), "copy original pair quality");
    }
    build_score_key_kernel<<<grid, TPB>>>(d_frags, n, paired, (duplicate_scores || device) ? d_idx_out.get() : nullptr,
                                         d_key_in, d_idx_in);
    cuda_check(cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_key_in.get(), d_key_out.get(), d_idx_in.get(), d_idx_out.get(), n, 0, paired ? 48 : 17), "sort score");

    build_dup_key_kernel<<<grid, TPB>>>(d_frags, d_idx_out, n, paired, d_key_in);
    cuda_check(cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_key_in.get(), d_key_out.get(), d_idx_out.get(), d_idx_in.get(), n, 0, coord_bits), "sort dup key");
    mark_duplicates_kernel<<<grid, TPB>>>(d_frags, d_idx_in, d_key_out, n, paired);
    if (original) {
        original->rows.resize(n);
        cuda_check(cudaMemcpy(original->rows.data(), d_frags, size_t(n) * sizeof(AlignedFragment),
                              cudaMemcpyDeviceToHost), "copy original pair placements");
    }

    // Step 2: Coordinate sort all fragments (tid, start)
    build_coord_key_kernel<<<grid, TPB>>>(d_frags, n, d_key_in, d_idx_in);
    cuda_check(cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_key_in.get(), d_key_out.get(), d_idx_in.get(), d_idx_out.get(), n, 0, coord_bits), "sort coord");
    gather_fragments_kernel<<<grid, TPB>>>(d_frags, d_idx_out, n, d_frags_sorted);

    // Copy coordinate-sorted, dup-marked fragments back to caller
    if (copy_back) cuda_check(cudaMemcpy(all_fragments.data(), d_frags_sorted, static_cast<size_t>(n) * sizeof(AlignedFragment), cudaMemcpyDeviceToHost), "D2H sorted frags");

    // Step 3: Filter classification + complexity keys
    bool remove_dups = (cfg.duplicate_policy == DuplicatePolicy::Remove);
    bool req_both = paired ? cfg.require_both_mates : true;
    filter_classify_kernel<<<grid, TPB>>>(
        d_frags_sorted, d_mask, n_contigs, n,
        cfg.min_mapq, req_both, remove_dups,
        d_usable, cfg.complexity ? d_idx_in.get() : nullptr, d_counts
    );

    uint32_t h_counts[16] = {0};
    cuda_check(cudaMemcpy(h_counts, d_counts, 16 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H filter counts");

    stats.examined -= h_counts[7];
    stats.excl_qcfail          = h_counts[0];
    stats.excl_discordant      = h_counts[1];
    stats.excl_low_mapq        = h_counts[2];
    stats.excl_outside_contigs = h_counts[3];
    stats.qualified            = h_counts[4];
    stats.duplicates           = h_counts[5];
    stats.unique_qualified     = stats.qualified - stats.duplicates;
    stats.usable               = h_counts[6];

    // Step 4: Complexity metrics (NRF, PBC1, PBC2) on qualified fragments
    if (cfg.complexity && stats.qualified > 0) {
        uint32_t n_qual = static_cast<uint32_t>(stats.qualified);
        // The previous sort left exact (tid, start) keys in d_key_out.
        // Invalid rows sort last. Avoid a second compaction and lossy key packing.
        size_t srt_bytes = temp_bytes;
        cuda_check(cub::DeviceRadixSort::SortPairs(d_temp, srt_bytes, d_idx_in.get(), d_idx_out.get(),
                                                   d_key_out.get(), d_key_in.get(), n), "sort complexity");
        complexity_counts_kernel<<<(n_qual + TPB - 1) / TPB, TPB>>>(d_idx_out, d_key_in, n_qual, d_counts + 12);

        uint32_t h_cplx[4] = {0};
        cuda_check(cudaMemcpy(h_cplx, d_counts + 12, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H cplx");
        stats.distinct_locations = h_cplx[0];
        stats.once_locations     = h_cplx[1];
        stats.twice_locations    = h_cplx[2];
        stats.nrf  = static_cast<double>(stats.distinct_locations) / static_cast<double>(stats.qualified);
        stats.pbc1 = (stats.distinct_locations > 0) ? (static_cast<double>(stats.once_locations) / static_cast<double>(stats.distinct_locations)) : 0.0;
        stats.pbc2 = (stats.twice_locations > 0) ? (static_cast<double>(stats.once_locations) / static_cast<double>(stats.twice_locations)) : 0.0;
    }

    // Step 5: Stream-compact usable fragments into d_frags (reused buffer)
    if (stats.usable > 0) {
        size_t sel_bytes = temp_bytes;
        cuda_check(cub::DeviceSelect::Flagged(d_temp, sel_bytes, d_frags_sorted.get(), d_usable.get(), d_frags.get(), d_counts.get() + 15, n), "select usable");
        uint32_t n_usable = static_cast<uint32_t>(stats.usable);

        if (resident) {
            if (cfg.usable_cap > 0 && cfg.usable_cap < n_usable)
                throw std::invalid_argument("Depth sampling requires a host library");
            resident->rows.swap(d_frags);
            resident->count = n_usable;
            stats.selected = n_usable;
            stats.selected_duplicates = remove_dups ? 0 : stats.duplicates;
            stats.dedup_filter_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        calling_fragments.resize(n_usable);
        cuda_check(cudaMemcpy(calling_fragments.data(), d_frags, static_cast<size_t>(n_usable) * sizeof(AlignedFragment), cudaMemcpyDeviceToHost), "D2H usable");

        // Apply optional calling depth cap (uniform seeded subsample preserving coordinate order)
        if (cfg.usable_cap > 0 && static_cast<int64_t>(n_usable) > cfg.usable_cap) {
            SelectionRandom rng(cfg.seed, SamplingStream::Calling);
            std::vector<AlignedFragment> sub;
            sub.reserve(static_cast<size_t>(cfg.usable_cap));
            uint64_t needed = static_cast<uint64_t>(cfg.usable_cap);
            uint64_t rem = n_usable;
            for (uint32_t i = 0; i < n_usable && needed > 0; ++i) {
                if (rng.below(rem) < needed) {
                    sub.push_back(calling_fragments[i]);
                    --needed;
                }
                --rem;
            }
            calling_fragments.swap(sub);
        }

        stats.selected = static_cast<int64_t>(calling_fragments.size());
        int64_t sel_dups = remove_dups ? 0 : stats.duplicates;
        if (!remove_dups && stats.selected != stats.usable) {
            sel_dups = 0;
            for (const auto& f : calling_fragments) {
                if (f.flags & FRAG_DUPLICATE) ++sel_dups;
            }
        }
        stats.selected_duplicates = sel_dups;
    }

    stats.dedup_filter_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace nvichip
