#include "nvichip/macs3_gpu.cuh"
#include "nvichip/fragment_store.cuh"

#include "nvichip/cuda_support.cuh"
#include <cub/cub.cuh>
#include <cuda/iterator>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace nvichip {

namespace {

constexpr double INV_LN10 = 0.43429448190325182765;

// MACS3 upper-tail Poisson -log10(P(X > k | lam)), rounded to 5 decimals
// matching MACS3.Signal.Prob.log10_poisson_cdf_Q_large_lambda(k, lam)
__host__ __device__ inline float macs3_pscore_impl(uint32_t k, double lam) {
    if (lam <= 0.0) lam = 1e-12;
    double log10_p = 0.0;

    if (k == 0u) {
        // P(X > 0) = 1 - exp(-lam) = -expm1(-lam)
        if (lam > 37.0) {
            log10_p = 0.0;
        } else {
            double p = -expm1(-lam);
            log10_p = (p > 0.0) ? (log(p) * INV_LN10) : -300.0;
        }
    } else if ((static_cast<double>(k) + 1.0) >= lam) {
        // Enriched upper tail: scaled series starting at m = k + 1
        double kd = (static_cast<double>(k) + 1.0);
        double log_pref = -lam + kd * log(lam) - lgamma(kd + 1.0);
        double term = 1.0;
        double sum = 1.0;
        for (int iter = 1; iter < 4000; ++iter) {
            term *= lam / (kd + static_cast<double>(iter));
            sum += term;
            // MACS3 stops when the log of the running sum changes by
            // less than 1e-5. The equivalent fraction avoids two logs.
            constexpr double stop_fraction = 9.999950000166666e-6; // 1 - exp(-1e-5)
            if (term < sum * stop_fraction) break;
        }
        log10_p = (log_pref + log(sum)) * INV_LN10;
    } else {
        // Depleted region (k + 1 < lam): compute lower tail P(X <= k) backwards from m = k
        double kd = static_cast<double>(k);
        double log_pref = -lam + kd * log(lam) - lgamma(kd + 1.0);
        double term = 1.0;
        double sum = 1.0;
        for (uint32_t j = 0; j < k && j < 4000u; ++j) {
            term *= static_cast<double>(k - j) / lam;
            sum += term;
            if (term <= sum * 1e-12) break;
        }
        double log_lower = log_pref + log(sum);
        if (log_lower < -37.0) {
            log10_p = 0.0;
        } else {
            double p_lower = exp(log_lower);
            if (p_lower >= 1.0) p_lower = 1.0 - 1e-15;
            log10_p = log1p(-p_lower) * INV_LN10;
        }
    }

    if (log10_p > 0.0) log10_p = 0.0;
    // Match MACS3 Prob.py: round((residue - lbd)/ln(10), 5), then negate
    double r = -floor(log10_p * 1e5 + 0.5) * 1e-5;
    if (r < 0.0) r = 0.0;
    return static_cast<float>(r);
}

// One sorted stream contains all treatment and local-background events. An
// event stores a 29-bit contig, a 31-bit coordinate and a four-bit operation.
// The low bits are ignored by radix sort, then decoded into an integer scan
// over the channels. Counts return to zero at the end of every chromosome.
constexpr uint32_t POS_BITS = 31;
constexpr uint32_t OP_BITS = 4;
constexpr uint32_t TID_BITS = POS_BITS + OP_BITS;
constexpr uint32_t ZERO_EVENT = 8;
constexpr uint32_t THREADS = 256;

// CUB's size query and actual invocation must have exactly the same arguments.
template<class Operation>
void run_cub(const char* name, Operation op) {
    size_t bytes = 0;
    cuda_check(op(nullptr, bytes), name);
    DeviceBuffer<char> storage(std::max<size_t>(1, bytes));
    cuda_check(op(storage.get(), bytes), name);
}

struct TrackConfig {
    int d, shift;
    bool paired;
    int n_ctrl = 0;
    int width[3]{};
    float scales[4] = {1.0f};
    float baseline = 0.0f;

    void add_window(int w, double scale) {
        width[n_ctrl++] = w;
        scales[n_ctrl] = static_cast<float>(scale);
    }
};

// A paired fragment supplies both ends. A strand-specific tag supplies just
// one, with -1 marking the unused end. Coordinates are 0-based, half-open.
struct Tag {
    int tid;
    int plus;
    int minus;
};

struct Range {
    size_t begin = 0, count = 0;
    int last_plus = -1, last_minus = -1;

    int64_t treatment_end(const TrackConfig& cfg) const {
        if (cfg.paired) return last_minus;
        const int64_t plus = last_plus < 0 ? 0 : int64_t(last_plus) + cfg.shift + cfg.d;
        const int64_t minus = last_minus < 0 ? 0 : int64_t(last_minus) - cfg.shift;
        return std::max(plus, minus);
    }

    int64_t control_end(int width, bool paired) const {
        const int half = width / 2;
        // PE control uses floor(w/2) on both sides. The extra base of
        // an odd SE window belongs on the 3' side, which depends on strand.
        const int64_t plus = last_plus < 0 ? 0 : int64_t(last_plus) + (paired ? half : width - half);
        const int64_t minus = last_minus < 0 ? 0 : int64_t(last_minus) + half;
        return std::max(plus, minus);
    }
};

struct TagStats {
    int plus = -1, minus = -1;
    unsigned int count = 0;
    unsigned long long length = 0;
};

__host__ __device__ Tag project_tag(const AlignedFragment& f, bool pe_mode, bool use_mate1) {
    if (pe_mode) return {f.tid, f.start, f.start + f.span + f.extra};
    const bool rev = (f.flags & FRAG_REVERSE) != 0;
    int p5 = rev ? f.start + f.span : f.start;
    if (use_mate1 && f.r1_5p > 0) p5 = f.r1_5p;
    return {f.tid, rev ? -1 : p5, rev ? p5 : -1};
}

// Filtered device rows already have the right order and validated references.
// Reduce by warp before updating a chromosome shared by millions of tags.
__global__ void project_tags(const AlignedFragment* rows, unsigned n, bool paired, bool mate1,
                             Tag* tags, TagStats* stats, int* lengths) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const AlignedFragment f = rows[i];
    const Tag t = project_tag(f, paired, mate1);
    tags[i] = t;
    const unsigned length = f.span + f.extra;
    if (i < 10) lengths[i] = length;
    auto& group = stats[t.tid];
#if __CUDA_ARCH__ >= 800
    const unsigned mask = __match_any_sync(__activemask(), t.tid);
    const int plus = __reduce_max_sync(mask, t.plus);
    const int minus = __reduce_max_sync(mask, t.minus);
    // A warp of long fragments can exceed 32 bits. Split the sum in two.
    const unsigned lo = __reduce_add_sync(mask, length & 0xffffu);
    const unsigned hi = __reduce_add_sync(mask, length >> 16);
    if ((threadIdx.x & 31) != __ffs(mask) - 1) return;
    atomicMax(&group.plus, plus);
    atomicMax(&group.minus, minus);
    atomicAdd(&group.count, __popc(mask));
    atomicAdd(&group.length, (uint64_t(hi) << 16) + lo);
#else
    atomicMax(&group.plus, t.plus);
    atomicMax(&group.minus, t.minus);
    atomicAdd(&group.count, 1u);
    atomicAdd(&group.length, length);
#endif
}

// Count ordinary spans exactly in the first pass. Group longer spans by
// their top 11 bits, then refine only the winning group, 10 bits at a time.
// Positive int32_t spans need at most 4096 bins and three passes.
constexpr int SHORT_SPANS = 1 << 11;
constexpr int SPAN_BINS = 2 * SHORT_SPANS;
using SpanCount = unsigned long long; // host libraries can exceed UINT32_MAX rows

__host__ __device__ int span_bin(int32_t span, int shift, int prefix) {
    if (span < SHORT_SPANS) return prefix < 0 ? span : -1;
    const int key = span >> shift;
    if (prefix < 0) return SHORT_SPANS + key;
    return (key >> 10) == prefix ? (key & 1023) : -1;
}

__global__ void span_counts(const AlignedFragment* rows, unsigned n, int shift, int prefix, SpanCount* bins) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const int bin = i < n ? span_bin(rows[i].span, shift, prefix) : -1;
#if __CUDA_ARCH__ >= 700
    // All lanes participate, including out-of-range and nonmatching lanes.
    static_assert(THREADS % 32 == 0);
    const unsigned peers = __match_any_sync(0xffffffffu, bin);
    if (bin >= 0 && int(threadIdx.x % 32) == __ffs(peers) - 1)
        atomicAdd(bins + bin, __popc(peers));
#else
    if (bin >= 0) atomicAdd(bins + bin, 1ULL);
#endif
}

int32_t lower_median_span(const std::vector<AlignedFragment>& host, const DeviceLibrary* device) {
    const size_t n = device ? device->count : host.size();
    size_t rank = (n - 1) / 2; // The caller has already excluded empty treatments.
    std::vector<SpanCount> bins(SPAN_BINS);
    DeviceBuffer<SpanCount> counts(device ? SPAN_BINS : 0);
    auto select = [&](int shift, int prefix, size_t expected) {
        if (device) {
            constexpr size_t bytes = SPAN_BINS * sizeof(SpanCount);
            cuda_check(cudaMemset(counts, 0, bytes), "clear span histogram");
            const unsigned blocks = 1 + (device->count - 1) / THREADS;
            span_counts<<<blocks, THREADS>>>(device->rows, device->count, shift, prefix, counts);
            cuda_check(cudaGetLastError(), "count treatment spans");
            cuda_check(cudaMemcpy(bins.data(), counts, bytes, cudaMemcpyDeviceToHost), "read span histogram");
        } else {
            std::fill(bins.begin(), bins.end(), 0);
            for (const auto& row : host) {
                const int bin = span_bin(row.span, shift, prefix);
                if (bin >= 0) ++bins[bin];
            }
        }
        if (std::accumulate(bins.begin(), bins.end(), size_t(0)) != expected)
            throw std::runtime_error("Inconsistent treatment span count");
        int bin = 0;
        while (rank >= bins[bin]) rank -= bins[bin++];
        return bin;
    };
    const int first = select(20, -1, n);
    if (first < SHORT_SPANS) return first;
    const int high = first - SHORT_SPANS;
    const int middle = select(10, high, bins[first]);
    const int prefix = (high << 10) | middle;
    const int low = select(0, prefix, bins[middle]);
    return (prefix << 10) | low;
}

struct Library {
    std::vector<Range> ranges;
    std::vector<Tag> tags;
    DeviceBuffer<Tag> device_tags;
    int64_t total_length = 0, first_lengths = 0;

    void build_device(const DeviceLibrary& lib, size_t n_contigs, bool paired, bool mate1) {
        ranges.resize(n_contigs);
        std::vector<TagStats> host(n_contigs);
        DeviceBuffer<TagStats> stats(n_contigs);
        DeviceBuffer<int> lengths(10);
        stats.upload(host.data(), n_contigs);
        device_tags.allocate(lib.count);
        project_tags<<<(lib.count + THREADS - 1) / THREADS, THREADS>>>(
            lib.rows, lib.count, paired, mate1, device_tags, stats, lengths);
        cuda_check(cudaGetLastError(), "project filtered tags");
        cuda_check(cudaMemcpy(host.data(), stats, n_contigs * sizeof(TagStats), cudaMemcpyDeviceToHost), "tag totals");
        int first[10]{};
        cuda_check(cudaMemcpy(first, lengths, std::min(lib.count, 10u) * sizeof(int), cudaMemcpyDeviceToHost), "tag sizes");
        first_lengths = std::accumulate(first, first + 10, int64_t(0));
        size_t begin = 0;
        for (size_t c = 0; c < n_contigs; ++c) {
            const auto& h = host[c];
            ranges[c] = {begin, h.count, h.plus, h.minus};
            begin += h.count;
            total_length += h.length;
        }
    }

    // Bucket once. Subsequent batches upload one contiguous slice per library
    // regardless of how many local lambda windows will be projected.
    void build(const std::vector<AlignedFragment>& fragments, size_t n_contigs,
               bool pe_mode, bool use_mate1) {
        ranges.resize(n_contigs);
        tags.reserve(fragments.size());
        bool ordered = true;
        int previous_tid = -1;
        for (const auto& f : fragments) {
            if (f.tid < 0 || size_t(f.tid) >= n_contigs || f.start < 0 || f.span <= 0 ||
                int64_t(f.start) + f.span > INT32_MAX) {
                throw std::invalid_argument("Invalid fragment coordinate or contig in peak input");
            }
            int64_t length = int64_t(f.span) + f.extra;
            if (length <= 0 || (pe_mode && int64_t(f.start) + length > INT32_MAX)) {
                throw std::invalid_argument("Invalid read/template length in peak input");
            }
            total_length += length;
            if (f.tid < previous_tid) ordered = false;
            previous_tid = f.tid;
            if (tags.size() < 10) first_lengths += length;
            const Tag tag = project_tag(f, pe_mode, use_mate1);
            auto& r = ranges[f.tid];
            r.last_plus = std::max(r.last_plus, tag.plus);
            r.last_minus = std::max(r.last_minus, tag.minus);
            ++r.count;
            tags.push_back(tag);
        }
        // Filtered CGF inputs are already grouped, even when contig
        // names are not lexicographically ordered.
        if (!ordered)
            std::sort(tags.begin(), tags.end(), [](const Tag& a, const Tag& b) { return a.tid < b.tid; });
        size_t begin = 0;
        for (auto& r : ranges) {
            r.begin = begin;
            begin += r.count;
        }
    }
};

struct PassingInterval {
    int32_t tid;
    int32_t start;
    int32_t end;
    float treat;
    float ctrl;
    float pscore;
};

__device__ inline void emit_pair(uint64_t* events, uint32_t stride, uint32_t& idx,
                                 uint64_t base, int limit, int track, int64_t left, int64_t right) {
    const uint64_t start = left < 0 ? 0 : (left > limit ? limit : left);
    const uint64_t end = right < 0 ? 0 : (right > limit ? limit : right);
    // Store consecutive starts and consecutive ends for coalesced writes.
    events[idx] = base | (start << OP_BITS) | (track << 1);
    idx += stride;
    events[idx] = base | (end << OP_BITS) | (track << 1) | 1u;
    idx += stride;
}

__global__ void emit_events(const Tag* tags, uint32_t n, const int* limits,
                            TrackConfig cfg, bool treatment, bool control, uint64_t* events) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Tag t = tags[i];
    const uint64_t base = uint64_t(t.tid) << TID_BITS;
    const int limit = limits[t.tid];
    const int64_t plus = t.plus, minus = t.minus;
    if (treatment) {
        int64_t start = plus, end = minus;
        if (!cfg.paired) {
            start = plus >= 0 ? plus + cfg.shift : minus - cfg.shift - cfg.d;
            end = start + cfg.d;
        }
        emit_pair(events, n, i, base, limit, 0, start, end);
    }
    if (!control) return;
    for (int j = 0; j < cfg.n_ctrl; ++j) {
        const int half = cfg.width[j] / 2;
        const int other = cfg.paired ? half : cfg.width[j] - half;
        if (plus >= 0)
            emit_pair(events, n, i, base, limit, j + 1, plus - half, plus + other);
        if (minus >= 0)
            emit_pair(events, n, i, base, limit, j + 1, minus - other, minus + half);
    }
}

__global__ void emit_origins(int first, int n, uint64_t* events) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) events[i] = (uint64_t(first + i) << TID_BITS) | ZERO_EVENT;
}

template<int Channels>
struct Coverage {
    int count[Channels];

    __host__ __device__ Coverage operator+(const Coverage& other) const {
        Coverage result;
        for (int i = 0; i < Channels; ++i) result.count[i] = count[i] + other.count[i];
        return result;
    }
};

template<int Channels>
struct EventDelta {
    __host__ __device__ Coverage<Channels> operator()(uint64_t key) const {
        Coverage<Channels> result{};
        const int channel = (key & 15) >> 1;
        for (int i = 0; i < Channels; ++i)
            if (i == channel) result.count[i] = (key & 1) ? -1 : 1;
        return result;
    }
};

// MACS3 ignores a breakpoint when matching starts and ends cancel. Retaining
// that breakpoint would split plateaus and move the median summit.
template<int Channels>
struct KeepBoundary {
    const uint64_t* events;
    const Coverage<Channels>* depth;
    uint32_t size;

    __device__ bool operator()(uint32_t i) const {
        const uint64_t key = events[i] >> OP_BITS;
        if (i + 1 < size && (events[i + 1] >> OP_BITS) == key) return false;
        if ((key & INT32_MAX) == 0) return true;
        if ((events[i - 1] >> OP_BITS) != key) return true;
        uint32_t begin = i - 1;
        // Avoid a serial walk across very deep duplicate stacks. Every
        // nonzero coordinate is preceded by its contig's origin sentinel.
        if (begin > 8 && (events[begin - 8] >> OP_BITS) == key) {
            uint32_t lo = 0, hi = begin - 8;
            while (lo < hi) {
                uint32_t mid = lo + (hi - lo) / 2;
                if ((events[mid] >> OP_BITS) < key) lo = mid + 1;
                else hi = mid;
            }
            begin = lo;
        } else {
            while ((events[begin - 1] >> OP_BITS) == key) --begin;
        }
        for (int j = 0; j < Channels; ++j)
            if (depth[i].count[j] != depth[begin - 1].count[j]) return true;
        return false;
    }
};

// Most bases share a small set of (treatment, control) depths. Cache the
// exact Poisson values once per call. Deep sites still use the full series.
constexpr uint32_t CACHED_TREAT = 64;
constexpr uint32_t CACHED_CTRL = 1024;

__global__ void fill_score_table(TrackConfig cfg, uint32_t size, float* table) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const uint32_t depth = i / CACHED_TREAT;
    float tv = (i % CACHED_TREAT) * cfg.scales[0];
    float cv = fmaxf(cfg.baseline, (depth % CACHED_CTRL) * cfg.scales[1 + depth / CACHED_CTRL]);
    table[i] = macs3_pscore_impl(uint32_t(tv), cv);
}

template<int Channels>
struct ScoreInterval {
    const uint64_t* events;
    const Coverage<Channels>* depth;
    const uint32_t* boundaries;
    const float* table;
    TrackConfig cfg;

    __device__ PassingInterval operator()(uint32_t i) const {
        uint32_t a = boundaries[i], b = boundaries[i + 1];
        uint64_t k0 = events[a] >> OP_BITS, k1 = events[b] >> OP_BITS;
        if ((k0 >> POS_BITS) != (k1 >> POS_BITS)) return {};
        const auto& counts = depth[a].count;
        float tv = counts[0] * cfg.scales[0];
        float cv = cfg.baseline;
        int window = 0;
        uint32_t ctrl_depth = 0;
        for (int j = 1; j < Channels; ++j) {
            float local = counts[j] * cfg.scales[j];
            if (local > cv) {
                cv = local;
                window = j - 1;
                ctrl_depth = counts[j];
            }
        }
        float pscore = uint32_t(counts[0]) < CACHED_TREAT && ctrl_depth < CACHED_CTRL
            ? table[(window * CACHED_CTRL + ctrl_depth) * CACHED_TREAT + counts[0]]
            : macs3_pscore_impl(uint32_t(tv), cv);
        return {int32_t(k0 >> POS_BITS), int32_t(k0 & INT32_MAX), int32_t(k1 & INT32_MAX),
                tv, cv, pscore};
    }
};

struct Candidate {
    float cutoff;
    __device__ bool operator()(const PassingInterval& interval) const {
        return interval.pscore > cutoff;
    }
};

template<class Input, class Output, class Predicate>
uint32_t select_ordered(Input input, Output* output, uint32_t count, Predicate pred) {
    DeviceBuffer<uint32_t> selected(1);
    run_cub("select peak intervals", [&](void* tmp, size_t& bytes) {
        return cub::DeviceSelect::If(tmp, bytes, input, output, selected.get(), count, pred);
    });
    uint32_t n = 0;
    cuda_check(cudaMemcpy(&n, selected.get(), sizeof(n), cudaMemcpyDeviceToHost), "read peak interval count");
    return n;
}

// Batch boundaries never split a chromosome. Keep each transfer in its
// own buffer to avoid copying and zero-initializing earlier candidate arrays.
struct CandidateBatch {
    std::unique_ptr<PassingInterval[]> data;
    uint32_t count;
    std::span<PassingInterval> intervals() const { return {data.get(), count}; }
};
using Candidates = std::vector<CandidateBatch>;

template<int Channels>
void score_batch(const uint64_t* sorted, uint32_t n, const TrackConfig& cfg,
                 float q_cut, const float* table, Candidates& passing) {
    DeviceBuffer<Coverage<Channels>> depth(n);
    auto deltas = cuda::make_transform_iterator(sorted, EventDelta<Channels>{});
    run_cub("scan pileups", [&](void* tmp, size_t& bytes) {
        return cub::DeviceScan::InclusiveSum(tmp, bytes, deltas, depth.get(), n);
    });
    const auto ids = cuda::counting_iterator<uint32_t>(0);
    DeviceBuffer<uint32_t> boundaries(n);
    uint32_t n_bounds = select_ordered(ids, boundaries.get(), n, KeepBoundary<Channels>{sorted, depth.get(), n});
    if (n_bounds < 2) return;
    // BH cannot increase a -log10 score. Scores below the least stringent
    // cutoff affect the total tested length, but never the rank of a survivor.
    auto intervals = cuda::make_transform_iterator(ids, ScoreInterval<Channels>{sorted, depth.get(), boundaries.get(), table, cfg});
    DeviceBuffer<PassingInterval> candidates(n_bounds - 1);
    const uint32_t n_passing = select_ordered(intervals, candidates.get(), n_bounds - 1, Candidate{q_cut});
    if (!n_passing) return;
    auto batch = std::make_unique_for_overwrite<PassingInterval[]>(n_passing);
    cuda_check(cudaMemcpy(batch.get(), candidates.get(), n_passing * sizeof(PassingInterval),
                          cudaMemcpyDeviceToHost), "read peak intervals");
    passing.push_back({std::move(batch), n_passing});
}

size_t event_count(const TrackConfig& cfg, size_t n_treat, size_t n_control) {
    return n_treat * 2 + n_control * (cfg.paired ? 4 : 2) * cfg.n_ctrl;
}

void process_batch(const Library& treat, const Library* ctrl, int first, int last, const int* limits,
                   const TrackConfig& cfg, float q_cut, const float* table, Candidates& passing) {
    auto size = [=](const Library& lib) {
        return lib.ranges[last].begin + lib.ranges[last].count - lib.ranges[first].begin;
    };
    size_t nt = size(treat), nc = ctrl ? size(*ctrl) : nt;
    const int n_contigs = last - first + 1;
    const size_t n_events = event_count(cfg, nt, nc) + n_contigs;
    if (n_events > INT32_MAX)
        throw std::length_error("Too many peak pileup events on one contig");
    DeviceBuffer<uint64_t> events(n_events), scratch(n_events);
    auto generate = [&](const Library& lib, size_t n, bool treatment, bool control, size_t offset) {
        if (n == 0) return;
        DeviceBuffer<Tag> uploaded;
        const auto start = lib.ranges[first].begin;
        const Tag* tags = lib.device_tags.get();
        if (tags) tags += start;
        else {
            uploaded.allocate(n);
            uploaded.upload(lib.tags.data() + start, n);
            tags = uploaded.get();
        }
        emit_events<<<(n + THREADS - 1) / THREADS, THREADS>>>(
            tags, n, limits, cfg, treatment, control, events.get() + offset);
        cuda_check(cudaGetLastError(), "emit peak events");
    };
    generate(treat, nt, true, !ctrl, 0);
    if (ctrl && cfg.n_ctrl) generate(*ctrl, nc, false, true, nt * 2);
    emit_origins<<<(n_contigs + THREADS - 1) / THREADS, THREADS>>>(
        first, n_contigs, events.get() + n_events - n_contigs);
    cuda_check(cudaGetLastError(), "emit peak origins");
    const int end_bit = TID_BITS + std::bit_width(uint32_t(last));
    cub::DoubleBuffer<uint64_t> keys(events.get(), scratch.get());
    run_cub("sort peak events", [&](void* tmp, size_t& bytes) {
        return cub::DeviceRadixSort::SortKeys(tmp, bytes, keys, n_events, OP_BITS, end_bit);
    });
    switch (cfg.n_ctrl) {
        case 0: return score_batch<1>(keys.Current(), n_events, cfg, q_cut, table, passing);
        case 1: return score_batch<2>(keys.Current(), n_events, cfg, q_cut, table, passing);
        default: return score_batch<4>(keys.Current(), n_events, cfg, q_cut, table, passing);
    }
}

struct Score {
    uint64_t bp = 0;
    float q = 0;
};
// Every retained p-score is finite and strictly positive, so the float
// bit pattern is a unique key (including scores above 40,000).
struct ScoreHash {
    size_t operator()(float p) const noexcept { return std::bit_cast<uint32_t>(p); }
};
using Scores = std::unordered_map<float, Score, ScoreHash>;

Scores adjust_scores(const Candidates& passing, uint64_t tested_bp) {
    Scores scores;
    // More threads would spend longer merging their maps than they save.
    #pragma omp parallel num_threads(std::min(8, omp_get_max_threads()))
    {
        Scores local;
        for (const auto& batch : passing) {
            const auto intervals = batch.intervals();
            #pragma omp for schedule(static) nowait
            for (size_t i = 0; i < intervals.size(); ++i)
                local[intervals[i].pscore].bp += intervals[i].end - intervals[i].start;
        }
        #pragma omp critical
        for (const auto& [p, score] : local) scores[p].bp += score.bp;
    }
    std::vector<float> pvalues;
    pvalues.reserve(scores.size());
    for (const auto& entry : scores) pvalues.push_back(entry.first);
    std::sort(pvalues.begin(), pvalues.end(), std::greater<float>());
    const float log_n = std::log10(double(tested_bp));
    uint64_t rank = 1;
    float previous = std::numeric_limits<float>::max();
    for (float p : pvalues) {
        Score& score = scores.at(p);
        score.q = std::min(previous, float(p + (std::log10(double(rank)) - log_n)));
        if (score.q <= 0) {
            score.q = 0;
            break;
        }
        previous = score.q;
        rank += score.bp;
    }
    return scores;
}

int32_t bed_score(float q) {
    return int32_t(std::min(double(INT32_MAX), double(q) * 10));
}

Peak make_narrow(std::span<const PassingInterval> content, const Scores& scores) {
    // MACS3 chooses the lower median interval at maximum pileup.
    float max_t = -1;
    size_t ties = 0;
    for (const auto& iv : content) {
        if (iv.treat > max_t) {
            max_t = iv.treat;
            ties = 1;
        } else if (iv.treat == max_t) ++ties;
    }
    size_t middle = (ties - 1) / 2;
    const PassingInterval* summit = nullptr;
    for (const auto& iv : content) {
        if (iv.treat == max_t && middle-- == 0) {
            summit = &iv;
            break;
        }
    }
    Peak pk{};
    pk.tid = summit->tid;
    pk.start = content.front().start;
    pk.end = content.back().end;
    pk.summit_offset = std::midpoint(summit->start, summit->end) - pk.start;
    pk.pileup = max_t;
    pk.fold_enrichment = (max_t + 1.0) / (summit->ctrl + 1.0);
    pk.neg_log10_p = summit->pscore;
    pk.neg_log10_q = scores.at(summit->pscore).q;
    pk.score = bed_score(pk.neg_log10_q);
    return pk;
}

Peak make_broad(std::span<const PassingInterval> content, const Scores& scores) {
    // Linkage gaps are excluded from the length-weighted means.
    double length = 0, sum_t = 0, sum_fe = 0, sum_p = 0, sum_q = 0;
    for (const auto& iv : content) {
        double bp = iv.end - iv.start;
        length += bp;
        sum_t += iv.treat * bp;
        // MACS3 stores each interval's enrichment in a float32 array
        // before accumulating the length-weighted mean in double precision.
        const float enrichment = (iv.treat + 1.0) / (iv.ctrl + 1.0);
        sum_fe += enrichment * bp;
        sum_p += iv.pscore * bp;
        sum_q += scores.at(iv.pscore).q * bp;
    }
    Peak pk{};
    pk.tid = content.front().tid;
    pk.start = content.front().start;
    pk.end = content.back().end;
    pk.pileup = sum_t / length;
    pk.fold_enrichment = sum_fe / length;
    pk.neg_log10_p = sum_p / length;
    pk.neg_log10_q = sum_q / length;
    pk.score = bed_score(pk.neg_log10_q);
    return pk;
}

void merge_peaks(const Candidates& passing, uint64_t tested_bp,
                 const PeakConfig& cfg, const PeakCallStats& stats, int64_t gap,
                 const std::vector<ContigInfo>& contigs, std::vector<Peak>& peaks) {
    if (passing.empty()) return;
    auto scores = adjust_scores(passing, tested_bp);
    const bool broad = cfg.mark_class == MarkClass::Broad;
    const float strong = -std::log10(cfg.qvalue);
    const float weak = broad ? -std::log10(cfg.broad_cutoff) : strong;
    float p_strong = INFINITY, p_weak = INFINITY;
    for (const auto& [p, score] : scores) {
        const float test = cfg.use_pvalue ? p : score.q;
        if (test > strong) p_strong = std::min(p_strong, p);
        if (test > weak) p_weak = std::min(p_weak, p);
    }
    if (!std::isfinite(p_strong)) return;

    // MACS3 emits level-2 regions only on chromosomes containing a complete
    // level-1 peak. One high-scoring base alone does not qualify a chromosome.
    std::vector<uint8_t> eligible(contigs.size(), !broad);
    #pragma omp parallel for schedule(dynamic)
    for (size_t b = 0; b < passing.size(); ++b) {
        std::vector<Peak> found;
        std::span<PassingInterval> intervals = passing[b].intervals();
        if (broad) {
            int tid = -1, start = 0, end = 0;
            for (const auto& iv : intervals) {
                if (iv.pscore < p_strong) continue;
                if (iv.tid != tid || iv.start - end > stats.maxgap_used) {
                    tid = iv.tid;
                    start = iv.start;
                }
                end = iv.end;
                if (end - start >= stats.minlen_used) eligible[tid] = 1;
            }
        }
        auto last = std::remove_if(intervals.begin(), intervals.end(), [&](const auto& iv) {
            return !eligible[iv.tid] || iv.pscore < p_weak || iv.treat == 0;
        });
        intervals = intervals.first(last - intervals.begin());
        for (size_t i = 0; i < intervals.size();) {
            size_t j = i + 1;
            while (j < intervals.size() && intervals[j].tid == intervals[i].tid &&
                   intervals[j].start - intervals[j-1].end <= gap) ++j;
            if (intervals[j-1].end - intervals[i].start >= stats.minlen_used) {
                std::span<const PassingInterval> group(intervals.data() + i, j - i);
                found.push_back(broad ? make_broad(group, scores) : make_narrow(group, scores));
                if (cfg.use_pvalue) found.back().score = bed_score(found.back().neg_log10_p);
            }
            i = j;
        }
        #pragma omp critical
        peaks.insert(peaks.end(), found.begin(), found.end());
    }
    std::sort(peaks.begin(), peaks.end(), [&](const Peak& a, const Peak& b) {
        if (a.tid != b.tid) return contigs[a.tid].name < contigs[b.tid].name;
        return a.start < b.start;
    });
}

} // namespace

float macs3_poisson_pscore_host(uint32_t k, double lam) {
    return macs3_pscore_impl(k, lam);
}

void call_peaks_gpu(
    const std::vector<AlignedFragment>& treat_fragments,
    const std::vector<AlignedFragment>* ctrl_fragments,
    const std::vector<ContigInfo>& contigs,
    bool paired,
    const PeakConfig& cfg,
    std::vector<Peak>& out_peaks,
    PeakCallStats& stats, const DeviceLibrary* device_treat, const DeviceLibrary* device_ctrl,
    bool compute_span_median
) {
    auto started = std::chrono::steady_clock::now();
    stats = {};
    out_peaks.clear();
    const bool broad = cfg.mark_class == MarkClass::Broad;
    const bool pe_mode = paired && (!broad || cfg.broad_paired_spans);
    const bool nolambda = cfg.nolambda || (broad && cfg.broad_background == BroadBackground::Genome);
    if (!(cfg.qvalue > 0 && cfg.qvalue <= 1) ||
        (broad && !(cfg.broad_cutoff >= cfg.qvalue && cfg.broad_cutoff <= 1))) {
        throw std::invalid_argument("Peak calling requires 0 < q-value <= broad cutoff <= 1");
    }
    const int64_t nt = device_treat ? device_treat->count : treat_fragments.size();
    const int64_t nc = device_ctrl ? device_ctrl->count : ctrl_fragments ? ctrl_fragments->size() : 0;
    if (ctrl_fragments && !nc)
        throw std::invalid_argument("Empty control library for peak calling");
    if (!nt) return;
    if (contigs.empty() || contigs.size() > (1u << (64 - TID_BITS)))
        throw std::invalid_argument("Invalid contig count for peak calling");
    int64_t total_bp = 0;
    for (const auto& contig : contigs) {
        if (contig.length < 0 || contig.length > INT32_MAX)
            throw std::invalid_argument("Peak caller requires 32-bit nonnegative contig lengths");
        total_bp += contig.length;
    }
    const int64_t gsize = cfg.effective_genome_size > 0 ? cfg.effective_genome_size : total_bp;
    if (gsize <= 0) throw std::invalid_argument("Effective genome size must be positive");

    Library treatment, control;
    if (device_treat) treatment.build_device(*device_treat, contigs.size(), pe_mode, paired && !pe_mode);
    else treatment.build(treat_fragments, contigs.size(), pe_mode, paired && !pe_mode);
    if (device_ctrl) control.build_device(*device_ctrl, contigs.size(), pe_mode, paired && !pe_mode);
    else if (ctrl_fragments) control.build(*ctrl_fragments, contigs.size(), pe_mode, paired && !pe_mode);
    stats.treatment_fragments = nt;
    stats.control_fragments = nc;
    stats.effective_genome_size = gsize;

    // MACS3 keeps paired mean template lengths in single precision. The mean
    // it parsed sizes the control windows, gaps and minimum lengths. The mean
    // of the templates kept after --keep-dup scales the control, divided in
    // single precision unless a duplicate limit recomputed it.
    const double exact_len = double(treatment.total_length) / nt;
    const double read_len = !pe_mode ? exact_len : cfg.template_mean_bp > 0 ? cfg.template_mean_bp : float(exact_len);
    const double kept_len = cfg.duplicates_limited ? float(exact_len) : float(treatment.total_length) / float(nt);
    const int d = pe_mode ? int(read_len) : broad ? cfg.broad_extension_bp : (cfg.extsize > 0 ? cfg.extsize : 200);
    if (d <= 0) throw std::invalid_argument("Peak extension must be positive");
    int tsize = cfg.tsize;
    if (tsize <= 0) {
        if (paired) {
            tsize = int(read_len);
        } else {
            size_t count = std::min<size_t>(10, nt);
            tsize = int(treatment.first_lengths / count);
        }
    }
    stats.d_used = d;
    stats.tsize_used = tsize;
    if (paired && compute_span_median)
        stats.median_span_bp = lower_median_span(treat_fragments, device_treat);
    stats.minlen_used = cfg.minlen > 0 ? cfg.minlen : d;
    stats.maxgap_used = cfg.maxgap > 0 ? cfg.maxgap : tsize;

    TrackConfig tracks{d, cfg.shift, pe_mode};
    const double treatment_bp = pe_mode ? treatment.total_length : double(d) * nt;
    stats.lambda_bg = treatment_bp / gsize;
    if (!ctrl_fragments) {
        if (!nolambda && cfg.llocal > 0) {
            tracks.add_window(cfg.llocal, treatment_bp / (double(cfg.llocal) * nt * (pe_mode ? 2 : 1)));
        }
    } else {
        const int64_t ctrl_tags = nc * (pe_mode ? 2 : 1);
        const double control_bp = pe_mode ? std::floor(double(ctrl_tags) * kept_len) : double(ctrl_tags) * d;
        const double ratio = cfg.ratio == 1.0 ? treatment_bp / control_bp : cfg.ratio;
        bool scale_treatment = cfg.scale_to_large ? nt <= ctrl_tags : nt > ctrl_tags;
        if (scale_treatment) {
            stats.lambda_bg = control_bp / gsize;
            tracks.scales[0] = float(1.0 / ratio);
        }
        if (!nolambda) {
            const double scale = scale_treatment ? 1.0 : ratio;
            tracks.add_window(d, scale);
            if (cfg.slocal > d)
                tracks.add_window(cfg.slocal, scale * (pe_mode ? read_len : d) / cfg.slocal);
            if (cfg.llocal > std::max(cfg.slocal, d))
                tracks.add_window(cfg.llocal, scale * (pe_mode ? read_len : d) / cfg.llocal);
        }
    }
    tracks.baseline = float(stats.lambda_bg);

    // MACS3 intersects active chromosomes and sweeps to the first exhausted
    // track. The effective genome size controls lambda, not the BH denominator.
    int first = -1, last = -1;
    uint64_t tested_bp = 0;
    std::vector<int> limits(contigs.size());
    for (int tid = 0; tid < int(contigs.size()); ++tid) {
        const Range& tr = treatment.ranges[tid];
        const Range& cr = ctrl_fragments ? control.ranges[tid] : tr;
        if (!tr.count || !cr.count) continue;
        if (first < 0) first = tid;
        last = tid;
        int64_t end = std::min(contigs[tid].length, tr.treatment_end(tracks));
        for (int i = 0; i < tracks.n_ctrl; ++i)
            end = std::min(end, cr.control_end(tracks.width[i], pe_mode));
        limits[tid] = int(std::max<int64_t>(0, end));
        tested_bp += limits[tid];
    }
    if (first < 0 && ctrl_fragments)
        throw std::invalid_argument("Treatment and control have no shared contigs with fragments");
    if (!tested_bp) return;

    const float cutoff = -std::log10(broad ? cfg.broad_cutoff : cfg.qvalue);
    DeviceBuffer<int> d_limits(limits.size());
    d_limits.upload(limits.data(), limits.size());
    const uint32_t entries = CACHED_TREAT * (tracks.n_ctrl > 0 ? tracks.n_ctrl * CACHED_CTRL : 1);
    DeviceBuffer<float> score_table(entries);
    fill_score_table<<<(entries + THREADS - 1) / THREADS, THREADS>>>(tracks, entries, score_table.get());
    cuda_check(cudaGetLastError(), "cache peak scores");
    Candidates passing;
    // Budget by the number of events, since each PE control can add 12
    // events. Each chromosome stays intact so pileup resets are implicit.
    constexpr size_t TARGET_EVENTS = 36000000;
    while (first <= last) {
        size_t count = 0;
        int next = first;
        for (; next <= last; ++next) {
            const size_t t = treatment.ranges[next].count;
            const size_t c = ctrl_fragments ? control.ranges[next].count : t;
            const size_t work = event_count(tracks, t, c) + 1;
            if (next > first && count + work > TARGET_EVENTS) break;
            count += work;
        }
        process_batch(treatment, ctrl_fragments ? &control : nullptr, first, next - 1,
                      d_limits.get(), tracks, cutoff, score_table.get(), passing);
        first = next;
    }
    // Level-2 regions link across four times the gap. MACS3 multiplies a
    // paired mean template length before truncating it.
    const int64_t gap = !broad ? stats.maxgap_used
                      : pe_mode && cfg.maxgap <= 0 && cfg.tsize <= 0 ? int64_t(4 * read_len)
                      : 4 * int64_t(stats.maxgap_used);
    merge_peaks(passing, tested_bp, cfg, stats, gap, contigs, out_peaks);
    std::erase_if(out_peaks, [&](const Peak& p) { return p.fold_enrichment < cfg.fe_cutoff; });
    stats.peaks_called = stats.peaks_retained = out_peaks.size();
    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

} // namespace nvichip
