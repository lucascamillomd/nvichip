#include "nvichip/aligner_gpu.cuh"
#include "nvichip/bwt.cuh"
#include "sam_writer.hpp"
#include "nvichip/fragment_store.cuh"

#include "nvichip/cuda_support.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <semaphore>
#include <stdexcept>
#include <thread>

namespace nvichip {

namespace {

constexpr int32_t MAX_SEEDS_PER_STRAND = 16;
constexpr int32_t MAX_SEEDS_TOTAL      = MAX_SEEDS_PER_STRAND * 2; // 32
constexpr int32_t MAX_CANDS_HARD       = 64;
constexpr int32_t BAND_HALF            = 12;
constexpr int32_t BAND_WIDTH           = 2 * BAND_HALF + 1; // 25
constexpr int32_t MAX_RESCUE_PER_PAIR  = 20;
constexpr int16_t SCORE_NEG_INF        = -30000;

// 32 bases as bit planes. Bit i of cost[j] is bit j of the penalty for not
// matching base i. Costs are zero past the end of the read.
constexpr int COST_BITS = 5;
struct alignas(16) BaseBlock {
    uint32_t lo, hi, ambiguous;
    uint32_t cost[COST_BITS];
};
constexpr int MAX_BLOCK_COST = (1 << COST_BITS) - 1;

// Optional synchronized profiling is kept off the normal execution path.
struct StageTimer {
    using Clock = std::chrono::steady_clock;
    bool enabled;
    Clock::time_point previous{};
    double seconds[6]{};
    void start() {
        if (enabled) previous = Clock::now();
    }
    void finish(unsigned slot) {
        if (!enabled) return;
        cuda_check(cudaDeviceSynchronize(), "profile stage");
        auto now = Clock::now();
        seconds[slot] += std::chrono::duration<double>(now - previous).count();
        previous = now;
    }
    ~StageTimer() {
        if (enabled) std::fprintf(stderr,
            "[nvichip profile] upload=%.3f exact=%.3f seeds=%.3f enumerate=%.3f scoring=%.3f rescue/select=%.3f seconds\n",
            seconds[0], seconds[1], seconds[2], seconds[5], seconds[3], seconds[4]);
    }
};

// One set of device arrays per input mate, reused for all batches.
struct DeviceReads {
    static constexpr size_t STAGING_WINDOW = 8 << 20;
    size_t max_reads, capacity;
    DeviceBuffer<uint32_t> offsets;
    DeviceBuffer<uint16_t> lengths;
    DeviceBuffer<uint8_t> seq, pen;
    DeviceBuffer<uint16_t> quality_sums;
    cudaStream_t stream;
    uint8_t* staging = nullptr;
    bool staging_attempted = false;
    cudaEvent_t done[2]{};

    explicit DeviceReads(size_t batch_size, bool qualities = false, cudaStream_t uploads = nullptr)
        : max_reads(batch_size), capacity(batch_size * 160), offsets(batch_size), lengths(batch_size), seq(capacity), pen(capacity),
          quality_sums(qualities ? batch_size : 0), stream(uploads) {}

    void prepare_staging() {
        staging_attempted = true;
        auto rc = cudaMallocHost(&staging, 2 * STAGING_WINDOW);
        if (rc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            staging = nullptr;
        } else {
            cuda_check(rc, "allocate read upload staging");
            for (auto& ev : done) cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "read upload event");
        }
    }

    ~DeviceReads() {
        for (auto ev : done) if (ev) cudaEventDestroy(ev);
        if (staging) cudaFreeHost(staging);
    }

    DeviceReads(const DeviceReads&) = delete;
    DeviceReads& operator=(const DeviceReads&) = delete;

    void upload_bytes(void* dst, const void* src, size_t bytes, const char* label) {
        if (!bytes) return;
        // Small transfers never use the two pinned staging buffers.
        constexpr size_t threshold = 256 << 10;
        if (bytes >= threshold && !staging_attempted) prepare_staging();
        if (!staging || bytes < threshold) {
            cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), label);
            return;
        }
        for (size_t off = 0, i = 0; off < bytes; off += STAGING_WINDOW, i ^= 1) {
            const size_t n = std::min(STAGING_WINDOW, bytes - off);
            uint8_t* buf = staging + i * STAGING_WINDOW;
            cuda_check(cudaEventSynchronize(done[i]), label);
            std::memcpy(buf, static_cast<const uint8_t*>(src) + off, n);
            cuda_check(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + off, buf, n, cudaMemcpyHostToDevice, stream), label);
            cuda_check(cudaEventRecord(done[i], stream), label);
        }
    }

    void upload(const ReadBatch& batch) {
        if (batch.seq.size() > capacity) {
            capacity = batch.seq.size() + batch.seq.size() / 4;
            seq.allocate(capacity);
            pen.allocate(capacity);
        }
        upload_bytes(offsets, batch.offsets.data(), batch.count * sizeof(uint32_t), "H2D offsets");
        upload_bytes(lengths, batch.lengths.data(), batch.count * sizeof(uint16_t), "H2D lengths");
        if (!batch.seq.empty()) {
            upload_bytes(seq, batch.seq.data(), batch.seq.size(), "H2D seq");
            upload_bytes(pen, batch.pen.data(), batch.pen.size(), "H2D pen");
        }
        if (quality_sums) upload_bytes(quality_sums, batch.quality_sums.data(), batch.count * sizeof(uint16_t), "H2D qualities");
    }
};

// Wait for the default stream without blocking inside the CUDA runtime, which
// would stall calls from the upload thread until the kernels finish.
class StreamWaiter {
    uint32_t* value = nullptr;
    cudaEvent_t event = nullptr;

public:
    StreamWaiter() {
        cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "stream event");
        const auto rc = cudaMallocHost(&value, sizeof(*value));
        if (rc != cudaSuccess) {
            cudaEventDestroy(event);
            cuda_check(rc, "allocate count buffer");
        }
    }
    StreamWaiter(const StreamWaiter&) = delete;
    StreamWaiter& operator=(const StreamWaiter&) = delete;
    ~StreamWaiter() {
        cudaEventDestroy(event);
        cudaFreeHost(value);
    }

    void wait() {
        cuda_check(cudaEventRecord(event), "record stream event");
        cudaError_t status;
        while ((status = cudaEventQuery(event)) == cudaErrorNotReady) std::this_thread::sleep_for(std::chrono::microseconds(20));
        cuda_check(status, "wait for GPU");
    }

    uint32_t read(const uint32_t* count) {
        cuda_check(cudaMemcpyAsync(value, count, sizeof(*value), cudaMemcpyDeviceToHost), "read count");
        wait();
        return *value;
    }
};

// Upload the next batch while the GPU aligns the current one. This holds two
// batches on the device. Host batches go stale once uploaded, so callers that
// read them (SAM output and host fragment lists) use one slot synchronously.
// So do pipes, which would block the worker, and GPUs short of memory.
class BatchUploader {
public:
    struct Slot {
        DeviceReads first, second;
        const FastqPipeline::Batch* host = nullptr;
        uint32_t count = 0;
        std::exception_ptr error;
        Slot(uint32_t n, bool paired, bool qualities, cudaStream_t stream)
            : first(n, qualities, stream), second(paired ? n : 0, qualities, stream) {}
    };

    BatchUploader(FastqPipeline& source, bool host_batches, double& io_time, StageTimer& timer)
        : input(source), io_seconds(io_time), profile(timer) {
        size_t available = 0, total = 0;
        cuda_check(cudaMemGetInfo(&available, &total), "query GPU memory");
        const bool background = !host_batches && input.prefetches() && available >= (4ull << 30);
        if (background) cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "upload stream");
        try {
            for (int i = 0; i < (background ? 2 : 1); ++i)
                slots.push_back(std::make_unique<Slot>(input.capacity(), input.paired(), !host_batches, stream));
            if (background) worker = std::jthread([this](std::stop_token stop) { run(stop); });
        } catch (...) {
            slots.clear();
            if (stream) cudaStreamDestroy(stream);
            throw;
        }
    }
    BatchUploader(const BatchUploader&) = delete;
    BatchUploader& operator=(const BatchUploader&) = delete;
    ~BatchUploader() {
        if (worker.joinable()) {
            worker.request_stop();
            free_slots.release();
            worker.join();
        }
        slots.clear();
        if (stream) cudaStreamDestroy(stream);
    }

    Slot* next() {
        if (finished) return nullptr;
        if (worker.joinable()) {
            // Uploads use their own stream. Finish reading a slot before reusing it.
            stream_done.wait();
            if (current >= 0) free_slots.release();
            ready.acquire();
        }
        current = (current + 1) % slots.size();
        auto& slot = *slots[current];
        if (!worker.joinable()) fill(slot);
        finished = slot.error || !slot.count;
        if (slot.error) std::rethrow_exception(slot.error);
        return finished ? nullptr : &slot;
    }

private:
    FastqPipeline& input;
    double& io_seconds;
    StageTimer& profile;
    cudaStream_t stream = nullptr;
    std::vector<std::unique_ptr<Slot>> slots;
    std::counting_semaphore<3> free_slots{2}; // one extra permit for shutdown
    std::counting_semaphore<2> ready{0};
    int current = -1;
    bool finished = false;
    StreamWaiter stream_done;
    std::jthread worker;

    void fill(Slot& slot) {
        slot.host = input.next(io_seconds);
        slot.count = slot.host ? slot.host->first.count : 0;
        if (!slot.count) return;
        if (!stream) profile.start(); // exclude the wait for input
        slot.first.upload(slot.host->first);
        if (input.paired()) slot.second.upload(slot.host->second);
        if (stream) cuda_check(cudaStreamSynchronize(stream), "finish read upload");
    }

    void run(std::stop_token stop) {
        for (size_t i = 0; ; i ^= 1) {
            free_slots.acquire();
            if (stop.stop_requested()) return;
            auto& slot = *slots[i];
            try { fill(slot); }
            catch (...) { slot.error = std::current_exception(); }
            const bool done = slot.error || !slot.count;
            ready.release();
            if (done) return;
        }
    }
};

// Packed copies of one mate's active reads. Read r starts at offsets[r] / 32 + r.
class PackedReads {
    DeviceBuffer<BaseBlock> blocks;
    size_t capacity = 0;

public:
    BaseBlock* fit(const DeviceReads& reads) {
        const size_t needed = reads.capacity / 32 + reads.max_reads;
        if (needed > capacity) {
            blocks.allocate(needed);
            capacity = needed;
        }
        return blocks;
    }
    BaseBlock* get() const { return blocks; }
};

// Include GPU buffer teardown in elapsed time, as well as allocation.
struct AlignmentTimer {
    double& elapsed;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~AlignmentTimer() {
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

// Per-read GPU alignment configuration (POD)
struct DeviceAlignParams {
    int32_t mode;               // 0 = EndToEnd, 1 = Local
    int32_t match_bonus;        // 0 or 2
    int32_t np_penalty;         // 1
    int32_t rdg_open;           // 5
    int32_t rdg_ext;            // 3
    int32_t rfg_open;           // 5
    int32_t rfg_ext;            // 3
    int32_t gbar;               // 4
    int32_t seed_len;           // 20 or 22
    float   seed_ival_const;
    float   seed_ival_coeff;
    int32_t max_cands;
    int32_t max_rescue_anchors;
    int32_t min_pe_span;
    int32_t max_pe_span;
    int32_t dovetail;
    int32_t no_overlap, no_contain;
    bool one_mismatch_seed, no_fw, no_rc;
    bool paired, dense_pairs, default_penalties;
    bool word_parallel;         // penalties fit BaseBlock and scoring is end to end
    char n_function;
    float n_intercept, n_slope;
    char score_function;
    double score_intercept, score_slope;
    uint32_t first_read;        // library offset for batch-independent sampling
};

__device__ __forceinline__ int seed_interval(int length, const DeviceAlignParams& params) {
    return max(1, int(floorf(params.seed_ival_const + params.seed_ival_coeff * sqrtf(float(length)))));
}

struct alignas(16) SeedHit {
    uint32_t lo;
    uint32_t hi;
    uint32_t singleton; // resolved joined offset when hi - lo == 1
    uint16_t seed_off;
    uint8_t  rc;
    uint8_t  seed_len;          // 0 for an empty slot
};

struct alignas(16) ScoredCand {
    int32_t tid;
    int32_t start;
    int16_t span;
    int16_t score;
    uint8_t rc;
    uint8_t valid;
    uint16_t sampled; // one of more seed hits or exact matches than the search budget kept
};

// Stage-1 exact result per read
struct ExactResult {
    int32_t tid;
    int32_t start;
    uint8_t rc;
    uint8_t status; // 0 = no exact, 1/2 = unique (by suffix/full read), 3 = multi, 4 = N-filtered
    uint8_t direct_mask; // bit per strand: range contains a joined position instead of an SA row
    bool seed_order;
    uint32_t range[2];
    uint32_t count[2];
};

struct RescueTask {
    uint32_t pair_idx;
    int32_t  tid;
    int32_t  anchor_start;
    int32_t  anchor_end;
    int16_t  anchor_score;
    uint8_t  anchor_mate; // 0 = R1 is anchor (rescue R2), 1 = R2 is anchor (rescue R1)
    uint8_t  anchor_rc;   // strand of anchor; rescued mate has opposite strand (1 - anchor_rc)
};

struct RescueProbe {
    int32_t start, alternative, score;
    int32_t other, other_score; // best ungapped placement at any other offset
};

struct RescueResult {
    int32_t start;
    int16_t span;
    int16_t score;
    uint8_t valid;
    uint8_t other_valid; // a second ungapped placement of the mate competes with this pair
    int16_t other_score;
    int32_t other_start;
};

// ============================================================================
// Device FM-Index & Reference Primitives
// ============================================================================

__device__ __forceinline__ uint8_t read_base_oriented(
    const uint8_t* __restrict__ seq,
    int32_t len,
    int32_t pos,
    int32_t rc
) {
    if (!rc) return seq[pos];
    uint8_t b = seq[len - 1 - pos];
    return (b < 4u) ? static_cast<uint8_t>(3u - b) : 4u;
}

__device__ __forceinline__ uint8_t read_pen_oriented(
    const uint8_t* __restrict__ pen,
    int32_t len,
    int32_t pos,
    int32_t rc
) {
    return rc ? pen[len - 1 - pos] : pen[pos];
}

__device__ __forceinline__ uint32_t bt2_resolve_sa(const Bt2IndexDeviceView& idx, uint32_t row) {
    uint32_t steps = 0;
    while ((row & idx.off_mask) != 0u) {
        if (row == idx.z_off) {
            return steps;
        }
        uint32_t c = bwt_symbol(idx.ebwt, row);
        row = bwt_rank(idx.ebwt, idx.z_off, row, c);
        ++steps;
    }
    uint64_t sa = static_cast<uint64_t>(idx.offs[row >> idx.off_rate]) + steps;
    if (sa >= idx.bwt_len) sa -= idx.bwt_len;
    return static_cast<uint32_t>(sa);
}

// Binary search RefSegment table for joined offset joff
__device__ __forceinline__ int32_t bt2_find_segment(const Bt2IndexDeviceView& idx, uint32_t joff) {
    int32_t lo = 0;
    int32_t hi = static_cast<int32_t>(idx.n_segments) - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        uint32_t s = idx.segments[mid].joined_off;
        if (joff < s) {
            hi = mid - 1;
        } else if (joff >= s + idx.segments[mid].length) {
            lo = mid + 1;
        } else {
            return mid;
        }
    }
    return -1;
}

// Backward search for substring seq[off .. off + slen) (oriented by rc).
// Optionally records the range size at suffix depth `check_depth` into *depth_cnt.
__device__ __forceinline__ void bt2_backward_search(
    const Bt2IndexDeviceView& idx,
    const uint8_t* __restrict__ seq,
    int32_t read_len,
    int32_t rc,
    int32_t off,
    int32_t slen,
    uint32_t& lo,
    uint32_t& hi,
    int32_t check_depth = 0,
    uint32_t* depth_cnt = nullptr,
    uint32_t* singleton_joff = nullptr
) {
    const int32_t kc = static_cast<int32_t>(idx.kmer_chars);
    int32_t pos = off + slen;
    int32_t matched = 0;

    if (depth_cnt) *depth_cnt = 0u;

    if (slen >= kc && (check_depth == 0 || check_depth >= kc)) {
        uint32_t kmer = 0u;
        bool ok = true;
        int32_t start_k = pos - kc;
        for (int32_t j = 0; j < kc; ++j) {
            uint8_t c = read_base_oriented(seq, read_len, start_k + j, rc);
            if (c >= 4u) { ok = false; break; }
            kmer = (kmer << 2) | static_cast<uint32_t>(c);
        }
        if (!ok) { lo = hi = 0u; return; }
        const KmerRange range = idx.kmers[kmer];
        lo = range.lo;
        hi = range.hi;
        pos -= kc;
        matched = kc;
        if (check_depth == matched && depth_cnt) *depth_cnt = hi - lo;
        if (lo >= hi) { lo = hi = 0u; return; }
    } else {
        lo = 0u;
        hi = idx.bwt_len;
    }

    while (pos > off && lo < hi) {
        // Exact-read search only. Once the suffix has one occurrence,
        // verify the remaining prefix directly in the packed reference
        // instead of walking the FM index for every remaining base. The
        // caller uses this coordinate in place of the suffix's SA row.
        if (singleton_joff && hi - lo == 1u && matched >= check_depth && pos - off > 6) {
            uint32_t suffix = bt2_resolve_sa(idx, lo);
            const uint32_t prefix_len = static_cast<uint32_t>(pos - off);
            if (suffix < prefix_len) { lo = hi = 0u; return; }
            uint32_t start = suffix - prefix_len;
            for (uint32_t j = 0; j < prefix_len; ++j) {
                uint32_t jp = start + j;
                uint8_t gb = (idx.ref4[jp >> 2] >> ((jp & 3u) << 1)) & 3u;
                if (gb != read_base_oriented(seq, read_len, off + j, rc)) {
                    lo = hi = 0u;
                    return;
                }
            }
            *singleton_joff = start;
            return;
        }
        --pos;
        uint8_t c = read_base_oriented(seq, read_len, pos, rc);
        if (c >= 4u) { lo = hi = 0u; return; }
        if (hi - lo == 1u) {
            // A singleton interval needs only one rank query.
            if (lo == idx.z_off || bwt_symbol(idx.ebwt, lo) != c) {
                lo = hi = 0u;
                return;
            }
            lo = bwt_rank(idx.ebwt, idx.z_off, lo, c);
            hi = lo + 1u;
        } else {
            lo = bwt_rank(idx.ebwt, idx.z_off, lo, c);
            hi = bwt_rank(idx.ebwt, idx.z_off, hi, c);
        }
        ++matched;
        if (check_depth > 0 && matched == check_depth && depth_cnt) {
            *depth_cnt = (hi > lo) ? (hi - lo) : 0u;
        }
    }
    if (lo >= hi) lo = hi = 0u;
}

__device__ __forceinline__ int32_t bt2_min_score(int32_t read_len, const DeviceAlignParams& p) {
    const int mode = p.mode;
    if (p.score_function) {
        // Bowtie2 evaluates an explicit function in double precision, without
        // a fused multiply, and truncates. L,-0.6,-0.6 gives -14 at 24 bases.
        double x = read_len;
        if (p.score_function == 'C') x = 0;
        else if (p.score_function == 'S') x = sqrt(x);
        else if (p.score_function == 'G') x = log(fmax(1.0, x));
        return int(__dadd_rn(p.score_intercept, __dmul_rn(p.score_slope, x)));
    }
    if (mode == 0) {
        // End-to-end default: L,-0.6,-0.6
        return -(3 * (read_len + 1) / 5); // Bowtie2 truncates toward zero.
    } else {
        // Local default: G,20,8
        float l = (read_len > 1) ? static_cast<float>(read_len) : 1.0f;
        return static_cast<int32_t>(floorf(20.0f + 8.0f * logf(l)));
    }
}

// Bowtie2-style MAPQ. Secondary-hit bins and local-mode values are approximations.
__device__ __forceinline__ uint8_t bt2_compute_mapq(
    int32_t best,
    bool has_second,
    int32_t second,
    int32_t min_score,
    int32_t max_score
) {
    int32_t diff = max_score - min_score;
    if (diff <= 0) diff = 1;

    if (!has_second || second < min_score) {
        // Integer cut points avoid fast-math rounding near thresholds (e.g. -6/30).
        int32_t penalty10 = 10 * (max_score - best);
        if (penalty10 <  2 * diff) return 42u;
        if (penalty10 <= 3 * diff) return 40u;
        if (penalty10 <  4 * diff) return 24u;
        if (penalty10 <= 5 * diff) return 23u;
        if (penalty10 <  6 * diff) return 8u;
        if (penalty10 <  7 * diff) return 3u;
        return 0u;
    }

    // Calibrated against the pinned Bowtie2 score pairs. A large gap
    // alone is insufficient for a high MAPQ if the primary is imperfect.
    const int gap = best - second;
    const int penalty = max_score - best;
    if (gap <= 0) return 5 * penalty <= diff ? 1u : 0u;
    if (max_score == 0) {
        if (10 * gap >= 9 * diff) return penalty == 0 ? 39 : 33;
        if (10 * gap > 8 * diff) return penalty == 0 ? 38 : 27;
        if (10 * gap >= 7 * diff) return penalty == 0 ? 37 : 26;
        if (10 * gap > 6 * diff) return penalty == 0 ? 36 : 22;
        if (10 * gap >= 5 * diff) return penalty == 0 ? 35 : (20 * penalty <= 3 * diff ? 25 : 16);
        if (10 * gap > 4 * diff) return penalty == 0 ? 34 : (20 * penalty <= 3 * diff ? 21 : 14);
        if (10 * gap > 3 * diff) return penalty == 0 ? 32 : (10 * penalty <= diff ? 18 : 15);
        if (10 * gap > 2 * diff) return penalty == 0 ? 31 : (10 * penalty <= diff ? 17 : 11);
        if (10 * gap > diff) return penalty == 0 ? 30 : (10 * penalty <= diff ? 12 : 7);
        return 6;
    }
    // Local mode has a length-dependent match bonus.
    if (!penalty) return min(39, 30 + 95 * gap / (10 * diff));
    return 10 * penalty <= 3 * diff ? min(38, 5 + 33 * gap / diff) : min(23, 2 + 21 * gap / diff);
}

// Use direct reference access when the window lies in a single segment.
struct RefAccessor {
    const uint8_t* ref4;
    uint32_t jbase;
    int32_t win_start;
    bool single_seg;
    Bt2IndexDeviceView idx;
    int32_t tid;

    __device__ __forceinline__ void init(const Bt2IndexDeviceView& index, int32_t t, int32_t ws, int32_t wlen) {
        idx = index;
        tid = t;
        ref4 = index.ref4;
        win_start = ws;
        single_seg = false;
        jbase = 0u;

        uint32_t sbeg = index.contig_seg_beg[t];
        uint32_t send = index.contig_seg_end[t];
        if (sbeg >= send) return;

        uint32_t lo = sbeg, hi = send;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            const RefSegment& seg = index.segments[mid];
            if (static_cast<int64_t>(seg.contig_off) + seg.length <= static_cast<int64_t>(ws)) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < send) {
            const RefSegment& seg = index.segments[lo];
            if (ws >= static_cast<int32_t>(seg.contig_off) &&
                ws + wlen <= static_cast<int32_t>(seg.contig_off + seg.length)) {
                single_seg = true;
                jbase = seg.joined_off + static_cast<uint32_t>(ws - static_cast<int32_t>(seg.contig_off));
            }
        }
    }

    __device__ __forceinline__ uint8_t get(int32_t rel_pos) const {
        if (single_seg) {
            uint32_t jp = jbase + static_cast<uint32_t>(rel_pos);
            return (ref4[jp >> 2] >> ((jp & 3u) << 1)) & 3u;
        }
        int32_t cpos = win_start + rel_pos;
        uint32_t sbeg = idx.contig_seg_beg[tid];
        uint32_t send = idx.contig_seg_end[tid];
        uint32_t lo = sbeg, hi = send;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            const RefSegment& seg = idx.segments[mid];
            if (static_cast<int64_t>(seg.contig_off) + seg.length <= static_cast<int64_t>(cpos)) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < send) {
            const RefSegment& seg = idx.segments[lo];
            if (cpos >= static_cast<int32_t>(seg.contig_off) &&
                cpos < static_cast<int32_t>(seg.contig_off + seg.length)) {
                uint32_t jp = seg.joined_off + static_cast<uint32_t>(cpos - static_cast<int32_t>(seg.contig_off));
                return (ref4[jp >> 2] >> ((jp & 3u) << 1)) & 3u;
            }
        }
        return 4u;
    }

    // A long reference gap cannot stand in for a high-quality alignment simply
    // because each unknown reference base carries only a one-point penalty.
    __device__ __forceinline__ bool valid_span(int32_t start, int32_t span, int32_t len) const {
        if (single_seg) return true;
        int32_t budget = len * 3 / 20;
        for (int32_t i = 0; i < span; ++i) {
            if (get(start - win_start + i) >= 4u && --budget < 0) return false;
        }
        return true;
    }
};

// ============================================================================
// Word-parallel comparison of 32 bases at a time
// ============================================================================
__global__ void pack_reads_kernel(
    const uint32_t* __restrict__ active_ids, uint32_t n_active,
    const uint32_t* __restrict__ offsets, const uint16_t* __restrict__ lengths,
    const uint8_t* __restrict__ seq, const uint8_t* __restrict__ pen,
    uint32_t ambiguous_cost, BaseBlock* __restrict__ blocks
) {
    const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_active) return;
    const uint32_t r = active_ids[a], off = offsets[r];
    const int len = lengths[r];
    auto* out = blocks + off / 32 + r;
    for (int start = 0; start < len; start += 32) {
        BaseBlock b{};
        for (int i = 0; i < min(32, len - start); ++i) {
            const uint32_t base = seq[off + start + i];
            const uint32_t cost = base >= 4u ? ambiguous_cost : pen[off + start + i];
            b.lo |= (base & 1u) << i;
            b.hi |= ((base >> 1) & 1u) << i;
            b.ambiguous |= (base >> 2) << i;
            for (int j = 0; j < COST_BITS; ++j) b.cost[j] |= ((cost >> j) & 1u) << i;
        }
        *out++ = b;
    }
}

struct PackedRead {
    const BaseBlock* blocks;
    int len, rc;

    __device__ __forceinline__ int size() const { return (len + 31) >> 5; }

    // Bases [32 * i, 32 * i + 32) of the read in its aligned orientation.
    __device__ __forceinline__ BaseBlock get(int i) const {
        if (!rc) return blocks[i];
        const int start = len - 32 * (i + 1);
        const int word = max(start, 0) >> 5, shift = start & 31;
        const BaseBlock a = blocks[word];
        BaseBlock b{};
        if (start > 0 && shift) b = blocks[word + 1];
        auto take = [&](uint32_t x, uint32_t y) {
            return __brev(start < 0 ? x << -start : __funnelshift_r(x, y, shift));
        };
        BaseBlock out;
        out.lo = ~take(a.lo, b.lo);
        out.hi = ~take(a.hi, b.hi);
        out.ambiguous = take(a.ambiguous, b.ambiguous);
        for (int j = 0; j < COST_BITS; ++j) out.cost[j] = take(a.cost[j], b.cost[j]);
        return out;
    }
};

// Bit planes of 32 reference bases from a joined offset.
__device__ __forceinline__ uint2 reference_block(const uint8_t* ref4, uint32_t joff) {
    const auto* words = reinterpret_cast<const uint32_t*>(ref4) + (joff >> 4);
    const uint32_t shift = (joff & 15u) * 2u;
    const uint32_t a = words[0], b = words[1], c = words[2];
    const uint32_t x = __funnelshift_r(a, b, shift), y = __funnelshift_r(b, c, shift);
    return make_uint2(even_bits(x) | (even_bits(y) << 16), even_bits(x >> 1) | (even_bits(y >> 1) << 16));
}

__device__ __forceinline__ uint32_t mismatches(const BaseBlock& read, uint32_t lo, uint32_t hi) {
    return (lo ^ read.lo) | (hi ^ read.hi) | read.ambiguous;
}

__device__ __forceinline__ int mismatch_cost(const BaseBlock& read, uint32_t mismatch) {
    int sum = 0;
    #pragma unroll
    for (int j = 0; j < COST_BITS; ++j) sum += __popc(mismatch & read.cost[j]) << j;
    return sum;
}

// Banded affine-gap alignment of one placement in one unambiguous reference
// segment, advanced a row at a time so lanes of a warp can work on alignments
// of different lengths. The low five bits of a score carry the start column.
// The next bit breaks ties, preferring a diagonal step to an insertion, either
// to a deletion, and opening a gap to extending one.
struct BandAligner {
    static_assert(BAND_WIDTH <= 32);
    static constexpr int scale = 64, prefer = 32, neg = -(1 << 26);
    PackedRead read;
    const uint8_t* ref4;
    uint32_t jbase;
    int row, threshold;
    int h[BAND_WIDTH], ins[BAND_WIDTH];
    BaseBlock bases;
    uint2 ref, next_ref;

    __device__ __forceinline__ void start(const PackedRead& r, const uint8_t* reference, uint32_t joff, int min_score) {
        read = r;
        ref4 = reference;
        jbase = joff;
        row = 0;
        threshold = max(min_score, int(SCORE_NEG_INF)) * scale; // no 512-base read costs more
        next_ref = reference_block(ref4, jbase);
        #pragma unroll
        for (int k = 0; k < BAND_WIDTH; ++k) {
            h[k] = prefer | k;
            ins[k] = neg;
        }
    }

    // Returns false once every path scores below the threshold.
    __device__ __forceinline__ bool step(const DeviceAlignParams& p) {
        const int bit = row & 31;
        if (!bit) {
            bases = read.get(row >> 5);
            ref = next_ref;
            next_ref = reference_block(ref4, jbase + row + 32);
        }
        const uint32_t lo = __funnelshift_r(ref.x, next_ref.x, bit), hi = __funnelshift_r(ref.y, next_ref.y, bit);
        auto spread = [&](uint32_t plane) { return uint32_t(-int((plane >> bit) & 1u)); };
        const uint32_t mism = (lo ^ spread(bases.lo)) | (hi ^ spread(bases.hi)) | spread(bases.ambiguous);
        int cost = 0;
        #pragma unroll
        for (int j = 0; j < COST_BITS; ++j) cost |= ((bases.cost[j] >> bit) & 1u) << j;
        cost *= scale;
        // A prohibitive cost disables gaps near the ends of the read.
        const int bar_ins = row >= p.gbar && row < read.len - p.gbar ? 0 : -neg;
        const int bar_del = row + 1 >= p.gbar && row + 1 <= read.len - p.gbar ? 0 : -neg;
        const int ins_open = scale * (p.rfg_open + p.rfg_ext) + bar_ins, ins_ext = scale * p.rfg_ext + bar_ins;
        const int del_open = scale * (p.rdg_open + p.rdg_ext) + bar_del, del_ext = scale * p.rdg_ext + bar_del;
        int del = neg, row_max = 2 * neg;
        #pragma unroll
        for (int k = 0; k < BAND_WIDTH; ++k) {
            int best = h[k] - ((mism >> k) & 1u ? cost : 0);
            if (k + 1 < BAND_WIDTH) {
                ins[k] = max(max(h[k + 1] - ins_open, ins[k + 1] - ins_ext) & ~prefer, neg);
                best = max(best, ins[k]) | prefer;
            }
            const int open = best - del_open;
            best = max(best, del) | prefer;
            h[k] = best;
            row_max = max(row_max, best);
            del = max(max(open, del - del_ext) & ~prefer, neg);
        }
        ++row;
        return row_max >= threshold;
    }

    __device__ __forceinline__ int finish(int& first, int& last) const {
        int top = h[0] | 31;
        last = 0;
        first = h[0] & 31;
        #pragma unroll
        for (int k = 1; k < BAND_WIDTH; ++k) {
            if (h[k] > top) {
                top = h[k] | 31;
                last = k;
                first = h[k] & 31;
            }
        }
        return top >> 6;
    }
};

// Mask of the first n bits, for any n.
__device__ __forceinline__ uint32_t low_bits(int n) {
    return n <= 0 ? 0u : n >= 32 ? ~0u : (1u << n) - 1u;
}

// Mismatch cost of an ungapped alignment, stopping once it reaches a limit.
__device__ __forceinline__ int ungapped_cost(const PackedRead& read, const uint8_t* ref4, uint32_t joff, int limit) {
    int cost = 0;
    for (int i = 0; i < read.size() && cost < limit; ++i) {
        const uint2 ref = reference_block(ref4, joff + 32 * i);
        const BaseBlock bases = read.get(i);
        cost += mismatch_cost(bases, mismatches(bases, ref.x, ref.y));
    }
    return cost;
}

// Joined offset of a placement's band if it lies in one reference segment.
__device__ __forceinline__ bool full_band(const Bt2IndexDeviceView& idx, int tid, int pos, int len, uint32_t& jbase) {
    const int window = pos - BAND_HALF, width = len + 2 * BAND_HALF;
    if (window < 0 || window + width > int(idx.contig_lengths[tid])) return false;
    RefAccessor ref;
    ref.init(idx, tid, window, width);
    jbase = ref.jbase;
    return ref.single_seg;
}

__device__ __forceinline__ int cheapest_gap(const DeviceAlignParams& p) {
    return min(p.rdg_open + p.rdg_ext, p.rfg_open + p.rfg_ext);
}

// score_candidate for a complete band of packed bases.
__device__ __forceinline__ int score_packed(const Bt2IndexDeviceView& idx, const DeviceAlignParams& p,
                                            const PackedRead& read, int pos, uint32_t jbase, int& start, int& span) {
    const int cost = ungapped_cost(read, idx.ref4, jbase + BAND_HALF, cheapest_gap(p));
    start = pos;
    span = read.len;
    if (cost < cheapest_gap(p)) return -cost;
    BandAligner dp;
    dp.start(read, idx.ref4, jbase, bt2_min_score(read.len, p));
    while (dp.row < read.len) if (!dp.step(p)) return SCORE_NEG_INF;
    int first = 0, last = 0;
    const int score = dp.finish(first, last);
    start += first - BAND_HALF;
    span += last - first;
    return score;
}

// Ungapped fast path followed by banded affine-gap dynamic programming.
__device__ __forceinline__ int32_t score_candidate(
    const Bt2IndexDeviceView& idx,
    const DeviceAlignParams& p,
    const uint8_t* __restrict__ seq,
    const uint8_t* __restrict__ pen,
    int32_t read_len,
    int32_t rc,
    int32_t tid,
    int32_t cand_pos,
    int32_t& out_start,
    int32_t& out_span
) {
    const int32_t contig_len = static_cast<int32_t>(idx.contig_lengths[tid]);
    const int32_t min_sc = bt2_min_score(read_len, p);

    // A gap cannot improve on an ungapped score above the cheapest gap cost.
    if (p.mode == 0 && cand_pos >= 0 && cand_pos + read_len <= contig_len) {
        RefAccessor racc;
        racc.init(idx, tid, cand_pos, read_len);
        int32_t u_score = 0;
        const int32_t one_gap_cost = min(p.rdg_open + p.rdg_ext, p.rfg_open + p.rfg_ext);
        for (int32_t i = 0; i < read_len; ++i) {
            uint8_t rb = read_base_oriented(seq, read_len, i, rc);
            uint8_t gb = racc.get(i);
            if (rb >= 4u || gb >= 4u) {
                u_score -= p.np_penalty;
            } else if (rb != gb) {
                u_score -= static_cast<int32_t>(read_pen_oriented(pen, read_len, i, rc));
            }
            if (u_score <= -one_gap_cost) break;
        }
        if (u_score > -one_gap_cost && racc.valid_span(cand_pos, read_len, read_len)) {
            out_start = cand_pos;
            out_span = read_len;
            return u_score;
        }
    }

    // Diagonal k visits reference base win_start + i + k. Keep the band
    // centered at the seed even at a contig edge. Clipping the band itself
    // would disallow insertions that shift an endpoint to a lower diagonal.
    const int32_t win_start = cand_pos - BAND_HALF;
    const int32_t win_end = min(contig_len, cand_pos + read_len + BAND_HALF);
    const int32_t win_len = win_end - win_start;
    const int32_t first_col = max(0, -win_start);
    if (win_len <= first_col || (p.mode == 0 && (win_len < read_len || first_col >= BAND_WIDTH))) {
        return SCORE_NEG_INF;
    }

    RefAccessor racc;
    racc.init(idx, tid, win_start, win_len);
    // Slide the reference bases under the band to look up just one per row.
    constexpr uint8_t OUTSIDE = 255;
    auto reference = [&](int32_t column) -> uint8_t {
        return column < first_col || column >= win_len ? OUTSIDE : racc.get(column);
    };
    uint8_t band[BAND_WIDTH];
    for (int32_t k = 1; k < BAND_WIDTH; ++k) band[k] = reference(k - 1);

    int16_t H[BAND_WIDTH];
    int16_t F[BAND_WIDTH];
    uint16_t scol[BAND_WIDTH];
    uint16_t f_start[BAND_WIDTH];
    for (int32_t k = 0; k < BAND_WIDTH; ++k) {
        H[k] = (k >= first_col || p.mode == 1) ? 0 : SCORE_NEG_INF;
        F[k] = SCORE_NEG_INF;
        scol[k] = static_cast<uint16_t>(k);
        f_start[k] = 0;
    }

    const int16_t rdg_oe = static_cast<int16_t>(p.rdg_open + p.rdg_ext);
    const int16_t rdg_e  = static_cast<int16_t>(p.rdg_ext);
    const int16_t rfg_oe = static_cast<int16_t>(p.rfg_open + p.rfg_ext);
    const int16_t rfg_e  = static_cast<int16_t>(p.rfg_ext);
    const int16_t match_b = static_cast<int16_t>(p.match_bonus);
    const int16_t np_p    = static_cast<int16_t>(p.np_penalty);
    const bool is_local   = (p.mode == 1);

    int32_t local_best = SCORE_NEG_INF;
    int32_t local_best_s = 0;
    int32_t local_best_e = 0;

    for (int32_t i = 0; i < read_len; ++i) {
        const uint8_t rb = read_base_oriented(seq, read_len, i, rc);
        const int16_t mp = static_cast<int16_t>(read_pen_oriented(pen, read_len, i, rc));
        const bool insertion_ok = (i >= p.gbar && i < read_len - p.gbar);
        const bool deletion_ok = (i + 1 >= p.gbar && i + 1 <= read_len - p.gbar);

        int16_t E = SCORE_NEG_INF;
        uint16_t E_scol = 0;
        int16_t row_max = SCORE_NEG_INF;
        #pragma unroll
        for (int32_t k = 0; k + 1 < BAND_WIDTH; ++k) band[k] = band[k + 1];
        band[BAND_WIDTH - 1] = reference(i + BAND_WIDTH - 1);

        #pragma unroll
        for (int32_t k = 0; k < BAND_WIDTH; ++k) {
            const int32_t rj = i + k;
            int16_t sub;
            const uint8_t gb = band[k];
            if (gb == OUTSIDE) {
                sub = SCORE_NEG_INF;
            } else {
                if (rb >= 4u || gb >= 4u) sub = -np_p;
                else sub = (rb == gb) ? match_b : -mp;
            }

            int16_t h_diag = (H[k] > SCORE_NEG_INF / 2 && sub != SCORE_NEG_INF)
                ? static_cast<int16_t>(H[k] + sub) : SCORE_NEG_INF;
            uint16_t s_best = scol[k];

            int16_t f_val = SCORE_NEG_INF;
            uint16_t f_scol = 0;
            // F consumes the read (reference gap), E the reference (read gap).
            // An extended F must keep its original start, even when H won the
            // intervening cell along a different path.
            if (insertion_ok && k + 1 < BAND_WIDTH) {
                int16_t f_open = static_cast<int16_t>(H[k + 1] - rfg_oe);
                int16_t f_ext  = static_cast<int16_t>(F[k + 1] - rfg_e);
                f_val = max(f_open, f_ext);
                f_scol = (f_open >= f_ext) ? scol[k + 1] : f_start[k + 1];
            }
            F[k] = f_val;
            f_start[k] = f_scol;

            int16_t e_val = (deletion_ok && k > 0) ? E : SCORE_NEG_INF;

            int16_t h_new = h_diag;
            if (f_val > h_new) { h_new = f_val; s_best = f_scol; }
            if (e_val > h_new) { h_new = e_val; s_best = E_scol; }
            if (is_local && h_new < 0) {
                h_new = 0;
                s_best = static_cast<uint16_t>(rj + 1);
            }

            H[k] = h_new;
            scol[k] = s_best;
            if (h_new > row_max) row_max = h_new;

            if (deletion_ok) {
                int16_t e_open = static_cast<int16_t>(h_new - rdg_oe);
                int16_t e_ext  = static_cast<int16_t>(E - rdg_e);
                if (e_open >= e_ext) {
                    E = e_open;
                    E_scol = s_best;
                } else {
                    E = e_ext;
                }
            } else {
                E = SCORE_NEG_INF;
            }

            if (is_local && h_new > local_best && rj < win_len) {
                local_best = h_new;
                local_best_s = static_cast<int32_t>(s_best);
                local_best_e = rj + 1;
            }
        }
        // End-to-end scores cannot increase. Stop if every path falls below min_sc.
        if (!is_local && row_max < min_sc) {
            return SCORE_NEG_INF;
        }
    }

    if (is_local) {
        if (local_best < min_sc) return SCORE_NEG_INF;
        out_start = win_start + local_best_s;
        out_span = local_best_e - local_best_s;
        if (out_span < 1) out_span = 1;
        return racc.valid_span(out_start, out_span, read_len) ? local_best : SCORE_NEG_INF;
    }

    int32_t best_sc = SCORE_NEG_INF;
    int32_t best_k = 0;
    for (int32_t k = 0; k < BAND_WIDTH; ++k) {
        if (read_len + k <= win_len && H[k] > best_sc) {
            best_sc = H[k];
            best_k = k;
        }
    }
    if (best_sc < min_sc) return SCORE_NEG_INF;
    out_start = win_start + static_cast<int32_t>(scol[best_k]);
    int32_t aln_end = win_start + read_len + best_k;
    out_span = aln_end - out_start;
    if (out_span < 1) out_span = 1;
    return racc.valid_span(out_start, out_span, read_len) ? best_sc : SCORE_NEG_INF;
}

// Check Bowtie2 --fr concordant pair geometry
__device__ __forceinline__ bool check_pe_concordant(
    int32_t tid1, int32_t s1, int32_t e1, uint8_t rc1,
    int32_t tid2, int32_t s2, int32_t e2, uint8_t rc2,
    const DeviceAlignParams& params,
    int32_t& frag_start, int32_t& frag_span
) {
    if (tid1 != tid2 || rc1 == rc2) return false;
    int32_t fs = (rc1 == 0) ? s1 : s2; // forward mate start
    int32_t fe = (rc1 == 0) ? e1 : e2; // forward mate end
    int32_t rs = (rc1 == 0) ? s2 : s1; // reverse mate start
    int32_t re = (rc1 == 0) ? e2 : e1; // reverse mate end

    int32_t lo = (s1 < s2) ? s1 : s2;
    int32_t hi = (e1 > e2) ? e1 : e2;
    int32_t span = hi - lo;
    if (span < params.min_pe_span || span > params.max_pe_span) return false;

    // Even with dovetailing, a reverse mate wholly upstream of its
    // forward partner points outward and cannot form a proper FR pair.
    if (re <= fs) return false;
    if (params.no_overlap && rs < fe) return false;
    if (params.no_contain && ((rs >= fs && re <= fe) || (fs >= rs && fe <= re))) return false;
    if (!params.dovetail && (rs < fs || re < fe)) return false;
    frag_start = lo;
    frag_span = span;
    return true;
}

// ============================================================================
// Stage 1. Find exact full-read matches and flag possible paralogs.
// ============================================================================
__global__ void stage1_exact_kernel(
    Bt2IndexDeviceView idx,
    DeviceAlignParams params,
    const uint32_t* __restrict__ offsets,
    const uint16_t* __restrict__ lengths,
    const uint8_t*  __restrict__ seq,
    uint32_t n_reads,
    ExactResult* __restrict__ exact_out
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;

    ExactResult res{};
    res.tid = -1;
    res.status = 0;

    int32_t len = static_cast<int32_t>(lengths[r]);
    const uint8_t* s = seq + offsets[r];
    // Bowtie2 default --n-ceil L,0,0.15, applied to each mate before rescue.
    int32_t n_limit = len * 3 / 20;
    if (params.n_function) {
        float x = params.n_function == 'C' ? 0 : params.n_function == 'S' ? sqrtf(float(len)) :
                  params.n_function == 'G' ? logf(float(len)) : float(len);
        n_limit = max(0, int(params.n_intercept + x * params.n_slope));
    }
    int32_t n_budget = n_limit;
    for (int32_t i = 0; i < len; ++i) {
        if (s[i] >= 4u && --n_budget < 0) {
            res.status = 4u;
            exact_out[r] = res;
            return;
        }
    }
    if (params.mode != 0 || len < 12 || n_budget != n_limit) {
        exact_out[r] = res;
        return;
    }

    int32_t h = (len / 2 < 22) ? (len / 2) : 22;
    h = max(h, min(12, static_cast<int32_t>(idx.kmer_chars)));

    uint32_t lo_f = 0, hi_f = 0, suf_f = 0;
    uint32_t lo_r = 0, hi_r = 0, suf_r = 0;
    uint32_t direct_f = UINT32_MAX, direct_r = UINT32_MAX;
    if (!params.no_fw) bt2_backward_search(idx, s, len, 0, 0, len, lo_f, hi_f, h, &suf_f, &direct_f);
    if (!params.no_rc) bt2_backward_search(idx, s, len, 1, 0, len, lo_r, hi_r, h, &suf_r, &direct_r);

    uint32_t cnt_f = hi_f - lo_f;
    uint32_t cnt_r = hi_r - lo_r;
    uint32_t tot = cnt_f + cnt_r;
    if (tot == 0u) {
        exact_out[r] = res;
        return;
    }

    if (tot >= 2u) {
        // Preserve all complete placements when they fit the mate search.
        // Early singletons already have a verified coordinate. Their FM
        // rows refer to a suffix and must not be resolved a second time.
        if (params.paired && tot <= uint32_t(min(params.max_cands, MAX_CANDS_HARD))) {
            res.status = 3u;
            res.range[0] = direct_f != UINT32_MAX ? direct_f : lo_f;
            res.range[1] = direct_r != UINT32_MAX ? direct_r : lo_r;
            res.count[0] = cnt_f;
            res.count[1] = cnt_r;
            res.direct_mask = (direct_f != UINT32_MAX) | ((direct_r != UINT32_MAX) << 1);
            exact_out[r] = res;
            return;
        }
        // Multi-hit exact match: pick deterministic pseudo-random row
        uint32_t pick = ((params.first_read + r) * 2654435761u) % tot;
        uint8_t hit_rc = (pick < cnt_f) ? 0u : 1u;
        uint32_t row = (hit_rc == 0u) ? (lo_f + pick) : (lo_r + (pick - cnt_f));
        uint32_t joff = hit_rc ? direct_r : direct_f;
        if (joff == UINT32_MAX) joff = bt2_resolve_sa(idx, row);
        int32_t seg_i = bt2_find_segment(idx, joff);
        if (seg_i >= 0) {
            const RefSegment& seg = idx.segments[seg_i];
            if (joff - seg.joined_off + static_cast<uint32_t>(len) <= seg.length) {
                res.tid = static_cast<int32_t>(seg.tid);
                res.start = static_cast<int32_t>(seg.contig_off + (joff - seg.joined_off));
                res.rc = hit_rc;
                res.status = 3u; // multi exact
            }
        }
        exact_out[r] = res;
        return;
    }

    // Unique exact match (tot == 1)
    uint8_t hit_rc = (cnt_f == 1u) ? 0u : 1u;
    uint32_t row = (hit_rc == 0u) ? lo_f : lo_r;
    uint32_t joff = hit_rc ? direct_r : direct_f;
    if (joff == UINT32_MAX) joff = bt2_resolve_sa(idx, row);
    int32_t seg_i = bt2_find_segment(idx, joff);
    if (seg_i < 0) {
        exact_out[r] = res;
        return;
    }
    const RefSegment& seg = idx.segments[seg_i];
    if (joff - seg.joined_off + static_cast<uint32_t>(len) > seg.length) {
        // Straddles a contig/N boundary in joined text -> reject and fall through to Stage 2
        exact_out[r] = res;
        return;
    }

    // A unique whole-read hit can still have a near-exact paralog.
    // Use suffix multiplicity as a fast confidence estimate.
    res.tid = static_cast<int32_t>(seg.tid);
    res.start = static_cast<int32_t>(seg.contig_off + (joff - seg.joined_off));
    res.rc = hit_rc;
    uint32_t hit_suf = (hit_rc == 0u) ? suf_f : suf_r;
    uint32_t opp_suf = (hit_rc == 0u) ? suf_r : suf_f;
    res.status = (hit_suf == 1u && opp_suf == 0u) ? 1u : 2u;
    exact_out[r] = res;
}

// Exact SE hits only need a competitor search for MAPQ filtering when
// an alternative can come within a tenth of the allowed score range.
__global__ void se_finalize_stage1_kernel(
    DeviceAlignParams params,
    const uint8_t* __restrict__ penalties,
    const uint32_t* __restrict__ offsets,
    const ExactResult* __restrict__ exact_res,
    const uint16_t* __restrict__ lengths,
    uint32_t n_reads,
    AlignedFragment* __restrict__ frags,
    uint32_t* __restrict__ active_ids,
    uint32_t* __restrict__ active_count,
    uint32_t* __restrict__ stat_counters // [0]=unique_fast, [1]=multi_fast
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;

    const ExactResult& er = exact_res[r];
    uint16_t len = lengths[r];
    bool verify = false;
    if (er.status == 2u) {
        const int max_cost = -bt2_min_score(len, params) / 10;
        verify = min(params.rdg_open + params.rdg_ext, params.rfg_open + params.rfg_ext) <= max_cost;
        const auto* pen = penalties + offsets[r];
        for (int i = 0; i < len && !verify; ++i) verify = pen[i] <= max_cost;
    }
    if (er.status == 4u) {
        AlignedFragment f{};
        f.tid = -1;
        f.read_len = len;
        frags[r] = f;
        atomicAdd(&stat_counters[3], 1u);
    } else if (er.status >= 1u && !verify) {
        AlignedFragment f{};
        f.tid = er.tid;
        f.start = er.start;
        f.span = static_cast<int32_t>(len);
        f.extra = 0;
        f.r1_5p = er.rc ? (er.start + static_cast<int32_t>(len)) : er.start;
        f.r2_5p = 0;
        f.score = 0;
        uint8_t mq = (er.status == 1u) ? 42u : ((er.status == 2u) ? 34u : 1u);
        f.mapq_min = mq;
        f.mapq_max = mq;
        f.flags = FRAG_MAPPED | (er.rc ? FRAG_REVERSE : 0u);
        f.read_len = len;
        frags[r] = f;
        atomicAdd(&stat_counters[(er.status == 3u) ? 1 : 0], 1u);
    } else {
        uint32_t pos = atomicAdd(active_count, 1u);
        active_ids[pos] = r;
    }
}

// Finalize concordant unique pairs or queue them for competitor scoring.
__global__ void pe_finalize_stage1_kernel(
    ExactResult* __restrict__ exact1,
    ExactResult* __restrict__ exact2,
    const uint16_t* __restrict__ len1,
    const uint16_t* __restrict__ len2,
    DeviceAlignParams params,
    uint32_t n_pairs,
    AlignedFragment* __restrict__ frags,
    uint32_t* __restrict__ active_ids,
    uint32_t* __restrict__ active_count,
    PairTrace* trace,
    uint32_t* __restrict__ stat_counters // [0]=unique_fast
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;

    const ExactResult& e1 = exact1[p];
    const ExactResult& e2 = exact2[p];
    uint16_t l1 = len1[p];
    uint16_t l2 = len2[p];

    if (e1.status == 4u || e2.status == 4u) {
        AlignedFragment f{};
        f.tid = -1;
        f.read_len = l1;
        frags[p] = f;
        atomicAdd(&stat_counters[3], 1u);
        return;
    }
    bool can_finalize = false;
    int32_t f_start = 0, f_span = 0;
    // A pair can have two unique full-length matches and still be a close
    // repeat. In the absence of a unique seed on either mate, get the
    // runner-up pair before deciding whether it passes MAPQ filtering.
    if ((e1.status == 1u && (e2.status == 1u || e2.status == 2u)) ||
        (e2.status == 1u && e1.status == 2u)) {
        can_finalize = check_pe_concordant(
            e1.tid, e1.start, e1.start + l1, e1.rc,
            e2.tid, e2.start, e2.start + l2, e2.rc,
            params,
            f_start, f_span
        );
    }

    // A unique, concordant whole-read placement is already first. Search
    // competitors in rare-seed order if we can examine the whole seed grid.
    // After thinning that grid, rank the remaining evidence by score.
    auto full_grid = [&](int len) {
        return (len - params.seed_len) / seed_interval(len, params) < MAX_SEEDS_PER_STRAND;
    };
    if (params.dense_pairs && e1.status == 2u && e2.status == 2u &&
        full_grid(l1) && full_grid(l2) &&
        check_pe_concordant(e1.tid, e1.start, e1.start + l1, e1.rc,
                            e2.tid, e2.start, e2.start + l2, e2.rc, params, f_start, f_span)) {
        exact1[p].seed_order = exact2[p].seed_order = true;
    }
    if (can_finalize) {
        AlignedFragment f{};
        f.tid = e1.tid;
        f.start = f_start;
        f.span = f_span;
        f.r1_5p = e1.rc ? (e1.start + l1) : e1.start;
        f.r2_5p = e2.rc ? (e2.start + l2) : e2.start;
        // samtools fixmate computes TLEN between aligned 5' ends. Dovetail
        // pairs retain their outer span for overlap counts and a shorter TLEN
        // for the MACS3 paired pileup.
        f.extra = abs(f.r1_5p - f.r2_5p) - f.span;
        f.score = 0;
        constexpr uint8_t mq = 42u;
        f.mapq_min = mq;
        f.mapq_max = mq;
        f.flags = FRAG_MAPPED | (e1.rc ? FRAG_REVERSE : 0u) | (e2.rc ? FRAG_R2_REVERSE : 0u);
        f.read_len = l1;
        if (trace) trace[p] = PairTrace{int16_t(l1), int16_t(l2), 0, 0};
        frags[p] = f;
        atomicAdd(&stat_counters[0], 1u);
    } else {
        uint32_t pos = atomicAdd(active_count, 1u);
        active_ids[pos] = p;
    }
}

// ============================================================================
// Stage 2. Look up each seed in one thread.
// ============================================================================
// One interval per seed slot. If the exact seed is absent, probe all
// one-substitution variants and keep the rarest nonempty interval. The DP
// extension still scores against the original read and Phred qualities.
__device__ __noinline__ SeedHit mismatch_seed(const Bt2IndexDeviceView& idx, const uint8_t* seq,
                                               int len, int rc, int offset, int size) {
    uint8_t bases[32];
    int ambiguous = 0;
    for (int i = 0; i < size; ++i) {
        bases[i] = read_base_oriented(seq, len, offset + i, rc);
        ambiguous += bases[i] >= 4;
    }
    SeedHit best{};
    if (ambiguous > 1) return best;
    for (int i = 0; i < size; ++i) {
        const uint8_t saved = bases[i];
        if (ambiguous && saved < 4) continue;
        for (uint8_t b = 0; b < 4; ++b) {
            if (b == saved) continue;
            bases[i] = b;
            uint32_t lo, hi;
            bt2_backward_search(idx, bases, size, 0, 0, size, lo, hi);
            if (hi > lo && (!best.seed_len || hi - lo < best.hi - best.lo)) {
                best = {lo, hi, 0, uint16_t(offset), uint8_t(rc), uint8_t(size)};
                if (hi - lo == 1) return best;
            }
        }
        bases[i] = saved;
    }
    return best;
}

__global__ void stage2_seed_lookup_kernel(
    Bt2IndexDeviceView idx,
    DeviceAlignParams params,
    const uint32_t* __restrict__ active_ids,
    uint32_t n_active,
    const uint32_t* __restrict__ offsets,
    const uint16_t* __restrict__ lengths,
    const uint8_t*  __restrict__ seq,
    uint32_t* __restrict__ order,
    uint32_t* __restrict__ partitions,
    SeedHit* __restrict__ seeds_out // [n_active * MAX_SEEDS_TOTAL]
) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total_slots = static_cast<uint64_t>(n_active) * MAX_SEEDS_TOTAL;
    if (tid >= total_slots) return;

    uint32_t a_idx = static_cast<uint32_t>(tid / MAX_SEEDS_TOTAL);
    int32_t  s_slot = static_cast<int32_t>(tid - static_cast<uint64_t>(a_idx) * MAX_SEEDS_TOTAL);
    int32_t  rc = (s_slot >= MAX_SEEDS_PER_STRAND) ? 1 : 0;
    int32_t  s_num = rc ? (s_slot - MAX_SEEDS_PER_STRAND) : s_slot;

    SeedHit sh{};
    uint32_t r = active_ids[a_idx];
    int32_t len = static_cast<int32_t>(lengths[r]);
    int32_t slen = min(params.seed_len, len);
    const bool skip = slen < 12;
    if (!skip) {
        const int ival = seed_interval(len, params);
        int32_t max_off = len - slen;
        int32_t n_regular = (max_off / ival) + 1;
        // Dense paired search follows the requested interval even when
        // thinning to one warp. An off-grid tail can displace a rarer seed.
        const bool add_tail = !params.dense_pairs && (n_regular - 1) * ival < max_off;
        int32_t n_seeds = n_regular + (add_tail ? 1 : 0);
        const uint8_t* s = seq + offsets[r];
        auto lookup = [&](int32_t offset, int32_t size) {
            uint32_t lo, hi;
            bt2_backward_search(idx, s, len, rc, offset, size, lo, hi);
            if (hi > lo) {
                sh.lo = lo;
                sh.hi = hi;
                sh.seed_off = static_cast<uint16_t>(offset);
                sh.rc = static_cast<uint8_t>(rc);
                sh.seed_len = static_cast<uint8_t>(size);
            }
        };
        // All 32 lanes still participate in the seed ballots below.
        const bool allowed = rc ? !params.no_rc : !params.no_fw;
        if (allowed && s_num < n_seeds) {
            int offset = min(max_off, s_num * ival);
            if (n_seeds > MAX_SEEDS_PER_STRAND) {
                const int last = MAX_SEEDS_PER_STRAND - 1;
                offset = params.dense_pairs ? (s_num * (n_regular - 1) / last) * ival
                                            : s_num * max_off / last;
            }
            lookup(offset, slen);
            if (params.one_mismatch_seed && !sh.seed_len)
                sh = mismatch_seed(idx, s, len, rc, offset, slen);
        }
        // One warp owns a read. If neither strand produced any seed, retry
        // shorter disjoint ends and interior windows. This recovers, e.g., a
        // 36-base read whose one central mismatch breaks every 22-mer.
        static_assert(MAX_SEEDS_TOTAL == 32);
        if (!__any_sync(0xffffffffu, sh.seed_len != 0u) && len > 12) {
            int32_t short_len = max(12, min(slen - 1, min(18, len / 2)));
            int32_t count = (len <= 2 * short_len) ? 2 : 4;
            if (allowed && s_num < count) lookup((s_num * (len - short_len)) / (count - 1), short_len);
        }
    }

    // The warp already has one lane per seed. Resolve singleton rows here
    // so their independent LF walks overlap instead of serializing per read.
    if (sh.hi - sh.lo == 1u) sh.singleton = bt2_resolve_sa(idx, sh.lo);

    // Group repeat-heavy reads at the far end of the work queue. Scoring
    // one difficult read among 31 singletons otherwise stalls the entire
    // warp for potentially dozens of additional candidate alignments.
    const bool repetitive = __any_sync(0xffffffffu, sh.hi - sh.lo > 4u);
    uint32_t slot = 0;
    if (s_slot == 0) {
        slot = repetitive ? n_active - 1 - atomicAdd(partitions + 1, 1u) : atomicAdd(partitions, 1u);
        order[slot] = a_idx;
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    seeds_out[static_cast<uint64_t>(slot) * MAX_SEEDS_TOTAL + s_slot] = sh;
}

// ============================================================================
// Stage 3. Build the candidate list, then score independent placements.
// Each read owns a fixed slice, so task order never affects tie breaking.
// ============================================================================
__global__ void enumerate_candidates_kernel(
    Bt2IndexDeviceView idx, DeviceAlignParams params,
    const uint32_t* active_ids, uint32_t n_active, const uint16_t* lengths,
    const ExactResult* exact, const uint32_t* order, const SeedHit* all_seeds,
    ScoredCand* candidates, int32_t* counts, uint32_t* jobs, uint32_t* num_jobs
) {
    const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_active) return;
    const uint32_t a = order[slot], r = active_ids[a], read_id = params.first_read + r;
    const uint32_t base = a * MAX_CANDS_HARD;
    auto* cands_out = candidates + base;
    const auto& er = exact[r];
    const auto* seeds = all_seeds + uint64_t(slot) * MAX_SEEDS_TOTAL;
    int max_cands = min(params.max_cands, MAX_CANDS_HARD);
    // Visit nonempty seed intervals in order of increasing occurrence count.
    // Sort slot numbers rather than whole hits, which spill to local memory.
    uint64_t by_count[MAX_SEEDS_TOTAL];
    int32_t ns = 0;
    for (int32_t i = 0; i < MAX_SEEDS_TOTAL; ++i) {
        if (!seeds[i].seed_len) continue;
        const uint64_t key = (uint64_t(seeds[i].hi - seeds[i].lo) << 5) | i;
        int32_t j = ns++;
        for (; j > 0 && by_count[j - 1] > key; --j) by_count[j] = by_count[j - 1];
        by_count[j] = key;
    }

    // Contig and strand share a word, so a duplicate check loads eight bytes.
    struct Placement { uint32_t target; int32_t pos; } found[MAX_CANDS_HARD];
    uint64_t sampled = 0;
    int32_t nc = 0;

    // Full-read matches are more informative than high-copy seeds.
    // Enumerate their intervals first and skip redundant extension work.
    const uint32_t total = er.count[0] + er.count[1];
    if (total) {
        for (uint32_t i = 0; i < total; ++i) {
            const uint8_t rc = i >= er.count[0];
            const uint32_t row = er.range[rc] + (rc ? i - er.count[0] : i);
            const uint32_t joff = (er.direct_mask & (1u << rc)) ? row : bt2_resolve_sa(idx, row);
            const int segment = bt2_find_segment(idx, joff);
            if (segment < 0) continue;
            const auto& sg = idx.segments[segment];
            const uint32_t offset = joff - sg.joined_off;
            if (sg.length - offset < lengths[r]) continue;
            found[nc++] = {(sg.tid << 1) | rc, int32_t(sg.contig_off + offset)};
        }
    } else if (er.tid >= 0) {
        sampled = er.status == 3u;
        found[nc++] = {(uint32_t(er.tid) << 1) | er.rc, er.start};
    }
    const int first = nc;
    // Full exact hits consume no DP jobs. For dense, overlapping paired
    // seeds, bound extra extensions by the preset's mate-search effort.
    if (params.dense_pairs) max_cands = min(max_cands, first + params.max_rescue_anchors);
    for (int i = 0; i < first; ++i)
        cands_out[i] = ScoredCand{int32_t(found[i].target >> 1), found[i].pos, int16_t(lengths[r]), 0,
                                  uint8_t(found[i].target & 1u), 1u, uint16_t((sampled >> i) & 1u)};

    // Resolve SA entries from rarest seeds first up to max_cands budget
    const int tolerance = er.status == 3u ? 0 : 4;
    for (int32_t si = 0; si < ns && nc < max_cands; ++si) {
        const SeedHit seed = seeds[by_count[si] & 31u];
        const uint32_t occ = seed.hi - seed.lo;
        const uint32_t budget = static_cast<uint32_t>(max_cands - nc);
        uint32_t take = occ;
        uint32_t stride = 1u;
        uint32_t phase = 0u;
        if (occ > budget) {
            // Sample high-copy intervals so one repeat cannot consume the search budget.
            take = (occ > 100u && nc > 0) ? min(budget, 4u) : min(budget, 12u);
            stride = occ / take;
            phase = (read_id * 2654435761u + static_cast<uint32_t>(si) * 131u) % stride;
        }

        for (uint32_t k = 0; k < take && nc < max_cands; ++k) {
            const uint32_t row = seed.lo + phase + k * stride;
            if (row >= seed.hi) break;
            const uint32_t joff = occ == 1 ? seed.singleton : bt2_resolve_sa(idx, row);
            const int32_t seg_i = bt2_find_segment(idx, joff);
            if (seg_i < 0) continue;
            const RefSegment seg = idx.segments[seg_i];
            // BWT rows index a concatenated text. A hit may straddle a
            // chromosome boundary or a removed N run and is then not a seed.
            if (seg.length - (joff - seg.joined_off) < seed.seed_len) continue;
            const Placement hit{(seg.tid << 1) | seed.rc,
                                int32_t(seg.contig_off + (joff - seg.joined_off)) - int32_t(seed.seed_off)};

            // Never collapse separate perfect placements in tandem repeats:
            // a single unique mate can have multiple valid nearby partners.
            bool dup = false;
            for (int32_t j = 0; j < nc && !dup; ++j)
                dup = found[j].target == hit.target && abs(found[j].pos - hit.pos) <= tolerance;
            if (dup) continue;
            sampled |= uint64_t(occ > budget) << nc;
            found[nc++] = hit;
        }
    }

    counts[a] = nc;
    if (nc <= first) return;
    const uint32_t start = atomicAdd(num_jobs, uint32_t(nc - first));
    for (int i = first; i < nc; ++i) {
        cands_out[i] = ScoredCand{int32_t(found[i].target >> 1), found[i].pos, 0, 0,
                                  uint8_t(found[i].target & 1u), 0u, uint16_t((sampled >> i) & 1u)};
        jobs[start + i - first] = base + i;
    }
}

// Score most placements by word-parallel comparison and queue the rest. A
// persistent grid avoids synchronizing the host to read the queue length.
__global__ void settle_placements_kernel(
    Bt2IndexDeviceView idx, DeviceAlignParams params, const uint32_t* active_ids,
    const uint32_t* offsets, const uint16_t* lengths, const BaseBlock* blocks,
    ScoredCand* candidates, const uint32_t* jobs, const uint32_t* num_jobs,
    uint32_t* full, uint32_t* num_full, uint32_t* partial, uint32_t* num_partial
) {
    const uint32_t count = *num_jobs;
    const int gap_cost = cheapest_gap(params);
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += gridDim.x * blockDim.x) {
        const uint32_t i = jobs[j], r = active_ids[i / MAX_CANDS_HARD];
        auto& c = candidates[i];
        const PackedRead read{blocks + offsets[r] / 32 + r, lengths[r], c.rc};
        uint32_t jbase = 0;
        if (!full_band(idx, c.tid, c.start, read.len, jbase)) {
            partial[-int(atomicAdd(num_partial, 1u))] = i;
            continue;
        }
        // A gap cannot improve on an ungapped score above the cheapest gap cost.
        const int cost = ungapped_cost(read, idx.ref4, jbase + BAND_HALF, gap_cost);
        if (cost >= gap_cost) {
            // These fields are free until the placement has a score.
            memcpy(&c.span, &jbase, sizeof(jbase));
            full[atomicAdd(num_full, 1u)] = i;
        } else if (-cost >= bt2_min_score(read.len, params)) {
            c.span = int16_t(read.len);
            c.score = int16_t(-cost);
            c.valid = 1;
        }
    }
}

// Alignments vary widely in length because most hopeless ones stop early.
// Each lane takes the next placement as soon as enough of its warp is idle.
__global__ void align_placements_kernel(
    Bt2IndexDeviceView idx, DeviceAlignParams params, const uint32_t* active_ids,
    const uint32_t* offsets, const uint16_t* lengths, const BaseBlock* blocks,
    ScoredCand* candidates, const uint32_t* jobs, const uint32_t* num_jobs, uint32_t* next_job
) {
    constexpr int REFILL_LANES = 8;
    const uint32_t count = *num_jobs;
    BandAligner dp;
    ScoredCand* current = nullptr;
    bool busy = false, more = true;
    for (;;) {
        const uint32_t running = __ballot_sync(0xffffffffu, busy);
        const uint32_t waiting = __ballot_sync(0xffffffffu, !busy && more);
        if (!(running | waiting)) return;
        if (waiting && (__popc(waiting) >= REFILL_LANES || !running)) {
            if (!busy && more) {
                const uint32_t j = atomicAdd(next_job, 1u);
                more = j < count;
                if (more) {
                    const uint32_t i = jobs[j], r = active_ids[i / MAX_CANDS_HARD];
                    current = candidates + i;
                    uint32_t jbase;
                    memcpy(&jbase, &current->span, sizeof(jbase));
                    const int len = lengths[r];
                    dp.start(PackedRead{blocks + offsets[r] / 32 + r, len, current->rc}, idx.ref4, jbase,
                             bt2_min_score(len, params));
                    busy = true;
                }
            }
        }
        if (busy) {
            if (!dp.step(params)) busy = false;
            else if (dp.row == dp.read.len) {
                int first = 0, last = 0;
                const int score = dp.finish(first, last);
                if (score * BandAligner::scale >= dp.threshold) {
                    current->start += first - BAND_HALF;
                    current->span = int16_t(dp.read.len + last - first);
                    current->score = int16_t(score);
                    current->valid = 1;
                }
                busy = false;
            }
        }
    }
}

// Separate warps can work on alignments of a single ambiguous read.
__global__ void score_placements_kernel(
    Bt2IndexDeviceView idx, DeviceAlignParams params, const uint32_t* active_ids,
    const uint32_t* offsets, const uint16_t* lengths, const uint8_t* seq, const uint8_t* pen,
    ScoredCand* candidates, const uint32_t* jobs, int stride, const uint32_t* num_jobs
) {
    const uint32_t count = *num_jobs;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += gridDim.x * blockDim.x) {
        const uint32_t i = jobs[int64_t(j) * stride], r = active_ids[i / MAX_CANDS_HARD];
        const uint32_t off = offsets[r];
        const int len = lengths[r];
        auto& c = candidates[i];
        int start = 0, span = 0;
        const int score = score_candidate(idx, params, seq + off, pen + off, len,
                                          c.rc, c.tid, c.start, start, span);
        if (score >= bt2_min_score(len, params)) {
            c.start = start;
            c.span = int16_t(span);
            c.score = int16_t(score);
            c.valid = 1;
        }
    }
}

// Different seeds can converge on the same placement after a gapped
// alignment. Merge in seed order and retain distinct tandem exact hits.
__device__ int compact_candidates(ScoredCand* hits, int count, bool multi_exact) {
    int used = 0;
    for (int i = 0; i < count; ++i) {
        const auto hit = hits[i];
        if (!hit.valid) continue;
        int j = 0;
        for (; j < used; ++j) {
            if (hits[j].tid == hit.tid && hits[j].rc == hit.rc &&
                abs(hits[j].start - hit.start) <= (multi_exact ? 0 : 8)) {
                if (hit.score > hits[j].score) hits[j] = hit;
                break;
            }
        }
        if (j == used) hits[used++] = hit;
    }
    return used;
}

struct PlacementQueue {
    // Lookup and extension finish on the same stream before mate rescue.
    // Reuse their workspace for both rescue arrays, even at the anchor cap.
    static constexpr size_t seed_bytes = MAX_SEEDS_TOTAL * sizeof(SeedHit);
    static constexpr size_t bytes_per_read = seed_bytes + MAX_CANDS_HARD * sizeof(uint32_t);
    static_assert(bytes_per_read >= MAX_RESCUE_PER_PAIR * (sizeof(RescueProbe) + sizeof(RescueResult)));
    static_assert(seed_bytes % alignof(uint32_t) == 0 && sizeof(RescueProbe) % alignof(RescueResult) == 0);

    StageTimer& profile;
    DeviceBuffer<uint8_t> workspace;
    DeviceBuffer<uint32_t> count, unsettled;
    uint32_t* jobs;
    PlacementQueue(uint32_t capacity, StageTimer& timer, bool word_parallel)
        : profile(timer), workspace(capacity * bytes_per_read), count(4),
          unsettled(word_parallel ? size_t(capacity) * MAX_CANDS_HARD : 0),
          jobs(reinterpret_cast<uint32_t*>(workspace.get() + capacity * seed_bytes)) {}

    SeedHit* seeds() { return reinterpret_cast<SeedHit*>(workspace.get()); }
    RescueProbe* probes() { return reinterpret_cast<RescueProbe*>(workspace.get()); }
    RescueResult* results(size_t capacity) {
        return reinterpret_cast<RescueResult*>(workspace.get() + capacity * sizeof(RescueProbe));
    }

    void score(Bt2IndexDeviceView idx, DeviceAlignParams params, const DeviceReads& reads, PackedReads& packed,
               const uint32_t* active, uint32_t n, const ExactResult* exact, const uint32_t* order,
               const SeedHit* seeds, ScoredCand* candidates, int32_t* counts) {
        cuda_check(cudaMemset(count.get(), 0, 4 * sizeof(uint32_t)), "clear placement queue");
        enumerate_candidates_kernel<<<(n + 127) / 128, 128>>>(idx, params, active, n, reads.lengths,
            exact, order, seeds, candidates, counts, jobs, count);
        profile.finish(5);
        const uint32_t blocks = std::min(8192u, (n * MAX_CANDS_HARD + 127) / 128);
        const uint32_t *queue = jobs, *queued = count;
        int stride = 1;
        if (params.word_parallel) {
            auto* bases = packed.fit(reads);
            pack_reads_kernel<<<(n + 127) / 128, 128>>>(active, n, reads.offsets, reads.lengths,
                reads.seq, reads.pen, params.np_penalty, bases);
            // Full bands fill the queue from the front, partial ones the back.
            auto* partial = unsettled + size_t(n) * MAX_CANDS_HARD - 1;
            settle_placements_kernel<<<blocks, 128>>>(idx, params, active, reads.offsets, reads.lengths,
                bases, candidates, jobs, count, unsettled, count + 1, partial, count + 2);
            align_placements_kernel<<<blocks, 128>>>(idx, params, active, reads.offsets, reads.lengths,
                bases, candidates, unsettled, count + 1, count + 3);
            queue = partial;
            queued = count + 2;
            stride = -1;
        }
        score_placements_kernel<<<blocks, 128>>>(idx, params, active, reads.offsets, reads.lengths,
            reads.seq, reads.pen, candidates, queue, stride, queued);
    }
};

__global__ void se_select_kernel(
    DeviceAlignParams params, const uint32_t* active_ids, uint32_t n_active,
    const uint16_t* lengths, const ExactResult* exact_res,
    const uint32_t* order, const SeedHit* seeds, ScoredCand* candidates, const int32_t* counts,
    AlignedFragment* frags, uint32_t* stat_counters
) {
    const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_active) return;
    const uint32_t a = order[slot], r = active_ids[a];
    const int len = lengths[r];
    auto* cands = candidates + a * MAX_CANDS_HARD;
    const int nc = compact_candidates(cands, counts[a], exact_res[r].status == 3u);

    if (nc == 0) {
        AlignedFragment f{};
        f.tid = -1;
        f.read_len = static_cast<uint16_t>(len);
        frags[r] = f;
        atomicAdd(&stat_counters[3], 1u);
        return;
    }

    // Find best and second-best distinct alignment
    int32_t best_i = 0;
    int32_t tie_count = 1;
    for (int32_t i = 1; i < nc; ++i) {
        if (cands[i].score > cands[best_i].score) {
            best_i = i;
            tie_count = 1;
        } else if (cands[i].score == cands[best_i].score) {
            ++tie_count;
            // Deterministic reservoir tie-breaking (like Bowtie2's PRNG)
            if ((((params.first_read + r) * 2654435761u + static_cast<uint32_t>(i) * 17u) % static_cast<uint32_t>(tie_count)) == 0u) {
                best_i = i;
            }
        }
    }

    const ScoredCand& best = cands[best_i];
    bool has_second = false;
    int32_t second_sc = SCORE_NEG_INF;
    for (int32_t i = 0; i < nc; ++i) {
        if (i == best_i) continue;
        bool distinct = (cands[i].tid != best.tid || cands[i].rc != best.rc || cands[i].start != best.start);
        if (distinct && (!has_second || cands[i].score > second_sc)) {
            has_second = true;
            second_sc = cands[i].score;
        }
    }

    int32_t min_sc = bt2_min_score(len, params);
    int32_t max_sc = (params.mode == 0) ? 0 : (len * params.match_bonus);
    uint8_t mq = bt2_compute_mapq(best.score, has_second, second_sc, min_sc, max_sc);
    // A primary recovered only from shorter fallback seeds can have
    // unsampled competitors. Keep it mapped, but require stronger support
    // than a multi-error score for high-confidence single-end filtering.
    if (params.mode == 0 && best.score < -6 && mq >= 30) {
        const SeedHit* hits = seeds + static_cast<uint64_t>(slot) * MAX_SEEDS_TOTAL;
        for (int i = 0; i < MAX_SEEDS_TOTAL; ++i) {
            if (!hits[i].seed_len) continue;
            if (hits[i].seed_len < min(params.seed_len, len)) mq = 24;
            break;
        }
    }

    AlignedFragment f{};
    f.tid = best.tid;
    f.start = best.start;
    f.span = best.span;
    f.extra = len - static_cast<int32_t>(best.span);
    f.r1_5p = best.rc ? (best.start + best.span) : best.start;
    f.r2_5p = 0;
    f.score = best.score;
    f.mapq_min = mq;
    f.mapq_max = mq;
    f.flags = FRAG_MAPPED | (best.rc ? FRAG_REVERSE : 0u);
    f.read_len = static_cast<uint16_t>(len);
    frags[r] = f;
    atomicAdd(&stat_counters[2], 1u);
}

// ============================================================================
// Paired reads. Score mates, test concordance and rescue unmatched anchors.
// ============================================================================
__global__ void rank_mates_kernel(
    const uint32_t* active_ids, uint32_t n_active, const ExactResult* exact_res,
    ScoredCand* cands_out, int32_t* n_cands_out
) {
    const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_active) return;
    ScoredCand* my_cands = cands_out + a * MAX_CANDS_HARD;
    const int nc = compact_candidates(my_cands, n_cands_out[a], exact_res[active_ids[a]].status == 3u);

    n_cands_out[a] = nc;
    if (exact_res[active_ids[a]].seed_order) return;

    // Sort valid candidates by descending score so best anchors come first
    for (int32_t i = 1; i < nc; ++i) {
        ScoredCand key = my_cands[i];
        int32_t j = i - 1;
        while (j >= 0 && my_cands[j].score < key.score) {
            my_cands[j + 1] = my_cands[j];
            --j;
        }
        my_cands[j + 1] = key;
    }
}

// Identify unmatched anchors and enqueue GPU mate-rescue tasks
__global__ void pe_queue_rescue_kernel(
    DeviceAlignParams params,
    uint32_t n_active,
    const ScoredCand* __restrict__ c1,
    const int32_t* __restrict__ n1,
    const ScoredCand* __restrict__ c2,
    const int32_t* __restrict__ n2,
    RescueTask* __restrict__ tasks,
    uint32_t* __restrict__ task_offsets, // [n_active] start offset in tasks
    uint32_t* __restrict__ task_counts,  // [n_active] count of tasks
    uint32_t* __restrict__ total_tasks
) {
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_active) return;

    const ScoredCand* m1 = c1 + static_cast<uint64_t>(a) * MAX_CANDS_HARD;
    const ScoredCand* m2 = c2 + static_cast<uint64_t>(a) * MAX_CANDS_HARD;
    int32_t k1 = n1[a];
    int32_t k2 = n2[a];

    // Some verified pairs retain seed order. A low-scoring anchor
    // disqualifies that anchor only, not the rest of the candidate list.
    // Check which anchors already have a concordant partner
    RescueTask local_t[MAX_RESCUE_PER_PAIR];
    int32_t nt = 0;
    int32_t cap = params.max_rescue_anchors;
    if (cap > MAX_RESCUE_PER_PAIR) cap = MAX_RESCUE_PER_PAIR;

    // Count direct concordant pairs and track best direct pair score. Two
    // settle the search unless one rests on a sampled placement of a repeat,
    // which can pair with the unlisted ones in the window as well.
    int32_t direct_pairs = 0;
    int32_t best_direct_score = SCORE_NEG_INF;
    bool sampled = false;
    for (int32_t i = 0; i < k1; ++i) {
        for (int32_t j = 0; j < k2; ++j) {
            int32_t fs, fsp;
            if (check_pe_concordant(m1[i].tid, m1[i].start, m1[i].start + m1[i].span, m1[i].rc,
                                    m2[j].tid, m2[j].start, m2[j].start + m2[j].span, m2[j].rc,
                                    params, fs, fsp)) {
                sampled |= m1[i].sampled || m2[j].sampled;
                if (++direct_pairs == 2 && !sampled) {
                    task_offsets[a] = task_counts[a] = 0;
                    return;
                }
                int32_t psc = static_cast<int32_t>(m1[i].score) + static_cast<int32_t>(m2[j].score);
                if (psc > best_direct_score) best_direct_score = psc;
            }
        }
    }

    // A perfect primary needs only close competitors for high-confidence
    // filtering. An imperfect one can drop below MAPQ 30 even when the
    // alternative is much weaker. Keep the best unmatched anchors for it.
    const bool have_direct = (direct_pairs > 0);
    const int32_t min_anc_score = (have_direct && best_direct_score == 0 && params.mode == 0)
        ? (best_direct_score - 24) : SCORE_NEG_INF;
    const int32_t direct_limit = have_direct ? min(cap, 4) : cap;
    const bool revisit_perfect = sampled && params.mode == 0 && best_direct_score == 0;

    // Queue an anchor of one mate unless a placement of the other pairs with
    // it. A sampled partner leaves the rest of its repeat in the window unseen.
    auto queue = [&](const ScoredCand& anc, uint8_t mate, int32_t slot) {
        if (anc.score < min_anc_score) return false;
        const ScoredCand* others = mate ? m1 : m2;
        const int32_t n_others = mate ? k1 : k2;
        for (int32_t j = 0; j < n_others; ++j) {
            int32_t fs, fsp;
            if (!others[j].sampled &&
                check_pe_concordant(anc.tid, anc.start, anc.start + anc.span, anc.rc,
                                    others[j].tid, others[j].start, others[j].start + others[j].span,
                                    others[j].rc, params, fs, fsp)) return false;
        }
        local_t[slot] = RescueTask{a, anc.tid, anc.start, anc.start + anc.span, anc.score, mate, anc.rc};
        return true;
    };
    // On perfect ties, search from the mate whose exact placements fit
    // the budget. Otherwise a sampled repeat can crowd out the second
    // anchor on its partner and hide an equally good concordant pair.
    auto prefer_first = [&](const ScoredCand& left, const ScoredCand& right) {
        if (left.score != right.score) return left.score > right.score;
        if (params.mode == 0 && left.score == 0 && left.sampled != right.sampled)
            return !left.sampled;
        return true;
    };
    int32_t i1 = 0, i2 = 0;
    while (nt < cap && (i1 < k1 || i2 < k2)) {
        const bool pick1 = i1 < k1 && (i2 >= k2 || prefer_first(m1[i1], m2[i2]));
        // A direct pair with a sampled repeat can still have an exact
        // competitor. Spend the remaining budget on the other mate's
        // known perfect placements, without expanding the inexact search.
        if (nt >= direct_limit) {
            const auto& next = pick1 ? m1[i1] : m2[i2];
            if (!revisit_perfect || next.score != 0 || next.sampled) break;
        }
        nt += pick1 ? queue(m1[i1++], 0u, nt) : queue(m2[i2++], 1u, nt);
    }
    // A repeat on one mate can fill the budget before the best placement of
    // its partner anchors a search. That anchor replaces the weakest one.
    if (nt >= direct_limit && nt > 0) {
        if (i1 == 0 && k1 > 0) queue(m1[0], 0u, nt - 1);
        if (i2 == 0 && k2 > 0) queue(m2[0], 1u, nt - 1);
    }

    uint32_t base = nt ? atomicAdd(total_tasks, static_cast<uint32_t>(nt)) : 0u;
    task_offsets[a] = base;
    task_counts[a] = static_cast<uint32_t>(nt);
    for (int32_t t = 0; t < nt; ++t) tasks[base + t] = local_t[t];
}

// One warp searches each mate rescue window.
// Searches the expected FR window using parallel ungapped scan + banded Gotoh DP around top hits.
__global__ void pe_mate_rescue_warp_kernel(
    Bt2IndexDeviceView idx,
    DeviceAlignParams params,
    const uint32_t* __restrict__ active_ids,
    const uint32_t* __restrict__ off1, const uint16_t* __restrict__ len1,
    const uint8_t* __restrict__ seq1, const uint8_t* __restrict__ pen1,
    const uint32_t* __restrict__ off2, const uint16_t* __restrict__ len2,
    const uint8_t* __restrict__ seq2, const uint8_t* __restrict__ pen2,
    const BaseBlock* __restrict__ blocks1, const BaseBlock* __restrict__ blocks2,
    const RescueTask* __restrict__ tasks,
    uint32_t n_tasks,
    RescueProbe* __restrict__ probes
) {
    constexpr int32_t WARPS_PER_BLOCK = 4;
    constexpr int32_t MAX_WIN = 1536; // shared-memory tile, overlapping the next by mlen - 1
    __shared__ __align__(8) uint8_t s_ref[WARPS_PER_BLOCK][MAX_WIN]; // or pairs of bit planes
    __shared__ BaseBlock s_mate[WARPS_PER_BLOCK][16]; // up to 512 bases

    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t task_id = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
    if (task_id >= n_tasks) return;

    const RescueTask t = tasks[task_id];
    const uint32_t pair_id = active_ids[t.pair_idx];
    const bool rescue_r2 = (t.anchor_mate == 0u);
    const uint8_t mate_rc = 1u - t.anchor_rc;

    const int32_t mlen = static_cast<int32_t>(rescue_r2 ? len2[pair_id] : len1[pair_id]);
    const uint8_t* mseq = (rescue_r2 ? seq2 : seq1) + (rescue_r2 ? off2[pair_id] : off1[pair_id]);
    const uint8_t* mpen = (rescue_r2 ? pen2 : pen1) + (rescue_r2 ? off2[pair_id] : off1[pair_id]);
    const int32_t contig_len = static_cast<int32_t>(idx.contig_lengths[t.tid]);

    // Dovetailing permits an overlapping mate to extend past the anchor,
    // never an entirely outward-facing pair. Restrict the offset search to
    // locations that can form a valid FR pair, even on long insert spans.
    int32_t w_start;
    const int right_limit = t.anchor_start + min(params.max_pe_span, contig_len - t.anchor_start);
    int32_t w_end = right_limit;
    if (t.anchor_rc == 0u) {
        w_start = params.dovetail ? max(t.anchor_end - params.max_pe_span, t.anchor_start - mlen + 1)
                                  : max(t.anchor_start, t.anchor_end - mlen);
    } else {
        w_start = t.anchor_end - params.max_pe_span;
        w_end = params.dovetail ? t.anchor_end + min(mlen - 1, right_limit - t.anchor_end)
                                : t.anchor_start + min(mlen, t.anchor_end - t.anchor_start);
    }
    if (params.no_overlap) {
        if (t.anchor_rc) w_end = min(w_end, t.anchor_start);
        else w_start = max(w_start, t.anchor_end);
    }
    w_start = max(w_start, 0);
    if (w_end - w_start < mlen || mlen <= 0 || mlen > MAX_WIN) {
        if (lane == 0u) probes[task_id] = RescueProbe{0, -1, SCORE_NEG_INF, 0, SCORE_NEG_INF};
        return;
    }

    const int32_t half_l = mlen >> 1;
    int32_t best_u = SCORE_NEG_INF;
    int32_t best_u_off = 0;
    int32_t next_u = SCORE_NEG_INF;
    int32_t next_u_off = 0;
    int32_t best_half_matches = -1;
    int32_t best_half_off = 0;
    uint8_t* wref = s_ref[warp_in_blk];
    RefAccessor ref;
    ref.init(idx, t.tid, w_start, w_end - w_start);
    // Compare 32 bases at a time in windows free of ambiguous reference bases.
    const bool word_parallel = params.word_parallel && ref.single_seg && mlen <= 512;
    const PackedRead mate{(rescue_r2 ? blocks2 : blocks1) + (rescue_r2 ? off2[pair_id] : off1[pair_id]) / 32 + pair_id,
                          mlen, mate_rc};
    BaseBlock* bases = s_mate[warp_in_blk];
    auto* planes = reinterpret_cast<uint2*>(wref);
    if (word_parallel && int(lane) < mate.size()) bases[lane] = mate.get(lane);
    for (int tile = 0; tile <= w_end - w_start - mlen; tile += MAX_WIN - mlen + 1) {
        const int32_t tile_len = min(MAX_WIN, w_end - w_start - tile);
        if (word_parallel) {
            for (int32_t i = lane; 32 * i < tile_len + 32; i += 32)
                planes[i] = reference_block(idx.ref4, ref.jbase + tile + 32 * i);
        } else {
            for (int32_t i = lane; i < tile_len; i += 32) wref[i] = ref.get(tile + i);
        }
        __syncwarp();
        for (int32_t o = lane; o <= tile_len - mlen; o += 32) {
            // Invalid offsets must not occupy both probe slots. With
            // dovetailing the admissible offsets can span disjoint ranges.
            if (params.min_pe_span || params.no_contain) {
                int fs, span;
                const int pos = w_start + tile + o;
                if (!check_pe_concordant(t.tid, t.anchor_start, t.anchor_end, t.anchor_rc,
                                         t.tid, pos, pos + mlen, mate_rc, params, fs, span)) continue;
            }
            int32_t sc = 0;
            int32_t m_left = 0, m_right = 0;
            int32_t ref_n = 0;
            if (word_parallel) {
                uint2 first = planes[o >> 5];
                for (int32_t i = 0; i < mate.size(); ++i) {
                    const uint2 next = planes[(o >> 5) + i + 1];
                    const uint32_t mism = mismatches(bases[i], __funnelshift_r(first.x, next.x, o & 31),
                                                     __funnelshift_r(first.y, next.y, o & 31));
                    sc -= mismatch_cost(bases[i], mism);
                    const uint32_t left = low_bits(half_l - 32 * i);
                    m_left += __popc(~mism & left);
                    m_right += __popc(~mism & low_bits(mlen - 32 * i) & ~left);
                    first = next;
                }
            } else for (int32_t i = 0; i < mlen; ++i) {
                uint8_t rb = read_base_oriented(mseq, mlen, i, mate_rc);
                uint8_t gb = wref[o + i];
                if (rb >= 4u || gb >= 4u) {
                    sc -= params.np_penalty;
                    ref_n += (gb >= 4u);
                } else if (rb != gb) {
                    sc -= static_cast<int32_t>(read_pen_oriented(mpen, mlen, i, mate_rc));
                } else {
                    sc += params.match_bonus;
                    if (i < half_l) ++m_left; else ++m_right;
                }
            }
            if (ref_n > mlen * 3 / 20) continue;
            if (sc > best_u) {
                next_u = best_u;
                next_u_off = best_u_off;
                best_u = sc;
                best_u_off = tile + o;
            } else if (sc > next_u) {
                next_u = sc;
                next_u_off = tile + o;
            }
            int32_t hm = max(m_left, m_right);
            if (hm > best_half_matches) {
                best_half_matches = hm;
                best_half_off = tile + o;
            }
        }
        __syncwarp();
    }

    // Reduce the two best ungapped hits and the best half-match diagonal for indels.
    for (int32_t delta = 16; delta > 0; delta >>= 1) {
        int32_t other_u = __shfl_down_sync(0xFFFFFFFFu, best_u, delta);
        int32_t other_uo = __shfl_down_sync(0xFFFFFFFFu, best_u_off, delta);
        int32_t other_n = __shfl_down_sync(0xFFFFFFFFu, next_u, delta);
        int32_t other_no = __shfl_down_sync(0xFFFFFFFFu, next_u_off, delta);
        if (other_u > best_u) {
            if (best_u > other_n) { other_n = best_u; other_no = best_u_off; }
            next_u = other_n; next_u_off = other_no;
            best_u = other_u; best_u_off = other_uo;
        } else if (other_u > next_u) {
            next_u = other_u; next_u_off = other_uo;
        }

        int32_t other_h = __shfl_down_sync(0xFFFFFFFFu, best_half_matches, delta);
        int32_t other_ho = __shfl_down_sync(0xFFFFFFFFu, best_half_off, delta);
        if (other_h > best_half_matches) { best_half_matches = other_h; best_half_off = other_ho; }
    }

    if (lane == 0u) {
        const bool second = abs(best_half_off - best_u_off) > 4 && best_half_matches >= half_l - 4;
        probes[task_id] = RescueProbe{w_start + best_u_off, second ? w_start + best_half_off : -1, best_u,
                                      w_start + next_u_off, next_u};
    }
}

// The window search uses a warp per task. Run traceback-free DP with one
// thread per task instead of leaving the other 31 lanes idle on every row.
__global__ void score_rescues_kernel(
    Bt2IndexDeviceView idx,
    DeviceAlignParams params,
    const uint32_t* __restrict__ active_ids,
    const uint32_t* __restrict__ off1, const uint16_t* __restrict__ len1,
    const uint8_t* __restrict__ seq1, const uint8_t* __restrict__ pen1,
    const uint32_t* __restrict__ off2, const uint16_t* __restrict__ len2,
    const uint8_t* __restrict__ seq2, const uint8_t* __restrict__ pen2,
    const BaseBlock* __restrict__ blocks1, const BaseBlock* __restrict__ blocks2,
    const RescueTask* __restrict__ tasks,
    uint32_t n_tasks,
    const RescueProbe* __restrict__ probes, RescueResult* __restrict__ results
) {
    const uint32_t task_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (task_id >= n_tasks) return;

    const auto probe = probes[task_id];
    if (probe.score == SCORE_NEG_INF) {
        results[task_id] = RescueResult{};
        return;
    }
    const RescueTask t = tasks[task_id];
    const uint32_t pair_id = active_ids[t.pair_idx];
    const bool rescue_r2 = (t.anchor_mate == 0u);
    const uint8_t mate_rc = 1u - t.anchor_rc;

    const int32_t mlen = static_cast<int32_t>(rescue_r2 ? len2[pair_id] : len1[pair_id]);
    const uint8_t* mseq = (rescue_r2 ? seq2 : seq1) + (rescue_r2 ? off2[pair_id] : off1[pair_id]);
    const uint8_t* mpen = (rescue_r2 ? pen2 : pen1) + (rescue_r2 ? off2[pair_id] : off1[pair_id]);

    const PackedRead mate{(rescue_r2 ? blocks2 : blocks1) + (rescue_r2 ? off2[pair_id] : off1[pair_id]) / 32 + pair_id,
                          mlen, mate_rc};
    const int min_score = bt2_min_score(mlen, params);
    const int gap_cost = min(params.rdg_open + params.rdg_ext, params.rfg_open + params.rfg_ext);
    // Bowtie2 keeps a placement of the mate only if it shares no cell with an
    // earlier one, whether or not that one paired with the anchor.
    struct Placement { int lo, hi, score; bool paired; } found[4];
    int n_found = 0;
    RescueResult best{};
    auto place = [&](int start, int span, int sc) {
        if (sc < min_score) return false;
        int fs, fsp;
        const bool paired = rescue_r2
            ? check_pe_concordant(t.tid, t.anchor_start, t.anchor_end, t.anchor_rc,
                                  t.tid, start, start + span, mate_rc, params, fs, fsp)
            : check_pe_concordant(t.tid, start, start + span, mate_rc,
                                  t.tid, t.anchor_start, t.anchor_end, t.anchor_rc, params, fs, fsp);
        found[n_found++] = Placement{min(start, start + span - mlen), max(start, start + span - mlen), sc, paired};
        return paired;
    };
    if (params.mode == 0 && probe.score > -gap_cost && probe.score >= min_score) {
        if (place(probe.start, mlen, probe.score))
            best = RescueResult{probe.start, int16_t(mlen), int16_t(probe.score), 1u};
    } else {
        auto extend = [&](int pos) {
            int start = 0, span = 0;
            uint32_t jbase = 0;
            const int sc = params.word_parallel && full_band(idx, t.tid, pos, mlen, jbase)
                ? score_packed(idx, params, mate, pos, jbase, start, span)
                : score_candidate(idx, params, mseq, mpen, mlen, mate_rc, t.tid, pos, start, span);
            if (place(start, span, sc) && (!best.valid || sc > best.score))
                best = RescueResult{start, int16_t(span), int16_t(sc), 1u};
        };
        extend(probe.start);
        if (probe.alternative >= 0) extend(probe.alternative);
    }
    // The two best ungapped placements can be distinct from those. Bowtie2
    // also drops one that a gap joins to a paired placement at a better
    // score. The first stands in for an extension that left the window and
    // the next competes with the pair for its MAPQ.
    const int starts[2] = {probe.start, probe.other}, scores[2] = {probe.score, probe.other_score};
    for (int i = 0; i < 2 && params.mode == 0 && !best.other_valid; ++i) {
        bool distinct = scores[i] >= min_score;
        for (int k = 0; k < n_found && distinct; ++k) {
            const Placement& f = found[k];
            const int joined = starts[i] > f.hi ? f.score - params.rdg_open - params.rdg_ext * (starts[i] - f.hi)
                                                : f.score - params.rfg_open - params.rfg_ext * (f.lo - starts[i]);
            distinct = (starts[i] < f.lo || starts[i] > f.hi) && !(f.paired && scores[i] <= joined);
        }
        if (!distinct || !place(starts[i], mlen, scores[i])) continue;
        if (!best.valid) {
            best = RescueResult{starts[i], int16_t(mlen), int16_t(scores[i]), 1u};
        } else {
            best.other_valid = 1u;
            best.other_start = starts[i];
            best.other_score = int16_t(scores[i]);
        }
    }
    results[task_id] = best;
}

// Return the single substituted base and its reference position as a key.
// The caller has already excluded gapped alignments and low-scoring reads.
__device__ int64_t substitution_key(const Bt2IndexDeviceView& idx, int tid, int start,
                                    const uint8_t* read, int len, uint8_t rc) {
    RefAccessor ref;
    ref.init(idx, tid, start, len);
    int64_t key = -1;
    for (int i = 0; i < len; ++i) {
        const uint8_t base = read_base_oriented(read, len, i, rc);
        const uint8_t genome = ref.get(i);
        if (base >= 4 || genome >= 4) return -1;
        if (base == genome) continue;
        if (key >= 0) return -1;
        key = 4LL * (start + i) + base;
    }
    return key;
}

// Final PE selection combining direct concordant pairs + rescued pairs -> MAPQ & AlignedFragment
__global__ void pe_select_final_kernel(
    Bt2IndexDeviceView idx,
    const uint32_t* __restrict__ off1, const uint8_t* __restrict__ seq1,
    const uint32_t* __restrict__ off2, const uint8_t* __restrict__ seq2,
    DeviceAlignParams params,
    const uint32_t* __restrict__ active_ids,
    uint32_t n_active,
    const uint16_t* __restrict__ len1,
    const uint16_t* __restrict__ len2,
    const ScoredCand* __restrict__ c1,
    const int32_t* __restrict__ n1,
    const ScoredCand* __restrict__ c2,
    const int32_t* __restrict__ n2,
    const RescueTask* __restrict__ tasks,
    const RescueResult* __restrict__ rescue_res,
    const uint32_t* __restrict__ task_offsets,
    const uint32_t* __restrict__ task_counts,
    AlignedFragment* __restrict__ frags,
    PairTrace* trace,
    uint32_t* __restrict__ stat_counters // [2]=seed_dp_mapped, [3]=unmapped, [4]=mate_rescued
) {
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_active) return;

    uint32_t p = active_ids[a];
    int32_t l1 = static_cast<int32_t>(len1[p]);
    int32_t l2 = static_cast<int32_t>(len2[p]);

    const ScoredCand* m1 = c1 + static_cast<uint64_t>(a) * MAX_CANDS_HARD;
    const ScoredCand* m2 = c2 + static_cast<uint64_t>(a) * MAX_CANDS_HARD;
    int32_t k1 = n1[a];
    int32_t k2 = n2[a];

    struct PairCand {
        int32_t tid;
        int32_t frag_start;
        int32_t frag_span;
        int32_t r1_5p;
        int32_t r2_5p;
        int32_t pair_score;
        uint8_t rc1;
        uint8_t rc2;
        uint8_t from_rescue;
    };

    // The best placement and the best distinct placement enter MAPQ.
    // Keep them online instead of materializing a 32-element pool per thread.
    // Both 5' coordinates matter, including two alternatives for a single mate.
    PairCand best{};
    best.pair_score = SCORE_NEG_INF;
    int32_t second_sc = SCORE_NEG_INF;
    uint32_t ties = 0;
    const int min1 = bt2_min_score(l1, params), min2 = bt2_min_score(l2, params);
    bool best_weak = false, second_weak = false, single_substitutions = false;
    // With the default mismatch penalties, Phred scores below 30 cost
    // two to four points. Custom scoring keeps the usual Bowtie2 rules.
    const bool standard = params.mode == 0 && params.default_penalties &&
                          params.np_penalty == 1 && !params.score_function;
    constexpr int low_quality_cost = 4;
    bool skipped_competitor = false;

    auto add_pair = [&](int32_t tid1, int32_t s1, int32_t e1, uint8_t rc1, int16_t sc1,
                        int32_t tid2, int32_t s2, int32_t e2, uint8_t rc2, int16_t sc2, uint8_t rescued) {
        int32_t fs, fsp;
        if (!check_pe_concordant(tid1, s1, e1, rc1, tid2, s2, e2, rc2,
                                 params, fs, fsp)) {
            return;
        }
        const int32_t psc = static_cast<int32_t>(sc1) + static_cast<int32_t>(sc2);
        // Search tightening can hide a nearly identical copy if a weaker
        // pair was seen first. Always keep alternatives within one
        // low-quality substitution of a perfect pair.
        if (params.mode == 0 && second_sc != SCORE_NEG_INF && psc < best.pair_score) {
            const int floor = second_sc + 3 * (best.pair_score - second_sc) / 4;
            const bool close = standard && best.pair_score == 0 && psc >= -low_quality_cost;
            if (!close && psc <= floor) {
                skipped_competitor |= psc > second_sc;
                return;
            }
        }
        const int32_t p1 = rc1 ? e1 : s1;
        const int32_t p2 = rc2 ? e2 : s2;
        const bool same = tid1 == best.tid && rc1 == best.rc1 && p1 == best.r1_5p && p2 == best.r2_5p;
        const bool weak = 2 * sc1 < min1 && 2 * sc2 < min2;
        if (psc > best.pair_score) {
            if (!same) {
                second_sc = best.pair_score;
                second_weak = best_weak;
            }
            ties = 1;
        } else {
            if (same) return;
            if (psc > second_sc) {
                second_sc = psc;
                second_weak = weak;
            } else if (psc == second_sc) {
                second_weak &= weak;
            }
            if (psc < best.pair_score) return;
            ++ties;
            if (((params.first_read + p) * 2654435761u + ties * 29u) % ties != 0u) return;
        }
        if (trace) trace[p] = PairTrace{int16_t(e1-s1), int16_t(e2-s2), sc1, sc2};
        best_weak = weak;
        // Under default scoring a single gap costs at least eight.
        single_substitutions = sc1 == -6 && sc2 == -6 && e1 - s1 == l1 && e2 - s2 == l2;
        best = PairCand{tid1, fs, fsp, p1, p2, psc, rc1, rc2, rescued};
    };

    // 1. Direct concordant pairs
    for (int32_t i = 0; i < k1; ++i) {
        for (int32_t j = 0; j < k2; ++j) {
            add_pair(m1[i].tid, m1[i].start, m1[i].start + m1[i].span, m1[i].rc, m1[i].score,
                     m2[j].tid, m2[j].start, m2[j].start + m2[j].span, m2[j].rc, m2[j].score, 0u);
        }
    }

    // 2. Rescued pairs
    uint32_t toff = task_offsets[a];
    uint32_t tcnt = task_counts[a];
    for (uint32_t ti = 0; ti < tcnt; ++ti) {
        const RescueResult& rr = rescue_res[toff + ti];
        if (!rr.valid) continue;
        const RescueTask& rt = tasks[toff + ti];
        auto add_rescued = [&](int32_t start, int32_t end, int16_t score) {
            if (rt.anchor_mate == 0u) {
                add_pair(rt.tid, rt.anchor_start, rt.anchor_end, rt.anchor_rc, rt.anchor_score,
                         rt.tid, start, end, 1u - rt.anchor_rc, score, 1u);
            } else {
                add_pair(rt.tid, start, end, 1u - rt.anchor_rc, score,
                         rt.tid, rt.anchor_start, rt.anchor_end, rt.anchor_rc, rt.anchor_score, 1u);
            }
        };
        add_rescued(rr.start, rr.start + rr.span, rr.score);
        if (rr.other_valid) add_rescued(rr.other_start, rr.other_start + (rt.anchor_mate == 0u ? l2 : l1), rr.other_score);
    }

    if (best.pair_score == SCORE_NEG_INF) {
        // --no-mixed --no-discordant: unmapped pair
        AlignedFragment f{};
        f.tid = -1;
        f.read_len = static_cast<uint16_t>(l1);
        frags[p] = f;
        atomicAdd(&stat_counters[3], 1u);
        return;
    }

    const bool has_second = second_sc != SCORE_NEG_INF;
    int min_p_sc = min1 + min2;
    const int max_p_sc = params.mode == 0 ? 0 : (l1 + l2) * params.match_bonus;
    int primary = best.pair_score;
    bool normalize = false;
    // A single low-quality mismatch can sharply reduce paired MAPQ even
    // when each mate independently supports the same fragment. Require
    // unique direct hits, no near match on either mate and a weak runner-up.
    auto clear_hit = [](const ScoredCand* hits, int count) {
        return count > 0 && !hits[0].sampled && (count == 1 || hits[1].score < -6);
    };
    if (standard && primary <= -2 && primary >= -low_quality_cost && has_second && second_weak &&
        !skipped_competitor && !best.from_rescue && clear_hit(m1, k1) && clear_hit(m2, k2) &&
        m1[0].score + m2[0].score == primary && (m1[0].score == 0 || m2[0].score == 0)) {
        const bool first = m1[0].score < 0;
        const auto& hit = first ? m1[0] : m2[0];
        // Ambiguous bases can incur the same penalty as a substitution.
        normalize = substitution_key(idx, hit.tid, hit.start, first ? seq1 + off1[p] : seq2 + off2[p],
                                     first ? l1 : l2, hit.rc) >= 0;
    }
    // A substitution confirmed by both overlapping mates can represent one
    // allele. Compare confidence relative to that allele only when the next
    // placement is weak on BOTH mates and well separated from the primary.
    // Preserve the score gap, the actual AS tags and the chosen placement.
    if (params.mode == 0 && params.default_penalties && single_substitutions &&
        has_second && second_weak && 2 * (primary - second_sc) > -min_p_sc) {
        const int start1 = best.r1_5p - (best.rc1 ? l1 : 0);
        const int start2 = best.r2_5p - (best.rc2 ? l2 : 0);
        if (start1 < start2 + l2 && start2 < start1 + l1) {
            const auto key = substitution_key(idx, best.tid, start1, seq1 + off1[p], l1, best.rc1);
            normalize = key >= 0 && key == substitution_key(idx, best.tid, start2, seq2 + off2[p], l2, best.rc2);
        }
    }
    if (normalize) {
        min_p_sc -= primary;
        second_sc -= primary;
        primary = 0;
    }
    uint8_t pair_mq = bt2_compute_mapq(primary, has_second, second_sc, min_p_sc, max_p_sc);
    // If both perfect-hit lists were sampled, neither mate can establish
    // uniqueness. Keep the alignment but report the confidence of a tie.
    if (params.mode == 0 && best.pair_score == 0 && k1 && k2 &&
        m1[0].score == 0 && m2[0].score == 0 && m1[0].sampled && m2[0].sampled)
        pair_mq = 1;

    AlignedFragment f{};
    f.tid = best.tid;
    f.start = best.frag_start;
    f.span = best.frag_span;
    f.r1_5p = best.r1_5p;
    f.r2_5p = best.r2_5p;
    f.extra = abs(f.r1_5p - f.r2_5p) - f.span;
    f.score = static_cast<int16_t>(max(-32000, min(32000, best.pair_score)));
    f.mapq_min = pair_mq;
    f.mapq_max = pair_mq;
    f.flags = FRAG_MAPPED | (best.rc1 ? FRAG_REVERSE : 0u) | (best.rc2 ? FRAG_R2_REVERSE : 0u);
    f.read_len = static_cast<uint16_t>(l1);
    frags[p] = f;

    atomicAdd(&stat_counters[2], 1u);
    if (best.from_rescue) atomicAdd(&stat_counters[4], 1u);
}

// ============================================================================
// Helper: Build DeviceAlignParams & Optional SAM Emission
// ============================================================================
DeviceAlignParams make_device_params(const AlignConfig& cfg, bool paired) {
    DeviceAlignParams p{};
    p.mode = (cfg.mode == AlignMode::Local) ? 1 : 0;
    p.paired = paired;
    p.dense_pairs = paired && cfg.mode == AlignMode::EndToEnd && cfg.preset == AlignPreset::VerySensitive;
    p.default_penalties = cfg.mismatch_max == 6 && cfg.mismatch_min == 2 &&
                          cfg.rdg_open == 5 && cfg.rdg_ext == 3 && cfg.rfg_open == 5 && cfg.rfg_ext == 3;
    p.word_parallel = cfg.mode == AlignMode::EndToEnd && cfg.mismatch_max <= MAX_BLOCK_COST &&
                      cfg.np_penalty >= 0 && cfg.np_penalty <= MAX_BLOCK_COST;
    p.match_bonus = cfg.match_bonus;
    p.np_penalty = cfg.np_penalty;
    p.rdg_open = cfg.rdg_open;
    p.rdg_ext = cfg.rdg_ext;
    p.rfg_open = cfg.rfg_open;
    p.rfg_ext = cfg.rfg_ext;
    p.gbar = cfg.gbar;
    p.seed_len = (cfg.seed_len > 0) ? cfg.seed_len : 22;
    p.seed_ival_const = static_cast<float>(cfg.seed_ival_const);
    p.seed_ival_coeff = static_cast<float>(cfg.seed_ival_coeff);
    p.max_cands = (cfg.max_cands_per_read > 0) ? cfg.max_cands_per_read : 40;
    p.max_rescue_anchors = (cfg.max_rescue_anchors > 0) ? cfg.max_rescue_anchors : 12;
    p.min_pe_span = cfg.min_pe_span_bp;
    p.max_pe_span = cfg.max_pe_span_bp;
    p.dovetail = cfg.dovetail;
    p.no_overlap = cfg.no_overlap;
    p.no_contain = cfg.no_contain;
    p.one_mismatch_seed = cfg.one_mismatch_seed;
    p.no_fw = cfg.no_fw;
    p.no_rc = cfg.no_rc;
    p.n_function = cfg.n_function;
    p.n_intercept = cfg.n_intercept;
    p.n_slope = cfg.n_slope;
    p.score_function = cfg.score_function;
    p.score_intercept = cfg.score_intercept;
    p.score_slope = cfg.score_slope;
    return p;
}

} // namespace

// ============================================================================
// Single-End GPU Aligner Driver (Double-Buffered I/O + GPU Pipeline)
// ============================================================================
void align_single_end_gpu(
    const Bt2Index& index,
    const std::vector<std::string>& fastq_paths,
    const AlignConfig& cfg,
    std::vector<AlignedFragment>& out_fragments,
    AlignStats& stats,
    std::vector<uint32_t>* duplicate_scores
) {
    FastqPipeline input(cfg, fastq_paths);
    align_fastq_gpu(index, input, cfg, out_fragments, stats, duplicate_scores);
}

static void align_single_batches(const Bt2Index& index, FastqPipeline& input, const AlignConfig& cfg,
                                 std::vector<AlignedFragment>& out_fragments, AlignStats& stats,
                                 std::vector<uint32_t>* duplicate_scores, FragmentStore* device) {
    stats = AlignStats{};
    AlignmentTimer timer{stats.align_time_s};
    StageTimer profile{cfg.profile};
    const uint32_t B = input.capacity();
    DeviceAlignParams dparams = make_device_params(cfg, input.paired());
    const Bt2IndexDeviceView d_idx = index.device_view();
    SamWriter sam(index, cfg);

    PackedReads packed;
    DeviceBuffer<ScoredCand> candidates(size_t(B) * MAX_CANDS_HARD);
    DeviceBuffer<int32_t> counts(B);
    DeviceBuffer<ExactResult> d_exact(B);
    DeviceBuffer<AlignedFragment> d_frags(B);
    DeviceBuffer<uint32_t> d_active_ids(B), d_active_cnt(1), d_order(B), d_stats(8);
    PlacementQueue placements(B, profile, dparams.word_parallel);
    auto* d_seeds = placements.seeds();
    cuda_check(cudaMemset(d_stats, 0, 8 * sizeof(uint32_t)), "memset d_stats");

    std::vector<AlignedFragment> h_frags(device && !cfg.emit_sam ? 0 : B);
    StreamWaiter counter;
    BatchUploader uploads(input, !device || cfg.emit_sam || cfg.profile, stats.io_time_s, profile);
    while (auto* batch = uploads.next()) {
        const uint32_t cur_n = batch->count;
        dparams.first_read = static_cast<uint32_t>(stats.total_input) + cfg.tie_seed;
        const auto& reads = batch->first;
        cuda_check(cudaMemset(d_active_cnt, 0, sizeof(uint32_t)), "zero active_cnt");

        constexpr uint32_t TPB = 256;
        uint32_t grid = (cur_n + TPB - 1) / TPB;

        profile.finish(0);
        // Stage 1: exact match + paralog certification
        stage1_exact_kernel<<<grid, TPB>>>(d_idx, dparams, reads.offsets, reads.lengths, reads.seq, cur_n, d_exact);
        se_finalize_stage1_kernel<<<grid, TPB>>>(dparams, reads.pen, reads.offsets, d_exact, reads.lengths, cur_n, d_frags, d_active_ids, d_active_cnt, d_stats);

        const uint32_t n_active = counter.read(d_active_cnt);

        // Stages 2-4 on active reads only
        profile.finish(1);
        if (n_active > 0) {
            uint64_t total_seeds = static_cast<uint64_t>(n_active) * MAX_SEEDS_TOTAL;
            uint32_t seed_grid = static_cast<uint32_t>((total_seeds + TPB - 1) / TPB);
            cuda_check(cudaMemset(d_stats + 5, 0, 2 * sizeof(uint32_t)), "reset seed queues");
            stage2_seed_lookup_kernel<<<seed_grid, TPB>>>(
                d_idx, dparams, d_active_ids, n_active, reads.offsets, reads.lengths, reads.seq, d_order, d_stats + 5, d_seeds
            );

            profile.finish(2);
            uint32_t act_grid = (n_active + 127) / 128;
            placements.score(d_idx, dparams, reads, packed, d_active_ids, n_active, d_exact,
                             d_order, d_seeds, candidates, counts);
            se_select_kernel<<<act_grid, 128>>>(dparams, d_active_ids, n_active, reads.lengths, d_exact,
                d_order, d_seeds, candidates, counts, d_frags, d_stats);
            profile.finish(3);
        }

        cuda_check(cudaGetLastError(), "SE align kernels");
        if (!h_frags.empty()) cuda_check(cudaMemcpy(h_frags.data(), d_frags, cur_n * sizeof(AlignedFragment), cudaMemcpyDeviceToHost), "D2H frags");

        const auto& b = batch->host->first; // stale unless uploads are synchronous
        if (cfg.emit_sam) sam.write(b, h_frags);
        if (device) device->append(d_frags, cur_n, reads.quality_sums ? reads.quality_sums.get() : b.quality_sums.data());

        // Collect mapped fragments (unmapped stay counted in stats)
        if (!device && !cfg.sam_only) for (uint32_t i = 0; i < cur_n; ++i) {
            if (h_frags[i].tid >= 0) {
                if (duplicate_scores) duplicate_scores->push_back(b.quality_sums[i]);
                out_fragments.push_back(h_frags[i]);
            }
        }
        stats.total_input += cur_n;
    }

    uint32_t h_stats[8] = {0};
    cuda_check(cudaMemcpy(h_stats, d_stats, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H stats");
    stats.unique_exact_fast = h_stats[0];
    stats.multi_exact_fast  = h_stats[1];
    stats.seed_dp_mapped    = h_stats[2];
    stats.unmapped          = h_stats[3];
    stats.mapped_fragments  = stats.total_input - stats.unmapped;

    sam.close();
}

// ============================================================================
// Paired-End GPU Aligner Driver (Parallel R1/R2 I/O + Double-Buffered GPU)
// ============================================================================
void align_paired_end_gpu(
    const Bt2Index& index,
    const std::vector<std::string>& r1_paths,
    const std::vector<std::string>& r2_paths,
    const AlignConfig& cfg,
    std::vector<AlignedFragment>& out_fragments,
    AlignStats& stats,
    std::vector<uint32_t>* duplicate_scores
) {
    FastqPipeline input(cfg, r1_paths, r2_paths);
    align_fastq_gpu(index, input, cfg, out_fragments, stats, duplicate_scores);
}

static void align_paired_batches(const Bt2Index& index, FastqPipeline& input, const AlignConfig& cfg,
                                 std::vector<AlignedFragment>& out_fragments, AlignStats& stats,
                                 std::vector<uint32_t>* duplicate_scores, FragmentStore* device) {
    stats = AlignStats{};
    AlignmentTimer timer{stats.align_time_s};
    StageTimer profile{cfg.profile};
    const uint32_t B = input.capacity();
    DeviceAlignParams dparams = make_device_params(cfg, input.paired());
    const Bt2IndexDeviceView d_idx = index.device_view();
    SamWriter sam(index, cfg);
    DeviceBuffer<PairTrace> d_trace(cfg.emit_sam ? B : 0);
    std::vector<PairTrace> trace(cfg.emit_sam ? B : 0);
    PackedReads packed1, packed2;
    DeviceBuffer<ExactResult> d_ex1(B), d_ex2(B);
    DeviceBuffer<AlignedFragment> d_frags(B);
    DeviceBuffer<uint32_t> d_active_ids(B), d_active_cnt(1), d_order(B), d_stats(8);
    PlacementQueue placements(B, profile, dparams.word_parallel);
    auto* d_seeds = placements.seeds();
    const size_t candidates = static_cast<size_t>(B) * MAX_CANDS_HARD;
    DeviceBuffer<ScoredCand> d_cands1(candidates), d_cands2(candidates);
    DeviceBuffer<int32_t> d_nc1(B), d_nc2(B);

    // Capacity must cover every anchor. Dropping a partially fitting allocation
    // left uninitialized tasks visible to the rescue kernel on repetitive data.
    const uint32_t max_tasks = B * std::min(dparams.max_rescue_anchors, MAX_RESCUE_PER_PAIR);
    DeviceBuffer<RescueTask> d_tasks(max_tasks);
    auto* d_probes = placements.probes();
    auto* d_rescue_res = placements.results(max_tasks);
    DeviceBuffer<uint32_t> d_task_off(B), d_task_cnt(B), d_total_tasks(1);
    cuda_check(cudaMemset(d_stats, 0, 8 * sizeof(uint32_t)), "memset d_stats");

    std::vector<AlignedFragment> h_frags(device && !cfg.emit_sam ? 0 : B);
    StreamWaiter counter;
    BatchUploader uploads(input, !device || cfg.emit_sam || cfg.profile, stats.io_time_s, profile);
    while (auto* batch = uploads.next()) {
        const uint32_t cur_n = batch->count;
        dparams.first_read = static_cast<uint32_t>(stats.total_input) + cfg.tie_seed;
        const auto& mate1 = batch->first;
        const auto& mate2 = batch->second;
        // FR pairing flips the strand restrictions on the second mate.
        auto mate2_params = dparams;
        std::swap(mate2_params.no_fw, mate2_params.no_rc);
        cuda_check(cudaMemset(d_active_cnt, 0, sizeof(uint32_t)), "zero active_cnt");

        constexpr uint32_t TPB = 256;
        uint32_t grid = (cur_n + TPB - 1) / TPB;

        profile.finish(0);
        // Stage 1: Exact match for both mates + fast concordant finalization
        stage1_exact_kernel<<<grid, TPB>>>(d_idx, dparams, mate1.offsets, mate1.lengths, mate1.seq, cur_n, d_ex1);
        stage1_exact_kernel<<<grid, TPB>>>(d_idx, mate2_params, mate2.offsets, mate2.lengths, mate2.seq, cur_n, d_ex2);
        pe_finalize_stage1_kernel<<<grid, TPB>>>(
            d_ex1, d_ex2, mate1.lengths, mate2.lengths, dparams, cur_n, d_frags, d_active_ids, d_active_cnt, d_trace, d_stats
        );

        const uint32_t n_active = counter.read(d_active_cnt);

        profile.finish(1);
        if (n_active > 0) {
            // Reuse the same seed buffer for both mates, saving 128 MiB/batch.
            uint64_t total_seeds = static_cast<uint64_t>(n_active) * MAX_SEEDS_TOTAL;
            uint32_t seed_grid = static_cast<uint32_t>((total_seeds + TPB - 1) / TPB);
            cuda_check(cudaMemset(d_stats + 5, 0, 2 * sizeof(uint32_t)), "reset seed queues");
            stage2_seed_lookup_kernel<<<seed_grid, TPB>>>(
                d_idx, dparams, d_active_ids, n_active, mate1.offsets, mate1.lengths, mate1.seq, d_order, d_stats + 5, d_seeds
            );
            profile.finish(2);
            uint32_t act_grid = (n_active + 127) / 128;
            placements.score(d_idx, dparams, mate1, packed1, d_active_ids, n_active, d_ex1,
                             d_order, d_seeds, d_cands1, d_nc1);
            rank_mates_kernel<<<act_grid, 128>>>(d_active_ids, n_active, d_ex1, d_cands1, d_nc1);
            profile.finish(3);
            cuda_check(cudaMemset(d_stats + 5, 0, 2 * sizeof(uint32_t)), "reset seed queues");
            stage2_seed_lookup_kernel<<<seed_grid, TPB>>>(
                d_idx, mate2_params, d_active_ids, n_active, mate2.offsets, mate2.lengths, mate2.seq, d_order, d_stats + 5, d_seeds
            );
            profile.finish(2);
            placements.score(d_idx, dparams, mate2, packed2, d_active_ids, n_active, d_ex2,
                             d_order, d_seeds, d_cands2, d_nc2);
            rank_mates_kernel<<<act_grid, 128>>>(d_active_ids, n_active, d_ex2, d_cands2, d_nc2);
            profile.finish(3);
            // Stage 4a: Queue unmatched anchors for warp-cooperative mate rescue
            cuda_check(cudaMemset(d_total_tasks, 0, sizeof(uint32_t)), "zero total_tasks");
            pe_queue_rescue_kernel<<<(n_active + TPB - 1) / TPB, TPB>>>(
                dparams, n_active, d_cands1, d_nc1, d_cands2, d_nc2,
                d_tasks, d_task_off, d_task_cnt, d_total_tasks
            );

            const uint32_t n_tasks = counter.read(d_total_tasks);

            // Stage 4b: Warp-cooperative mate rescue
            if (n_tasks > 0) {
                constexpr uint32_t WARPS_PER_BLK = 4;
                uint32_t r_grid = (n_tasks + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
                pe_mate_rescue_warp_kernel<<<r_grid, WARPS_PER_BLK * 32>>>(
                    d_idx, dparams, d_active_ids,
                    mate1.offsets, mate1.lengths, mate1.seq, mate1.pen,
                    mate2.offsets, mate2.lengths, mate2.seq, mate2.pen,
                    packed1.get(), packed2.get(),
                    d_tasks, n_tasks, d_probes
                );
                score_rescues_kernel<<<(n_tasks + 127) / 128, 128>>>(
                    d_idx, dparams, d_active_ids,
                    mate1.offsets, mate1.lengths, mate1.seq, mate1.pen,
                    mate2.offsets, mate2.lengths, mate2.seq, mate2.pen,
                    packed1.get(), packed2.get(),
                    d_tasks, n_tasks, d_probes, d_rescue_res
                );
            }

            // Stage 5: Final PE concordant pair selection & MAPQ
            pe_select_final_kernel<<<(n_active + TPB - 1) / TPB, TPB>>>(
                d_idx, mate1.offsets, mate1.seq, mate2.offsets, mate2.seq,
                dparams, d_active_ids, n_active, mate1.lengths, mate2.lengths,
                d_cands1, d_nc1, d_cands2, d_nc2,
                d_tasks, d_rescue_res, d_task_off, d_task_cnt,
                d_frags, d_trace, d_stats
            );
            profile.finish(4);
        }

        cuda_check(cudaGetLastError(), "PE align kernels");
        if (!h_frags.empty()) cuda_check(cudaMemcpy(h_frags.data(), d_frags, cur_n * sizeof(AlignedFragment), cudaMemcpyDeviceToHost), "D2H PE frags");

        const auto& r1 = batch->host->first; // stale unless uploads are synchronous
        const auto& r2 = batch->host->second;
        if (cfg.emit_sam) {
            cuda_check(cudaMemcpy(trace.data(), d_trace.get(), cur_n * sizeof(PairTrace), cudaMemcpyDeviceToHost), "pair SAM details");
            sam.write(r1, h_frags, &r2, trace.data());
        }
        if (device) device->append(d_frags, cur_n, mate1.quality_sums ? mate1.quality_sums.get() : r1.quality_sums.data(),
                                   mate2.quality_sums ? mate2.quality_sums.get() : r2.quality_sums.data());
        if (!device && !cfg.sam_only) for (uint32_t i = 0; i < cur_n; ++i) {
            if (h_frags[i].tid >= 0) {
                if (duplicate_scores) duplicate_scores->push_back(uint32_t(r1.quality_sums[i]) + r2.quality_sums[i]);
                out_fragments.push_back(h_frags[i]);
            }
        }
        stats.total_input += cur_n;
    }

    uint32_t h_stats[8] = {0};
    cuda_check(cudaMemcpy(h_stats, d_stats, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H PE stats");
    stats.unique_exact_fast = h_stats[0];
    stats.seed_dp_mapped    = h_stats[2];
    stats.unmapped          = h_stats[3];
    stats.mate_rescued      = h_stats[4];
    sam.close();
    stats.mapped_fragments  = stats.total_input - stats.unmapped;
}

void align_fastq_gpu(const Bt2Index& index, FastqPipeline& input, const AlignConfig& cfg,
                     std::vector<AlignedFragment>& fragments, AlignStats& stats,
                     std::vector<uint32_t>* qualities, FragmentStore* device) {
    if (input.paired()) align_paired_batches(index, input, cfg, fragments, stats, qualities, device);
    else align_single_batches(index, input, cfg, fragments, stats, qualities, device);
}

} // namespace nvichip
