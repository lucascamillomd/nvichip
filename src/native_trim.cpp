#include "native_trim.hpp"
#include "dup_bloom_gpu.hpp"
#include "gzip_blocks.hpp"
#include "known_adapters.hpp"
#include "nvichip/mapped_file.hpp"
#include "version.hpp"

#include <zlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace nvichip {

extern "C" DupBloom* nvichip_try_create_gpu_dup_bloom() noexcept __attribute__((weak));

namespace {

constexpr size_t MAX_READ_LEN = 512;
constexpr size_t STREAM_BUF_SIZE = 16 * 1024 * 1024;
constexpr uint8_t INVALID_BASE = 255;

constexpr int PASS_FILTER = 0;
constexpr int FAIL_N_BASE = 12;
constexpr int FAIL_LENGTH = 16;
constexpr int FAIL_TOO_LONG = 17;
constexpr int FAIL_QUALITY = 20;
constexpr int FAIL_ADAPTER_DIMER = 28;
constexpr int FILTER_RESULT_TYPES = 32;

constexpr int INSERT_SIZE_MAX = 512;
constexpr int OVERLAP_REQUIRE = 30;
constexpr int OVERLAP_DIFF_LIMIT = 5;
constexpr double OVERLAP_DIFF_PERCENT_LIMIT = 0.20;
constexpr int COMPLETE_COMPARE_REQUIRE = 50;
constexpr int POLY_G_MIN_LEN = 10;
constexpr int DIMER_MAX_LEN = 2;
constexpr int QUALIFIED_PHRED_ASCII = 33 + 15; // '0'
constexpr int UNQUALIFIED_PERCENT_LIMIT = 40;
constexpr int N_BASE_LIMIT = 5;

constexpr size_t MAX_ADAPTER_REC = 20000;
constexpr size_t LOW_COMPLEXITY_SKIP = 5000;

// ---------------------------------------------------------------------------
// CPU fallback for exact fastp 1.3.6 1 GiB 2-table Bloom filter.
// Anonymous mmap pages are demand-zeroed by the OS without a 1 GiB memset.
// ---------------------------------------------------------------------------
class CpuDupBloom final : public DupBloom {
public:
    static constexpr size_t TABLE_BYTES = 1ULL << 29; // 512 MiB = 2^32 bits
    static constexpr size_t TOTAL_BYTES = 2 * TABLE_BYTES;

    CpuDupBloom() {
        void* p = mmap(nullptr, TOTAL_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("Cannot allocate duplication Bloom filter");
        bits_ = static_cast<uint8_t*>(p);
    }
    ~CpuDupBloom() override {
        if (bits_) munmap(bits_, TOTAL_BYTES);
    }

    void add_batch(const DupHashPair* hashes, size_t count) override {
        uint8_t* b0 = bits_;
        uint8_t* b1 = bits_ + TABLE_BYTES;
        uint64_t dups = 0;
        if (count >= 4096) {
            // Two-phase race-free parallel insert matching GpuDupBloom:
            // Phase 1 sets bits0 (and bits1 for unique !had0 winners); Phase 2 checks bits1 for had0 candidates.
            deferred_.resize(count);
            std::atomic<size_t> n_def{0};
            #pragma omp parallel
            {
                std::vector<uint32_t> loc;
                loc.reserve(count / 8 + 64);
                #pragma omp for schedule(static)
                for (size_t i = 0; i < count; ++i) {
                    if (i + 16 < count) {
                        __builtin_prefetch(&b0[hashes[i + 16].h0 >> 3], 1, 0);
                        __builtin_prefetch(&b1[hashes[i + 16].h1 >> 3], 1, 0);
                    }
                    const uint32_t h0 = hashes[i].h0;
                    const uint32_t h1 = hashes[i].h1;
                    const uint8_t m0 = static_cast<uint8_t>(1u << (h0 & 7u));
                    const uint8_t prev0 = __atomic_fetch_or(&b0[h0 >> 3], m0, __ATOMIC_RELAXED);
                    if ((prev0 & m0) == 0) {
                        const uint8_t m1 = static_cast<uint8_t>(1u << (h1 & 7u));
                        __atomic_fetch_or(&b1[h1 >> 3], m1, __ATOMIC_RELAXED);
                    } else {
                        loc.push_back(h1);
                    }
                }
                if (!loc.empty()) {
                    const size_t base = n_def.fetch_add(loc.size(), std::memory_order_relaxed);
                    std::memcpy(deferred_.data() + base, loc.data(), loc.size() * sizeof(uint32_t));
                }
            }
            const size_t nd = n_def.load(std::memory_order_relaxed);
            #pragma omp parallel for schedule(static) reduction(+:dups)
            for (size_t i = 0; i < nd; ++i) {
                if (i + 16 < nd) __builtin_prefetch(&b1[deferred_[i + 16] >> 3], 1, 0);
                const uint32_t h1 = deferred_[i];
                const uint8_t m1 = static_cast<uint8_t>(1u << (h1 & 7u));
                const uint8_t prev1 = __atomic_fetch_or(&b1[h1 >> 3], m1, __ATOMIC_RELAXED);
                dups += static_cast<uint64_t>((prev1 & m1) != 0);
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                const uint32_t h0 = hashes[i].h0;
                const uint32_t h1 = hashes[i].h1;
                const uint8_t m0 = static_cast<uint8_t>(1u << (h0 & 7u));
                const uint8_t m1 = static_cast<uint8_t>(1u << (h1 & 7u));
                uint8_t& c0 = b0[h0 >> 3];
                uint8_t& c1 = b1[h1 >> 3];
                const bool had0 = (c0 & m0) != 0;
                const bool had1 = (c1 & m1) != 0;
                c0 |= m0;
                c1 |= m1;
                dups += static_cast<uint64_t>(had0 && had1);
            }
        }
        total_ += count;
        dups_ += dups;
    }

    void reset() override {
        if (bits_ && total_ > 0) {
            if (madvise(bits_, TOTAL_BYTES, MADV_DONTNEED) != 0) {
                std::memset(bits_, 0, TOTAL_BYTES);
            }
        }
        total_ = 0;
        dups_ = 0;
    }

    uint64_t total_reads() const override { return total_; }
    uint64_t duplicate_reads() const override { return dups_; }

private:
    uint8_t* bits_ = nullptr;
    FastVec<uint32_t> deferred_;
    uint64_t total_ = 0;
    uint64_t dups_ = 0;
};

struct DupHashTables {
    // 520 entries (last 8 wrap 0..7) so 8-lane AVX2 loads never cross the table end.
    alignas(32) uint32_t prime0[520]{};
    alignas(32) uint32_t prime1[520]{};
    // Prefix sums of prime[pos & 511] * pos for pos in [0, 1024), eliminating per-base
    // position additions from the inner SIMD hash loop via exact mod-2^32 distributivity.
    uint32_t pos_sum0[1025]{};
    uint32_t pos_sum1[1025]{};
    uint8_t base_val[256]{};

    DupHashTables() {
        // Exact fastp 1.3.6 Duplicate::initPrimeArrays() for mBufNum=2, PRIME_ARRAY_LEN=512.
        uint64_t number = 10000;
        size_t count = 0;
        while (count < 1024) {
            ++number;
            bool is_prime = true;
            const uint64_t lim = static_cast<uint64_t>(std::sqrt(static_cast<double>(number)));
            for (uint64_t d = 2; d <= lim; ++d) {
                if (number % d == 0) { is_prime = false; break; }
            }
            if (is_prime) {
                if ((count & 1u) == 0u) prime0[count >> 1] = static_cast<uint32_t>(number);
                else prime1[count >> 1] = static_cast<uint32_t>(number);
                ++count;
                number += 10000;
            }
        }
        for (int i = 0; i < 8; ++i) {
            prime0[512 + i] = prime0[i];
            prime1[512 + i] = prime1[i];
        }
        pos_sum0[0] = 0;
        pos_sum1[0] = 0;
        for (uint32_t pos = 0; pos < 1024; ++pos) {
            pos_sum0[pos + 1] = pos_sum0[pos] + prime0[pos & 511u] * pos;
            pos_sum1[pos + 1] = pos_sum1[pos] + prime1[pos & 511u] * pos;
        }
        std::fill_n(base_val, 256, uint8_t{13});
        base_val['A'] = 7;
        base_val['C'] = 74;
        base_val['G'] = 31;
        base_val['T'] = 222;
    }
};

const DupHashTables& dup_tables() {
    static const DupHashTables t;
    return t;
}

#ifdef __AVX2__
inline uint32_t hsum32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<uint32_t>(_mm_cvtsi128_si32(s));
}
#endif

inline void dup_hash_accumulate(const char* seq, uint32_t len, uint32_t pos_offset,
                                uint32_t& h0, uint32_t& h1) {
    const auto& tbl = dup_tables();
    const uint32_t* p0 = tbl.prime0;
    const uint32_t* p1 = tbl.prime1;
    const uint8_t* bv = tbl.base_val;
    uint32_t s0 = h0, s1 = h1;
    uint32_t i = 0;

#ifdef __AVX2__
    if (len >= 16) {
        auto acc0 = _mm256_setzero_si256();
        auto acc1 = _mm256_setzero_si256();

        auto accum8 = [&](__m128i bytes8, uint32_t base_pos) {
            const auto bv32 = _mm256_cvtepu8_epi32(bytes8);
            const uint32_t idx = base_pos & 511u;
            const auto vp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + idx));
            const auto vp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + idx));
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(vp0, bv32));
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(vp1, bv32));
        };

        if (len >= 32) {
            const auto vA = _mm256_set1_epi8('A');
            const auto vC = _mm256_set1_epi8('C');
            const auto vG = _mm256_set1_epi8('G');
            const auto vT = _mm256_set1_epi8('T');
            const auto cOther = _mm256_set1_epi8(13);
            const auto cA = _mm256_set1_epi8(7);
            const auto cC = _mm256_set1_epi8(74);
            const auto cG = _mm256_set1_epi8(31);
            const auto cT = _mm256_set1_epi8(static_cast<char>(222));
            for (; i + 32 <= len; i += 32) {
                const auto sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + i));
                auto mapped = cOther;
                mapped = _mm256_blendv_epi8(mapped, cA, _mm256_cmpeq_epi8(sv, vA));
                mapped = _mm256_blendv_epi8(mapped, cC, _mm256_cmpeq_epi8(sv, vC));
                mapped = _mm256_blendv_epi8(mapped, cG, _mm256_cmpeq_epi8(sv, vG));
                mapped = _mm256_blendv_epi8(mapped, cT, _mm256_cmpeq_epi8(sv, vT));
                const __m128i lo = _mm256_castsi256_si128(mapped);
                const __m128i hi = _mm256_extracti128_si256(mapped, 1);
                accum8(lo, pos_offset + i);
                accum8(_mm_srli_si128(lo, 8), pos_offset + i + 8);
                accum8(hi, pos_offset + i + 16);
                accum8(_mm_srli_si128(hi, 8), pos_offset + i + 24);
            }
        }
        if (i + 16 <= len) {
            const auto sv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(seq + i));
            auto mapped = _mm_set1_epi8(13);
            mapped = _mm_blendv_epi8(mapped, _mm_set1_epi8(7), _mm_cmpeq_epi8(sv, _mm_set1_epi8('A')));
            mapped = _mm_blendv_epi8(mapped, _mm_set1_epi8(74), _mm_cmpeq_epi8(sv, _mm_set1_epi8('C')));
            mapped = _mm_blendv_epi8(mapped, _mm_set1_epi8(31), _mm_cmpeq_epi8(sv, _mm_set1_epi8('G')));
            mapped = _mm_blendv_epi8(mapped, _mm_set1_epi8(static_cast<char>(222)), _mm_cmpeq_epi8(sv, _mm_set1_epi8('T')));
            accum8(mapped, pos_offset + i);
            accum8(_mm_srli_si128(mapped, 8), pos_offset + i + 8);
            i += 16;
        }
        s0 += hsum32_avx2(acc0);
        s1 += hsum32_avx2(acc1);
    }
#endif
    for (; i < len; ++i) {
        const uint32_t pos = pos_offset + i;
        const uint32_t val = static_cast<uint32_t>(bv[static_cast<uint8_t>(seq[i])]);
        const uint32_t idx = pos & 511u;
        s0 += p0[idx] * val;
        s1 += p1[idx] * val;
    }
    s0 += tbl.pos_sum0[pos_offset + len] - tbl.pos_sum0[pos_offset];
    s1 += tbl.pos_sum1[pos_offset + len] - tbl.pos_sum1[pos_offset];
    h0 = s0;
    h1 = s1;
}

// ---------------------------------------------------------------------------
// Fast raw FASTQ record reader (zero-copy mmap / single-member libdeflate /
// parallel multi-member GzipBlocks / strict multi-member zlib fallback).
// ---------------------------------------------------------------------------
struct RawRec {
    const char* hdr;
    const char* seq;
    const char* sep;
    const char* qual;
    uint32_t hdr_len;
    uint32_t seq_len;
    uint32_t sep_len;
    uint32_t qual_len;
};

struct GzipStreamState {
    z_stream stream{};
    std::vector<Bytef> compressed;
    bool member_done = false;

    GzipStreamState() : compressed(1 << 20) {
        if (inflateInit2(&stream, 16 + MAX_WBITS) != Z_OK)
            throw std::runtime_error("Cannot initialize gzip decoder");
    }
    GzipStreamState(const GzipStreamState&) = delete;
    GzipStreamState& operator=(const GzipStreamState&) = delete;
    ~GzipStreamState() { inflateEnd(&stream); }
};

// Parse complete 4-line FASTQ records out of [pos, end) in a single AVX2 pass.
// Advances pos past the last complete record.
inline size_t parse_records_span(const char* base, size_t& pos, size_t end,
                                 FastVec<RawRec>& out, size_t max_records, bool at_eof,
                                 const std::string& path, uint64_t& record_no) {
    if (max_records == 0 || pos >= end) return 0;
    const size_t start_size = out.size();
    const char* p = base + pos;
    const char* const e = base + end;
    const char* line_start = p;
    const char* rec_start = p;
    RawRec cur{};
    int field = 0;

    auto finish_line = [&](const char* nl) -> bool {
        uint32_t llen = static_cast<uint32_t>(nl - line_start);
        if (llen && nl[-1] == '\r') --llen;
        switch (field) {
            case 0: cur.hdr = line_start; cur.hdr_len = llen; break;
            case 1: cur.seq = line_start; cur.seq_len = llen; break;
            case 2: cur.sep = line_start; cur.sep_len = llen; break;
            default: cur.qual = line_start; cur.qual_len = llen; break;
        }
        line_start = (nl < e) ? (nl + 1) : e;
        if (++field == 4) {
            out.push_back(cur);
            ++record_no;
            field = 0;
            rec_start = line_start;
            return (out.size() - start_size) >= max_records;
        }
        return false;
    };

#ifdef __AVX2__
    const auto vnl = _mm256_set1_epi8('\n');
    for (; p + 32 <= e; p += 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vnl)));
        while (m) {
            const char* nl = p + __builtin_ctz(m);
            m &= m - 1u;
            if (finish_line(nl)) {
                pos = static_cast<size_t>(rec_start - base);
                return out.size() - start_size;
            }
        }
    }
#endif
    for (; p < e; ++p) {
        if (*p == '\n') {
            if (finish_line(p)) {
                pos = static_cast<size_t>(rec_start - base);
                return out.size() - start_size;
            }
        }
    }

    if (at_eof) {
        if (line_start < e) {
            finish_line(e);
        }
        if (field != 0) {
            throw std::runtime_error(path + " (FASTQ record " +
                                     std::to_string(record_no + 1) + "): truncated record");
        }
    }
    pos = static_cast<size_t>(rec_start - base);
    return out.size() - start_size;
}

// Parallel AVX2 newline indexer + direct thread-local RawRec builder for large spans (>= 256 KiB).
// Exact same semantics as parse_records_span (CRLF stripping, missing trailing newline at EOF,
// strict truncated-record detection at EOF) without copying newlines into a global scratch buffer.
struct ParallelLineScratch {
    std::vector<FastVec<uint32_t>> thread_nl;
};

inline size_t parse_records_parallel(const char* base, size_t& pos, size_t end,
                                     FastVec<RawRec>& out, size_t max_records, bool at_eof,
                                     const std::string& path, uint64_t& record_no, int threads,
                                     ParallelLineScratch& scratch) {
    const size_t len = end - pos;
    if (len < (256ULL << 10) || threads <= 1 || max_records < 256 || len > (1ULL << 30)) {
        return parse_records_span(base, pos, end, out, max_records, at_eof, path, record_no);
    }

    const char* buf = base + pos;
    const int nthreads = std::max(1, std::min<int>(threads, static_cast<int>(len / (128ULL << 10))));
    if (static_cast<int>(scratch.thread_nl.size()) < nthreads) scratch.thread_nl.resize(nthreads);

    std::vector<size_t> off(static_cast<size_t>(nthreads) + 1, 0);
    size_t total_lines = 0;
    size_t n_recs = 0;
    bool truncated = false;
    const bool trailing_no_nl = at_eof && len > 0 && buf[len - 1] != '\n';
    const size_t start_size = out.size();

    auto get_nl = [&](size_t lidx) -> uint32_t {
        if (lidx >= off[nthreads]) return static_cast<uint32_t>(len);
        for (int tt = 0; tt < nthreads; ++tt) {
            if (lidx < off[tt + 1]) return scratch.thread_nl[tt][lidx - off[tt]];
        }
        return static_cast<uint32_t>(len);
    };

    #pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        auto& loc = scratch.thread_nl[tid];
        loc.clear();
        const size_t s = (len * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
        const size_t e = (len * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
        if (loc.capacity() < (e - s) / 32) loc.reserve((e - s) / 32);
        size_t i = s;
#ifdef __AVX2__
        const auto vnl = _mm256_set1_epi8('\n');
        for (; i + 32 <= e; i += 32) {
            const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vnl)));
            while (m) {
                loc.push_back(static_cast<uint32_t>(i + static_cast<uint32_t>(__builtin_ctz(m))));
                m &= m - 1u;
            }
        }
#endif
        for (; i < e; ++i) {
            if (buf[i] == '\n') loc.push_back(static_cast<uint32_t>(i));
        }

        #pragma omp barrier
        #pragma omp single
        {
            for (int t = 0; t < nthreads; ++t) off[t + 1] = off[t] + scratch.thread_nl[t].size();
            total_lines = off[nthreads] + (trailing_no_nl ? 1 : 0);
            const size_t avail_recs = total_lines / 4;
            n_recs = std::min(max_records, avail_recs);
            if (at_eof && n_recs == avail_recs && (total_lines % 4) != 0) {
                truncated = true;
            } else if (n_recs > 0) {
                out.resize(start_size + n_recs);
            }
        }

        if (!truncated && n_recs > 0) {
            RawRec* dst = out.data() + start_size;
            auto emit_boundary = [&](size_t r) {
                auto set_line = [&](size_t lidx, const char*& ptr, uint32_t& llen) {
                    const uint32_t ls = (lidx == 0) ? 0u : (get_nl(lidx - 1) + 1u);
                    uint32_t le = get_nl(lidx);
                    if (le > ls && buf[le - 1] == '\r') --le;
                    ptr = buf + ls;
                    llen = le - ls;
                };
                RawRec rec;
                set_line(4 * r + 0, rec.hdr, rec.hdr_len);
                set_line(4 * r + 1, rec.seq, rec.seq_len);
                set_line(4 * r + 2, rec.sep, rec.sep_len);
                set_line(4 * r + 3, rec.qual, rec.qual_len);
                dst[r] = rec;
            };

            const size_t base_off = off[tid];
            const size_t r_beg = std::min(n_recs, base_off / 4);
            const size_t r_end = std::min(n_recs, off[tid + 1] / 4);
            size_t r = r_beg;
            if (r < r_end && 4 * r <= base_off) {
                emit_boundary(r);
                ++r;
            }
            const uint32_t* tnl = loc.data();
            for (; r < r_end; ++r) {
                const size_t k = 4 * r - base_off;
                const uint32_t ls0 = tnl[k - 1] + 1u;
                const uint32_t e0 = tnl[k];
                const uint32_t ls1 = e0 + 1u;
                const uint32_t e1 = tnl[k + 1];
                const uint32_t ls2 = e1 + 1u;
                const uint32_t e2 = tnl[k + 2];
                const uint32_t ls3 = e2 + 1u;
                const uint32_t e3 = tnl[k + 3];
                uint32_t l0 = e0 - ls0; if (l0 && buf[e0 - 1] == '\r') --l0;
                uint32_t l1 = e1 - ls1; if (l1 && buf[e1 - 1] == '\r') --l1;
                uint32_t l2 = e2 - ls2; if (l2 && buf[e2 - 1] == '\r') --l2;
                uint32_t l3 = e3 - ls3; if (l3 && buf[e3 - 1] == '\r') --l3;
                dst[r] = RawRec{buf + ls0, buf + ls1, buf + ls2, buf + ls3, l0, l1, l2, l3};
            }
            if (tid == nthreads - 1 && trailing_no_nl && 4 * n_recs == total_lines) {
                emit_boundary(n_recs - 1);
            }
        }
    }

    if (truncated) {
        throw std::runtime_error(path + " (FASTQ record " +
                                 std::to_string(record_no + n_recs + 1) + "): truncated record");
    }
    if (n_recs == 0) return 0;

    const uint32_t last_end = get_nl(4 * n_recs - 1);
    pos += (last_end < len) ? (static_cast<size_t>(last_end) + 1) : len;
    record_no += n_recs;
    return n_recs;
}

class RawFastqSource {
public:
    static constexpr size_t TAIL_HEADROOM = 64ULL << 10;

    RawFastqSource(std::string path, int threads, size_t zlib_whole_cap = 0)
        : path_(std::move(path)), threads_(threads) {
        file_.reset(std::fopen(path_.c_str(), "rb"));
        if (!file_) throw std::runtime_error("Cannot open FASTQ file: " + path_);
        struct stat st{};
        if (fstat(fileno(file_.get()), &st) != 0 || !S_ISREG(st.st_mode))
            throw std::runtime_error("--trim requires regular FASTQ files: " + path_);
        file_size_ = static_cast<size_t>(st.st_size);
        if (st.st_size == 0) {
            eof_ = true;
            return;
        }
        uint8_t magic[2]{};
        const size_t got = std::fread(magic, 1, 2, file_.get());
        if (std::ferror(file_.get())) throw std::runtime_error("Input read error: " + path_);

        if (got == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
            // Gzipped regular file.
            bool allow_zlib_whole = false;
#ifndef NVICHIP_LIBDEFLATE
            if (zlib_whole_cap > 0 && st.st_size >= 18 && static_cast<size_t>(st.st_size) <= (256ULL << 20)) {
                uint32_t isize = 0;
                if (fseeko(file_.get(), -4, SEEK_END) == 0 &&
                    std::fread(&isize, 1, 4, file_.get()) == 4 &&
                    isize > 0 && isize <= zlib_whole_cap &&
                    (st.st_size <= 65536 || isize >= static_cast<uint32_t>(st.st_size))) {
                    allow_zlib_whole = true;
                }
                if (fseeko(file_.get(), 2, SEEK_SET) != 0)
                    throw std::runtime_error("Cannot seek FASTQ file: " + path_);
            }
#else
            (void)zlib_whole_cap;
#endif
#ifdef NVICHIP_LIBDEFLATE
            constexpr off_t blocks_min_size = 18;
#else
            const off_t blocks_min_size = allow_zlib_whole ? 18 : 65536;
#endif
            if (st.st_size >= blocks_min_size) {
                blocks_ = std::make_unique<GzipBlocks>(path_, std::max(1, threads_));
                if (auto view = blocks_->whole_single_member(allow_zlib_whole)) {
                    whole_ptr_ = view->first;
                    whole_size_ = view->second;
                    whole_pos_ = 0;
                    whole_from_single_gz_ = true;
                    mem_bytes_ = whole_size_;
                    file_.reset();
                    return;
                }
            }
            // Streaming multi-member GzipBlocks or zlib fallback.
            gzip_ = std::make_unique<GzipStreamState>();
            gzip_->compressed[0] = magic[0];
            gzip_->compressed[1] = magic[1];
            gzip_->stream.next_in = gzip_->compressed.data();
            gzip_->stream.avail_in = 2;
            stream_buf_.resize(STREAM_BUF_SIZE);
            active_ptr_ = stream_buf_.data();
            mem_bytes_ = STREAM_BUF_SIZE;
        } else {
            // Uncompressed regular file: zero-copy mmap.
            plain_map_ = std::make_unique<MappedFile>(path_);
            whole_ptr_ = reinterpret_cast<const char*>(plain_map_->data());
            whole_size_ = plain_map_->size();
            whole_pos_ = 0;
            mem_bytes_ = 0;
            file_.reset();
        }
    }

    ~RawFastqSource() { stop_async(); }
    RawFastqSource(const RawFastqSource&) = delete;
    RawFastqSource& operator=(const RawFastqSource&) = delete;

    bool whole_in_memory() const noexcept { return whole_ptr_ != nullptr; }
    bool eof() const noexcept { return eof_; }
    const std::string& path() const noexcept { return path_; }
    size_t mem_bytes() const noexcept { return mem_bytes_; }
    void set_threads(int n) noexcept { threads_ = std::max(1, n); }

    // Begin asynchronous double-buffered gzip decompression for steady-state streaming.
    // Overlaps R1/R2 inflate with each other and with parallel OpenMP trimming.
    void start_async_streaming() {
        if (async_active_ || whole_ptr_ || stream_eof_ || eof_ || !gzip_ || file_size_ < (256ULL << 10)) return;
        for (int s = 0; s < 2; ++s) {
            slots_[s].buf.resize(TAIL_HEADROOM + STREAM_BUF_SIZE);
            slots_[s].bytes = 0;
            slots_[s].err = nullptr;
            slot_state_[s] = SlotState::Empty;
        }
        async_stop_ = false;
        async_active_ = true;
        active_slot_ = -1;
        cons_idx_ = 0;
        async_thread_ = std::jthread([this] {
            int prod_idx = 0;
            while (true) {
                {
                    std::unique_lock lk(async_mtx_);
                    async_cv_.wait(lk, [&] { return async_stop_ || slot_state_[prod_idx] == SlotState::Empty; });
                    if (async_stop_) break;
                }
                auto& sl = slots_[prod_idx];
                sl.bytes = 0;
                sl.err = nullptr;
                bool hit_eof = false;
                try {
                    sl.bytes = read_gzip_chunk(sl.buf.data() + TAIL_HEADROOM, STREAM_BUF_SIZE);
                    hit_eof = (sl.bytes == 0);
                } catch (...) {
                    sl.err = std::current_exception();
                    hit_eof = true;
                }
                {
                    std::lock_guard lk(async_mtx_);
                    slot_state_[prod_idx] = SlotState::Ready;
                }
                async_cv_.notify_all();
                if (hit_eof) break;
                prod_idx ^= 1;
            }
        });
    }

    void stop_async() noexcept {
        if (!async_active_) return;
        {
            std::lock_guard lk(async_mtx_);
            async_stop_ = true;
        }
        async_cv_.notify_all();
        if (async_thread_.joinable()) async_thread_.join();
        async_active_ = false;
    }

    // Fetch up to max_records into out. Any backing buffer for returned RawRec pointers stays
    // valid until the next call to next_records() (or release_saved() for buffered startup chunks).
    size_t next_records(FastVec<RawRec>& out, size_t max_records) {
        out.clear();
        if (eof_) return 0;

        uint64_t rec_no = record_no_.load(std::memory_order_relaxed);
        if (whole_ptr_) {
            while (out.size() < max_records && whole_pos_ < whole_size_) {
                const size_t want = max_records - out.size();
                const size_t est = std::clamp<size_t>(want * avg_rec_bytes_ + (2ULL << 20), 4ULL << 20, 128ULL << 20);
                const size_t win_end = std::min(whole_size_, whole_pos_ + est);
                const size_t before = whole_pos_;
                const size_t got = parse_records_parallel(
                    whole_ptr_, whole_pos_, win_end, out, want, win_end == whole_size_,
                    path_, rec_no, threads_, nl_scratch_);
                record_no_.store(rec_no, std::memory_order_relaxed);
                if (got > 0) {
                    avg_rec_bytes_ = std::max<size_t>(32, (whole_pos_ - before) / got + 16);
                } else if (win_end < whole_size_) {
                    // Single record spanned the window boundary; fall back to full remaining scan.
                    parse_records_span(whole_ptr_, whole_pos_, whole_size_, out, want, true, path_, rec_no);
                    record_no_.store(rec_no, std::memory_order_relaxed);
                    break;
                } else {
                    break;
                }
            }
            if (whole_pos_ >= whole_size_) eof_ = true;
            return out.size();
        }

        // Streaming path: refill until we have records or hit EOF.
        while (out.size() < max_records && !eof_) {
            if (buf_pos_ < buf_end_) {
                parse_records_parallel(active_ptr_, buf_pos_, buf_end_, out,
                                       max_records - out.size(), stream_eof_, path_, rec_no,
                                       threads_, nl_scratch_);
                record_no_.store(rec_no, std::memory_order_relaxed);
                if (out.size() >= max_records) break;
                if (stream_eof_) {
                    eof_ = true;
                    break;
                }
                // Do not overwrite active buffer while out already holds pointers into it.
                if (!out.empty()) break;
            }
            refill_stream();
        }
        return out.size();
    }

    void advise_done_through(const char* ptr) noexcept {
        if (whole_from_single_gz_ && whole_ptr_ && ptr >= whole_ptr_) {
            blocks_->advise_single_consumed(static_cast<size_t>(ptr - whole_ptr_));
        }
    }

    // Read a fresh owned chunk (for startup buffering during auto-adapter detection).
    // Returns false at EOF.
    bool read_owned_chunk(FastVec<char>& owned_buf, FastVec<RawRec>& out, size_t max_records) {
        out.clear();
        if (eof_) return false;
        if (whole_ptr_) {
            next_records(out, max_records);
            return !out.empty();
        }
        if (buf_pos_ == buf_end_ && !stream_eof_) refill_stream();
        if (buf_pos_ == buf_end_ && stream_eof_) {
            eof_ = true;
            return false;
        }
        // Snapshot the readable portion of active_ptr_ into owned_buf, leaving any trailing partial
        // record in active_ptr_ for the next chunk.
        uint64_t rec_no = record_no_.load(std::memory_order_relaxed);
        size_t scan_pos = buf_pos_;
        FastVec<RawRec> tmp;
        parse_records_parallel(active_ptr_, scan_pos, buf_end_, tmp, max_records,
                               stream_eof_, path_, rec_no, threads_, nl_scratch_);
        if (tmp.empty() && !stream_eof_) {
            refill_stream();
            scan_pos = buf_pos_;
            parse_records_parallel(active_ptr_, scan_pos, buf_end_, tmp, max_records,
                                   stream_eof_, path_, rec_no, threads_, nl_scratch_);
        }
        record_no_.store(rec_no, std::memory_order_relaxed);
        if (tmp.empty()) {
            eof_ = true;
            return false;
        }
        const size_t bytes = scan_pos - buf_pos_;
        owned_buf.resize(bytes);
        std::memcpy(owned_buf.data(), active_ptr_ + buf_pos_, bytes);
        const char* old_base = active_ptr_ + buf_pos_;
        const char* new_base = owned_buf.data();
        out.reserve(tmp.size());
        for (const auto& r : tmp) {
            out.push_back(RawRec{
                new_base + (r.hdr - old_base),
                new_base + (r.seq - old_base),
                new_base + (r.sep - old_base),
                new_base + (r.qual - old_base),
                r.hdr_len, r.seq_len, r.sep_len, r.qual_len
            });
        }
        buf_pos_ = scan_pos;
        if (buf_pos_ == buf_end_ && stream_eof_) eof_ = true;
        return true;
    }

private:
    enum class SlotState { Empty, Ready };
    struct AsyncSlot {
        FastVec<char> buf;
        size_t bytes = 0;
        std::exception_ptr err;
    };

    size_t read_file_bytes(void* dst, size_t cap) {
        const size_t n = std::fread(dst, 1, cap, file_.get());
        if (std::ferror(file_.get()))
            throw std::runtime_error(path_ + " (FASTQ record " +
                                     std::to_string(record_no_.load(std::memory_order_relaxed) + 1) +
                                     "): input read error");
        return n;
    }

    size_t read_gzip_chunk(char* dst, size_t cap) {
        auto& z = gzip_->stream;
        if (blocks_) {
            if (auto got = blocks_->read(dst, cap)) return *got;
            if (fseeko(file_.get(), static_cast<off_t>(blocks_->offset()), SEEK_SET) != 0)
                throw std::runtime_error(path_ + ": cannot resume gzip stream");
            z.avail_in = 0;
            blocks_.reset();
        }
        z.next_out = reinterpret_cast<Bytef*>(dst);
        z.avail_out = static_cast<uInt>(cap);
        while (z.avail_out) {
            if (!z.avail_in) {
                z.next_in = gzip_->compressed.data();
                z.avail_in = static_cast<uInt>(read_file_bytes(z.next_in, gzip_->compressed.size()));
                if (!z.avail_in) {
                    if (!gzip_->member_done)
                        throw std::runtime_error(path_ + " (FASTQ record " +
                                                 std::to_string(record_no_.load(std::memory_order_relaxed) + 1) +
                                                 "): truncated gzip member");
                    break;
                }
            }
            if (gzip_->member_done && inflateReset(&z) != Z_OK)
                throw std::runtime_error(path_ + ": cannot reset gzip decoder");
            const int status = inflate(&z, Z_NO_FLUSH);
            if (status != Z_OK && status != Z_STREAM_END)
                throw std::runtime_error(path_ + " (FASTQ record " +
                                         std::to_string(record_no_.load(std::memory_order_relaxed) + 1) + "): " +
                                         (z.msg ? z.msg : "invalid gzip member"));
            gzip_->member_done = (status == Z_STREAM_END);
        }
        return cap - z.avail_out;
    }

    void refill_stream() {
        const size_t tail = buf_end_ - buf_pos_;
        if (tail >= STREAM_BUF_SIZE)
            throw std::runtime_error(path_ + " (FASTQ record " +
                                     std::to_string(record_no_.load(std::memory_order_relaxed) + 1) +
                                     "): record exceeds FASTQ input buffer");
        if (async_active_) {
            const int next_idx = cons_idx_;
            {
                std::unique_lock lk(async_mtx_);
                async_cv_.wait(lk, [&] { return async_stop_ || slot_state_[next_idx] == SlotState::Ready; });
                if (async_stop_) {
                    stream_eof_ = true;
                    if (!tail) eof_ = true;
                    return;
                }
            }
            auto& sl = slots_[next_idx];
            if (sl.err) std::rethrow_exception(sl.err);
            if (sl.bytes == 0) {
                stream_eof_ = true;
                if (!tail) eof_ = true;
                return;
            }
            if (tail <= TAIL_HEADROOM) {
                if (tail) std::memcpy(sl.buf.data() + TAIL_HEADROOM - tail, active_ptr_ + buf_pos_, tail);
                const int prev_idx = active_slot_;
                active_slot_ = next_idx;
                active_ptr_ = sl.buf.data();
                buf_pos_ = TAIL_HEADROOM - tail;
                buf_end_ = TAIL_HEADROOM + sl.bytes;
                cons_idx_ ^= 1;
                if (prev_idx >= 0) {
                    {
                        std::lock_guard lk(async_mtx_);
                        slot_state_[prev_idx] = SlotState::Empty;
                    }
                    async_cv_.notify_all();
                }
            } else {
                if (tail + sl.bytes > stream_buf_.size()) stream_buf_.resize(tail + sl.bytes);
                std::memmove(stream_buf_.data(), active_ptr_ + buf_pos_, tail);
                std::memcpy(stream_buf_.data() + tail, sl.buf.data() + TAIL_HEADROOM, sl.bytes);
                const int prev_idx = active_slot_;
                active_slot_ = -1;
                active_ptr_ = stream_buf_.data();
                buf_pos_ = 0;
                buf_end_ = tail + sl.bytes;
                cons_idx_ ^= 1;
                {
                    std::lock_guard lk(async_mtx_);
                    if (prev_idx >= 0) slot_state_[prev_idx] = SlotState::Empty;
                    slot_state_[next_idx] = SlotState::Empty;
                }
                async_cv_.notify_all();
            }
            return;
        }
        if (tail) std::memmove(stream_buf_.data(), stream_buf_.data() + buf_pos_, tail);
        active_ptr_ = stream_buf_.data();
        buf_pos_ = 0;
        buf_end_ = tail;
        const size_t got = read_gzip_chunk(stream_buf_.data() + tail, STREAM_BUF_SIZE - tail);
        if (got > 0) {
            buf_end_ += got;
        } else {
            stream_eof_ = true;
            if (!tail) eof_ = true;
        }
    }

    std::string path_;
    int threads_ = 1;
    size_t file_size_ = 0;
    size_t mem_bytes_ = 0;
    std::unique_ptr<FILE, decltype(&std::fclose)> file_{nullptr, std::fclose};
    std::unique_ptr<MappedFile> plain_map_;
    std::unique_ptr<GzipBlocks> blocks_;
    std::unique_ptr<GzipStreamState> gzip_;
    const char* whole_ptr_ = nullptr;
    size_t whole_size_ = 0;
    size_t whole_pos_ = 0;
    bool whole_from_single_gz_ = false;
    FastVec<char> stream_buf_;
    char* active_ptr_ = nullptr;
    size_t buf_pos_ = 0;
    size_t buf_end_ = 0;
    bool stream_eof_ = false;
    bool eof_ = false;
    std::atomic<uint64_t> record_no_{0};
    size_t avg_rec_bytes_ = 256;
    ParallelLineScratch nl_scratch_;

    // Async double-buffered streaming state (active only when streaming gzip >= 256 KiB).
    bool async_active_ = false;
    bool async_stop_ = false;
    int active_slot_ = -1;
    int cons_idx_ = 0;
    SlotState slot_state_[2] = {SlotState::Empty, SlotState::Empty};
    AsyncSlot slots_[2];
    std::mutex async_mtx_;
    std::condition_variable async_cv_;
    std::jthread async_thread_;
};

// ---------------------------------------------------------------------------
// SIMD primitives for exact fastp 1.3.6 trimming, overlap, adapter detection
// ---------------------------------------------------------------------------
inline int count_mismatches_bounded(const char* a, const char* b, int len, int limit) {
    int diff = 0;
    int i = 0;
#ifdef __AVX2__
    for (; i + 32 <= len; i += 32) {
        const auto va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const auto vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
        diff += __builtin_popcount(~eq);
        if (diff > limit) return diff;
    }
    if (i + 16 <= len) {
        const auto va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const auto vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const uint32_t eq = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)));
        diff += __builtin_popcount((~eq) & 0xffffu);
        if (diff > limit) return diff;
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        if (a[i] != b[i]) {
            if (++diff > limit) return diff;
        }
    }
    return diff;
}

inline void reverse_complement(const char* src, char* dst, int len) {
    int i = 0;
#ifdef __AVX2__
    alignas(16) static constexpr uint8_t kComp[16] = {
        'N','T','N','G','A','N','N','C','N','N','N','N','N','N','N','N'
    };
    alignas(16) static constexpr uint8_t kRev16[16] = {
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    };
    const auto lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kComp)));
    const auto rev = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kRev16)));
    const auto mask = _mm256_set1_epi8(0x0f);
    for (; i + 32 <= len; i += 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const auto comp = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask));
        const auto r16 = _mm256_shuffle_epi8(comp, rev);
        const auto r32 = _mm256_permute2x128_si256(r16, r16, 0x01);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + len - i - 32), r32);
    }
#endif
    for (; i < len; ++i) {
        char c;
        switch (src[i]) {
            case 'A': case 'a': c = 'T'; break;
            case 'T': case 't': c = 'A'; break;
            case 'C': case 'c': c = 'G'; break;
            case 'G': case 'g': c = 'C'; break;
            default: c = 'N'; break;
        }
        dst[len - 1 - i] = c;
    }
}

struct OverlapResult {
    bool overlapped = false;
    int offset = 0;
    int overlap_len = 0;
};

// Exact fastp 1.3.6 OverlapAnalysis::analyze (allowGap=false, overlapRequire=30,
// diffLimit=5, diffPercentLimit=0.20, complete_compare_require=50).
// When need_forward is false (the 7/8 of pairs where insert size is not sampled),
// only negative-offset overlaps (adapter read-through) have any effect. Searching
// negative offsets first and verifying forward precedence only on a hit is 100%
// mathematically identical while nearly halving overlap work.
// Vertical 32-offset AVX2 prefiltering tests 16 bases across 32 candidate offsets
// simultaneously (~0.5 cycles/offset) with zero false negatives.
inline OverlapResult analyze_overlap(const char* s1, int len1, const char* s2, int len2,
                                     bool need_forward = true) {
    if (len1 <= OVERLAP_REQUIRE && len2 <= OVERLAP_REQUIRE) return {};

    alignas(32) char rcr2[MAX_READ_LEN + 64];
    reverse_complement(s2, rcr2, len2);
    std::memset(rcr2 + len2, 0, 32);

#ifdef __AVX2__
    auto scan_forward = [&]() -> OverlapResult {
        const int lim_off = len1 - OVERLAP_REQUIRE;
        if (lim_off <= 0) return {};
        int off = 0;
        if (len2 >= 32 && lim_off >= 32) {
            __m256i bc[16];
            for (int p = 0; p < 16; ++p) bc[p] = _mm256_set1_epi8(rcr2[p]);
            const auto vthresh = _mm256_set1_epi8(10); // >= 11 matches in 16 bp <=> <= 5 mismatches
            auto check_cand = [&](uint32_t cand, int base_off) -> OverlapResult {
                while (cand) {
                    const int bit = __builtin_ctz(cand);
                    const int coff = base_off + bit;
                    const int ov = std::min(len1 - coff, len2);
                    const int pref = std::min(ov, COMPLETE_COMPARE_REQUIRE);
                    if (count_mismatches_bounded(s1 + coff, rcr2, pref, OVERLAP_DIFF_LIMIT) <= OVERLAP_DIFF_LIMIT) {
                        return {true, coff, ov};
                    }
                    cand &= cand - 1u;
                }
                return {};
            };
            for (; off + 31 < lim_off; off += 32) {
                auto matches = _mm256_setzero_si256();
                for (int p = 0; p < 16; ++p) {
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off + p));
                    matches = _mm256_sub_epi8(matches, _mm256_cmpeq_epi8(v, bc[p]));
                }
                const uint32_t cand = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(matches, vthresh)));
                if (cand) {
                    if (auto r = check_cand(cand, off); r.overlapped) return r;
                }
            }
            if (off < lim_off) {
                const int ov_start = lim_off - 32;
                auto matches = _mm256_setzero_si256();
                for (int p = 0; p < 16; ++p) {
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + ov_start + p));
                    matches = _mm256_sub_epi8(matches, _mm256_cmpeq_epi8(v, bc[p]));
                }
                uint32_t cand = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(matches, vthresh)));
                cand &= ~((1u << (off - ov_start)) - 1u);
                if (cand) {
                    if (auto r = check_cand(cand, ov_start); r.overlapped) return r;
                }
            }
            return {};
        }
        // Remaining < 32 offsets (or short len2 < 32): zero-padded tail copy of s1.
        const int tail_start = off;
        const int tail_len = len1 - tail_start;
        if (tail_len <= 96) {
            alignas(32) char s1_tail[128];
            std::memcpy(s1_tail, s1 + tail_start, static_cast<size_t>(tail_len));
            std::memset(s1_tail + tail_len, 0, 32);
            const auto rc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2));
            const auto rc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2 + 32));
            for (; off < lim_off; ++off) {
                const int ov = std::min(len1 - off, len2);
                const int lim = std::min(OVERLAP_DIFF_LIMIT, static_cast<int>(ov * OVERLAP_DIFF_PERCENT_LIMIT));
                const int pref = std::min(ov, COMPLETE_COMPARE_REQUIRE);
                const char* cur = s1_tail + (off - tail_start);
                const auto a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur));
                uint32_t ne0 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, rc0)));
                if (pref < 32) ne0 &= (1u << pref) - 1u;
                int mm = __builtin_popcount(ne0);
                if (mm > lim) continue;
                if (pref > 32) {
                    const auto a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + 32));
                    const uint32_t ne1 = (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, rc1))))
                                         & ((1u << (pref - 32)) - 1u);
                    mm += __builtin_popcount(ne1);
                    if (mm > lim) continue;
                }
                return {true, off, ov};
            }
        } else {
            for (; off < lim_off; ++off) {
                const int ov = std::min(len1 - off, len2);
                const int lim = std::min(OVERLAP_DIFF_LIMIT, static_cast<int>(ov * OVERLAP_DIFF_PERCENT_LIMIT));
                if (count_mismatches_bounded(s1 + off, rcr2, std::min(ov, COMPLETE_COMPARE_REQUIRE), lim) <= lim)
                    return {true, off, ov};
            }
        }
        return {};
    };

    auto scan_reverse = [&](int start_neg) -> OverlapResult {
        const int lim_neg = len2 - OVERLAP_REQUIRE;
        if (start_neg >= lim_neg) return {};
        int neg = start_neg;
        if (len1 >= 32 && neg + 31 < lim_neg) {
            __m256i bc[16];
            for (int p = 0; p < 16; ++p) bc[p] = _mm256_set1_epi8(s1[p]);
            const auto vthresh = _mm256_set1_epi8(10); // >= 11 matches in 16 bp <=> <= 5 mismatches
            auto check_cand = [&](uint32_t cand, int base_neg) -> OverlapResult {
                while (cand) {
                    const int bit = __builtin_ctz(cand);
                    const int cneg = base_neg + bit;
                    const int ov = std::min(len1, len2 - cneg);
                    const int pref = std::min(ov, COMPLETE_COMPARE_REQUIRE);
                    if (count_mismatches_bounded(s1, rcr2 + cneg, pref, OVERLAP_DIFF_LIMIT) <= OVERLAP_DIFF_LIMIT) {
                        return {true, -cneg, ov};
                    }
                    cand &= cand - 1u;
                }
                return {};
            };
            for (; neg + 31 < lim_neg; neg += 32) {
                auto matches = _mm256_setzero_si256();
                for (int p = 0; p < 16; ++p) {
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2 + neg + p));
                    matches = _mm256_sub_epi8(matches, _mm256_cmpeq_epi8(v, bc[p]));
                }
                const uint32_t cand = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(matches, vthresh)));
                if (cand) {
                    if (auto r = check_cand(cand, neg); r.overlapped) return r;
                }
            }
            if (neg < lim_neg) {
                const int ov_start = lim_neg - 32;
                auto matches = _mm256_setzero_si256();
                for (int p = 0; p < 16; ++p) {
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2 + ov_start + p));
                    matches = _mm256_sub_epi8(matches, _mm256_cmpeq_epi8(v, bc[p]));
                }
                uint32_t cand = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(matches, vthresh)));
                cand &= ~((1u << (neg - ov_start)) - 1u);
                if (cand) {
                    if (auto r = check_cand(cand, ov_start); r.overlapped) return r;
                }
            }
            return {};
        }
        // Remaining < 32 offsets (or short len1 < 32): load first 64 bp of s1 (padded only if len1 < 64).
        alignas(32) char s1_head[64];
        const char* p1_head = s1;
        if (len1 < 64) {
            std::memcpy(s1_head, s1, static_cast<size_t>(len1));
            std::memset(s1_head + len1, 0, static_cast<size_t>(64 - len1));
            p1_head = s1_head;
        }
        const auto s1_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1_head));
        const auto s1_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1_head + 32));
        for (; neg < lim_neg; ++neg) {
            const int ov = std::min(len1, len2 - neg);
            const int lim = std::min(OVERLAP_DIFF_LIMIT, static_cast<int>(ov * OVERLAP_DIFF_PERCENT_LIMIT));
            const int pref = std::min(ov, COMPLETE_COMPARE_REQUIRE);
            const auto b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2 + neg));
            uint32_t ne0 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(s1_0, b0)));
            if (pref < 32) ne0 &= (1u << pref) - 1u;
            int mm = __builtin_popcount(ne0);
            if (mm > lim) continue;
            if (pref > 32) {
                const auto b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2 + neg + 32));
                const uint32_t ne1 = (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(s1_1, b1))))
                                     & ((1u << (pref - 32)) - 1u);
                mm += __builtin_popcount(ne1);
                if (mm > lim) continue;
            }
            return {true, -neg, ov};
        }
        return {};
    };
#else
    auto scan_forward = [&]() -> OverlapResult {
        for (int off = 0; off < len1 - OVERLAP_REQUIRE; ++off) {
            const int ov = std::min(len1 - off, len2);
            const int lim = std::min(OVERLAP_DIFF_LIMIT, static_cast<int>(ov * OVERLAP_DIFF_PERCENT_LIMIT));
            if (count_mismatches_bounded(s1 + off, rcr2, std::min(ov, COMPLETE_COMPARE_REQUIRE), lim) <= lim)
                return {true, off, ov};
        }
        return {};
    };
    auto scan_reverse = [&](int start_neg) -> OverlapResult {
        for (int neg = start_neg; neg < len2 - OVERLAP_REQUIRE; ++neg) {
            const int ov = std::min(len1, len2 - neg);
            const int lim = std::min(OVERLAP_DIFF_LIMIT, static_cast<int>(ov * OVERLAP_DIFF_PERCENT_LIMIT));
            if (count_mismatches_bounded(s1, rcr2 + neg, std::min(ov, COMPLETE_COMPARE_REQUIRE), lim) <= lim)
                return {true, -neg, ov};
        }
        return {};
    };
#endif

    if (need_forward) {
        if (auto f = scan_forward(); f.overlapped) return f;
        const int start_neg = (len1 > OVERLAP_REQUIRE) ? 1 : 0;
        return scan_reverse(start_neg);
    } else {
        // Only negative offsets trigger adapter trimming; check neg >= 1 first.
        auto r = scan_reverse(1);
        if (!r.overlapped) return {};
        // Verify forward search does not shadow this negative hit.
        if (auto f = scan_forward(); f.overlapped) return f;
        return r;
    }
}

// Exact fastp 1.3.6 Matcher::matchWithOneInsertion for arbitrary cmplen.
inline bool match_with_one_insertion_scalar(const char* ins_data, const char* normal_data,
                                            int cmplen, int diff_limit) {
    if (diff_limit < 0 || cmplen < 2) return false;
    int left_mm[MAX_READ_LEN];
    int right_mm[MAX_READ_LEN];
    left_mm[0] = (ins_data[0] != normal_data[0]) ? 1 : 0;
    right_mm[cmplen - 1] = (ins_data[cmplen] != normal_data[cmplen - 1]) ? 1 : 0;
    for (int i = 1; i < cmplen; ++i) {
        left_mm[i] = left_mm[i - 1] + (ins_data[i] != normal_data[i] ? 1 : 0);
        if (left_mm[i] + right_mm[cmplen - 1] > diff_limit) break;
    }
    for (int i = cmplen - 2; i >= 0; --i) {
        right_mm[i] = right_mm[i + 1] + (ins_data[i + 1] != normal_data[i] ? 1 : 0);
        if (right_mm[i] + left_mm[0] > diff_limit) {
            for (int p = 0; p < i; ++p) right_mm[p] = diff_limit + 1;
            break;
        }
    }
    for (int i = 1; i < cmplen; ++i) {
        if (left_mm[i - 1] + right_mm[cmplen - 1] > diff_limit) return false;
        if (left_mm[i - 1] + right_mm[i] <= diff_limit) return true;
    }
    return false;
}

// Fast bit-parallel exact equivalent of fastp 1.3.6's 1-indel loop in AdapterTrimmer::trimBySequence.
// fastp calls Matcher::matchWithOneInsertion(ins, norm, cmplen, cmplen/8 - 1) for pos = 0..limit-1
// without advancing pointers by pos; hence all pos yielding cmplen==max_cmp are identical, and only
// distinct cmplen values down to 8 (where allowed >= 0) need to be tested once.
inline int find_one_indel_pos(const char* ins_data, const char* normal_data,
                              int pos_limit, int base_minus, int max_cmp) {
    if (pos_limit <= 0 || max_cmp < 8) return -1;
    // Note: cmplen(pos) = min(base_minus - pos, max_cmp).
    // Maximum cmplen occurs at pos=0: hi_cmp = min(base_minus, max_cmp).
    const int hi_cmp = std::min(base_minus, max_cmp);
    if (hi_cmp < 8) return -1;
    int lo_cmp = std::max(8, base_minus - (pos_limit - 1));

    if (hi_cmp <= 64) {
        const int max_allowed = hi_cmp / 8 - 1;
#ifdef __AVX2__
        // Ultra-fast 8-byte SSE early-out (reads strictly bytes 0..7 / 0..8):
        // rejects >75% of clean reads before touching bytes 8..hi_cmp.
        {
            const auto vn8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(normal_data));
            const auto vi8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ins_data));
            const auto vi8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ins_data + 1));
            const uint32_t lm8 = (~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(vi8_0, vn8)))) & 0xffu;
            const uint32_t rm8 = (~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(vi8_1, vn8)))) & 0xffu;
            const int b8 = __builtin_popcount(lm8 & rm8);
            if (b8 > max_allowed) return -1;
            if (b8 > 0 && lo_cmp < 16) lo_cmp = 16;
            if (lo_cmp > hi_cmp) return -1;
        }
#endif
        uint64_t l_mask = 0; // bit i == 1 iff ins_data[i] != normal_data[i]
        uint64_t r_mask = 0; // bit i == 1 iff ins_data[i+1] != normal_data[i]
        int i = 0;
#ifdef __AVX2__
        if (hi_cmp >= 32) {
            const auto vn0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(normal_data));
            const auto vi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ins_data));
            const auto vi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ins_data + 1));
            l_mask = static_cast<uint64_t>(~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(vi0, vn0))));
            r_mask = static_cast<uint64_t>(~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(vi1, vn0))));
            i = 32;
            if (hi_cmp == 64) {
                const auto vn1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(normal_data + 32));
                const auto vj0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ins_data + 32));
                const auto vj1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ins_data + 33));
                l_mask |= static_cast<uint64_t>(~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(vj0, vn1)))) << 32;
                r_mask |= static_cast<uint64_t>(~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(vj1, vn1)))) << 32;
                i = 64;
            }
        }
#endif
        for (; i < hi_cmp; ++i) {
            if (ins_data[i] != normal_data[i]) l_mask |= (1ULL << i);
            if (ins_data[i + 1] != normal_data[i]) r_mask |= (1ULL << i);
        }
        // Any split k incurs at least popcnt((l_mask & r_mask)[0..cmp-1]) mismatches.
        // Raise lo_cmp across 8-base buckets whenever a bucket's mandatory mismatches exceed its allowance.
        const uint64_t both = l_mask & r_mask;
        const int b8 = __builtin_popcountll(both & 0xffULL);
        if (b8 > max_allowed) return -1;
        if (b8 > 0 && lo_cmp < 16) lo_cmp = 16;
        if (lo_cmp <= hi_cmp && lo_cmp >= 16) {
            const int b16 = __builtin_popcountll(both & 0xffffULL);
            if (b16 > max_allowed) return -1;
            if (b16 > 1 && lo_cmp < 24) lo_cmp = 24;
        }
        if (lo_cmp <= hi_cmp && lo_cmp >= 24) {
            const int b24 = __builtin_popcountll(both & 0xffffffULL);
            if (b24 > max_allowed) return -1;
            if (b24 > 2 && lo_cmp < 32) lo_cmp = 32;
        }
        if (lo_cmp <= hi_cmp && lo_cmp >= 32) {
            const int b32 = __builtin_popcountll(both & 0xffffffffULL);
            if (b32 > max_allowed) return -1;
            if (b32 > 3 && lo_cmp < 40) lo_cmp = 40;
        }
        if (lo_cmp > hi_cmp) return -1;

        for (int cmp = hi_cmp; cmp >= lo_cmp; --cmp) {
            const int allowed = cmp / 8 - 1;
            const uint64_t cmp_bits = (cmp == 64) ? ~0ULL : ((1ULL << cmp) - 1ULL);
            if (__builtin_popcountll(both & cmp_bits) > allowed) continue;
            const uint64_t lm = l_mask & cmp_bits;
            const uint64_t rm = r_mask & cmp_bits;
            int l_cnt = static_cast<int>(lm & 1ULL);
            int r_cnt = __builtin_popcountll(rm >> 1);
            if (l_cnt + r_cnt <= allowed) {
                return (cmp == hi_cmp) ? 0 : (base_minus - cmp);
            }
            const int r_last = static_cast<int>((rm >> (cmp - 1)) & 1ULL);
            if (l_cnt + r_last > allowed) continue;
            for (int k = 2; k < cmp; ++k) {
                l_cnt += static_cast<int>((lm >> (k - 1)) & 1ULL);
                r_cnt -= static_cast<int>((rm >> (k - 1)) & 1ULL);
                if (l_cnt + r_last > allowed) break;
                if (l_cnt + r_cnt <= allowed) {
                    return (cmp == hi_cmp) ? 0 : (base_minus - cmp);
                }
            }
        }
        return -1;
    }

    for (int cmp = hi_cmp; cmp >= lo_cmp; --cmp) {
        const int allowed = cmp / 8 - 1;
        if (match_with_one_insertion_scalar(ins_data, normal_data, cmp, allowed)) {
            return (cmp == hi_cmp) ? 0 : (base_minus - cmp);
        }
    }
    return -1;
}

struct alignas(32) PreparedAdapter {
    std::string seq;
    alignas(32) char padded[64]{};
    alignas(32) char padded_neg[4][32]{};
#ifdef __AVX2__
    alignas(32) __m256i bcast[16]{};
#endif
    uint32_t a4 = 0;
    int len = 0;
    int start = 0;

    void init(std::string s) {
        seq = std::move(s);
        len = static_cast<int>(seq.size());
        std::memset(padded, 0, sizeof(padded));
        std::memset(padded_neg, 0, sizeof(padded_neg));
        if (len > 0 && len <= 64) std::memcpy(padded, seq.data(), static_cast<size_t>(len));
        for (int sidx = 0; sidx < 4; ++sidx) {
            const int soff = sidx + 1;
            if (len > soff) {
                const int n = std::min(32, len - soff);
                std::memcpy(padded_neg[sidx], seq.data() + soff, static_cast<size_t>(n));
            }
        }
        a4 = 0;
        if (len >= 4) std::memcpy(&a4, seq.data(), 4);
#ifdef __AVX2__
        for (int p = 0; p < 16; ++p) {
            bcast[p] = _mm256_set1_epi8(p < len ? seq[p] : 0);
        }
#endif
        start = 0;
        if (len >= 16) start = -4;
        else if (len >= 12) start = -3;
        else if (len >= 8) start = -2;
    }
    bool empty() const noexcept { return len == 0; }
};

// Exact fastp 1.3.6 AdapterTrimmer::trimBySequence (matchReq=4).
// Updates rlen in place and sets trimmed_view to the trimmed adapter substring (either into
// adapter for pos<0 or into seq for pos>=0).
inline bool trim_by_sequence(const char* seq, int& rlen, const PreparedAdapter& pa,
                             std::string_view& trimmed_view) {
    constexpr int match_req = 4;
    constexpr int allow_one_per = 8;
    const int alen = pa.len;
    if (alen < match_req) return false;
    const char* adata = pa.seq.data();

    int found_pos = 0;
    bool found = false;
    int pos = pa.start;
#ifdef __AVX2__
    if (pos < 0 && alen <= 36 && rlen >= std::max(32, alen)) {
        const auto s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq));
        const int allowed = alen / allow_one_per;
        for (; pos < 0; ++pos) {
            const int soff = -pos;
            const int cmp = alen - soff;
            if (cmp <= 32) {
                const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.padded_neg[soff - 1]));
                const uint32_t mask = (cmp == 32) ? 0xffffffffu : ((1u << cmp) - 1u);
                const uint32_t ne = (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(s0, a0)))) & mask;
                if (__builtin_popcount(ne) <= allowed) {
                    found_pos = pos;
                    found = true;
                    break;
                }
            } else if (count_mismatches_bounded(adata + soff, seq, cmp, allowed) <= allowed) {
                found_pos = pos;
                found = true;
                break;
            }
        }
    }
#endif
    if (!found) {
        for (; pos < 0 && pos < rlen - match_req; ++pos) {
            const int cmplen = std::min(rlen - pos, alen);
            const int allowed = cmplen / allow_one_per;
            const int soff = -pos;
            if (count_mismatches_bounded(adata + soff, seq, cmplen - soff, allowed) <= allowed) {
                found_pos = pos;
                found = true;
                break;
            }
        }
    }
#ifdef __AVX2__
    if (!found && pos >= 0 && pos < rlen - match_req) {
        const int full_end = std::min(rlen - alen, rlen - match_req - 1);
        const int full_allowed = alen / allow_one_per;
        // Region A: Vertical 32-positions-at-a-time SIMD prefilter for full-adapter region (with overlapped tail).
        if (alen >= 12 && alen <= 127 && pos + 31 <= full_end) {
            const int K = (full_allowed <= 3) ? std::min(alen, 12)
                        : (full_allowed == 4) ? std::min(alen, 14)
                                              : std::min(alen, 16);
            const auto vthresh = _mm256_set1_epi8(static_cast<char>(K - full_allowed - 1));
            auto verify_full = [&](uint32_t cand, int base_pos) -> bool {
                while (cand) {
                    const int bit = __builtin_ctz(cand);
                    const int cpos = base_pos + bit;
                    if (count_mismatches_bounded(adata, seq + cpos, alen, full_allowed) <= full_allowed) {
                        found_pos = cpos;
                        found = true;
                        return true;
                    }
                    cand &= cand - 1u;
                }
                return false;
            };
            for (; pos + 31 <= full_end; pos += 32) {
                auto matches = _mm256_setzero_si256();
                for (int p = 0; p < K; ++p) {
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + pos + p));
                    matches = _mm256_sub_epi8(matches, _mm256_cmpeq_epi8(v, pa.bcast[p]));
                }
                const uint32_t cand = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(matches, vthresh)));
                if (cand && verify_full(cand, pos)) break;
            }
            if (!found && pos <= full_end) {
                const int ov = full_end - 31;
                auto matches = _mm256_setzero_si256();
                for (int p = 0; p < K; ++p) {
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + ov + p));
                    matches = _mm256_sub_epi8(matches, _mm256_cmpeq_epi8(v, pa.bcast[p]));
                }
                uint32_t cand = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(matches, vthresh)));
                cand &= ~((1u << (pos - ov)) - 1u);
                if (!cand || !verify_full(cand, ov)) pos = full_end + 1;
            }
        }
        // Remaining full-adapter positions (short read where full_end < 31 or short adapter < 12 bp).
        if (!found && pos <= full_end && alen <= 64 && rlen >= 32) {
            const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.padded));
            if (alen <= 32) {
                const uint32_t mask = (alen == 32) ? 0xffffffffu : ((1u << alen) - 1u);
                const int lim = std::min(rlen - 32, full_end);
                for (; pos <= lim; ++pos) {
                    const auto sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + pos));
                    const uint32_t ne = (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv, a0)))) & mask;
                    if (__builtin_popcount(ne) <= full_allowed) {
                        found_pos = pos;
                        found = true;
                        break;
                    }
                }
            } else {
                for (; pos <= full_end; ++pos) {
                    const auto sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + pos));
                    const int mm0 = __builtin_popcount(~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv, a0))));
                    if (mm0 <= full_allowed) {
                        if (count_mismatches_bounded(adata + 32, seq + pos + 32, alen - 32, full_allowed - mm0) <= full_allowed - mm0) {
                            found_pos = pos;
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
        // Regions B/C/D: Vertical SIMD 3' tail prefilter (rlen - pos <= 64).
        if (!found && pos < rlen - match_req && rlen - pos <= 64 && alen <= 64) {
            const int tail_start = pos;
            const int tlen = rlen - tail_start;
            alignas(32) char tbuf[128];
            std::memcpy(tbuf, seq + tail_start, static_cast<size_t>(tlen));
            std::memset(tbuf + tlen, 0, 64);

            // Region B: cmplen >= 16 (pos <= rlen - 16), vertical 32-pos AVX2 prefilter over 16 bases.
            if (alen >= 16) {
                while (!found && pos <= rlen - 16) {
                    const int b_hi = std::min(pos + 31, rlen - 16);
                    const int cnt = b_hi - pos + 1;
                    const int max_cmplen = std::min(rlen - pos, alen);
                    const int max_allowed = max_cmplen / allow_one_per;
                    if (max_allowed > 6) break;
                    const auto vthresh = _mm256_set1_epi8(static_cast<char>(15 - max_allowed));
                    auto matches = _mm256_setzero_si256();
                    const char* tcur = tbuf + (pos - tail_start);
                    for (int p = 0; p < 16; ++p) {
                        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tcur + p));
                        matches = _mm256_sub_epi8(matches, _mm256_cmpeq_epi8(v, pa.bcast[p]));
                    }
                    uint32_t cand = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(matches, vthresh)));
                    if (cnt < 32) cand &= (1u << cnt) - 1u;
                    while (cand) {
                        const int bit = __builtin_ctz(cand);
                        const int cpos = pos + bit;
                        const int cmplen = std::min(rlen - cpos, alen);
                        const int allowed = cmplen / allow_one_per;
                        if (count_mismatches_bounded(adata, seq + cpos, cmplen, allowed) <= allowed) {
                            found_pos = cpos;
                            found = true;
                            break;
                        }
                        cand &= cand - 1u;
                    }
                    if (!found) pos = b_hi + 1;
                }
            }
            // Fallback for rare long tails (>55 bp, max_allowed > 6) or short adapter (<16 bp) with rlen-pos > 15.
            if (!found && pos < rlen - match_req && rlen - pos > 15) {
                const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.padded));
                const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.padded + 32));
                const int stop_pos = std::min(rlen - match_req, rlen - 15);
                for (; pos < stop_pos; ++pos) {
                    const int cmplen = std::min(rlen - pos, alen);
                    const int allowed = cmplen / allow_one_per;
                    const char* cur = tbuf + (pos - tail_start);
                    const auto sv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur));
                    if (cmplen <= 32) {
                        const uint32_t mask = (cmplen == 32) ? 0xffffffffu : ((1u << cmplen) - 1u);
                        const uint32_t ne = (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv0, a0)))) & mask;
                        if (__builtin_popcount(ne) <= allowed) { found_pos = pos; found = true; break; }
                    } else {
                        const int mm0 = __builtin_popcount(~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv0, a0))));
                        if (mm0 <= allowed) {
                            const auto sv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + 32));
                            const uint32_t mask1 = (cmplen == 64) ? 0xffffffffu : ((1u << (cmplen - 32)) - 1u);
                            const int mm1 = __builtin_popcount((~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv1, a1)))) & mask1);
                            if (mm0 + mm1 <= allowed) { found_pos = pos; found = true; break; }
                        }
                    }
                }
            }
            // Region C: 8 <= cmplen <= 15 (pos in [rlen-15, rlen-8], allowed == 1), 8-base vertical SSE prefilter.
            if (!found && alen >= 8 && pos <= rlen - 8 && rlen - pos <= 15) {
                const int cnt = (rlen - 8) - pos + 1;
                auto matches = _mm_setzero_si128();
                const char* tcur = tbuf + (pos - tail_start);
                for (int p = 0; p < 8; ++p) {
                    const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tcur + p));
                    matches = _mm_sub_epi8(matches, _mm_cmpeq_epi8(v, _mm256_castsi256_si128(pa.bcast[p])));
                }
                uint32_t cand = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(matches, _mm_set1_epi8(6))))
                              & ((1u << cnt) - 1u);
                while (cand) {
                    const int bit = __builtin_ctz(cand);
                    const int cpos = pos + bit;
                    const int cmplen = std::min(rlen - cpos, alen);
                    if (count_mismatches_bounded(adata, seq + cpos, cmplen, 1) <= 1) {
                        found_pos = cpos;
                        found = true;
                        break;
                    }
                    cand &= cand - 1u;
                }
                if (!found) pos = rlen - 7;
            }
            // Region D: 5 <= rlen - pos <= 7 (allowed == 0, exact match required).
            if (!found && pos < rlen - match_req && rlen - pos <= 7) {
                for (; pos < rlen - match_req; ++pos) {
                    uint32_t s4 = 0;
                    std::memcpy(&s4, seq + pos, 4);
                    if (s4 == pa.a4) {
                        const int cmplen = std::min(rlen - pos, alen);
                        if (cmplen == 4 || std::memcmp(adata + 4, seq + pos + 4, static_cast<size_t>(cmplen - 4)) == 0) {
                            found_pos = pos;
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
    }
#endif
    if (!found) {
        for (; pos < rlen - match_req; ++pos) {
            const int cmplen = std::min(rlen - pos, alen);
            const int allowed = cmplen / allow_one_per;
            if (count_mismatches_bounded(adata, seq + pos, cmplen, allowed) <= allowed) {
                found_pos = pos;
                found = true;
                break;
            }
        }
    }
    if (!found) {
        const int ipos = find_one_indel_pos(seq, adata, rlen - match_req - 1, rlen - 1, alen);
        if (ipos >= 0) { found_pos = ipos; found = true; }
    }
    if (!found) {
        const int dpos = find_one_indel_pos(adata, seq, rlen - match_req, rlen, alen - 1);
        if (dpos >= 0) { found_pos = dpos; found = true; }
    }
    if (!found) return false;

    if (found_pos < 0) {
        trimmed_view = std::string_view(pa.seq).substr(0, static_cast<size_t>(alen + found_pos));
        rlen = 0;
    } else {
        trimmed_view = std::string_view(seq + found_pos, static_cast<size_t>(rlen - found_pos));
        rlen = found_pos;
    }
    return true;
}

// Exact fastp 1.3.6 PolyX::trimPolyG (compareReq=10).
// At i == 9 (the 10th base from the 3' end), allowed = 10 / 8 = 1, so any read with
// >= 2 non-'G' bases in its last 10 bases is guaranteed to break before i == 10.
inline void trim_poly_g(const char* seq, int& rlen) {
    if (rlen < POLY_G_MIN_LEN) return;
#ifdef __AVX2__
    if (rlen >= 16) {
        const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(seq + rlen - 16));
        const uint32_t eq = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8('G'))));
        if (__builtin_popcount(eq >> 6) <= POLY_G_MIN_LEN - 2) return;
    }
#endif
    constexpr int allow_one_per = 8;
    constexpr int max_mismatch = 5;
    int mismatch = 0;
    int i = 0;
    int first_g_pos = rlen - 1;
    for (i = 0; i < rlen; ++i) {
        if (seq[rlen - i - 1] != 'G') ++mismatch;
        else first_g_pos = rlen - i - 1;
        const int allowed = (i + 1) / allow_one_per;
        if (mismatch > max_mismatch || (mismatch > allowed && i >= POLY_G_MIN_LEN - 1)) break;
    }
    if (i >= POLY_G_MIN_LEN) rlen = first_g_pos;
}

// Exact fastp 1.3.6 Evaluator::isTwoColorSystem().
inline bool is_two_color_header(std::string_view hdr) {
    static constexpr std::array<std::string_view, 11> prefixes = {
        "@FS", "@MN", "@SH", "@NS", "@NB", "@NDX", "@VL", "@VH", "@A", "@NA", "@LH"
    };
    for (auto p : prefixes) {
        if (hdr.starts_with(p)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Exact fastp 1.3.6 Auto Adapter Detection (pigeonhole 8-mer index + 10-mer trie)
// ---------------------------------------------------------------------------
// Theorem: For any adapter match with cmplen = min(rlen - pos, alen) >= 8 and
// allowed = floor(cmplen / 16), 8 * (allowed + 1) <= cmplen always holds.
// By the pigeonhole principle, at least one of the disjoint 8-mers at offsets
// 0, 8, ..., 8 * floor(alen / 16) must match the read with zero mismatches.
struct KnownAdapterSeed {
    uint16_t aid;
    uint16_t shift;
};

struct KnownAdapterIndex {
    static constexpr size_t N = trim_detail::KNOWN_ADAPTERS.size();
    static constexpr size_t K8 = 1u << 16;
    alignas(64) std::array<uint64_t, K8 / 64> present{};
    std::array<uint32_t, K8 + 1> offsets{};
    std::vector<KnownAdapterSeed> seeds;
    std::array<int8_t, 256> acgt_code{};

    KnownAdapterIndex() {
        acgt_code.fill(-1);
        acgt_code['A'] = 0;
        acgt_code['C'] = 1;
        acgt_code['G'] = 2;
        acgt_code['T'] = 3;

        std::vector<std::vector<KnownAdapterSeed>> buckets(K8);
        for (size_t aid = 0; aid < N; ++aid) {
            const auto a = trim_detail::KNOWN_ADAPTERS[aid];
            const int alen = static_cast<int>(a.size());
            const int n_seeds = alen / 16 + 1;
            for (int j = 0; j < n_seeds; ++j) {
                const int shift = j * 8;
                if (shift + 8 > alen) break;
                uint32_t code = 0;
                for (int k = 0; k < 8; ++k) {
                    const int c = acgt_code[static_cast<uint8_t>(a[shift + k])];
                    code = (code << 2) | static_cast<uint32_t>(c);
                }
                buckets[code].push_back(KnownAdapterSeed{static_cast<uint16_t>(aid), static_cast<uint16_t>(shift)});
            }
        }
        uint32_t cur = 0;
        for (size_t k = 0; k < K8; ++k) {
            offsets[k] = cur;
            if (!buckets[k].empty()) {
                present[k >> 6] |= (1ULL << (k & 63));
                for (const auto& s : buckets[k]) seeds.push_back(s);
                cur = static_cast<uint32_t>(seeds.size());
            }
        }
        offsets[K8] = cur;
    }
};

const KnownAdapterIndex& known_adapter_index() {
    static const KnownAdapterIndex idx;
    return idx;
}

std::string check_known_adapters_fastp(const std::vector<std::string_view>& seqs, int threads,
                                       const std::atomic_bool* cancelled = nullptr) {
    constexpr size_t MAX_CHECK_READS = 100000;
    constexpr size_t MAX_CHECK_BASES = MAX_CHECK_READS * 1000;
    constexpr int MAX_HIT = 1000;
    constexpr int MATCH_REQ = 8;
    constexpr int ALLOW_ONE_PER = 16;

    const auto& kidx = known_adapter_index();
    constexpr size_t NA = KnownAdapterIndex::N;
    std::array<int, NA> possible_counts{};
    std::array<int, NA> mismatches{};
    std::array<uint8_t, NA> active{};
    active.fill(1);

    size_t limit = 0;
    size_t base_sum = 0;
    while (limit < seqs.size()) {
        const size_t next_reads = limit + 1;
        const size_t next_bases = base_sum + seqs[limit].size();
        if (next_reads > MAX_CHECK_READS || next_bases > MAX_CHECK_BASES) break;
        base_sum = next_bases;
        limit = next_reads;
    }

    size_t checked_reads = 0;
    int cur_max = 0;
    int last_prune_thresh = 0;
    constexpr size_t BLOCK = 4096;
    const uint64_t* present = kidx.present.data();

    struct Hit { uint16_t adapter; uint16_t mm; };
    const int nthreads = std::max(1, threads);
    // Flat per-thread hit storage avoids 4096 heap allocations per file.
    std::vector<std::vector<Hit>> th_hits(static_cast<size_t>(nthreads));
    std::array<uint32_t, BLOCK> hit_off{};
    std::array<uint16_t, BLOCK> hit_cnt{};
    std::array<uint8_t, BLOCK> hit_tid{};

    for (size_t bstart = 0; bstart < limit && cur_max <= MAX_HIT; bstart += BLOCK) {
        if (cancelled && cancelled->load(std::memory_order_relaxed)) return {};
        const size_t bend = std::min(limit, bstart + BLOCK);
        const size_t bcount = bend - bstart;

        #pragma omp parallel num_threads(nthreads) if(nthreads > 1 && bcount >= 256)
        {
            const int tid = omp_get_thread_num();
            auto& loc = th_hits[tid];
            loc.clear();
            std::array<int16_t, NA> best_pos;
            std::array<uint16_t, NA> best_mm{};
            std::array<uint16_t, NA> touched{};
            best_pos.fill(std::numeric_limits<int16_t>::max());
#ifdef __AVX2__
            alignas(32) uint8_t codes[MAX_READ_LEN + 32];
#endif

            #pragma omp for schedule(static)
            for (size_t bi = 0; bi < bcount; ++bi) {
                hit_cnt[bi] = 0;
                const std::string_view sv = seqs[bstart + bi];
                const char* rdata = sv.data();
                const int rlen = static_cast<int>(sv.size());
                if (rlen <= 19) continue; // shortest known adapter is 19 bp, fastp requires alen < rlen

                const int end_pos = rlen - MATCH_REQ;
                int n_touched = 0;

                auto check_seed = [&](uint32_t kmer, int seed_start) {
                    const uint32_t sb = kidx.offsets[kmer];
                    const uint32_t se = kidx.offsets[kmer + 1];
                    for (uint32_t si = sb; si < se; ++si) {
                        const uint16_t aid = kidx.seeds[si].aid;
                        if (!active[aid]) continue;
                        const int cand_pos = seed_start - static_cast<int>(kidx.seeds[si].shift);
                        if (cand_pos < 0 || cand_pos >= end_pos || cand_pos >= best_pos[aid]) continue;
                        const auto adapter = trim_detail::KNOWN_ADAPTERS[aid];
                        const int alen = static_cast<int>(adapter.size());
                        if (alen >= rlen) continue;
                        const int cmplen = std::min(rlen - cand_pos, alen);
                        const int allowed = cmplen / ALLOW_ONE_PER;
                        const int mm = count_mismatches_bounded(adapter.data(), rdata + cand_pos, cmplen, allowed);
                        if (mm <= allowed) {
                            if (best_pos[aid] == std::numeric_limits<int16_t>::max())
                                touched[n_touched++] = aid;
                            best_pos[aid] = static_cast<int16_t>(cand_pos);
                            best_mm[aid] = static_cast<uint16_t>(mm);
                        }
                    }
                };

                bool fast_done = false;
#ifdef __AVX2__
                if (rlen >= 32 && rlen <= static_cast<int>(MAX_READ_LEN)) {
                    const auto vA = _mm256_set1_epi8('A');
                    const auto vC = _mm256_set1_epi8('C');
                    const auto vG = _mm256_set1_epi8('G');
                    const auto vT = _mm256_set1_epi8('T');
                    const auto v1 = _mm256_set1_epi8(1);
                    const auto v2 = _mm256_set1_epi8(2);
                    auto all_ok = _mm256_set1_epi8(-1);
                    int p = 0;
                    for (; p + 32 <= rlen; p += 32) {
                        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rdata + p));
                        const auto eqA = _mm256_cmpeq_epi8(v, vA);
                        const auto eqC = _mm256_cmpeq_epi8(v, vC);
                        const auto eqG = _mm256_cmpeq_epi8(v, vG);
                        const auto eqT = _mm256_cmpeq_epi8(v, vT);
                        all_ok = _mm256_and_si256(all_ok, _mm256_or_si256(_mm256_or_si256(eqA, eqC),
                                                                          _mm256_or_si256(eqG, eqT)));
                        const auto b0 = _mm256_and_si256(_mm256_or_si256(eqC, eqT), v1);
                        const auto b1 = _mm256_and_si256(_mm256_or_si256(eqG, eqT), v2);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(codes + p), _mm256_or_si256(b0, b1));
                    }
                    bool clean = (_mm256_movemask_epi8(all_ok) == -1);
                    for (; clean && p < rlen; ++p) {
                        const int c = kidx.acgt_code[static_cast<uint8_t>(rdata[p])];
                        if (c < 0) clean = false;
                        else codes[p] = static_cast<uint8_t>(c);
                    }
                    if (clean) {
                        uint32_t kmer = (static_cast<uint32_t>(codes[0]) << 12) |
                                        (static_cast<uint32_t>(codes[1]) << 10) |
                                        (static_cast<uint32_t>(codes[2]) << 8) |
                                        (static_cast<uint32_t>(codes[3]) << 6) |
                                        (static_cast<uint32_t>(codes[4]) << 4) |
                                        (static_cast<uint32_t>(codes[5]) << 2) |
                                        static_cast<uint32_t>(codes[6]);
                        for (int q = 7; q < rlen; ++q) {
                            kmer = ((kmer << 2) | static_cast<uint32_t>(codes[q])) & 0xffffu;
                            if (__builtin_expect((present[kmer >> 6] >> (kmer & 63)) & 1ULL, 0)) {
                                check_seed(kmer, q - 7);
                            }
                        }
                        fast_done = true;
                    }
                }
#endif
                if (!fast_done) {
                    uint32_t kmer = 0;
                    int valid_run = 0;
                    for (int p = 0; p < rlen; ++p) {
                        const int c = kidx.acgt_code[static_cast<uint8_t>(rdata[p])];
                        if (c < 0) {
                            valid_run = 0;
                            kmer = 0;
                            continue;
                        }
                        kmer = ((kmer << 2) | static_cast<uint32_t>(c)) & 0xffffu;
                        if (++valid_run < 8) continue;
                        if (__builtin_expect((present[kmer >> 6] >> (kmer & 63)) & 1ULL, 0)) {
                            check_seed(kmer, p - 7);
                        }
                    }
                }
                if (n_touched > 0) {
                    if (n_touched > 1) std::sort(touched.begin(), touched.begin() + n_touched);
                    hit_tid[bi] = static_cast<uint8_t>(tid);
                    hit_off[bi] = static_cast<uint32_t>(loc.size());
                    hit_cnt[bi] = static_cast<uint16_t>(n_touched);
                    for (int t = 0; t < n_touched; ++t) {
                        const uint16_t aid = touched[t];
                        loc.push_back(Hit{aid, best_mm[aid]});
                        best_pos[aid] = std::numeric_limits<int16_t>::max();
                    }
                }
            }
        }

        // Exact sequential replay over the block (preserving curMaxCount > 20 pruning and > 1000 break).
        for (size_t bi = 0; bi < bcount; ++bi) {
            ++checked_reads;
            const uint16_t cnt = hit_cnt[bi];
            if (cnt) {
                const Hit* hp = th_hits[hit_tid[bi]].data() + hit_off[bi];
                for (uint16_t hi = 0; hi < cnt; ++hi) {
                    const Hit h = hp[hi];
                    if (cur_max > 20 && possible_counts[h.adapter] < cur_max / 10) continue;
                    const int c = ++possible_counts[h.adapter];
                    if (c > cur_max) cur_max = c;
                    mismatches[h.adapter] += h.mm;
                }
            }
            if (cur_max > 20) {
                const int thresh = cur_max / 10;
                if (thresh > last_prune_thresh) {
                    last_prune_thresh = thresh;
                    for (size_t a = 0; a < NA; ++a) {
                        if (active[a] && possible_counts[a] < thresh) active[a] = 0;
                    }
                }
            }
            if (cur_max > MAX_HIT) break;
        }
    }

    // Account for fastp's exact checkedReads increment before loop exit:
    // fastp increments checkedReads, then checks (checkedReads > MAX_CHECK_READS || checkedBases > MAX_CHECK_BASES)
    // BEFORE checking curMaxCount > MAX_HIT, so when breaking at limit < seqs.size() on MAX_CHECK_READS,
    // checkedReads in fastp is MAX_CHECK_READS + 1!
    if (cur_max <= MAX_HIT && limit < seqs.size()) ++checked_reads;
    else if (cur_max > MAX_HIT && checked_reads < seqs.size()) {
        // fastp breaks on the NEXT read after curMaxCount > MAX_HIT, AFTER checkedReads++.
        ++checked_reads;
    }

    int best_idx = -1;
    int max_count = 0;
    for (size_t a = 0; a < NA; ++a) {
        if (possible_counts[a] > max_count) {
            max_count = possible_counts[a];
            best_idx = static_cast<int>(a);
        }
    }
    if (best_idx >= 0) {
        const long cr = static_cast<long>(checked_reads);
        if (max_count > cr / 50 || (max_count > cr / 200 && mismatches[best_idx] < cr)) {
            return std::string(trim_detail::KNOWN_ADAPTERS[best_idx]);
        }
    }
    return {};
}

// Exact fastp 1.3.6 NucleotideTree for de novo adapter extension.
struct NucNode {
    int count = 0;
    char base = 'N';
    int children[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
};

class NucTree {
public:
    NucTree() { nodes_.emplace_back(); }

    void add_seq(const char* s, size_t len, bool reverse_dir) {
        int cur = 0;
        for (size_t i = 0; i < len; ++i) {
            const char ch = reverse_dir ? s[len - 1 - i] : s[i];
            if (ch == 'N') break;
            const int slot = ch & 0x07;
            int nxt = nodes_[cur].children[slot];
            if (nxt < 0) {
                nxt = static_cast<int>(nodes_.size());
                nodes_[cur].children[slot] = nxt;
                nodes_.emplace_back();
                nodes_[nxt].base = ch;
            }
            ++nodes_[nxt].count;
            cur = nxt;
        }
    }

    std::string dominant_path(bool& reached_leaf) const {
        std::string out;
        int cur = 0;
        while (true) {
            int total = 0;
            for (int i = 0; i < 8; ++i) {
                const int nxt = nodes_[cur].children[i];
                if (nxt >= 0) total += nodes_[nxt].count;
            }
            if (total < 50) break;
            bool has_dom = false;
            for (int i = 0; i < 8; ++i) {
                const int nxt = nodes_[cur].children[i];
                if (nxt < 0) continue;
                if (nodes_[nxt].count / static_cast<double>(total) >= 0.95) {
                    has_dom = true;
                    out.push_back(nodes_[nxt].base);
                    cur = nxt;
                    break;
                }
            }
            if (!has_dom) {
                reached_leaf = false;
                break;
            }
        }
        return out;
    }

private:
    std::vector<NucNode> nodes_;
};

inline int fastp_base_code(char c) {
    static constexpr std::array<int8_t, 256> kLut = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        t['A'] = 0;
        t['T'] = 1;
        t['C'] = 2;
        t['G'] = 3;
        return t;
    }();
    return kLut[static_cast<uint8_t>(c)];
}

std::string int2seq_10(uint32_t val) {
    static constexpr char bases[4] = {'A', 'T', 'C', 'G'};
    std::string s(10, 'N');
    for (int i = 9; i >= 0; --i) {
        s[i] = bases[val & 3u];
        val >>= 2;
    }
    return s;
}

// Precomputed 128 KiB validity bitset for 10-mers matching fastp's exact filter:
// k != 0, no base >= 6, G+C < 8, and (k >> 12) != 0xff.
struct ValidKmer10 {
    static constexpr int KSIZE = 1 << 20;
    std::array<uint64_t, KSIZE / 64> bits{};

    ValidKmer10() {
        for (int k = 1; k < KSIZE; ++k) {
            if ((k >> 12) == 0xff) continue;
            int atcg[4] = {0, 0, 0, 0};
            for (int i = 0; i < 10; ++i) ++atcg[(k >> (i * 2)) & 3];
            if (atcg[0] >= 6 || atcg[1] >= 6 || atcg[2] >= 6 || atcg[3] >= 6) continue;
            if (atcg[2] + atcg[3] >= 8) continue;
            bits[static_cast<size_t>(k) >> 6] |= (1ULL << (k & 63));
        }
    }
    bool test(int k) const noexcept {
        return (bits[static_cast<size_t>(k) >> 6] & (1ULL << (k & 63))) != 0;
    }
};

const ValidKmer10& valid_kmer10() {
    static const ValidKmer10 v;
    return v;
}

struct DeNovoScratch {
    std::vector<FastVec<uint16_t>> th_counts;
    void clear() noexcept { th_counts.clear(); th_counts.shrink_to_fit(); }
};

std::string detect_adapter_fastp(const std::vector<std::string_view>& seqs, int threads,
                                 const std::atomic_bool* cancelled = nullptr,
                                 DeNovoScratch* scratch = nullptr) {
    if (seqs.size() < 10000) return {};
    if (cancelled && cancelled->load(std::memory_order_relaxed)) return {};

    std::string known = check_known_adapters_fastp(seqs, threads, cancelled);
    if (known.size() > 8) return known;
    if (cancelled && cancelled->load(std::memory_order_relaxed)) return {};

    constexpr int KEYLEN = 10;
    constexpr int SHIFT_TAIL = 1;
    constexpr int KSIZE = 1 << (KEYLEN * 2);
    constexpr int NWORDS = KSIZE / 64;
    constexpr int TOPNUM = 10;
    const auto& valid_tbl = valid_kmer10();

    struct TopEntry {
        uint32_t count = 0;
        int key = 0;
    };
    auto insert_top = [](std::array<TopEntry, TOPNUM>& top, uint32_t val, int k) {
        if (val < top[TOPNUM - 1].count || (val == top[TOPNUM - 1].count && k <= top[TOPNUM - 1].key)) return;
        for (int t = TOPNUM - 1; t >= 0; --t) {
            if (val < top[t].count || (val == top[t].count && k < top[t].key)) {
                if (t < TOPNUM - 1) {
                    for (int m = TOPNUM - 1; m > t + 1; --m) top[m] = top[m - 1];
                    top[t + 1] = TopEntry{val, k};
                }
                return;
            } else if (t == 0) {
                for (int m = TOPNUM - 1; m > 0; --m) top[m] = top[m - 1];
                top[0] = TopEntry{val, k};
            }
        }
    };

    // Count 10-mers in [sb, se) into a thread-local 2 MiB uint16_t table with software prefetching.
    // Validity filtering is deferred to the 1M-entry merge pass (overflow pushes check valid_tbl
    // so invalid homopolymers saturate cleanly at 65535 without growing ovf).
    auto count_range = [&](size_t sb, size_t se, uint16_t* loc, std::vector<uint32_t>& ovf) {
#ifdef __AVX2__
        uint32_t keys[MAX_READ_LEN];
        alignas(32) uint8_t codes[MAX_READ_LEN + 32];
#endif
        for (size_t i = sb; i < se; ++i) {
            const auto sv = seqs[i];
            const int rlen = static_cast<int>(sv.size());
            const int span_end = rlen - SHIFT_TAIL;
            if (span_end < 20 + KEYLEN) continue;
            const char* d = sv.data() + 20;
            const int slen = span_end - 20;
#ifdef __AVX2__
            if (slen >= 32 && slen <= static_cast<int>(MAX_READ_LEN)) {
                const auto vA = _mm256_set1_epi8('A');
                const auto vT = _mm256_set1_epi8('T');
                const auto vC = _mm256_set1_epi8('C');
                const auto vG = _mm256_set1_epi8('G');
                const auto v1 = _mm256_set1_epi8(1);
                const auto v2 = _mm256_set1_epi8(2);
                auto all_ok = _mm256_set1_epi8(-1);
                int p = 0;
                for (; p + 32 <= slen; p += 32) {
                    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + p));
                    const auto eqA = _mm256_cmpeq_epi8(v, vA);
                    const auto eqT = _mm256_cmpeq_epi8(v, vT);
                    const auto eqC = _mm256_cmpeq_epi8(v, vC);
                    const auto eqG = _mm256_cmpeq_epi8(v, vG);
                    all_ok = _mm256_and_si256(all_ok, _mm256_or_si256(_mm256_or_si256(eqA, eqT),
                                                                      _mm256_or_si256(eqC, eqG)));
                    const auto b0 = _mm256_and_si256(_mm256_or_si256(eqT, eqG), v1);
                    const auto b1 = _mm256_and_si256(_mm256_or_si256(eqC, eqG), v2);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(codes + p), _mm256_or_si256(b0, b1));
                }
                bool clean = (_mm256_movemask_epi8(all_ok) == -1);
                for (; clean && p < slen; ++p) {
                    const int b = fastp_base_code(d[p]);
                    if (b < 0) clean = false;
                    else codes[p] = static_cast<uint8_t>(b);
                }
                if (clean) {
                    int n_keys = 0;
                    uint32_t key = 0;
                    for (int q = 0; q < KEYLEN - 1; ++q) key = (key << 2) | static_cast<uint32_t>(codes[q]);
                    for (int q = KEYLEN - 1; q < slen; ++q) {
                        key = ((key << 2) | static_cast<uint32_t>(codes[q])) & static_cast<uint32_t>(KSIZE - 1);
                        keys[n_keys++] = key;
                    }
                    for (int j = 0; j < n_keys; ++j) {
                        if (j + 8 < n_keys) __builtin_prefetch(&loc[keys[j + 8]], 1, 1);
                        const uint32_t k = keys[j];
                        const uint16_t c = loc[k];
                        if (__builtin_expect(c != 0xffffu, 1)) loc[k] = static_cast<uint16_t>(c + 1u);
                        else if (valid_tbl.test(static_cast<int>(k))) ovf.push_back(k);
                    }
                    continue;
                }
            }
#endif
            {
                uint32_t key = 0;
                int valid = 0;
                for (int p = 0; p < slen; ++p) {
                    const int b = fastp_base_code(d[p]);
                    if (b < 0) {
                        key = 0;
                        valid = 0;
                        continue;
                    }
                    key = ((key << 2) & static_cast<uint32_t>(KSIZE - 1)) | static_cast<uint32_t>(b);
                    if (++valid >= KEYLEN) {
                        const uint16_t c = loc[key];
                        if (__builtin_expect(c != 0xffffu, 1)) loc[key] = static_cast<uint16_t>(c + 1u);
                        else if (valid_tbl.test(static_cast<int>(key))) ovf.push_back(key);
                    }
                }
            }
        }
    };

    const int nthreads = std::max(1, threads);
    const int kthreads = (seqs.size() >= 16384 && nthreads > 1) ? std::min(nthreads, 8) : 1;
    std::array<TopEntry, TOPNUM> top{};
    uint64_t total = 0;

    DeNovoScratch local_scratch;
    auto& th_counts = scratch ? scratch->th_counts : local_scratch.th_counts;
    if (static_cast<int>(th_counts.size()) < kthreads) th_counts.resize(static_cast<size_t>(kthreads));

    if (kthreads == 1) {
        auto& loc = th_counts[0];
        if (loc.size() != KSIZE) loc.resize(KSIZE);
        std::memset(loc.data(), 0, static_cast<size_t>(KSIZE) * sizeof(uint16_t));
        std::vector<uint32_t> ovf;
        count_range(0, seqs.size(), loc.data(), ovf);
        std::unordered_map<uint32_t, uint32_t> overflow_map;
        for (uint32_t k : ovf) ++overflow_map[k];
        const bool has_ovf = !overflow_map.empty();
        const uint16_t* cptr = loc.data();
        for (int w = 0; w < NWORDS; ++w) {
            uint64_t mask = valid_tbl.bits[w];
            while (mask) {
                const int k = (w << 6) + __builtin_ctzll(mask);
                mask &= mask - 1ULL;
                uint32_t val = cptr[k];
                if (has_ovf && val == 65535u) {
                    auto it = overflow_map.find(static_cast<uint32_t>(k));
                    if (it != overflow_map.end()) val += it->second;
                }
                if (!val) continue;
                total += val;
                insert_top(top, val, k);
            }
        }
    } else {
        // Per-thread 2 MiB uint16_t tables fit in per-core L2 cache (zero atomic contention).
        std::vector<std::vector<uint32_t>> th_overflow(static_cast<size_t>(kthreads));
        std::vector<std::array<TopEntry, TOPNUM>> th_top(static_cast<size_t>(kthreads));
        std::vector<uint64_t> th_total(static_cast<size_t>(kthreads), 0);
        std::unordered_map<uint32_t, uint32_t> overflow_map;
        std::array<const uint16_t*, 16> c_ptrs{};

        #pragma omp parallel num_threads(kthreads)
        {
            const int tid = omp_get_thread_num();
            auto& loc = th_counts[tid];
            if (loc.size() != KSIZE) loc.resize(KSIZE);
            std::memset(loc.data(), 0, static_cast<size_t>(KSIZE) * sizeof(uint16_t));
            c_ptrs[tid] = loc.data();

            const size_t sb = (seqs.size() * static_cast<size_t>(tid)) / static_cast<size_t>(kthreads);
            const size_t se = (seqs.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(kthreads);
            count_range(sb, se, loc.data(), th_overflow[tid]);

            #pragma omp barrier
            #pragma omp single
            {
                for (const auto& o : th_overflow) {
                    for (uint32_t k : o) ++overflow_map[k];
                }
            }

            // Parallel merge & top-10 reduction directly over valid 10-mer bitset words.
            const int wb = (NWORDS * tid) / kthreads;
            const int we = (NWORDS * (tid + 1)) / kthreads;
            auto& ltop = th_top[tid];
            uint64_t ltot = 0;
            const bool has_ovf = !overflow_map.empty();
            for (int w = wb; w < we; ++w) {
                uint64_t mask = valid_tbl.bits[w];
                while (mask) {
                    const int k = (w << 6) + __builtin_ctzll(mask);
                    mask &= mask - 1ULL;
                    uint32_t val = 0;
                    for (int t = 0; t < kthreads; ++t) val += c_ptrs[t][k];
                    if (has_ovf && val >= 65535u) {
                        auto it = overflow_map.find(static_cast<uint32_t>(k));
                        if (it != overflow_map.end()) val += it->second;
                    }
                    if (!val) continue;
                    ltot += val;
                    insert_top(ltop, val, k);
                }
            }
            th_total[tid] = ltot;
        }

        for (int t = 0; t < kthreads; ++t) {
            total += th_total[t];
            for (const auto& e : th_top[t]) {
                if (e.count) insert_top(top, e.count, e.key);
            }
        }
    }

    constexpr uint64_t FOLD_THRESHOLD = 20;
    struct SeedCand {
        int seed;
        std::string str;
    };
    std::vector<SeedCand> cands;
    cands.reserve(TOPNUM);
    for (int t = 0; t < TOPNUM; ++t) {
        const int seed = top[t].key;
        if (seed == 0) continue;
        const uint64_t cnt = top[t].count;
        if (cnt < 10 || cnt * static_cast<uint64_t>(KSIZE) < total * FOLD_THRESHOLD) break;
        std::string seed_str = int2seq_10(static_cast<uint32_t>(seed));
        int diff = 0;
        for (size_t s = 0; s + 1 < seed_str.size(); ++s) diff += (seed_str[s] != seed_str[s + 1]);
        if (diff < 3) continue;
        cands.push_back(SeedCand{seed, std::move(seed_str)});
    }
    if (cands.empty()) return {};

    // Tag all <=10 candidate seeds in a compact 1 MiB table and scan seqs ONCE in parallel.
    std::vector<uint8_t> seed_tag(KSIZE, 0xffu);
    for (size_t s = 0; s < cands.size(); ++s) {
        seed_tag[cands[s].seed] = static_cast<uint8_t>(s);
    }
    struct SeedHit {
        uint32_t read_idx;
        uint16_t pos;
        uint8_t slot;
    };
    std::vector<std::vector<SeedHit>> th_hits(static_cast<size_t>(nthreads));
    #pragma omp parallel num_threads(nthreads) if(nthreads > 1)
    {
        const int tid = omp_get_thread_num();
        auto& loc = th_hits[tid];
        #pragma omp for schedule(static)
        for (size_t ri = 0; ri < seqs.size(); ++ri) {
            const auto sv = seqs[ri];
            const int rlen = static_cast<int>(sv.size());
            const int end_pos = std::min(rlen - KEYLEN - SHIFT_TAIL, 499);
            if (end_pos < 20) continue;
            const char* d = sv.data();
            int key = 0;
            int valid = 0;
            for (int p = 20; p < end_pos + KEYLEN; ++p) {
                const int b = fastp_base_code(d[p]);
                if (b < 0) {
                    key = 0;
                    valid = 0;
                    continue;
                }
                key = ((key << 2) & (KSIZE - 1)) | b;
                if (++valid >= KEYLEN) {
                    const uint8_t tag = seed_tag[key];
                    if (tag != 0xffu) {
                        loc.push_back(SeedHit{
                            static_cast<uint32_t>(ri),
                            static_cast<uint16_t>(p - (KEYLEN - 1)),
                            tag
                        });
                    }
                }
            }
        }
    }

    std::vector<NucTree> fwd_trees(cands.size());
    std::vector<NucTree> bwd_trees(cands.size());
    for (const auto& loc : th_hits) {
        for (const auto& h : loc) {
            const auto sv = seqs[h.read_idx];
            const int rlen = static_cast<int>(sv.size());
            const char* d = sv.data();
            fwd_trees[h.slot].add_seq(d + h.pos + KEYLEN, static_cast<size_t>(rlen - KEYLEN - SHIFT_TAIL - h.pos), false);
            bwd_trees[h.slot].add_seq(d, static_cast<size_t>(h.pos), true);
        }
    }

    for (size_t s = 0; s < cands.size(); ++s) {
        bool reached_leaf = true;
        std::string fwd = fwd_trees[s].dominant_path(reached_leaf);
        std::string bwd = bwd_trees[s].dominant_path(reached_leaf);
        std::reverse(bwd.begin(), bwd.end());
        std::string adapter = bwd + cands[s].str + fwd;
        if (adapter.size() > 60) adapter.resize(60);

        // Exact matchKnownAdapter check against KNOWN_ADAPTERS in sorted order.
        for (auto ka : trim_detail::KNOWN_ADAPTERS) {
            if (adapter.size() >= ka.size() && std::memcmp(adapter.data(), ka.data(), ka.size()) == 0) {
                return std::string(ka);
            }
        }
        if (reached_leaf) return adapter;
    }
    return {};
}

// ---------------------------------------------------------------------------
// Per-read stats, validation, filtering & ReadBatch encoding
// ---------------------------------------------------------------------------
struct ReadStatsAcc {
    uint64_t reads = 0;
    uint64_t bases = 0;
    uint64_t q20 = 0;
    uint64_t q30 = 0;
    uint64_t gc = 0;
    uint32_t max_cycles = 0;

    void merge(const ReadStatsAcc& o) {
        reads += o.reads;
        bases += o.bases;
        q20 += o.q20;
        q30 += o.q30;
        gc += o.gc;
        if (o.max_cycles > max_cycles) max_cycles = o.max_cycles;
    }
};

struct AdapterKeyCmp {
    bool operator()(const std::string& a, const std::string& b) const {
        if (a.size() != b.size()) return a.size() < b.size();
        return a < b;
    }
};

struct TrimStatsAcc {
    ReadStatsAcc pre1, pre2, post1, post2;
    uint64_t filter_counts[FILTER_RESULT_TYPES]{};
    uint64_t insert_hist[INSERT_SIZE_MAX + 1]{};
    uint64_t adapter_trimmed_reads = 0;
    uint64_t adapter_trimmed_bases = 0;
    uint64_t singletons_discarded = 0;
    std::unordered_map<std::string, uint64_t> adapter1;
    std::unordered_map<std::string, uint64_t> adapter2;

    static bool is_low_complexity(std::string_view s) {
        if (s.size() <= 1) return true;
        size_t diff = 0;
        for (size_t i = 0; i + 1 < s.size(); ++i) diff += (s[i] != s[i + 1]);
        return diff < s.size() / 2;
    }

    static void record_adapter_map(std::unordered_map<std::string, uint64_t>& m, std::string_view a) {
        if (a.empty()) return;
        std::string key(a);
        auto it = m.find(key);
        if (it != m.end()) {
            ++it->second;
            return;
        }
        if (m.size() > MAX_ADAPTER_REC || (m.size() > LOW_COMPLEXITY_SKIP && is_low_complexity(a))) return;
        m.emplace(std::move(key), 1ULL);
    }

    void add_adapter(std::string_view a, bool is_r2) {
        if (a.empty()) return;
        adapter_trimmed_bases += a.size();
        record_adapter_map(is_r2 ? adapter2 : adapter1, a);
    }

    void add_adapter_pair(std::string_view a1, std::string_view a2) {
        adapter_trimmed_bases += a1.size() + a2.size();
        if (!a1.empty()) record_adapter_map(adapter1, a1);
        if (!a2.empty()) record_adapter_map(adapter2, a2);
    }

    void merge(const TrimStatsAcc& o) {
        pre1.merge(o.pre1);
        pre2.merge(o.pre2);
        post1.merge(o.post1);
        post2.merge(o.post2);
        for (int i = 0; i < FILTER_RESULT_TYPES; ++i) filter_counts[i] += o.filter_counts[i];
        for (int i = 0; i <= INSERT_SIZE_MAX; ++i) insert_hist[i] += o.insert_hist[i];
        adapter_trimmed_reads += o.adapter_trimmed_reads;
        adapter_trimmed_bases += o.adapter_trimmed_bases;
        singletons_discarded += o.singletons_discarded;
        for (const auto& [k, v] : o.adapter1) adapter1[k] += v;
        for (const auto& [k, v] : o.adapter2) adapter2[k] += v;
    }
};

inline std::string_view parse_and_validate_name(std::string_view hdr, int mate, std::string& err) {
    if (hdr.size() < 2 || hdr[0] != '@' || static_cast<unsigned char>(hdr[1]) <= ' ') {
        err = "expected @ followed by a read name";
        return {};
    }
    size_t n = 1;
    while (n < hdr.size() && static_cast<unsigned char>(hdr[n]) > ' ') ++n;
    std::string_view name = hdr.substr(1, n - 1);
    if (mate) {
        const std::string_view tag = hdr.substr(n);
        if (tag.size() >= 5 && tag[0] == ' ' && (tag[1] == '1' || tag[1] == '2') &&
            tag[2] == ':' && (tag[3] == 'Y' || tag[3] == 'N') && tag[4] == ':' &&
            tag[1] != static_cast<char>('0' + mate)) {
            err = "wrong Illumina mate field";
            return {};
        }
        if (name.ends_with("/1") || name.ends_with("/2")) {
            if (name.back() != static_cast<char>('0' + mate)) {
                err = "wrong mate suffix on paired-end read";
                return {};
            }
            name.remove_suffix(2);
        }
        if (name.empty()) {
            err = "empty paired-end read name";
            return {};
        }
    }
    return name;
}

struct RawBaseStats {
    uint32_t q20 = 0;
    uint32_t q30 = 0;
    uint32_t gc = 0;
    uint16_t quality_sum = 0;
    int low_qual = 0;
    int n_bases = 0;
};

// Single-pass fused raw validation, pre-filtering stats, duplication hash accumulation,
// and base/penalty pre-encoding into stack buffers. Passing untrimmed reads become two
// small memcpy() calls with zero second scan over sequence or quality strings.
inline bool validate_stat_encode_hash_raw(const RawRec& r, const uint8_t* base_lut, const uint8_t* pen_lut,
                                          uint32_t hash_pos_offset, uint32_t& h0, uint32_t& h1,
                                          ReadStatsAcc& stats, RawBaseStats& out,
                                          uint8_t* enc_seq, uint8_t* enc_pen, std::string& err) {
    if (r.sep_len == 0 || r.sep[0] != '+') { err = "expected + separator"; return false; }
    if (r.seq_len != r.qual_len) { err = "sequence/quality length mismatch"; return false; }
    if (r.seq_len == 0) { err = "empty sequence"; return false; }
    if (r.seq_len > MAX_READ_LEN) { err = "read exceeds 512 bases"; return false; }

    const auto& tbl = dup_tables();
    const uint32_t* dp0 = tbl.prime0;
    const uint32_t* dp1 = tbl.prime1;
    const uint8_t* dbv = tbl.base_val;
    uint32_t s0 = h0, s1 = h1;

    const char* s = r.seq;
    const char* q = r.qual;
    const uint32_t len = r.seq_len;
    uint32_t q20 = 0, q30 = 0, gc = 0;
    uint16_t quality_sum = 0;
    int low_qual = 0, n_bases = 0;
    uint32_t i = 0;

#ifdef __AVX2__
    if (len >= 16) {
        auto lut256 = [](const uint8_t* src) {
            return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        };
        alignas(16) static constexpr uint8_t kDupLut[16] = {
            7, 74, 31, 222, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13
        };

        auto acc0 = _mm256_setzero_si256();
        auto acc1 = _mm256_setzero_si256();
        auto accum8 = [&](__m128i bytes8, uint32_t base_pos) {
            const auto bv32 = _mm256_cvtepu8_epi32(bytes8);
            const uint32_t idx = base_pos & 511u;
            const auto vp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp0 + idx));
            const auto vp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp1 + idx));
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(vp0, bv32));
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(vp1, bv32));
        };

        // Pass 1 (seq): validate + encode + N/GC stats + dup hash (fits <=13 YMM regs, zero spills).
        uint32_t bad_mask = 0;
        {
            const auto b_lo = lut256(base_lut + 96);
            const auto b_hi = lut256(base_lut + 112);
            const auto v_dup_lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kDupLut)));
            const auto v32 = _mm256_set1_epi8(32);
            const auto v96 = _mm256_set1_epi8(96);
            const auto v111 = _mm256_set1_epi8(111);
            const auto v_N = _mm256_set1_epi8('N');
            const auto v_dot = _mm256_set1_epi8('.');
            const auto v_n = _mm256_set1_epi8('n');
            const auto v1 = _mm256_set1_epi8(1);
            auto bad = _mm256_setzero_si256();

            for (; i + 32 <= len; i += 32) {
                const auto sv_orig = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
                n_bases += __builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv_orig, v_N))));

                auto sv = _mm256_blendv_epi8(sv_orig, v_n, _mm256_cmpeq_epi8(sv_orig, v_dot));
                sv = _mm256_or_si256(sv, v32);
                const auto b = _mm256_blendv_epi8(_mm256_shuffle_epi8(b_lo, sv),
                                                  _mm256_shuffle_epi8(b_hi, sv),
                                                  _mm256_cmpgt_epi8(sv, v111));
                bad = _mm256_or_si256(bad, _mm256_or_si256(b, _mm256_cmpgt_epi8(v96, sv)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(enc_seq + i), b);

                // For b in {0..4}, bit 1 of (b + 1) is 1 iff b in {1, 2} (C/G); shift into bit 7 for movemask.
                const auto gc_bits = _mm256_slli_epi16(_mm256_add_epi8(b, v1), 6);
                gc += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(gc_bits))));

                const auto dup_idx = _mm256_or_si256(b, _mm256_srli_epi16(_mm256_and_si256(sv_orig, v32), 3));
                const auto mapped = _mm256_shuffle_epi8(v_dup_lut, dup_idx);
                const __m128i mlo = _mm256_castsi256_si128(mapped);
                const __m128i mhi = _mm256_extracti128_si256(mapped, 1);
                accum8(mlo, hash_pos_offset + i);
                accum8(_mm_srli_si128(mlo, 8), hash_pos_offset + i + 8);
                accum8(mhi, hash_pos_offset + i + 16);
                accum8(_mm_srli_si128(mhi, 8), hash_pos_offset + i + 24);
            }
            bad_mask |= static_cast<uint32_t>(_mm256_movemask_epi8(bad));
            if (i + 16 <= len) {
                const auto sv_orig = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
                n_bases += __builtin_popcount(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(sv_orig, _mm_set1_epi8('N')))));
                auto sv = _mm_blendv_epi8(sv_orig, _mm_set1_epi8('n'), _mm_cmpeq_epi8(sv_orig, _mm_set1_epi8('.')));
                sv = _mm_or_si128(sv, _mm_set1_epi8(32));
                const auto b = _mm_blendv_epi8(_mm_shuffle_epi8(_mm256_castsi256_si128(b_lo), sv),
                                               _mm_shuffle_epi8(_mm256_castsi256_si128(b_hi), sv),
                                               _mm_cmpgt_epi8(sv, _mm_set1_epi8(111)));
                const auto bad16 = _mm_or_si128(b, _mm_cmpgt_epi8(_mm_set1_epi8(96), sv));
                bad_mask |= static_cast<uint32_t>(_mm_movemask_epi8(bad16));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(enc_seq + i), b);

                const auto gc_bits = _mm_slli_epi16(_mm_add_epi8(b, _mm_set1_epi8(1)), 6);
                gc += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm_movemask_epi8(gc_bits))));

                const auto dup_idx = _mm_or_si128(b, _mm_srli_epi16(_mm_and_si128(sv_orig, _mm_set1_epi8(32)), 3));
                const auto mapped = _mm_shuffle_epi8(_mm256_castsi256_si128(v_dup_lut), dup_idx);
                accum8(mapped, hash_pos_offset + i);
                accum8(_mm_srli_si128(mapped, 8), hash_pos_offset + i + 8);
                i += 16;
            }
        }
        if (bad_mask != 0) {
            err = "invalid nucleotide or Phred+33 quality";
            return false;
        }
        s0 += hsum32_avx2(acc0);
        s1 += hsum32_avx2(acc1);

        // Pass 2 (qual): validate + Q15/Q20/Q30/qsum + penalty encode (fits <=13 YMM regs, zero spills).
        {
            const auto p0_lut = lut256(pen_lut + 32);
            const auto p1_lut = lut256(pen_lut + 48);
            const auto p2_lut = lut256(pen_lut + 64);
            const auto v33 = _mm256_set1_epi8(33);
            const auto v47 = _mm256_set1_epi8(47);
            const auto v63 = _mm256_set1_epi8(63);
            const auto v73 = _mm256_set1_epi8(73);
            const auto v126 = _mm256_set1_epi8(126);
            const auto v_q15 = _mm256_set1_epi8(QUALIFIED_PHRED_ASCII);
            const auto v_q20 = _mm256_set1_epi8('5' - 1);
            const auto v_q30 = _mm256_set1_epi8('?' - 1);
            const auto vzero = _mm256_setzero_si256();
            auto bad = _mm256_setzero_si256();
            auto qsum = _mm256_setzero_si256();

            uint32_t qi = 0;
            for (; qi + 32 <= len; qi += 32) {
                auto qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + qi));
                bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi8(v33, qv), _mm256_cmpgt_epi8(qv, v126)));
                low_qual += __builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_q15, qv))));
                q20 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(qv, v_q20)))));
                q30 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(qv, v_q30)))));

                const auto phred = _mm256_and_si256(_mm256_cmpgt_epi8(qv, v47), _mm256_sub_epi8(qv, v33));
                qsum = _mm256_add_epi64(qsum, _mm256_sad_epu8(phred, vzero));
                qv = _mm256_min_epu8(qv, v73);
                auto pen = _mm256_blendv_epi8(_mm256_shuffle_epi8(p0_lut, qv), _mm256_shuffle_epi8(p1_lut, qv),
                                              _mm256_cmpgt_epi8(qv, v47));
                pen = _mm256_blendv_epi8(pen, _mm256_shuffle_epi8(p2_lut, qv), _mm256_cmpgt_epi8(qv, v63));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(enc_pen + qi), pen);
            }
            bad_mask |= static_cast<uint32_t>(_mm256_movemask_epi8(bad));
            auto halves = _mm_add_epi64(_mm256_castsi256_si128(qsum), _mm256_extracti128_si256(qsum, 1));
            if (qi + 16 <= len) {
                auto qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + qi));
                const auto bad16 = _mm_or_si128(_mm_cmpgt_epi8(_mm_set1_epi8(33), qv),
                                                _mm_cmpgt_epi8(qv, _mm_set1_epi8(126)));
                bad_mask |= static_cast<uint32_t>(_mm_movemask_epi8(bad16));
                low_qual += __builtin_popcount(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(_mm_set1_epi8(QUALIFIED_PHRED_ASCII), qv))));
                q20 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(qv, _mm_set1_epi8('5' - 1))))));
                q30 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(qv, _mm_set1_epi8('?' - 1))))));

                const auto phred = _mm_and_si128(_mm_cmpgt_epi8(qv, _mm_set1_epi8(47)), _mm_sub_epi8(qv, _mm_set1_epi8(33)));
                halves = _mm_add_epi64(halves, _mm_sad_epu8(phred, _mm_setzero_si128()));
                qv = _mm_min_epu8(qv, _mm_set1_epi8(73));
                auto pen = _mm_blendv_epi8(_mm_shuffle_epi8(_mm256_castsi256_si128(p0_lut), qv),
                                           _mm_shuffle_epi8(_mm256_castsi256_si128(p1_lut), qv),
                                           _mm_cmpgt_epi8(qv, _mm_set1_epi8(47)));
                pen = _mm_blendv_epi8(pen, _mm_shuffle_epi8(_mm256_castsi256_si128(p2_lut), qv),
                                      _mm_cmpgt_epi8(qv, _mm_set1_epi8(63)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(enc_pen + qi), pen);
            }
            if (bad_mask != 0) {
                err = "invalid nucleotide or Phred+33 quality";
                return false;
            }
            quality_sum = static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_add_epi64(halves, _mm_srli_si128(halves, 8))));
        }
    }
#endif
    for (; i < len; ++i) {
        const uint8_t ch = static_cast<uint8_t>(s[i]);
        const uint8_t qv = static_cast<uint8_t>(q[i]);
        const uint8_t b = base_lut[ch];
        if (b == INVALID_BASE || qv < 33 || qv > 126) {
            err = "invalid nucleotide or Phred+33 quality";
            return false;
        }
        enc_seq[i] = b;
        enc_pen[i] = pen_lut[qv];
        if (qv >= 48) quality_sum = static_cast<uint16_t>(quality_sum + (qv - 33));
        gc += (b == 1 || b == 2);
        low_qual += (qv < QUALIFIED_PHRED_ASCII);
        n_bases += (s[i] == 'N');
        q20 += (qv >= '5');
        q30 += (qv >= '?');
        const uint32_t idx = (hash_pos_offset + i) & 511u;
        const uint32_t dv = static_cast<uint32_t>(dbv[ch]);
        s0 += dp0[idx] * dv;
        s1 += dp1[idx] * dv;
    }

    s0 += tbl.pos_sum0[hash_pos_offset + len] - tbl.pos_sum0[hash_pos_offset];
    s1 += tbl.pos_sum1[hash_pos_offset + len] - tbl.pos_sum1[hash_pos_offset];
    h0 = s0;
    h1 = s1;

    out = RawBaseStats{q20, q30, gc, quality_sum, low_qual, n_bases};
    ++stats.reads;
    stats.bases += len;
    stats.q20 += q20;
    stats.q30 += q30;
    stats.gc += gc;
    if (len > stats.max_cycles) stats.max_cycles = len;
    return true;
}

inline int pass_filter_counts(int low_qual, int n_bases, int rlen, int min_length) {
    if (rlen <= 0) return FAIL_LENGTH;
    if (low_qual > (UNQUALIFIED_PERCENT_LIMIT * rlen / 100.0)) return FAIL_QUALITY;
    if (n_bases > N_BASE_LIMIT) return FAIL_N_BASE;
    if (rlen < min_length) return FAIL_LENGTH;
    return PASS_FILTER;
}

// Exact fastp 1.3.6 Filter::passFilter (Q15, 40% unqualified, 5 N, min_length).
inline int pass_filter_fastp(const char* seq, const char* qual, int rlen, int min_length) {
    if (!seq || rlen <= 0) return FAIL_LENGTH;
    int low_qual = 0;
    int n_bases = 0;
    int i = 0;
#ifdef __AVX2__
    if (rlen >= 32) {
        const auto v_thresh = _mm256_set1_epi8(QUALIFIED_PHRED_ASCII);
        const auto v_n = _mm256_set1_epi8('N');
        for (; i + 32 <= rlen; i += 32) {
            const auto qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qual + i));
            const auto sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + i));
            // Phred+33 chars are in [33, 126], so signed cmpgt(thresh, qv) <=> qv < thresh.
            low_qual += __builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_thresh, qv))));
            n_bases += __builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv, v_n))));
        }
    }
#endif
    for (; i < rlen; ++i) {
        if (static_cast<uint8_t>(qual[i]) < QUALIFIED_PHRED_ASCII) ++low_qual;
        if (seq[i] == 'N') ++n_bases;
    }
    if (low_qual > (UNQUALIFIED_PERCENT_LIMIT * rlen / 100.0)) return FAIL_QUALITY;
    if (n_bases > N_BASE_LIMIT) return FAIL_N_BASE;
    if (rlen < min_length) return FAIL_LENGTH;
    return PASS_FILTER;
}

// Copy pre-encoded bases/penalties into ReadBatch AND accumulate post-filtering stats.
// When untrimmed_stats != nullptr, reuses pre-computed quality_sum/Q20/Q30/GC directly.
inline void encode_and_stat_passing(ReadBatch& batch, std::string_view name,
                                    const char* seq, const char* qual, int rlen,
                                    const uint8_t* enc_seq, const uint8_t* enc_pen,
                                    bool keep_raw, ReadStatsAcc& post,
                                    const RawBaseStats* untrimmed_stats) {
    const size_t off = batch.seq.size();
    const size_t len = static_cast<size_t>(rlen);
    batch.offsets.push_back(static_cast<uint32_t>(off));
    batch.lengths.push_back(static_cast<uint16_t>(len));
    batch.seq.resize(off + len);
    batch.pen.resize(off + len);

    std::memcpy(batch.seq.data() + off, enc_seq, len);
    std::memcpy(batch.pen.data() + off, enc_pen, len);

    uint16_t quality_sum = 0;
    uint32_t q20 = 0, q30 = 0, gc = 0;
    if (untrimmed_stats) {
        quality_sum = untrimmed_stats->quality_sum;
        q20 = untrimmed_stats->q20;
        q30 = untrimmed_stats->q30;
        gc = untrimmed_stats->gc;
    } else {
        size_t i = 0;
#ifdef __AVX2__
        if (len >= 32) {
            const auto v1 = _mm256_set1_epi8(1);
            const auto v2 = _mm256_set1_epi8(2);
            const auto v33 = _mm256_set1_epi8(33);
            const auto v47 = _mm256_set1_epi8(47);
            const auto v_q20 = _mm256_set1_epi8('5' - 1);
            const auto v_q30 = _mm256_set1_epi8('?' - 1);
            const auto vzero = _mm256_setzero_si256();
            auto sum = _mm256_setzero_si256();
            for (; i + 32 <= len; i += 32) {
                const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(enc_seq + i));
                const auto is_gc = _mm256_or_si256(_mm256_cmpeq_epi8(b, v1), _mm256_cmpeq_epi8(b, v2));
                gc += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(is_gc))));

                const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qual + i));
                q20 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(q, v_q20)))));
                q30 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(q, v_q30)))));
                const auto phred = _mm256_and_si256(_mm256_cmpgt_epi8(q, v47), _mm256_sub_epi8(q, v33));
                sum = _mm256_add_epi64(sum, _mm256_sad_epu8(phred, vzero));
            }
            auto halves = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            quality_sum = static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_add_epi64(halves, _mm_srli_si128(halves, 8))));
        }
#endif
        for (; i < len; ++i) {
            const uint8_t b = enc_seq[i];
            const uint8_t qv = static_cast<uint8_t>(qual[i]);
            if (qv >= 48) quality_sum = static_cast<uint16_t>(quality_sum + (qv - 33));
            gc += (b == 1 || b == 2);
            q20 += (qv >= '5');
            q30 += (qv >= '?');
        }
    }

    batch.quality_sums.push_back(quality_sum);
    if (keep_raw) {
        batch.names.emplace_back(name);
        batch.raw_seqs.emplace_back(seq, len);
        batch.raw_quals.emplace_back(qual, len);
    }
    ++batch.count;
    ++post.reads;
    post.bases += len;
    post.q20 += q20;
    post.q30 += q30;
    post.gc += gc;
    if (rlen > static_cast<int>(post.max_cycles)) post.max_cycles = static_cast<uint32_t>(rlen);
}

// ---------------------------------------------------------------------------
// JSON & HTML report writers (zero external JSON library dependency)
// ---------------------------------------------------------------------------
std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (static_cast<unsigned char>(c) >= 0x20) out.push_back(c);
    }
    return out;
}

void write_adapter_counts_json(FILE* f, const std::unordered_map<std::string, uint64_t>& raw_map) {
    std::map<std::string, uint64_t, AdapterKeyCmp> ordered(raw_map.begin(), raw_map.end());
    uint64_t total = 0;
    for (const auto& [k, v] : ordered) total += v;
    if (!total) return;
    const double dtotal = static_cast<double>(total);
    uint64_t reported = 0;
    bool first = true;
    for (const auto& [k, v] : ordered) {
        if (static_cast<double>(v) / dtotal < 0.01) continue;
        std::fprintf(f, "%s\"%s\": %llu", first ? "" : ", ", json_escape(k).c_str(),
                     static_cast<unsigned long long>(v));
        first = false;
        reported += v;
    }
    const uint64_t others = total - reported;
    if (others > 0) {
        std::fprintf(f, "%s\"others\": %llu", first ? "" : ", ",
                     static_cast<unsigned long long>(others));
    }
}

std::string html_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string join_csv(const std::vector<std::string>& items) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out.push_back(',');
        out += items[i];
    }
    return out;
}

struct PerFileReport {
    size_t index = 0;
    std::string first_path, second_path;
    std::string poly_g_mode;
    bool poly_g_enabled = false;
    std::string adapter1, adapter2;
    TrimStatsAcc stats;
    uint64_t dup_total_reads = 0;
    uint64_t dup_duplicate_reads = 0;

    double dup_rate() const {
        return dup_total_reads ? static_cast<double>(dup_duplicate_reads) / static_cast<double>(dup_total_reads) : 0.0;
    }
};

std::string build_file_command(const FastpOptions& opt, bool paired, bool adapter_enabled,
                               const std::string& first_path, const std::string& second_path,
                               bool poly_g_enabled) {
    std::string cmd = "nvichip --trim -i " + first_path;
    if (paired) cmd += " -I " + second_path;
    cmd += " --length_required " + std::to_string(opt.min_length.value());
    if (!opt.prefix.empty()) {
        cmd += " --trim-prefix " + opt.prefix + " --trim_front1 " + std::to_string(opt.prefix.size());
    } else if (opt.front1) {
        cmd += " --trim_front1 " + std::to_string(*opt.front1) +
               " --trim_front2 " + std::to_string(opt.front2.value());
    }
    if (!adapter_enabled) cmd += " --disable_adapter_trimming";
    else if (opt.adapter != "auto") {
        cmd += " --adapter_sequence " + opt.adapter;
        if (!opt.adapter2.empty()) cmd += " --adapter_sequence_r2 " + opt.adapter2;
    } else if (paired) cmd += " --detect_adapter_for_pe";
    cmd += poly_g_enabled ? " --trim_poly_g" : " --disable_trim_poly_g";
    return cmd;
}

int compute_insert_peak(const TrimStatsAcc& st) {
    int peak = 0;
    int64_t max_cnt = -1;
    for (int i = 0; i < INSERT_SIZE_MAX; ++i) {
        if (static_cast<int64_t>(st.insert_hist[i]) > max_cnt) {
            max_cnt = static_cast<int64_t>(st.insert_hist[i]);
            peak = i;
        }
    }
    return peak;
}

void write_trim_section_json(FILE* jf, const char* ind, bool paired, bool adapter_enabled,
                             bool write_adapter_cutting, bool include_fastp_version,
                             const std::string& adapter1, const std::string& adapter2,
                             const TrimStatsAcc& st, double dup_rate) {
    const uint64_t pre_reads = st.pre1.reads + (paired ? st.pre2.reads : 0);
    const uint64_t pre_bases = st.pre1.bases + (paired ? st.pre2.bases : 0);
    const uint64_t pre_q20 = st.pre1.q20 + (paired ? st.pre2.q20 : 0);
    const uint64_t pre_q30 = st.pre1.q30 + (paired ? st.pre2.q30 : 0);
    const uint64_t pre_gc = st.pre1.gc + (paired ? st.pre2.gc : 0);

    const uint64_t post_reads = st.post1.reads + (paired ? st.post2.reads : 0);
    const uint64_t post_bases = st.post1.bases + (paired ? st.post2.bases : 0);
    const uint64_t post_q20 = st.post1.q20 + (paired ? st.post2.q20 : 0);
    const uint64_t post_q30 = st.post1.q30 + (paired ? st.post2.q30 : 0);
    const uint64_t post_gc = st.post1.gc + (paired ? st.post2.gc : 0);

    auto rate = [](uint64_t num, uint64_t den) {
        return den ? static_cast<double>(num) / static_cast<double>(den) : 0.0;
    };
    auto mean_len = [](const ReadStatsAcc& r) -> uint64_t {
        return r.reads ? (r.bases / r.reads) : 0ULL;
    };

    const std::string seq_info = paired
        ? ("paired end (" + std::to_string(st.pre1.max_cycles) + " cycles + " +
           std::to_string(st.pre2.max_cycles) + " cycles)")
        : ("single end (" + std::to_string(st.pre1.max_cycles) + " cycles)");

    std::fprintf(jf, "%s\"summary\": {\n", ind);
    if (include_fastp_version)
        std::fprintf(jf, "%s  \"fastp_version\": \"nvichip-%s\",\n", ind, version);
    std::fprintf(jf, "%s  \"sequencing\": \"%s\",\n", ind, seq_info.c_str());
    std::fprintf(jf, "%s  \"before_filtering\": {\n", ind);
    std::fprintf(jf, "%s    \"total_reads\": %llu,\n", ind, static_cast<unsigned long long>(pre_reads));
    std::fprintf(jf, "%s    \"total_bases\": %llu,\n", ind, static_cast<unsigned long long>(pre_bases));
    std::fprintf(jf, "%s    \"q20_bases\": %llu,\n", ind, static_cast<unsigned long long>(pre_q20));
    std::fprintf(jf, "%s    \"q30_bases\": %llu,\n", ind, static_cast<unsigned long long>(pre_q30));
    std::fprintf(jf, "%s    \"q20_rate\": %.6g,\n", ind, rate(pre_q20, pre_bases));
    std::fprintf(jf, "%s    \"q30_rate\": %.6g,\n", ind, rate(pre_q30, pre_bases));
    std::fprintf(jf, "%s    \"read1_mean_length\": %llu,\n", ind, static_cast<unsigned long long>(mean_len(st.pre1)));
    if (paired)
        std::fprintf(jf, "%s    \"read2_mean_length\": %llu,\n", ind, static_cast<unsigned long long>(mean_len(st.pre2)));
    std::fprintf(jf, "%s    \"gc_content\": %.6g\n", ind, rate(pre_gc, pre_bases));
    std::fprintf(jf, "%s  },\n", ind);
    std::fprintf(jf, "%s  \"after_filtering\": {\n", ind);
    std::fprintf(jf, "%s    \"total_reads\": %llu,\n", ind, static_cast<unsigned long long>(post_reads));
    std::fprintf(jf, "%s    \"total_bases\": %llu,\n", ind, static_cast<unsigned long long>(post_bases));
    std::fprintf(jf, "%s    \"q20_bases\": %llu,\n", ind, static_cast<unsigned long long>(post_q20));
    std::fprintf(jf, "%s    \"q30_bases\": %llu,\n", ind, static_cast<unsigned long long>(post_q30));
    std::fprintf(jf, "%s    \"q20_rate\": %.6g,\n", ind, rate(post_q20, post_bases));
    std::fprintf(jf, "%s    \"q30_rate\": %.6g,\n", ind, rate(post_q30, post_bases));
    std::fprintf(jf, "%s    \"read1_mean_length\": %llu,\n", ind, static_cast<unsigned long long>(mean_len(st.post1)));
    if (paired)
        std::fprintf(jf, "%s    \"read2_mean_length\": %llu,\n", ind, static_cast<unsigned long long>(mean_len(st.post2)));
    std::fprintf(jf, "%s    \"gc_content\": %.6g\n", ind, rate(post_gc, post_bases));
    std::fprintf(jf, "%s  }\n", ind);
    std::fprintf(jf, "%s},\n", ind);

    std::fprintf(jf, "%s\"filtering_result\": {\n", ind);
    std::fprintf(jf, "%s  \"passed_filter_reads\": %llu,\n", ind, static_cast<unsigned long long>(st.filter_counts[PASS_FILTER]));
    std::fprintf(jf, "%s  \"low_quality_reads\": %llu,\n", ind, static_cast<unsigned long long>(st.filter_counts[FAIL_QUALITY]));
    std::fprintf(jf, "%s  \"too_many_N_reads\": %llu,\n", ind, static_cast<unsigned long long>(st.filter_counts[FAIL_N_BASE]));
    if (adapter_enabled)
        std::fprintf(jf, "%s  \"adapter_dimer_reads\": %llu,\n", ind, static_cast<unsigned long long>(st.filter_counts[FAIL_ADAPTER_DIMER]));
    std::fprintf(jf, "%s  \"too_short_reads\": %llu,\n", ind, static_cast<unsigned long long>(st.filter_counts[FAIL_LENGTH]));
    std::fprintf(jf, "%s  \"too_long_reads\": %llu\n", ind, static_cast<unsigned long long>(st.filter_counts[FAIL_TOO_LONG]));
    std::fprintf(jf, "%s},\n", ind);

    std::fprintf(jf, "%s\"duplication\": {\n", ind);
    std::fprintf(jf, "%s  \"rate\": %.6g\n", ind, dup_rate);
    std::fprintf(jf, "%s},\n", ind);

    if (paired) {
        const int peak_isize = compute_insert_peak(st);
        std::fprintf(jf, "%s\"insert_size\": {\n", ind);
        std::fprintf(jf, "%s  \"peak\": %d,\n", ind, peak_isize);
        std::fprintf(jf, "%s  \"unknown\": %llu,\n", ind, static_cast<unsigned long long>(st.insert_hist[INSERT_SIZE_MAX]));
        std::fprintf(jf, "%s  \"histogram\": [", ind);
        for (int d = 0; d < INSERT_SIZE_MAX; ++d) {
            std::fprintf(jf, "%s%llu", d ? "," : "", static_cast<unsigned long long>(st.insert_hist[d]));
        }
        std::fprintf(jf, "]\n");
        std::fprintf(jf, "%s},\n", ind);
    }

    if (write_adapter_cutting) {
        std::fprintf(jf, "%s\"adapter_cutting\": {\n", ind);
        std::fprintf(jf, "%s  \"adapter_trimmed_reads\": %llu,\n", ind, static_cast<unsigned long long>(st.adapter_trimmed_reads));
        std::fprintf(jf, "%s  \"adapter_trimmed_bases\": %llu,\n", ind, static_cast<unsigned long long>(st.adapter_trimmed_bases));
        std::fprintf(jf, "%s  \"read1_adapter_sequence\": \"%s\",\n", ind, adapter1.empty() ? "unspecified" : adapter1.c_str());
        if (paired)
            std::fprintf(jf, "%s  \"read2_adapter_sequence\": \"%s\",\n", ind, adapter2.empty() ? "unspecified" : adapter2.c_str());
        std::fprintf(jf, "%s  \"read1_adapter_counts\": {", ind);
        write_adapter_counts_json(jf, st.adapter1);
        std::fprintf(jf, "}%s\n", paired ? "," : "");
        if (paired) {
            std::fprintf(jf, "%s  \"read2_adapter_counts\": {", ind);
            write_adapter_counts_json(jf, st.adapter2);
            std::fprintf(jf, "}\n");
        }
        std::fprintf(jf, "%s},\n", ind);
    }

    std::fprintf(jf, "%s\"singletons_discarded\": %llu,\n", ind, static_cast<unsigned long long>(st.singletons_discarded));
}

void write_trim_reports(const FastpOptions& opt, bool paired, bool adapter_enabled,
                        const std::vector<PerFileReport>& files) {
    TrimStatsAcc total_st;
    uint64_t total_dup_reads = 0, total_dup_dups = 0;
    std::vector<std::string> first_paths, second_paths;
    first_paths.reserve(files.size());
    if (paired) second_paths.reserve(files.size());

    bool any_adapter_cut = false;
    bool all_a1_same = true, all_a2_same = true, all_pg_same = true;
    std::string top_a1, top_a2;
    bool first_pg = false;
    for (size_t i = 0; i < files.size(); ++i) {
        const auto& fr = files[i];
        total_st.merge(fr.stats);
        total_dup_reads += fr.dup_total_reads;
        total_dup_dups += fr.dup_duplicate_reads;
        first_paths.push_back(fr.first_path);
        if (paired) second_paths.push_back(fr.second_path);
        if (adapter_enabled && (paired || !fr.adapter1.empty())) any_adapter_cut = true;
        if (i == 0) {
            top_a1 = fr.adapter1;
            top_a2 = fr.adapter2;
            first_pg = fr.poly_g_enabled;
        } else {
            if (fr.adapter1 != top_a1) all_a1_same = false;
            if (fr.adapter2 != top_a2) all_a2_same = false;
            if (fr.poly_g_enabled != first_pg) all_pg_same = false;
        }
    }
    if (!all_a1_same) top_a1 = "multiple";
    if (!all_a2_same) top_a2 = "multiple";
    const double total_dup_rate = total_dup_reads
        ? static_cast<double>(total_dup_dups) / static_cast<double>(total_dup_reads) : 0.0;

    std::string top_cmd;
    if (files.size() == 1) {
        top_cmd = build_file_command(opt, paired, adapter_enabled, files[0].first_path,
                                     files[0].second_path, files[0].poly_g_enabled);
    } else {
        top_cmd = "nvichip --trim -i " + join_csv(first_paths);
        if (paired) top_cmd += " -I " + join_csv(second_paths);
        top_cmd += " --length_required " + std::to_string(opt.min_length.value());
        if (!opt.prefix.empty()) {
            top_cmd += " --trim-prefix " + opt.prefix + " --trim_front1 " + std::to_string(opt.prefix.size());
        } else if (opt.front1) {
            top_cmd += " --trim_front1 " + std::to_string(*opt.front1) +
                       " --trim_front2 " + std::to_string(opt.front2.value());
        }
        if (!adapter_enabled) top_cmd += " --disable_adapter_trimming";
        else if (opt.adapter != "auto") {
            top_cmd += " --adapter_sequence " + opt.adapter;
            if (!opt.adapter2.empty()) top_cmd += " --adapter_sequence_r2 " + opt.adapter2;
        } else if (paired) top_cmd += " --detect_adapter_for_pe";
        if (all_pg_same) {
            top_cmd += first_pg ? " --trim_poly_g" : " --disable_trim_poly_g";
        } else {
            std::vector<std::string> resolved;
            resolved.reserve(files.size());
            for (const auto& fr : files) resolved.push_back(fr.poly_g_enabled ? "on" : "off");
            top_cmd += " --trim-poly-g " + join_csv(resolved);
        }
    }

    auto rate = [](uint64_t num, uint64_t den) {
        return den ? static_cast<double>(num) / static_cast<double>(den) : 0.0;
    };

    const uint64_t pre_reads = total_st.pre1.reads + (paired ? total_st.pre2.reads : 0);
    const uint64_t pre_bases = total_st.pre1.bases + (paired ? total_st.pre2.bases : 0);
    const uint64_t pre_q20 = total_st.pre1.q20 + (paired ? total_st.pre2.q20 : 0);
    const uint64_t pre_q30 = total_st.pre1.q30 + (paired ? total_st.pre2.q30 : 0);
    const uint64_t pre_gc = total_st.pre1.gc + (paired ? total_st.pre2.gc : 0);
    const uint64_t post_reads = total_st.post1.reads + (paired ? total_st.post2.reads : 0);
    const uint64_t post_bases = total_st.post1.bases + (paired ? total_st.post2.bases : 0);
    const uint64_t post_q20 = total_st.post1.q20 + (paired ? total_st.post2.q20 : 0);
    const uint64_t post_q30 = total_st.post1.q30 + (paired ? total_st.post2.q30 : 0);
    const uint64_t post_gc = total_st.post1.gc + (paired ? total_st.post2.gc : 0);
    const std::string seq_info = paired
        ? ("paired end (" + std::to_string(total_st.pre1.max_cycles) + " cycles + " +
           std::to_string(total_st.pre2.max_cycles) + " cycles)")
        : ("single end (" + std::to_string(total_st.pre1.max_cycles) + " cycles)");

    std::filesystem::create_directories(opt.report.parent_path());

    // Compact summary + per-file HTML report.
    {
        FILE* hf = std::fopen(opt.html.c_str(), "wb");
        if (!hf) throw std::runtime_error("Cannot open trim HTML report: " + opt.html.string());
        std::fprintf(hf,
            "<!doctype html><html><head><meta charset=\"utf-8\"><title>nvichip trim report</title></head>"
            "<body><h1>nvichip native trim report (fastp 1.3.6 compatible)</h1>"
            "<table>"
            "<tr><td>Sequencing</td><td>%s</td></tr>"
            "<tr><td>Input runs</td><td>%zu</td></tr>",
            seq_info.c_str(), files.size());
        if (!opt.prefix.empty()) {
            std::fprintf(hf, "<tr><td>Trim prefix</td><td>%s</td></tr>", html_escape(opt.prefix).c_str());
        }
        std::fprintf(hf,
            "<tr><td>Before filtering</td><td>%llu reads, %llu bases (Q20 %.2f%%, Q30 %.2f%%, GC %.2f%%)</td></tr>"
            "<tr><td>After filtering</td><td>%llu reads, %llu bases (Q20 %.2f%%, Q30 %.2f%%, GC %.2f%%)</td></tr>"
            "<tr><td>Passed / LowQ / TooManyN / TooShort / Dimer</td><td>%llu / %llu / %llu / %llu / %llu</td></tr>"
            "<tr><td>Adapter trimmed</td><td>%llu reads, %llu bases</td></tr>"
            "<tr><td>Singletons discarded</td><td>%llu</td></tr>"
            "<tr><td>Duplication rate</td><td>%.4f%%</td></tr>"
            "</table>"
            "<h2>Per-file trimming statistics</h2>"
            "<table><tr><th>#</th><th>Input</th><th>Poly-G</th><th>Adapter</th>"
            "<th>Before (reads / bases)</th><th>After (reads / bases)</th>"
            "<th>Passed / LowQ / N / Short / Dimer</th><th>Adapter trimmed</th>"
            "<th>Singletons</th><th>Dup rate</th>%s</tr>",
            static_cast<unsigned long long>(pre_reads), static_cast<unsigned long long>(pre_bases),
            100.0 * rate(pre_q20, pre_bases), 100.0 * rate(pre_q30, pre_bases), 100.0 * rate(pre_gc, pre_bases),
            static_cast<unsigned long long>(post_reads), static_cast<unsigned long long>(post_bases),
            100.0 * rate(post_q20, post_bases), 100.0 * rate(post_q30, post_bases), 100.0 * rate(post_gc, post_bases),
            static_cast<unsigned long long>(total_st.filter_counts[PASS_FILTER]),
            static_cast<unsigned long long>(total_st.filter_counts[FAIL_QUALITY]),
            static_cast<unsigned long long>(total_st.filter_counts[FAIL_N_BASE]),
            static_cast<unsigned long long>(total_st.filter_counts[FAIL_LENGTH]),
            static_cast<unsigned long long>(total_st.filter_counts[FAIL_ADAPTER_DIMER]),
            static_cast<unsigned long long>(total_st.adapter_trimmed_reads),
            static_cast<unsigned long long>(total_st.adapter_trimmed_bases),
            static_cast<unsigned long long>(total_st.singletons_discarded),
            100.0 * total_dup_rate,
            paired ? "<th>Insert peak</th>" : "");
        for (const auto& fr : files) {
            const uint64_t f_pre_r = fr.stats.pre1.reads + (paired ? fr.stats.pre2.reads : 0);
            const uint64_t f_pre_b = fr.stats.pre1.bases + (paired ? fr.stats.pre2.bases : 0);
            const uint64_t f_post_r = fr.stats.post1.reads + (paired ? fr.stats.post2.reads : 0);
            const uint64_t f_post_b = fr.stats.post1.bases + (paired ? fr.stats.post2.bases : 0);
            const std::string input_label = paired ? (fr.first_path + ", " + fr.second_path) : fr.first_path;
            const std::string adapter_label = !adapter_enabled ? "none"
                : paired ? ((fr.adapter1.empty() ? "unspecified" : fr.adapter1) + " / " +
                            (fr.adapter2.empty() ? "unspecified" : fr.adapter2))
                         : (fr.adapter1.empty() ? "unspecified" : fr.adapter1);
            std::fprintf(hf,
                "<tr><td>%zu</td><td>%s</td><td>%s (%s)</td><td>%s</td>"
                "<td>%llu / %llu</td><td>%llu / %llu</td>"
                "<td>%llu / %llu / %llu / %llu / %llu</td>"
                "<td>%llu / %llu</td><td>%llu</td><td>%.4f%%</td>",
                fr.index, html_escape(input_label).c_str(),
                fr.poly_g_enabled ? "on" : "off", fr.poly_g_mode.c_str(),
                html_escape(adapter_label).c_str(),
                static_cast<unsigned long long>(f_pre_r), static_cast<unsigned long long>(f_pre_b),
                static_cast<unsigned long long>(f_post_r), static_cast<unsigned long long>(f_post_b),
                static_cast<unsigned long long>(fr.stats.filter_counts[PASS_FILTER]),
                static_cast<unsigned long long>(fr.stats.filter_counts[FAIL_QUALITY]),
                static_cast<unsigned long long>(fr.stats.filter_counts[FAIL_N_BASE]),
                static_cast<unsigned long long>(fr.stats.filter_counts[FAIL_LENGTH]),
                static_cast<unsigned long long>(fr.stats.filter_counts[FAIL_ADAPTER_DIMER]),
                static_cast<unsigned long long>(fr.stats.adapter_trimmed_reads),
                static_cast<unsigned long long>(fr.stats.adapter_trimmed_bases),
                static_cast<unsigned long long>(fr.stats.singletons_discarded),
                100.0 * fr.dup_rate());
            if (paired) std::fprintf(hf, "<td>%d</td>", compute_insert_peak(fr.stats));
            std::fprintf(hf, "</tr>");
        }
        std::fprintf(hf, "</table></body></html>\n");
        const bool herr = std::ferror(hf);
        if (std::fclose(hf) || herr) throw std::runtime_error("Failed writing " + opt.html.string());
    }

    // Compatible fastp JSON report with aggregated summary + per-file breakdown.
    {
        FILE* jf = std::fopen(opt.report.c_str(), "wb");
        if (!jf) throw std::runtime_error("Cannot open trim JSON report: " + opt.report.string());
        std::fprintf(jf, "{\n");
        std::fprintf(jf, "  \"trimmer\": \"nvichip\",\n");
        std::fprintf(jf, "  \"fastp_compat_version\": \"1.3.6\",\n");
        write_trim_section_json(jf, "  ", paired, adapter_enabled, any_adapter_cut, true,
                                top_a1, top_a2, total_st, total_dup_rate);
        if (!opt.prefix.empty()) {
            std::fprintf(jf, "  \"trim_prefix\": \"%s\",\n", json_escape(opt.prefix).c_str());
        }
        std::fprintf(jf, "  \"files\": [\n");
        for (size_t i = 0; i < files.size(); ++i) {
            const auto& fr = files[i];
            const bool file_adapter_cut = adapter_enabled && (paired || !fr.adapter1.empty());
            const std::string fcmd = build_file_command(opt, paired, adapter_enabled, fr.first_path,
                                                        fr.second_path, fr.poly_g_enabled);
            std::fprintf(jf, "    {\n");
            std::fprintf(jf, "      \"index\": %zu,\n", fr.index);
            std::fprintf(jf, "      \"input1\": \"%s\",\n", json_escape(fr.first_path).c_str());
            if (paired)
                std::fprintf(jf, "      \"input2\": \"%s\",\n", json_escape(fr.second_path).c_str());
            std::fprintf(jf, "      \"poly_g_mode\": \"%s\",\n", fr.poly_g_mode.c_str());
            std::fprintf(jf, "      \"poly_g_enabled\": %s,\n", fr.poly_g_enabled ? "true" : "false");
            if (!opt.prefix.empty())
                std::fprintf(jf, "      \"trim_prefix\": \"%s\",\n", json_escape(opt.prefix).c_str());
            write_trim_section_json(jf, "      ", paired, adapter_enabled, file_adapter_cut, false,
                                    fr.adapter1, fr.adapter2, fr.stats, fr.dup_rate());
            std::fprintf(jf, "      \"command\": \"%s\"\n", json_escape(fcmd).c_str());
            std::fprintf(jf, "    }%s\n", (i + 1 < files.size()) ? "," : "");
        }
        std::fprintf(jf, "  ],\n");
        std::fprintf(jf, "  \"command\": \"%s\"\n", json_escape(top_cmd).c_str());
        std::fprintf(jf, "}\n");
        const bool jerr = std::ferror(jf);
        if (std::fclose(jf) || jerr) throw std::runtime_error("Failed writing " + opt.report.string());
    }
}

void merge_batch_parts(ReadBatch& dst, std::vector<ReadBatch>& parts, int active, bool keep_raw) {
    const size_t base_cnt = dst.count;
    const uint64_t base_bytes = dst.seq.size();
    std::vector<size_t> cnt_off(static_cast<size_t>(active) + 1, base_cnt);
    std::vector<uint64_t> byte_off(static_cast<size_t>(active) + 1, base_bytes);
    for (int t = 0; t < active; ++t) {
        cnt_off[t + 1] = cnt_off[t] + parts[t].count;
        byte_off[t + 1] = byte_off[t] + parts[t].seq.size();
    }
    const size_t total_cnt = cnt_off[active];
    const uint64_t total_bytes = byte_off[active];
    if (total_cnt == base_cnt) return;
    if (total_bytes > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("FASTQ batch exceeds 32-bit offsets, reduce --batch-size");

    dst.offsets.resize(total_cnt);
    dst.lengths.resize(total_cnt);
    dst.quality_sums.resize(total_cnt);
    dst.seq.resize(static_cast<size_t>(total_bytes));
    dst.pen.resize(static_cast<size_t>(total_bytes));

    const bool parallel = active > 1 && (total_bytes - base_bytes) >= (1ULL << 20);
    #pragma omp parallel for num_threads(active) schedule(static) if(parallel)
    for (int t = 0; t < active; ++t) {
        const auto& src = parts[t];
        if (!src.count) continue;
        const size_t co = cnt_off[t];
        const uint32_t bo = static_cast<uint32_t>(byte_off[t]);
        const size_t n = src.count;
        uint32_t* d_off = dst.offsets.data() + co;
        const uint32_t* s_off = src.offsets.data();
        for (size_t i = 0; i < n; ++i) d_off[i] = s_off[i] + bo;
        std::memcpy(dst.lengths.data() + co, src.lengths.data(), n * sizeof(uint16_t));
        std::memcpy(dst.quality_sums.data() + co, src.quality_sums.data(), n * sizeof(uint16_t));
        if (!src.seq.empty()) {
            std::memcpy(dst.seq.data() + bo, src.seq.data(), src.seq.size());
            std::memcpy(dst.pen.data() + bo, src.pen.data(), src.pen.size());
        }
    }
    if (keep_raw) {
        dst.names.reserve(total_cnt);
        dst.raw_seqs.reserve(total_cnt);
        dst.raw_quals.reserve(total_cnt);
        for (int t = 0; t < active; ++t) {
            auto& src = parts[t];
            if (!src.count) continue;
            dst.names.insert(dst.names.end(), std::make_move_iterator(src.names.begin()), std::make_move_iterator(src.names.end()));
            dst.raw_seqs.insert(dst.raw_seqs.end(), std::make_move_iterator(src.raw_seqs.begin()), std::make_move_iterator(src.raw_seqs.end()));
            dst.raw_quals.insert(dst.raw_quals.end(), std::make_move_iterator(src.raw_quals.begin()), std::make_move_iterator(src.raw_quals.end()));
        }
    }
    dst.count = static_cast<uint32_t>(total_cnt);
}

} // namespace

std::unique_ptr<DupBloom> create_dup_bloom() {
    if (nvichip_try_create_gpu_dup_bloom) {
        if (auto* gpu = nvichip_try_create_gpu_dup_bloom()) return std::unique_ptr<DupBloom>(gpu);
    }
    return std::make_unique<CpuDupBloom>();
}

struct NativeTrimStream::Impl {
    struct SavedChunk {
        FastVec<char> buf;
        FastVec<RawRec> recs;
        size_t pos = 0;
    };

    struct PreparedFile {
        size_t index = 0;
        std::string first_path, second_path;
        std::string poly_g_mode;
        bool poly_g_enabled = false;
        std::string adapter1, adapter2;
        PreparedAdapter pa1, pa2;
        std::unique_ptr<RawFastqSource> src1, src2;
        std::vector<SavedChunk> saved1, saved2;
        size_t saved1_idx = 0, saved2_idx = 0;
        FastVec<RawRec> cur1, cur2;
        size_t cur1_pos = 0, cur2_pos = 0;
        size_t mem_bytes = 0;
    };

    // Bounded-memory background prefetcher for multi-file libraries (2-20 runs).
    // Prepares files 1..N-1 concurrently across CPU cores (zero OpenMP inside workers
    // to eliminate libgomp pool contention) while file 0 runs directly on the consumer
    // thread with full OpenMP parallelism. For gzipped multi-file libraries, workers
    // decompress whole single-member files directly into anonymous mmap buffers in
    // parallel so all cores contribute to gzip inflate and subsequent files stream at
    // plain-mmap speed.
    class FilePrefetcher {
    public:
        static constexpr size_t MAX_PREFETCH_MEM = 2ULL << 30; // 2 GiB cap for buffered upcoming files
        static constexpr size_t ZLIB_WHOLE_PREFETCH_CAP = 768ULL << 20;

        FilePrefetcher(Impl& owner, size_t n_files)
            : owner_(owner), slots_(n_files), est_mem_(n_files, 0), is_gz_(n_files, false) {
            for (size_t k = 1; k < n_files; ++k) {
                bool g1 = false, g2 = false;
                est_mem_[k] = estimate_mem(owner_.first_paths[k], g1) +
                              (owner_.paired ? estimate_mem(owner_.second_paths[k], g2) : 0);
                is_gz_[k] = g1 || g2;
            }
        }

        ~FilePrefetcher() {
            stop();
            workers_.clear();
        }

        void start() {
            std::lock_guard lk(mtx_);
            if (started_ || stop_ || slots_.size() <= 1) return;
            started_ = true;
            const size_t bg_files = slots_.size() - 1;
            const int nt = std::max(1, owner_.config.threads);
            size_t gz_count = 0;
            for (size_t k = 1; k < slots_.size(); ++k) gz_count += is_gz_[k] ? 1 : 0;
            if (gz_count > 0) {
                // Gzip inflate is CPU-bound per file: scale up to all cores minus 1 for the active file.
                num_workers_ = std::clamp<size_t>(bg_files, 1, std::max<size_t>(1, static_cast<size_t>(nt) - 1));
                max_ahead_ = std::max<size_t>(num_workers_ + 2, 4);
            } else {
                // Plain mmap files prepare in ~10 ms single-threaded with AVX2; keep most cores on trimming.
                num_workers_ = std::clamp<size_t>(bg_files, 1, std::max<size_t>(1, static_cast<size_t>(nt) / 4));
                max_ahead_ = num_workers_ + 2;
            }
            next_to_start_ = 1;
            workers_.reserve(num_workers_);
            for (size_t w = 0; w < num_workers_; ++w) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        }

        void stop() noexcept {
            {
                std::lock_guard lk(mtx_);
                stop_ = true;
            }
            cv_.notify_all();
        }

        int busy_workers() const noexcept {
            return busy_workers_.load(std::memory_order_relaxed);
        }

        std::unique_ptr<PreparedFile> take(size_t k) {
            std::unique_lock lk(mtx_);
            cv_.wait(lk, [&] { return stop_ || slots_[k].ready; });
            if (slots_[k].err) std::rethrow_exception(slots_[k].err);
            return std::move(slots_[k].file);
        }

        void release_consumed(size_t k, size_t actual_mem) {
            {
                std::lock_guard lk(mtx_);
                buffered_bytes_ = (buffered_bytes_ >= actual_mem) ? (buffered_bytes_ - actual_mem) : 0;
                consumer_idx_ = k + 1;
            }
            cv_.notify_all();
        }

    private:
        struct Slot {
            std::unique_ptr<PreparedFile> file;
            std::exception_ptr err;
            bool ready = false;
        };

        static size_t estimate_mem(const std::string& path, bool& is_gz) {
            is_gz = false;
            struct stat st{};
            if (stat(path.c_str(), &st) != 0 || st.st_size <= 0) return 0;
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) return 0;
            uint8_t magic[2]{};
            const size_t got = std::fread(magic, 1, 2, f);
            size_t mem = 0;
            if (got == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
                is_gz = true;
#ifdef NVICHIP_LIBDEFLATE
                constexpr size_t MAX_C = 512ULL << 20;
                constexpr size_t MAX_U = 1536ULL << 20;
#else
                constexpr size_t MAX_C = 256ULL << 20;
                constexpr size_t MAX_U = ZLIB_WHOLE_PREFETCH_CAP;
#endif
                uint32_t isize = 0;
                if (st.st_size >= 18 && static_cast<size_t>(st.st_size) <= MAX_C &&
                    fseeko(f, -4, SEEK_END) == 0 && std::fread(&isize, 1, 4, f) == 4 &&
                    isize > 0 && isize <= MAX_U &&
                    (st.st_size <= 65536 || isize >= static_cast<uint32_t>(st.st_size))) {
                    mem = isize;
                } else {
                    mem = STREAM_BUF_SIZE * 2;
                }
            }
            std::fclose(f);
            return mem;
        }

        void worker_loop() {
            const int nt = std::max(1, owner_.config.threads);
            DeNovoScratch worker_scratch;
            while (true) {
                size_t k = 0;
                size_t est = 0;
                {
                    std::unique_lock lk(mtx_);
                    cv_.wait(lk, [&] {
                        if (stop_) return true;
                        if (next_to_start_ >= slots_.size()) return true;
                        if (next_to_start_ >= consumer_idx_ + max_ahead_) return false;
                        if (next_to_start_ <= consumer_idx_ + 1) return true;
                        return buffered_bytes_ + est_mem_[next_to_start_] <= MAX_PREFETCH_MEM;
                    });
                    if (stop_ || next_to_start_ >= slots_.size()) return;
                    k = next_to_start_++;
                    est = est_mem_[k];
                    buffered_bytes_ += est;
                }

                // Pure single-threaded prepare (zero OpenMP inside workers, full AVX2 SIMD).
                // For PE with small worker count, inflate R1 and R2 concurrently on 2 threads.
                const bool par_open = owner_.paired && (num_workers_ * 2 <= static_cast<size_t>(nt));

                busy_workers_.fetch_add(1, std::memory_order_relaxed);
                std::unique_ptr<PreparedFile> pf;
                std::exception_ptr err;
                try {
                    pf = owner_.prepare_file(k, 1, par_open, ZLIB_WHOLE_PREFETCH_CAP, false, &worker_scratch);
                } catch (...) {
                    err = std::current_exception();
                }
                busy_workers_.fetch_sub(1, std::memory_order_relaxed);

                {
                    std::lock_guard lk(mtx_);
                    const size_t actual = pf ? pf->mem_bytes : 0;
                    buffered_bytes_ = (buffered_bytes_ >= est) ? (buffered_bytes_ - est + actual) : actual;
                    slots_[k].file = std::move(pf);
                    slots_[k].err = err;
                    slots_[k].ready = true;
                }
                cv_.notify_all();
            }
        }

        Impl& owner_;
        std::vector<Slot> slots_;
        std::vector<size_t> est_mem_;
        std::vector<uint8_t> is_gz_;
        std::vector<std::jthread> workers_;
        std::mutex mtx_;
        std::condition_variable cv_;
        std::atomic<int> busy_workers_{0};
        bool started_ = false;
        bool stop_ = false;
        size_t num_workers_ = 1;
        size_t max_ahead_ = 2;
        size_t next_to_start_ = 1;
        size_t consumer_idx_ = 0;
        size_t buffered_bytes_ = 0;
    };

    FastpOptions opt;
    AlignConfig config;
    std::vector<std::string> first_paths, second_paths;
    std::vector<std::string> poly_g_modes;
    bool paired = false;
    bool adapter_enabled = true;
    int min_length = 35;
    int front1 = 0, front2 = 0;
    std::string prefix;
    uint32_t prefix_len = 0;
    uint32_t prefix4 = 0;
    std::string explicit_adapter1, explicit_adapter2;
    uint8_t base_lut[256]{};
    uint8_t pen_lut[256]{};

    std::atomic_bool cancelled{false};
    bool initialized = false;
    bool done = false;
    size_t file_idx = 0;
    uint64_t raw_fragments = 0;

    std::unique_ptr<FilePrefetcher> prefetcher;
    std::unique_ptr<PreparedFile> active_file;
    std::unique_ptr<DupBloom> dup_bloom;
    std::jthread bloom_init_thread;
    std::exception_ptr bloom_init_err;
    std::vector<PerFileReport> file_results;

    // Reusable per-thread scratch across chunks and files
    std::vector<ReadBatch> t_a, t_b;
    std::vector<TrimStatsAcc> t_stats;
    FastVec<DupHashPair> batch_hashes;
    DeNovoScratch main_denovo_scratch;

    Impl(const FastpOptions& options, const AlignConfig& cfg,
         std::vector<std::string> first, std::vector<std::string> second)
        : opt(options), config(cfg), first_paths(std::move(first)), second_paths(std::move(second)),
          paired(!second_paths.empty()), min_length(options.min_length.value()) {
        if (first_paths.empty()) throw std::runtime_error("--trim requires at least one FASTQ file");
        if (paired && first_paths.size() != second_paths.size())
            throw std::runtime_error("--trim requires matching R1 and R2 file counts");
        if (!opt.prefix.empty() && paired)
            throw std::runtime_error("--trim-prefix requires single-end reads");

        const size_t n_files = first_paths.size();
        const auto& modes = opt.poly_g.empty() ? std::vector<std::string>{"auto"} : opt.poly_g;
        if (modes.size() != 1 && modes.size() != n_files)
            throw std::runtime_error("--trim-poly-g expects 1 value or " + std::to_string(n_files) +
                                     " values, got " + std::to_string(modes.size()));
        poly_g_modes.resize(n_files);
        for (size_t k = 0; k < n_files; ++k) poly_g_modes[k] = (modes.size() == 1) ? modes[0] : modes[k];

        std::fill_n(base_lut, 256, INVALID_BASE);
        for (unsigned char c : std::string_view("ACGTURYSWKMBDHVNacgturyswkmbdhvn.")) base_lut[c] = 4;
        base_lut['A'] = base_lut['a'] = 0;
        base_lut['C'] = base_lut['c'] = 1;
        base_lut['G'] = base_lut['g'] = 2;
        base_lut['T'] = base_lut['t'] = 3;

        const int mp_max = cfg.mismatch_max, mp_min = cfg.mismatch_min;
        for (int i = 0; i < 256; ++i) {
            const int q = cfg.input.ignore_quals ? 40 : std::clamp(i - 33, 0, 40);
            pen_lut[i] = static_cast<uint8_t>(mp_min + ((mp_max - mp_min) * q) / 40);
        }

        if (!opt.prefix.empty()) {
            prefix = opt.prefix;
            prefix_len = static_cast<uint32_t>(prefix.size());
            if (prefix_len == 4) std::memcpy(&prefix4, prefix.data(), 4);
            front1 = static_cast<int>(prefix_len);
        } else if (opt.front1) {
            front1 = *opt.front1;
            front2 = opt.front2.value();
        }

        if (opt.adapter == "none") {
            adapter_enabled = false;
        } else if (opt.adapter != "auto") {
            explicit_adapter1 = opt.adapter;
            if (paired) explicit_adapter2 = opt.adapter2.empty() ? opt.adapter : opt.adapter2;
        }

        file_results.resize(n_files);
        if (n_files > 1) {
            prefetcher = std::make_unique<FilePrefetcher>(*this, n_files);
        }
    }

    ~Impl() {
        cancel();
        prefetcher.reset();
        active_file.reset();
        if (bloom_init_thread.joinable()) bloom_init_thread.join();
        dup_bloom.reset();
    }

    void cancel() noexcept {
        cancelled.store(true, std::memory_order_relaxed);
        if (prefetcher) prefetcher->stop();
    }

    // Prepare one independent file (or R1/R2 pair): open/decompress, resolve poly-G decision,
    // and run per-file auto-adapter detection. Safe to run concurrently on multiple files.
    std::unique_ptr<PreparedFile> prepare_file(size_t k, int threads, bool allow_parallel_open,
                                               size_t zlib_whole_cap, bool start_async_early,
                                               DeNovoScratch* denovo_scratch) {
        auto pf = std::make_unique<PreparedFile>();
        pf->index = k;
        pf->first_path = first_paths[k];
        if (paired) pf->second_path = second_paths[k];
        pf->poly_g_mode = poly_g_modes[k];
        if (pf->poly_g_mode == "on") pf->poly_g_enabled = true;
        else if (pf->poly_g_mode == "off") pf->poly_g_enabled = false;

        if (adapter_enabled && opt.adapter != "auto") {
            pf->adapter1 = explicit_adapter1;
            pf->pa1.init(pf->adapter1);
            if (paired) {
                pf->adapter2 = explicit_adapter2;
                pf->pa2.init(pf->adapter2);
            }
        }

        const int nt = std::max(1, threads);
        if (paired && allow_parallel_open) {
            std::exception_ptr err1;
            std::jthread th1([&] {
                try { pf->src1 = std::make_unique<RawFastqSource>(pf->first_path, nt, zlib_whole_cap); }
                catch (...) { err1 = std::current_exception(); }
            });
            pf->src2 = std::make_unique<RawFastqSource>(pf->second_path, nt, zlib_whole_cap);
            th1.join();
            if (err1) std::rethrow_exception(err1);
        } else {
            pf->src1 = std::make_unique<RawFastqSource>(pf->first_path, nt, zlib_whole_cap);
            if (paired && !cancelled.load(std::memory_order_relaxed)) {
                pf->src2 = std::make_unique<RawFastqSource>(pf->second_path, nt, zlib_whole_cap);
            }
        }

        if (cancelled.load(std::memory_order_relaxed)) return nullptr;

        // Overlap streaming gzip decompression with startup evaluation and auto-adapter detection.
        if (start_async_early) {
            pf->src1->start_async_streaming();
            if (pf->src2) pf->src2->start_async_streaming();
        }

        const bool need_auto_adapter = adapter_enabled && opt.adapter == "auto";
        const bool need_poly_g_probe = (pf->poly_g_mode == "auto");

        if (need_auto_adapter) {
            constexpr size_t EVAL_READ_LIMIT = 256 * 1024;
            constexpr size_t EVAL_BASE_LIMIT = 151ULL * EVAL_READ_LIMIT;

            auto buffer_for_eval = [&](RawFastqSource& src, std::vector<SavedChunk>& saved,
                                       FastVec<RawRec>& cur, size_t& cur_pos,
                                       std::vector<std::string_view>& eval_seqs) {
                eval_seqs.reserve(EVAL_READ_LIMIT);
                if (src.whole_in_memory()) {
                    // Zero-copy: parse the initial 256k records straight into cur once.
                    cur.clear();
                    cur_pos = 0;
                    src.next_records(cur, EVAL_READ_LIMIT);
                    size_t bases = 0;
                    for (const auto& r : cur) {
                        if (eval_seqs.size() >= EVAL_READ_LIMIT || bases >= EVAL_BASE_LIMIT) break;
                        eval_seqs.emplace_back(r.seq, r.seq_len);
                        bases += r.seq_len;
                    }
                    return;
                }
                size_t recs = 0, bases = 0;
                while (recs < EVAL_READ_LIMIT && bases < EVAL_BASE_LIMIT &&
                       !cancelled.load(std::memory_order_relaxed)) {
                    SavedChunk ch;
                    if (!src.read_owned_chunk(ch.buf, ch.recs, EVAL_READ_LIMIT - recs)) break;
                    if (ch.recs.empty()) break;
                    for (const auto& r : ch.recs) {
                        if (recs < EVAL_READ_LIMIT && bases < EVAL_BASE_LIMIT) {
                            eval_seqs.emplace_back(r.seq, r.seq_len);
                            bases += r.seq_len;
                            ++recs;
                        }
                    }
                    saved.push_back(std::move(ch));
                }
            };

            std::vector<std::string_view> seqs1, seqs2;
            if (paired && allow_parallel_open && nt == 1) {
                // Single-threaded worker pair: read R1 & R2 concurrently without nested OpenMP.
                std::exception_ptr err1;
                std::jthread th([&] {
                    try { buffer_for_eval(*pf->src1, pf->saved1, pf->cur1, pf->cur1_pos, seqs1); }
                    catch (...) { err1 = std::current_exception(); }
                });
                buffer_for_eval(*pf->src2, pf->saved2, pf->cur2, pf->cur2_pos, seqs2);
                th.join();
                if (err1) std::rethrow_exception(err1);
            } else if (paired && allow_parallel_open && !pf->src1->whole_in_memory() && !pf->src2->whole_in_memory()) {
                // Streaming PE gzip: buffer R1 & R2 concurrently (each mate already uses async_thread_).
                pf->src1->set_threads(1);
                pf->src2->set_threads(1);
                std::exception_ptr err1;
                std::jthread th([&] {
                    try { buffer_for_eval(*pf->src1, pf->saved1, pf->cur1, pf->cur1_pos, seqs1); }
                    catch (...) { err1 = std::current_exception(); }
                });
                buffer_for_eval(*pf->src2, pf->saved2, pf->cur2, pf->cur2_pos, seqs2);
                th.join();
                pf->src1->set_threads(nt);
                pf->src2->set_threads(nt);
                if (err1) std::rethrow_exception(err1);
            } else {
                buffer_for_eval(*pf->src1, pf->saved1, pf->cur1, pf->cur1_pos, seqs1);
                if (paired && !cancelled.load(std::memory_order_relaxed))
                    buffer_for_eval(*pf->src2, pf->saved2, pf->cur2, pf->cur2_pos, seqs2);
            }

            if (need_poly_g_probe) {
                const RawRec* r0 = nullptr;
                if (!pf->saved1.empty() && !pf->saved1.front().recs.empty()) r0 = &pf->saved1.front().recs.front();
                else if (!pf->cur1.empty()) r0 = &pf->cur1.front();
                if (r0) pf->poly_g_enabled = is_two_color_header(std::string_view(r0->hdr, r0->hdr_len));
            }

            if (!cancelled.load(std::memory_order_relaxed)) {
                if (paired && allow_parallel_open && nt == 1) {
                    // Single-threaded worker pair: detect R1 & R2 adapters concurrently (no OpenMP).
                    DeNovoScratch s1_scratch;
                    std::jthread th([&] {
                        pf->adapter1 = detect_adapter_fastp(seqs1, 1, &cancelled, &s1_scratch);
                        pf->pa1.init(pf->adapter1);
                    });
                    pf->adapter2 = detect_adapter_fastp(seqs2, 1, &cancelled, denovo_scratch);
                    pf->pa2.init(pf->adapter2);
                } else {
                    // Keep all OpenMP work on the single consumer thread (zero duplicate libgomp pools).
                    pf->adapter1 = detect_adapter_fastp(seqs1, nt, &cancelled, denovo_scratch);
                    pf->pa1.init(pf->adapter1);
                    if (paired && !cancelled.load(std::memory_order_relaxed)) {
                        pf->adapter2 = detect_adapter_fastp(seqs2, nt, &cancelled, denovo_scratch);
                        pf->pa2.init(pf->adapter2);
                    }
                }
            }
        } else if (need_poly_g_probe) {
            auto [p, n] = peek_mate(*pf, false, 65536);
            if (n > 0) pf->poly_g_enabled = is_two_color_header(std::string_view(p[0].hdr, p[0].hdr_len));
        }

        size_t mem = pf->src1->mem_bytes() + (pf->src2 ? pf->src2->mem_bytes() : 0);
        for (const auto& ch : pf->saved1) mem += ch.buf.size();
        for (const auto& ch : pf->saved2) mem += ch.buf.size();
        pf->mem_bytes = mem;
        return pf;
    }

    void ensure_bloom_ready() {
        if (bloom_init_thread.joinable()) {
            bloom_init_thread.join();
            if (bloom_init_err) {
                auto err = bloom_init_err;
                bloom_init_err = nullptr;
                std::rethrow_exception(err);
            }
        }
    }

    void init_if_needed() {
        if (initialized) return;
        initialized = true;
        if (prefetcher) prefetcher->start();
        bloom_init_thread = std::jthread([this] {
            try { dup_bloom = create_dup_bloom(); }
            catch (...) { bloom_init_err = std::current_exception(); }
        });
    }

    bool ensure_active_file() {
        if (active_file) return true;
        if (file_idx >= first_paths.size()) {
            done = true;
            return false;
        }
        const int nthreads = std::max(1, config.threads);
        if (prefetcher && file_idx > 0) {
            active_file = prefetcher->take(file_idx);
        } else {
            // File 0 (or single-file mode): prepare directly on the consumer thread so
            // all OpenMP regions run on one thread team, and allow zero-copy zlib decode
            // for small/medium files (<= 128 MiB uncompressed) while streaming larger ones.
            constexpr size_t ZLIB_FILE0_CAP = 128ULL << 20;
            const int busy = prefetcher ? prefetcher->busy_workers() : 0;
            const int prep_threads = std::max(1, nthreads - busy);
            active_file = prepare_file(file_idx, prep_threads, true, ZLIB_FILE0_CAP, true, &main_denovo_scratch);
        }
        if (!active_file || cancelled.load(std::memory_order_relaxed)) return false;
        // Hand the active file full OpenMP parsing threads and enable async R1/R2 streaming gzip.
        active_file->src1->set_threads(nthreads);
        active_file->src1->start_async_streaming();
        if (active_file->src2) {
            active_file->src2->set_threads(nthreads);
            active_file->src2->start_async_streaming();
        }
        raw_fragments = 0;
        return true;
    }

    void finalize_active_file() {
        auto& af = *active_file;
        PerFileReport fr;
        fr.index = af.index;
        fr.first_path = af.first_path;
        fr.second_path = af.second_path;
        fr.poly_g_mode = af.poly_g_mode;
        fr.poly_g_enabled = af.poly_g_enabled;
        fr.adapter1 = af.adapter1;
        fr.adapter2 = af.adapter2;
        for (auto& ts : t_stats) {
            fr.stats.merge(ts);
            ts = TrimStatsAcc{};
        }
        ensure_bloom_ready();
        if (dup_bloom) {
            fr.dup_total_reads = dup_bloom->total_reads();
            fr.dup_duplicate_reads = dup_bloom->duplicate_reads();
        }
        file_results[af.index] = std::move(fr);

        const size_t finished_idx = af.index;
        const size_t released_mem = (finished_idx > 0) ? af.mem_bytes : 0;
        active_file.reset();
        if (prefetcher) prefetcher->release_consumed(finished_idx, released_mem);

        ++file_idx;
        raw_fragments = 0;
        if (file_idx < first_paths.size()) {
            if (dup_bloom) dup_bloom->reset();
        } else {
            done = true;
        }
    }

    // Fetch next contiguous slice of raw records for mate 1 (or mate 2).
    // Returns pointer and available count, advancing only via consume_mate().
    static std::pair<const RawRec*, size_t> peek_mate(PreparedFile& pf, bool is_r2, size_t want) {
        auto& saved = is_r2 ? pf.saved2 : pf.saved1;
        auto& sidx = is_r2 ? pf.saved2_idx : pf.saved1_idx;
        auto& cur = is_r2 ? pf.cur2 : pf.cur1;
        auto& cpos = is_r2 ? pf.cur2_pos : pf.cur1_pos;
        auto& src = is_r2 ? *pf.src2 : *pf.src1;

        while (sidx < saved.size()) {
            auto& ch = saved[sidx];
            if (ch.pos < ch.recs.size()) {
                return {ch.recs.data() + ch.pos, ch.recs.size() - ch.pos};
            }
            ch.buf.clear();
            ch.buf.shrink_to_fit();
            ch.recs.clear();
            ch.recs.shrink_to_fit();
            ++sidx;
        }
        if (cpos < cur.size()) {
            return {cur.data() + cpos, cur.size() - cpos};
        }
        cur.clear();
        cpos = 0;
        if (!src.eof()) {
            src.next_records(cur, want);
        }
        return {cur.data(), cur.size()};
    }

    static void consume_mate(PreparedFile& pf, bool is_r2, size_t n, const RawRec* last_consumed) {
        auto& saved = is_r2 ? pf.saved2 : pf.saved1;
        auto& sidx = is_r2 ? pf.saved2_idx : pf.saved1_idx;
        auto& cpos = is_r2 ? pf.cur2_pos : pf.cur1_pos;
        auto& src = is_r2 ? *pf.src2 : *pf.src1;
        if (sidx < saved.size()) saved[sidx].pos += n;
        else cpos += n;
        if (last_consumed) src.advise_done_through(last_consumed->qual + last_consumed->qual_len);
    }

    uint32_t read_batch(ReadBatch& out_a, ReadBatch& out_b, uint32_t limit) {
        out_a.clear();
        if (paired) out_b.clear();
        if (done || cancelled.load(std::memory_order_relaxed)) return 0;
        init_if_needed();
        if (cancelled.load(std::memory_order_relaxed)) return 0;

        const int nthreads = std::max(1, config.threads);
        if (static_cast<int>(t_a.size()) != nthreads) {
            t_a.resize(nthreads);
            if (paired) t_b.resize(nthreads);
            t_stats.resize(nthreads);
            const size_t full_limit = std::max<size_t>(limit, config.batch_size > 0 ? static_cast<size_t>(config.batch_size) : 524288ULL);
            const size_t est = std::max<size_t>(4096, full_limit / static_cast<size_t>(nthreads) + 1024);
            for (int t = 0; t < nthreads; ++t) {
                t_a[t].reserve(static_cast<uint32_t>(est), 152, config.emit_sam);
                if (paired) t_b[t].reserve(static_cast<uint32_t>(est), 152, config.emit_sam);
            }
        }

        while (out_a.count < limit && !cancelled.load(std::memory_order_relaxed)) {
            if (!ensure_active_file()) break;
            auto& af = *active_file;
            const int busy = prefetcher ? prefetcher->busy_workers() : 0;
            const int trim_threads = std::max(1, nthreads - busy);
            af.src1->set_threads(trim_threads);
            if (af.src2) af.src2->set_threads(trim_threads);

            const uint32_t room = limit - out_a.count;
            const RawRec* p1 = nullptr;
            const RawRec* p2 = nullptr;
            size_t n1 = 0, n2 = 0;

            if (paired) {
                std::tie(p1, n1) = peek_mate(af, false, room);
                std::tie(p2, n2) = peek_mate(af, true, room);
                if (n1 == 0 && n2 == 0) {
                    finalize_active_file();
                    continue;
                }
                if (n1 == 0 || n2 == 0) {
                    throw std::runtime_error("Paired-end FASTQ read count mismatch in " + af.first_path +
                                             " / " + af.second_path + " at pair " +
                                             std::to_string(raw_fragments + 1));
                }
            } else {
                std::tie(p1, n1) = peek_mate(af, false, room);
                if (n1 == 0) {
                    finalize_active_file();
                    continue;
                }
            }

            const size_t n_chunk = std::min<size_t>(room, paired ? std::min(n1, n2) : n1);
            const uint64_t base_frag = raw_fragments;
            batch_hashes.resize(n_chunk);

            const bool poly_g_enabled = af.poly_g_enabled;
            const PreparedAdapter& pa1 = af.pa1;
            const PreparedAdapter& pa2 = af.pa2;

            const int active_threads = (n_chunk >= 1024) ? trim_threads : 1;
            std::atomic<size_t> first_err_i{std::numeric_limits<size_t>::max()};
            std::vector<size_t> thread_err_i(active_threads, std::numeric_limits<size_t>::max());
            std::vector<std::string> thread_errs(active_threads);

            auto record_error = [&](size_t idx, int tid, std::string msg) {
                thread_err_i[tid] = idx;
                thread_errs[tid] = std::move(msg);
                size_t cur = first_err_i.load(std::memory_order_relaxed);
                while (idx < cur && !first_err_i.compare_exchange_weak(cur, idx, std::memory_order_relaxed)) {}
            };

            #pragma omp parallel num_threads(active_threads)
            {
                const int tid = omp_get_thread_num();
                auto& la = t_a[tid];
                la.clear();
                if (paired) t_b[tid].clear();
                auto& st = t_stats[tid];

                const size_t beg = (n_chunk * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                const size_t end = (n_chunk * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);

                alignas(32) uint8_t enc_seq1[MAX_READ_LEN + 32];
                alignas(32) uint8_t enc_pen1[MAX_READ_LEN + 32];
                alignas(32) uint8_t enc_seq2[MAX_READ_LEN + 32];
                alignas(32) uint8_t enc_pen2[MAX_READ_LEN + 32];
                std::string err;

                for (size_t i = beg; i < end; ++i) {
                    if (i >= first_err_i.load(std::memory_order_relaxed)) break;
                    const uint64_t frag_idx = base_frag + i;

                    if (!paired) {
                        const RawRec& r = p1[i];
                        RawBaseStats raw1{};
                        uint32_t h0 = 0, h1 = 0;
                        const auto name = parse_and_validate_name(std::string_view(r.hdr, r.hdr_len), 0, err);
                        if (!err.empty() || !validate_stat_encode_hash_raw(r, base_lut, pen_lut, 0, h0, h1,
                                                                           st.pre1, raw1, enc_seq1, enc_pen1, err)) {
                            record_error(i, tid, af.first_path + " (FASTQ record " +
                                                 std::to_string(frag_idx + 1) + "): " + err);
                            break;
                        }
                        if (prefix_len) {
                            bool ok = false;
                            if (prefix_len == 4) {
                                if (r.seq_len >= 4) {
                                    uint32_t head4 = 0;
                                    std::memcpy(&head4, r.seq, 4);
                                    ok = (head4 == prefix4);
                                }
                            } else {
                                ok = (r.seq_len >= prefix_len && std::memcmp(r.seq, prefix.data(), prefix_len) == 0);
                            }
                            if (!ok) {
                                record_error(i, tid, af.first_path + " (FASTQ record " +
                                                     std::to_string(frag_idx + 1) +
                                                     "): read does not start with --trim-prefix " + prefix);
                                break;
                            }
                        }
                        batch_hashes[i] = DupHashPair{h0, h1};

                        int rlen = static_cast<int>(r.seq_len) - front1;
                        const char* s = (rlen > 0) ? (r.seq + front1) : nullptr;
                        const char* q = (rlen > 0) ? (r.qual + front1) : nullptr;

                        if (s && poly_g_enabled) trim_poly_g(s, rlen);

                        bool is_dimer = false;
                        if (s && adapter_enabled) {
                            bool trimmed = false;
                            if (!pa1.empty()) {
                                std::string_view cut;
                                trimmed = trim_by_sequence(s, rlen, pa1, cut);
                                if (trimmed) st.add_adapter(cut, false);
                            }
                            if (trimmed) ++st.adapter_trimmed_reads;
                            if (trimmed && rlen <= DIMER_MAX_LEN) is_dimer = true;
                        }

                        const bool untrimmed = (s == r.seq && rlen == static_cast<int>(r.seq_len));
                        int res = untrimmed ? pass_filter_counts(raw1.low_qual, raw1.n_bases, rlen, min_length)
                                            : pass_filter_fastp(s, q, rlen, min_length);
                        if (is_dimer) res = FAIL_ADAPTER_DIMER;
                        st.filter_counts[res] += 1;

                        if (s && res == PASS_FILTER) {
                            encode_and_stat_passing(la, name, s, q, rlen, enc_seq1 + front1, enc_pen1 + front1,
                                                    config.emit_sam, st.post1, untrimmed ? &raw1 : nullptr);
                        }
                    } else {
                        const RawRec& r1 = p1[i];
                        const RawRec& r2 = p2[i];
                        RawBaseStats raw1{}, raw2{};
                        uint32_t h0 = 0, h1 = 0;
                        const auto n1_sv = parse_and_validate_name(std::string_view(r1.hdr, r1.hdr_len), 1, err);
                        if (!err.empty() || !validate_stat_encode_hash_raw(r1, base_lut, pen_lut, 0, h0, h1,
                                                                           st.pre1, raw1, enc_seq1, enc_pen1, err)) {
                            record_error(i, tid, af.first_path + " (FASTQ record " +
                                                 std::to_string(frag_idx + 1) + "): " + err);
                            break;
                        }
                        const auto n2_sv = parse_and_validate_name(std::string_view(r2.hdr, r2.hdr_len), 2, err);
                        if (!err.empty() || !validate_stat_encode_hash_raw(r2, base_lut, pen_lut, r1.seq_len, h0, h1,
                                                                           st.pre2, raw2, enc_seq2, enc_pen2, err)) {
                            record_error(i, tid, af.second_path + " (FASTQ record " +
                                                 std::to_string(frag_idx + 1) + "): " + err);
                            break;
                        }
                        if (n1_sv != n2_sv) {
                            record_error(i, tid, "Paired-end FASTQ read names or per-file counts differ in " +
                                                 af.first_path + " / " + af.second_path + " at pair " +
                                                 std::to_string(frag_idx + 1));
                            break;
                        }
                        batch_hashes[i] = DupHashPair{h0, h1};

                        int len1 = static_cast<int>(r1.seq_len) - front1;
                        int len2 = static_cast<int>(r2.seq_len) - front2;
                        const char* s1 = (len1 > 0) ? (r1.seq + front1) : nullptr;
                        const char* q1 = (len1 > 0) ? (r1.qual + front1) : nullptr;
                        const char* s2 = (len2 > 0) ? (r2.seq + front2) : nullptr;
                        const char* q2 = (len2 > 0) ? (r2.qual + front2) : nullptr;
                        const int ft1 = (s1 && front1 > 0) ? front1 : 0;
                        const int ft2 = (s2 && front2 > 0) ? front2 : 0;

                        if (s1 && s2 && poly_g_enabled) {
                            trim_poly_g(s1, len1);
                            trim_poly_g(s2, len2);
                        }

                        // Exact fastp 1.3.6 --thread 8 insert-size sampling: pack k (1000 pairs) -> thread k%8.
                        const bool need_isize = ((frag_idx / 1000ULL) % 8ULL) == 0ULL;
                        OverlapResult ov{};
                        if (s1 && s2 && (adapter_enabled || need_isize)) {
                            ov = analyze_overlap(s1, len1, s2, len2, need_isize);
                        }
                        if (s1 && s2 && need_isize) {
                            int isize = INSERT_SIZE_MAX;
                            if (ov.overlapped) {
                                isize = (ov.offset > 0)
                                    ? (len1 + len2 - ov.overlap_len + ft1 + ft2)
                                    : (ov.overlap_len + ft1 + ft2);
                            }
                            if (isize > INSERT_SIZE_MAX) isize = INSERT_SIZE_MAX;
                            ++st.insert_hist[isize];
                        }

                        bool is_dimer = false;
                        if (s1 && s2 && adapter_enabled) {
                            bool trimmed = false;
                            if (ov.overlapped && ov.offset < 0) {
                                const int new_len1 = std::min(len1, ov.overlap_len + ft2);
                                const int new_len2 = std::min(len2, ov.overlap_len + ft1);
                                const std::string_view a1(s1 + new_len1, static_cast<size_t>(len1 - new_len1));
                                const std::string_view a2(s2 + new_len2, static_cast<size_t>(len2 - new_len2));
                                len1 = new_len1;
                                len2 = new_len2;
                                st.add_adapter_pair(a1, a2);
                                trimmed = true;
                            }
                            bool trimmed1 = trimmed;
                            bool trimmed2 = trimmed;
                            if (!trimmed) {
                                if (!pa1.empty()) {
                                    std::string_view cut1;
                                    trimmed1 = trim_by_sequence(s1, len1, pa1, cut1);
                                    if (trimmed1) st.add_adapter(cut1, false);
                                }
                                if (!pa2.empty()) {
                                    std::string_view cut2;
                                    trimmed2 = trim_by_sequence(s2, len2, pa2, cut2);
                                    if (trimmed2) st.add_adapter(cut2, true);
                                }
                            }
                            if (trimmed1) ++st.adapter_trimmed_reads;
                            if (trimmed2) ++st.adapter_trimmed_reads;
                            if ((trimmed1 || trimmed2) && len1 <= DIMER_MAX_LEN && len2 <= DIMER_MAX_LEN) {
                                is_dimer = true;
                            }
                        }

                        const bool ut1 = (s1 == r1.seq && len1 == static_cast<int>(r1.seq_len));
                        const bool ut2 = (s2 == r2.seq && len2 == static_cast<int>(r2.seq_len));
                        int res1 = ut1 ? pass_filter_counts(raw1.low_qual, raw1.n_bases, len1, min_length)
                                       : pass_filter_fastp(s1, q1, len1, min_length);
                        int res2 = ut2 ? pass_filter_counts(raw2.low_qual, raw2.n_bases, len2, min_length)
                                       : pass_filter_fastp(s2, q2, len2, min_length);
                        if (is_dimer) res1 = res2 = FAIL_ADAPTER_DIMER;
                        st.filter_counts[std::max(res1, res2)] += 2;

                        if (s1 && res1 == PASS_FILTER && s2 && res2 == PASS_FILTER) {
                            encode_and_stat_passing(la, n1_sv, s1, q1, len1, enc_seq1 + front1, enc_pen1 + front1,
                                                    config.emit_sam, st.post1, ut1 ? &raw1 : nullptr);
                            encode_and_stat_passing(t_b[tid], n2_sv, s2, q2, len2, enc_seq2 + front2, enc_pen2 + front2,
                                                    config.emit_sam, st.post2, ut2 ? &raw2 : nullptr);
                        } else if ((s1 && res1 == PASS_FILTER) || (s2 && res2 == PASS_FILTER)) {
                            ++st.singletons_discarded;
                        }
                    }
                }
            }

            if (first_err_i.load(std::memory_order_relaxed) != std::numeric_limits<size_t>::max()) {
                int best_tid = 0;
                size_t best_i = std::numeric_limits<size_t>::max();
                for (int t = 0; t < active_threads; ++t) {
                    if (thread_err_i[t] < best_i) {
                        best_i = thread_err_i[t];
                        best_tid = t;
                    }
                }
                throw std::runtime_error(thread_errs[best_tid]);
            }

            ensure_bloom_ready();
            dup_bloom->add_batch(batch_hashes.data(), n_chunk);

            merge_batch_parts(out_a, t_a, active_threads, config.emit_sam);
            if (paired) merge_batch_parts(out_b, t_b, active_threads, config.emit_sam);

            consume_mate(af, false, n_chunk, &p1[n_chunk - 1]);
            if (paired) consume_mate(af, true, n_chunk, &p2[n_chunk - 1]);
            raw_fragments += n_chunk;
        }
        return out_a.count;
    }

    void finish() {
        // Release 1 GiB Bloom VRAM/RAM and file handles immediately before peak calling / SPP.
        if (prefetcher) prefetcher->stop();
        prefetcher.reset();
        active_file.reset();
        if (bloom_init_thread.joinable()) bloom_init_thread.join();
        dup_bloom.reset();
        main_denovo_scratch.clear();
        write_trim_reports(opt, paired, adapter_enabled, file_results);
    }
};

NativeTrimStream::NativeTrimStream(const FastpOptions& options, const AlignConfig& config,
                                   const std::vector<std::string>& first,
                                   const std::vector<std::string>& second)
    : impl_(std::make_unique<Impl>(options, config, first, second)) {}

NativeTrimStream::~NativeTrimStream() { cancel(); }

uint32_t NativeTrimStream::read(ReadBatch& a, ReadBatch& b, uint32_t limit) {
    return impl_->read_batch(a, b, limit);
}

void NativeTrimStream::finish() { impl_->finish(); }

void NativeTrimStream::cancel() noexcept { impl_->cancel(); }

} // namespace nvichip
