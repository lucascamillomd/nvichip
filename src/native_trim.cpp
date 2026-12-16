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
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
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
        const auto v_iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        auto acc0 = _mm256_setzero_si256();
        auto acc1 = _mm256_setzero_si256();

        auto accum8 = [&](__m128i bytes8, uint32_t base_pos) {
            const auto bv32 = _mm256_cvtepu8_epi32(bytes8);
            const auto pos32 = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(base_pos)), v_iota);
            const auto val = _mm256_add_epi32(bv32, pos32);
            const uint32_t idx = base_pos & 511u;
            const auto vp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + idx));
            const auto vp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + idx));
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(vp0, val));
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(vp1, val));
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
        auto hsum32 = [](__m256i v) -> uint32_t {
            __m128i lo = _mm256_castsi256_si128(v);
            __m128i hi = _mm256_extracti128_si256(v, 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return static_cast<uint32_t>(_mm_cvtsi128_si32(s));
        };
        s0 += hsum32(acc0);
        s1 += hsum32(acc1);
    }
#endif
    for (; i < len; ++i) {
        const uint32_t pos = pos_offset + i;
        const uint32_t val = static_cast<uint32_t>(bv[static_cast<uint8_t>(seq[i])]) + pos;
        const uint32_t idx = pos & 511u;
        s0 += p0[idx] * val;
        s1 += p1[idx] * val;
    }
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

inline const char* find_nl(const char* p, const char* end) {
    return static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
}

// Parse complete 4-line FASTQ records out of [pos, end). Advances pos past the last complete record.
inline size_t parse_records_span(const char* base, size_t& pos, size_t end,
                                 FastVec<RawRec>& out, size_t max_records, bool at_eof,
                                 const std::string& path, uint64_t& record_no) {
    const size_t start_size = out.size();
    const char* p = base + pos;
    const char* e = base + end;

    auto take = [&](const char*& ptr, uint32_t& len) -> bool {
        if (p >= e) return false;
        const char* nl = find_nl(p, e);
        if (!nl) {
            if (!at_eof) return false;
            nl = e;
        }
        size_t n = static_cast<size_t>(nl - p);
        if (n && p[n - 1] == '\r') --n;
        ptr = p;
        len = static_cast<uint32_t>(n);
        p = (nl < e) ? (nl + 1) : e;
        return true;
    };

    while (out.size() - start_size < max_records && p < e) {
        const char* saved = p;
        RawRec r{};
        if (take(r.hdr, r.hdr_len) && take(r.seq, r.seq_len) &&
            take(r.sep, r.sep_len) && take(r.qual, r.qual_len)) {
            out.push_back(r);
            ++record_no;
        } else {
            p = saved;
            if (at_eof) {
                throw std::runtime_error(path + " (FASTQ record " +
                                         std::to_string(record_no + 1) + "): truncated record");
            }
            break;
        }
    }
    pos = static_cast<size_t>(p - base);
    return out.size() - start_size;
}

// Parallel AVX2 newline indexer + record builder for large FASTQ spans (>= 256 KiB).
// Exact same semantics as parse_records_span (CRLF stripping, missing trailing newline at EOF,
// strict truncated-record detection at EOF).
struct ParallelLineScratch {
    std::vector<FastVec<uint32_t>> thread_nl;
    FastVec<uint32_t> nl;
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
                scratch.nl.resize(total_lines);
                out.resize(start_size + n_recs);
                if (trailing_no_nl) scratch.nl[total_lines - 1] = static_cast<uint32_t>(len);
            }
        }

        if (!truncated && n_recs > 0) {
            if (!loc.empty()) {
                std::memcpy(scratch.nl.data() + off[tid], loc.data(), loc.size() * sizeof(uint32_t));
            }
            #pragma omp barrier
            const uint32_t* nl = scratch.nl.data();
            RawRec* dst = out.data() + start_size;
            const size_t rb = (n_recs * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
            const size_t re = (n_recs * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
            for (size_t r = rb; r < re; ++r) {
                auto set_line = [&](size_t lidx, const char*& ptr, uint32_t& llen) {
                    const uint32_t ls = (lidx == 0) ? 0u : (nl[lidx - 1] + 1u);
                    uint32_t le = nl[lidx];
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
            }
        }
    }

    if (truncated) {
        throw std::runtime_error(path + " (FASTQ record " +
                                 std::to_string(record_no + n_recs + 1) + "): truncated record");
    }
    if (n_recs == 0) return 0;

    const uint32_t last_end = scratch.nl[4 * n_recs - 1];
    pos += (last_end < len) ? (static_cast<size_t>(last_end) + 1) : len;
    record_no += n_recs;
    return n_recs;
}

class RawFastqSource {
public:
    RawFastqSource(std::string path, int threads) : path_(std::move(path)), threads_(threads) {
        file_.reset(std::fopen(path_.c_str(), "rb"));
        if (!file_) throw std::runtime_error("Cannot open FASTQ file: " + path_);
        struct stat st{};
        if (fstat(fileno(file_.get()), &st) != 0 || !S_ISREG(st.st_mode))
            throw std::runtime_error("--trim requires regular FASTQ files: " + path_);
        if (st.st_size == 0) {
            eof_ = true;
            return;
        }
        uint8_t magic[2]{};
        const size_t got = std::fread(magic, 1, 2, file_.get());
        if (std::ferror(file_.get())) throw std::runtime_error("Input read error: " + path_);

        if (got == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
            // Gzipped regular file.
            if (st.st_size >= 65536) {
                blocks_ = std::make_unique<GzipBlocks>(path_, std::max(1, threads_));
                if (auto view = blocks_->whole_single_member()) {
                    whole_ptr_ = view->first;
                    whole_size_ = view->second;
                    whole_pos_ = 0;
                    whole_from_single_gz_ = true;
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
        } else {
            // Uncompressed regular file: zero-copy mmap.
            plain_map_ = std::make_unique<MappedFile>(path_);
            whole_ptr_ = reinterpret_cast<const char*>(plain_map_->data());
            whole_size_ = plain_map_->size();
            whole_pos_ = 0;
            file_.reset();
        }
    }

    bool whole_in_memory() const noexcept { return whole_ptr_ != nullptr; }
    bool eof() const noexcept { return eof_; }
    const std::string& path() const noexcept { return path_; }

    // Fetch up to max_records into out. Any backing buffer for returned RawRec pointers stays
    // valid until the next call to next_records() (or release_saved() for buffered startup chunks).
    size_t next_records(FastVec<RawRec>& out, size_t max_records) {
        out.clear();
        if (eof_) return 0;

        if (whole_ptr_) {
            while (out.size() < max_records && whole_pos_ < whole_size_) {
                const size_t want = max_records - out.size();
                const size_t est = std::clamp<size_t>(want * avg_rec_bytes_ + (2ULL << 20), 4ULL << 20, 128ULL << 20);
                const size_t win_end = std::min(whole_size_, whole_pos_ + est);
                const size_t before = whole_pos_;
                const size_t got = parse_records_parallel(
                    whole_ptr_, whole_pos_, win_end, out, want, win_end == whole_size_,
                    path_, record_no_, threads_, nl_scratch_);
                if (got > 0) {
                    avg_rec_bytes_ = std::max<size_t>(32, (whole_pos_ - before) / got + 16);
                } else if (win_end < whole_size_) {
                    // Single record spanned the window boundary; fall back to full remaining scan.
                    parse_records_span(whole_ptr_, whole_pos_, whole_size_, out, want, true, path_, record_no_);
                    break;
                } else {
                    break;
                }
            }
            if (whole_pos_ >= whole_size_) eof_ = true;
            return out.size();
        }

        // Streaming path: refill stream_buf_ until we have records or hit EOF.
        while (out.size() < max_records && !eof_) {
            if (buf_pos_ < buf_end_) {
                parse_records_parallel(stream_buf_.data(), buf_pos_, buf_end_, out,
                                       max_records - out.size(), stream_eof_, path_, record_no_,
                                       threads_, nl_scratch_);
                if (out.size() >= max_records) break;
                if (stream_eof_) {
                    eof_ = true;
                    break;
                }
                // Wait: do not overwrite stream_buf_ while out already holds pointers into it!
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
        // Snapshot the readable portion of stream_buf_ into owned_buf, leaving any trailing partial
        // record in stream_buf_ for the next chunk.
        size_t scan_pos = buf_pos_;
        FastVec<RawRec> tmp;
        parse_records_parallel(stream_buf_.data(), scan_pos, buf_end_, tmp, max_records,
                               stream_eof_, path_, record_no_, threads_, nl_scratch_);
        if (tmp.empty() && !stream_eof_) {
            refill_stream();
            scan_pos = buf_pos_;
            parse_records_parallel(stream_buf_.data(), scan_pos, buf_end_, tmp, max_records,
                                   stream_eof_, path_, record_no_, threads_, nl_scratch_);
        }
        if (tmp.empty()) {
            eof_ = true;
            return false;
        }
        const size_t bytes = scan_pos - buf_pos_;
        owned_buf.resize(bytes);
        std::memcpy(owned_buf.data(), stream_buf_.data() + buf_pos_, bytes);
        const char* old_base = stream_buf_.data() + buf_pos_;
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
    size_t read_file_bytes(void* dst, size_t cap) {
        const size_t n = std::fread(dst, 1, cap, file_.get());
        if (std::ferror(file_.get()))
            throw std::runtime_error(path_ + " (FASTQ record " + std::to_string(record_no_ + 1) + "): input read error");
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
                        throw std::runtime_error(path_ + " (FASTQ record " + std::to_string(record_no_ + 1) + "): truncated gzip member");
                    break;
                }
            }
            if (gzip_->member_done && inflateReset(&z) != Z_OK)
                throw std::runtime_error(path_ + ": cannot reset gzip decoder");
            const int status = inflate(&z, Z_NO_FLUSH);
            if (status != Z_OK && status != Z_STREAM_END)
                throw std::runtime_error(path_ + " (FASTQ record " + std::to_string(record_no_ + 1) + "): " +
                                         (z.msg ? z.msg : "invalid gzip member"));
            gzip_->member_done = (status == Z_STREAM_END);
        }
        return cap - z.avail_out;
    }

    void refill_stream() {
        const size_t tail = buf_end_ - buf_pos_;
        if (tail == STREAM_BUF_SIZE)
            throw std::runtime_error(path_ + " (FASTQ record " + std::to_string(record_no_ + 1) + "): record exceeds FASTQ input buffer");
        if (tail) std::memmove(stream_buf_.data(), stream_buf_.data() + buf_pos_, tail);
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
    std::unique_ptr<FILE, decltype(&std::fclose)> file_{nullptr, std::fclose};
    std::unique_ptr<MappedFile> plain_map_;
    std::unique_ptr<GzipBlocks> blocks_;
    std::unique_ptr<GzipStreamState> gzip_;
    const char* whole_ptr_ = nullptr;
    size_t whole_size_ = 0;
    size_t whole_pos_ = 0;
    bool whole_from_single_gz_ = false;
    FastVec<char> stream_buf_;
    size_t buf_pos_ = 0;
    size_t buf_end_ = 0;
    bool stream_eof_ = false;
    bool eof_ = false;
    uint64_t record_no_ = 0;
    size_t avg_rec_bytes_ = 256;
    ParallelLineScratch nl_scratch_;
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
inline OverlapResult analyze_overlap(const char* s1, int len1, const char* s2, int len2,
                                     bool need_forward = true) {
    if (len1 <= OVERLAP_REQUIRE && len2 <= OVERLAP_REQUIRE) return {};

    alignas(32) char p1[MAX_READ_LEN + 64];
    alignas(32) char rcr2[MAX_READ_LEN + 64];
    std::memcpy(p1, s1, static_cast<size_t>(len1));
    std::memset(p1 + len1, 0, 32);
    reverse_complement(s2, rcr2, len2);
    std::memset(rcr2 + len2, 0, 32);

#ifdef __AVX2__
    auto scan_forward = [&]() -> OverlapResult {
        const auto rc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2));
        const auto rc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rcr2 + 32));
        for (int off = 0; off < len1 - OVERLAP_REQUIRE; ++off) {
            const int ov = std::min(len1 - off, len2);
            const int lim = std::min(OVERLAP_DIFF_LIMIT, static_cast<int>(ov * OVERLAP_DIFF_PERCENT_LIMIT));
            const int pref = std::min(ov, COMPLETE_COMPARE_REQUIRE);
            const auto a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off));
            uint32_t ne0 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, rc0)));
            if (pref < 32) ne0 &= (1u << pref) - 1u;
            int mm = __builtin_popcount(ne0);
            if (mm > lim) continue;
            if (pref > 32) {
                const auto a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off + 32));
                const uint32_t ne1 = (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, rc1))))
                                     & ((1u << (pref - 32)) - 1u);
                mm += __builtin_popcount(ne1);
                if (mm > lim) continue;
            }
            return {true, off, ov};
        }
        return {};
    };

    auto scan_reverse = [&](int start_neg) -> OverlapResult {
        const auto s1_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));
        const auto s1_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 32));
        for (int neg = start_neg; neg < len2 - OVERLAP_REQUIRE; ++neg) {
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
            if (count_mismatches_bounded(p1 + off, rcr2, std::min(ov, COMPLETE_COMPARE_REQUIRE), lim) <= lim)
                return {true, off, ov};
        }
        return {};
    };
    auto scan_reverse = [&](int start_neg) -> OverlapResult {
        for (int neg = start_neg; neg < len2 - OVERLAP_REQUIRE; ++neg) {
            const int ov = std::min(len1, len2 - neg);
            const int lim = std::min(OVERLAP_DIFF_LIMIT, static_cast<int>(ov * OVERLAP_DIFF_PERCENT_LIMIT));
            if (count_mismatches_bounded(p1, rcr2 + neg, std::min(ov, COMPLETE_COMPARE_REQUIRE), lim) <= lim)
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
    const int lo_cmp = std::max(8, base_minus - (pos_limit - 1));

    if (hi_cmp <= 64) {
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
        const uint64_t both = l_mask & r_mask;
        const uint64_t lo_bits = (lo_cmp == 64) ? ~0ULL : ((1ULL << lo_cmp) - 1ULL);
        if (__builtin_popcountll(both & lo_bits) > (hi_cmp / 8 - 1)) return -1;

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

struct PreparedAdapter {
    std::string seq;
    alignas(32) char padded[64]{};
    int len = 0;
    int start = 0;

    void init(std::string s) {
        seq = std::move(s);
        len = static_cast<int>(seq.size());
        std::memset(padded, 0, sizeof(padded));
        if (len > 0 && len <= 64) std::memcpy(padded, seq.data(), static_cast<size_t>(len));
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
#ifdef __AVX2__
    if (!found && pos >= 0 && alen <= 64 && rlen >= 32) {
        const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.padded));
        const int full_allowed = alen / allow_one_per;
        if (alen <= 32) {
            const uint32_t mask = (alen == 32) ? 0xffffffffu : ((1u << alen) - 1u);
            const int lim = std::min(rlen - 32, rlen - match_req - 1);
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
            const int lim = std::min(rlen - alen, rlen - match_req - 1);
            for (; pos <= lim; ++pos) {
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
inline void trim_poly_g(const char* seq, int& rlen) {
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
            for (const auto& s : buckets[k]) seeds.push_back(s);
            cur = static_cast<uint32_t>(seeds.size());
        }
        offsets[K8] = cur;
    }
};

const KnownAdapterIndex& known_adapter_index() {
    static const KnownAdapterIndex idx;
    return idx;
}

std::string check_known_adapters_fastp(const std::vector<std::string_view>& seqs, int threads) {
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
    constexpr size_t BLOCK = 4096;

    struct Hit { uint16_t adapter; uint16_t mm; };
    std::vector<std::vector<Hit>> block_hits(BLOCK);
    const int nthreads = std::max(1, threads);

    for (size_t bstart = 0; bstart < limit && cur_max <= MAX_HIT; bstart += BLOCK) {
        const size_t bend = std::min(limit, bstart + BLOCK);
        const size_t bcount = bend - bstart;

        #pragma omp parallel num_threads(nthreads)
        {
            std::array<int16_t, NA> best_pos;
            std::array<uint16_t, NA> best_mm{};
            std::array<uint16_t, NA> touched{};
            best_pos.fill(std::numeric_limits<int16_t>::max());

            #pragma omp for schedule(static)
            for (size_t bi = 0; bi < bcount; ++bi) {
                auto& hits = block_hits[bi];
                hits.clear();
                const std::string_view sv = seqs[bstart + bi];
                const char* rdata = sv.data();
                const int rlen = static_cast<int>(sv.size());
                if (rlen <= 19) continue; // shortest known adapter is 19 bp, fastp requires alen < rlen

                const int end_pos = rlen - MATCH_REQ;
                int n_touched = 0;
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

                    const uint32_t sb = kidx.offsets[kmer];
                    const uint32_t se = kidx.offsets[kmer + 1];
                    if (sb == se) continue;

                    const int seed_start = p - 7;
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
                }
                if (n_touched > 0) {
                    if (n_touched > 1) std::sort(touched.begin(), touched.begin() + n_touched);
                    hits.reserve(static_cast<size_t>(n_touched));
                    for (int t = 0; t < n_touched; ++t) {
                        const uint16_t aid = touched[t];
                        hits.push_back(Hit{aid, best_mm[aid]});
                        best_pos[aid] = std::numeric_limits<int16_t>::max();
                    }
                }
            }
        }

        // Exact sequential replay over the block (preserving curMaxCount > 20 pruning and > 1000 break).
        for (size_t bi = 0; bi < bcount; ++bi) {
            ++checked_reads;
            for (const auto& h : block_hits[bi]) {
                if (cur_max > 20 && possible_counts[h.adapter] < cur_max / 10) continue;
                const int c = ++possible_counts[h.adapter];
                if (c > cur_max) cur_max = c;
                mismatches[h.adapter] += h.mm;
            }
            if (cur_max > 20) {
                const int thresh = cur_max / 10;
                for (size_t a = 0; a < NA; ++a) {
                    if (active[a] && possible_counts[a] < thresh) active[a] = 0;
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

std::string detect_adapter_fastp(const std::vector<std::string_view>& seqs, int threads) {
    if (seqs.size() < 10000) return {};

    std::string known = check_known_adapters_fastp(seqs, threads);
    if (known.size() > 8) return known;

    constexpr int KEYLEN = 10;
    constexpr int SHIFT_TAIL = 1;
    constexpr int KSIZE = 1 << (KEYLEN * 2);
    // Single 4 MiB non-atomic table fits in L3 cache and avoids atomic contention
    // on repetitive k-mers (which are also pre-filtered by the 128 KiB bitset).
    std::vector<uint32_t> counts(KSIZE, 0);
    const auto& valid_tbl = valid_kmer10();

    for (size_t i = 0; i < seqs.size(); ++i) {
        const auto sv = seqs[i];
        const int rlen = static_cast<int>(sv.size());
        const char* d = sv.data();
        const int end_pos = rlen - KEYLEN - SHIFT_TAIL;
        if (end_pos < 20) continue;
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
            if (++valid >= KEYLEN && valid_tbl.test(key)) {
                ++counts[key];
            }
        }
    }
    counts[0] = 0;

    constexpr int TOPNUM = 10;
    int topkeys[TOPNUM] = {0};
    uint64_t total = 0;
    for (int k = 1; k < KSIZE; ++k) {
        const uint32_t val = counts[k];
        if (val == 0) continue;
        total += val;
        if (val < counts[topkeys[TOPNUM - 1]]) continue;
        for (int t = TOPNUM - 1; t >= 0; --t) {
            if (val < counts[topkeys[t]]) {
                if (t < TOPNUM - 1) {
                    for (int m = TOPNUM - 1; m > t + 1; --m) topkeys[m] = topkeys[m - 1];
                    topkeys[t + 1] = k;
                }
                break;
            } else if (t == 0) {
                for (int m = TOPNUM - 1; m > 0; --m) topkeys[m] = topkeys[m - 1];
                topkeys[0] = k;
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
        const int seed = topkeys[t];
        if (seed == 0) continue;
        const uint64_t cnt = counts[seed];
        if (cnt < 10 || cnt * static_cast<uint64_t>(KSIZE) < total * FOLD_THRESHOLD) break;
        std::string seed_str = int2seq_10(static_cast<uint32_t>(seed));
        int diff = 0;
        for (size_t s = 0; s + 1 < seed_str.size(); ++s) diff += (seed_str[s] != seed_str[s + 1]);
        if (diff < 3) continue;
        cands.push_back(SeedCand{seed, std::move(seed_str)});
    }
    if (cands.empty()) return {};

    // Tag all <=10 candidate seeds in the high bit of counts[] and scan seqs ONCE in parallel.
    for (size_t s = 0; s < cands.size(); ++s) {
        counts[cands[s].seed] = 0x80000000u | static_cast<uint32_t>(s);
    }
    struct SeedHit {
        uint32_t read_idx;
        uint16_t pos;
        uint8_t slot;
    };
    const int nthreads = std::max(1, threads);
    std::vector<std::vector<SeedHit>> th_hits(static_cast<size_t>(nthreads));
    #pragma omp parallel num_threads(nthreads)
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
                    const uint32_t tag = counts[key];
                    if (tag & 0x80000000u) {
                        loc.push_back(SeedHit{
                            static_cast<uint32_t>(ri),
                            static_cast<uint16_t>(p - (KEYLEN - 1)),
                            static_cast<uint8_t>(tag & 0x7fffffffu)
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
    int low_qual = 0;
    int n_bases = 0;
};

// Validate bases/qualities and accumulate pre-filtering Q20/Q30/GC/lowQ/N counts in one pass.
inline bool validate_and_stat_raw(const RawRec& r, const uint8_t* base_lut,
                                  ReadStatsAcc& stats, RawBaseStats& out, std::string& err) {
    if (r.sep_len == 0 || r.sep[0] != '+') { err = "expected + separator"; return false; }
    if (r.seq_len != r.qual_len) { err = "sequence/quality length mismatch"; return false; }
    if (r.seq_len == 0) { err = "empty sequence"; return false; }
    if (r.seq_len > MAX_READ_LEN) { err = "read exceeds 512 bases"; return false; }

    const char* s = r.seq;
    const char* q = r.qual;
    const uint32_t len = r.seq_len;
    uint32_t q20 = 0, q30 = 0, gc = 0;
    int low_qual = 0, n_bases = 0;
    uint32_t i = 0;

#ifdef __AVX2__
    if (len >= 32) {
        auto tbl = [](const uint8_t* src) {
            return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        };
        const auto b_lo = tbl(base_lut + 96);
        const auto b_hi = tbl(base_lut + 112);
        const auto v33 = _mm256_set1_epi8(33);
        const auto v126 = _mm256_set1_epi8(126);
        const auto v_q15 = _mm256_set1_epi8(QUALIFIED_PHRED_ASCII);
        const auto v_q20 = _mm256_set1_epi8('5' - 1); // q > '4' <=> q >= '5'
        const auto v_q30 = _mm256_set1_epi8('?' - 1); // q > '>' <=> q >= '?'
        const auto v_N = _mm256_set1_epi8('N');
        const auto v_mask7 = _mm256_set1_epi8(0x07);
        const auto v_g7 = _mm256_set1_epi8('G' & 0x07);
        const auto v_c7 = _mm256_set1_epi8('C' & 0x07);
        auto bad = _mm256_setzero_si256();
        for (; i + 32 <= len; i += 32) {
            auto sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
            n_bases += __builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(sv, v_N))));
            const auto sv_low = _mm256_and_si256(sv, v_mask7);
            const auto is_gc = _mm256_or_si256(_mm256_cmpeq_epi8(sv_low, v_g7),
                                               _mm256_cmpeq_epi8(sv_low, v_c7));
            gc += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(is_gc))));

            sv = _mm256_blendv_epi8(sv, _mm256_set1_epi8('n'), _mm256_cmpeq_epi8(sv, _mm256_set1_epi8('.')));
            sv = _mm256_or_si256(sv, _mm256_set1_epi8(32));
            const auto b = _mm256_blendv_epi8(_mm256_shuffle_epi8(b_lo, sv),
                                              _mm256_shuffle_epi8(b_hi, sv),
                                              _mm256_cmpgt_epi8(sv, _mm256_set1_epi8(111)));
            bad = _mm256_or_si256(bad, _mm256_or_si256(b, _mm256_cmpgt_epi8(_mm256_set1_epi8(96), sv)));

            const auto qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
            bad = _mm256_or_si256(bad, _mm256_cmpgt_epi8(v33, qv));
            bad = _mm256_or_si256(bad, _mm256_cmpgt_epi8(qv, v126));
            low_qual += __builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_q15, qv))));
            q20 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(qv, v_q20)))));
            q30 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(qv, v_q30)))));
        }
        if (_mm256_movemask_epi8(bad) != 0) {
            err = "invalid nucleotide or Phred+33 quality";
            return false;
        }
    }
#endif
    for (; i < len; ++i) {
        const uint8_t ch = static_cast<uint8_t>(s[i]);
        const uint8_t qv = static_cast<uint8_t>(q[i]);
        if (base_lut[ch] == INVALID_BASE || qv < 33 || qv > 126) {
            err = "invalid nucleotide or Phred+33 quality";
            return false;
        }
        const uint8_t b7 = ch & 0x07u;
        gc += (b7 == ('G' & 7) || b7 == ('C' & 7));
        low_qual += (qv < QUALIFIED_PHRED_ASCII);
        n_bases += (s[i] == 'N');
        q20 += (qv >= '5');
        q30 += (qv >= '?');
    }

    out = RawBaseStats{q20, q30, gc, low_qual, n_bases};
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

// Encode a validated passing read directly into ReadBatch AND accumulate post-filtering stats.
// When untrimmed_stats != nullptr, reuse pre-computed Q20/Q30/GC counts directly.
inline void encode_and_stat_passing(ReadBatch& batch, std::string_view name,
                                    const char* seq, const char* qual, int rlen,
                                    const uint8_t* base_lut, const uint8_t* pen_lut,
                                    bool keep_raw, ReadStatsAcc& post,
                                    const RawBaseStats* untrimmed_stats) {
    const size_t off = batch.seq.size();
    const size_t len = static_cast<size_t>(rlen);
    batch.offsets.push_back(static_cast<uint32_t>(off));
    batch.lengths.push_back(static_cast<uint16_t>(len));
    batch.seq.resize(off + len);
    batch.pen.resize(off + len);

    uint8_t* bases = batch.seq.data() + off;
    uint8_t* penalties = batch.pen.data() + off;
    uint16_t quality_sum = 0;
    uint32_t q20 = untrimmed_stats ? untrimmed_stats->q20 : 0;
    uint32_t q30 = untrimmed_stats ? untrimmed_stats->q30 : 0;
    uint32_t gc = untrimmed_stats ? untrimmed_stats->gc : 0;
    size_t i = 0;

#ifdef __AVX2__
    if (len >= 32) {
        auto tbl = [](const uint8_t* src) {
            return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        };
        const auto base_lo = tbl(base_lut + 96), base_hi = tbl(base_lut + 112);
        const auto p0 = tbl(pen_lut + 32), p1 = tbl(pen_lut + 48), p2 = tbl(pen_lut + 64);
        auto sum = _mm256_setzero_si256();
        if (untrimmed_stats) {
            for (; i + 32 <= len; i += 32) {
                auto s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + i));
                s = _mm256_blendv_epi8(s, _mm256_set1_epi8('n'), _mm256_cmpeq_epi8(s, _mm256_set1_epi8('.')));
                s = _mm256_or_si256(s, _mm256_set1_epi8(32));
                const auto b = _mm256_blendv_epi8(_mm256_shuffle_epi8(base_lo, s),
                                                  _mm256_shuffle_epi8(base_hi, s),
                                                  _mm256_cmpgt_epi8(s, _mm256_set1_epi8(111)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bases + i), b);

                auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qual + i));
                const auto phred = _mm256_and_si256(_mm256_cmpgt_epi8(q, _mm256_set1_epi8(47)),
                                                    _mm256_sub_epi8(q, _mm256_set1_epi8(33)));
                sum = _mm256_add_epi64(sum, _mm256_sad_epu8(phred, _mm256_setzero_si256()));
                q = _mm256_min_epu8(q, _mm256_set1_epi8(73));
                auto p = _mm256_blendv_epi8(_mm256_shuffle_epi8(p0, q), _mm256_shuffle_epi8(p1, q),
                                            _mm256_cmpgt_epi8(q, _mm256_set1_epi8(47)));
                p = _mm256_blendv_epi8(p, _mm256_shuffle_epi8(p2, q), _mm256_cmpgt_epi8(q, _mm256_set1_epi8(63)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(penalties + i), p);
            }
        } else {
            const auto v_q20 = _mm256_set1_epi8('5' - 1);
            const auto v_q30 = _mm256_set1_epi8('?' - 1);
            const auto v_mask7 = _mm256_set1_epi8(0x07);
            const auto v_g7 = _mm256_set1_epi8('G' & 0x07);
            const auto v_c7 = _mm256_set1_epi8('C' & 0x07);
            for (; i + 32 <= len; i += 32) {
                auto s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + i));
                const auto sl = _mm256_and_si256(s, v_mask7);
                const auto is_gc = _mm256_or_si256(_mm256_cmpeq_epi8(sl, v_g7), _mm256_cmpeq_epi8(sl, v_c7));
                gc += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(is_gc))));

                s = _mm256_blendv_epi8(s, _mm256_set1_epi8('n'), _mm256_cmpeq_epi8(s, _mm256_set1_epi8('.')));
                s = _mm256_or_si256(s, _mm256_set1_epi8(32));
                const auto b = _mm256_blendv_epi8(_mm256_shuffle_epi8(base_lo, s),
                                                  _mm256_shuffle_epi8(base_hi, s),
                                                  _mm256_cmpgt_epi8(s, _mm256_set1_epi8(111)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bases + i), b);

                auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qual + i));
                q20 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(q, v_q20)))));
                q30 += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(q, v_q30)))));
                const auto phred = _mm256_and_si256(_mm256_cmpgt_epi8(q, _mm256_set1_epi8(47)),
                                                    _mm256_sub_epi8(q, _mm256_set1_epi8(33)));
                sum = _mm256_add_epi64(sum, _mm256_sad_epu8(phred, _mm256_setzero_si256()));
                q = _mm256_min_epu8(q, _mm256_set1_epi8(73));
                auto p = _mm256_blendv_epi8(_mm256_shuffle_epi8(p0, q), _mm256_shuffle_epi8(p1, q),
                                            _mm256_cmpgt_epi8(q, _mm256_set1_epi8(47)));
                p = _mm256_blendv_epi8(p, _mm256_shuffle_epi8(p2, q), _mm256_cmpgt_epi8(q, _mm256_set1_epi8(63)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(penalties + i), p);
            }
        }
        auto halves = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        quality_sum = static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_add_epi64(halves, _mm_srli_si128(halves, 8))));
    }
#endif
    for (; i < len; ++i) {
        const uint8_t ch = static_cast<uint8_t>(seq[i]);
        const uint8_t qv = static_cast<uint8_t>(qual[i]);
        bases[i] = base_lut[ch];
        penalties[i] = pen_lut[qv];
        if (qv >= 48) quality_sum = static_cast<uint16_t>(quality_sum + (qv - 33));
        if (!untrimmed_stats) {
            const uint8_t b7 = ch & 0x07u;
            gc += (b7 == ('G' & 7) || b7 == ('C' & 7));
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

void write_trim_reports(const FastpOptions& opt, bool paired,
                        const std::string& first_path, const std::string& second_path,
                        bool adapter_enabled, const std::string& adapter1, const std::string& adapter2,
                        bool poly_g_enabled, const TrimStatsAcc& st, double dup_rate) {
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

    int peak_isize = 0;
    if (paired) {
        int64_t max_cnt = -1;
        for (int i = 0; i < INSERT_SIZE_MAX; ++i) {
            if (static_cast<int64_t>(st.insert_hist[i]) > max_cnt) {
                max_cnt = static_cast<int64_t>(st.insert_hist[i]);
                peak_isize = i;
            }
        }
    }

    std::string seq_info = paired
        ? ("paired end (" + std::to_string(st.pre1.max_cycles) + " cycles + " +
           std::to_string(st.pre2.max_cycles) + " cycles)")
        : ("single end (" + std::to_string(st.pre1.max_cycles) + " cycles)");

    std::string cmd = "nvichip --trim -i " + first_path;
    if (paired) cmd += " -I " + second_path;
    cmd += " --length_required " + std::to_string(opt.min_length.value());
    if (opt.front1) cmd += " --trim_front1 " + std::to_string(*opt.front1) +
                           " --trim_front2 " + std::to_string(opt.front2.value());
    if (!adapter_enabled) cmd += " --disable_adapter_trimming";
    else if (opt.adapter != "auto") {
        cmd += " --adapter_sequence " + opt.adapter;
        if (!opt.adapter2.empty()) cmd += " --adapter_sequence_r2 " + opt.adapter2;
    } else if (paired) cmd += " --detect_adapter_for_pe";
    cmd += poly_g_enabled ? " --trim_poly_g" : " --disable_trim_poly_g";

    std::filesystem::create_directories(opt.report.parent_path());

    // Compact summary HTML report.
    {
        FILE* hf = std::fopen(opt.html.c_str(), "wb");
        if (!hf) throw std::runtime_error("Cannot open trim HTML report: " + opt.html.string());
        std::fprintf(hf,
            "<!doctype html><html><head><meta charset=\"utf-8\"><title>nvichip trim report</title></head>"
            "<body><h1>nvichip native trim report (fastp 1.3.6 compatible)</h1>"
            "<table>"
            "<tr><td>Sequencing</td><td>%s</td></tr>"
            "<tr><td>Before filtering</td><td>%llu reads, %llu bases (Q20 %.2f%%, Q30 %.2f%%, GC %.2f%%)</td></tr>"
            "<tr><td>After filtering</td><td>%llu reads, %llu bases (Q20 %.2f%%, Q30 %.2f%%, GC %.2f%%)</td></tr>"
            "<tr><td>Passed / LowQ / TooManyN / TooShort / Dimer</td><td>%llu / %llu / %llu / %llu / %llu</td></tr>"
            "<tr><td>Singletons discarded</td><td>%llu</td></tr>"
            "<tr><td>Duplication rate</td><td>%.4f%%</td></tr>"
            "</table></body></html>\n",
            seq_info.c_str(),
            static_cast<unsigned long long>(pre_reads), static_cast<unsigned long long>(pre_bases),
            100.0 * rate(pre_q20, pre_bases), 100.0 * rate(pre_q30, pre_bases), 100.0 * rate(pre_gc, pre_bases),
            static_cast<unsigned long long>(post_reads), static_cast<unsigned long long>(post_bases),
            100.0 * rate(post_q20, post_bases), 100.0 * rate(post_q30, post_bases), 100.0 * rate(post_gc, post_bases),
            static_cast<unsigned long long>(st.filter_counts[PASS_FILTER]),
            static_cast<unsigned long long>(st.filter_counts[FAIL_QUALITY]),
            static_cast<unsigned long long>(st.filter_counts[FAIL_N_BASE]),
            static_cast<unsigned long long>(st.filter_counts[FAIL_LENGTH]),
            static_cast<unsigned long long>(st.filter_counts[FAIL_ADAPTER_DIMER]),
            static_cast<unsigned long long>(st.singletons_discarded),
            100.0 * dup_rate);
        const bool herr = std::ferror(hf);
        if (std::fclose(hf) || herr) throw std::runtime_error("Failed writing " + opt.html.string());
    }

    // Compatible fastp JSON report with explicit native trimmer provenance.
    {
        FILE* jf = std::fopen(opt.report.c_str(), "wb");
        if (!jf) throw std::runtime_error("Cannot open trim JSON report: " + opt.report.string());
        std::fprintf(jf, "{\n");
        std::fprintf(jf, "  \"trimmer\": \"nvichip\",\n");
        std::fprintf(jf, "  \"fastp_compat_version\": \"1.3.6\",\n");
        std::fprintf(jf, "  \"summary\": {\n");
        std::fprintf(jf, "    \"fastp_version\": \"nvichip-%s\",\n", version);
        std::fprintf(jf, "    \"sequencing\": \"%s\",\n", seq_info.c_str());
        std::fprintf(jf, "    \"before_filtering\": {\n");
        std::fprintf(jf, "      \"total_reads\": %llu,\n", static_cast<unsigned long long>(pre_reads));
        std::fprintf(jf, "      \"total_bases\": %llu,\n", static_cast<unsigned long long>(pre_bases));
        std::fprintf(jf, "      \"q20_bases\": %llu,\n", static_cast<unsigned long long>(pre_q20));
        std::fprintf(jf, "      \"q30_bases\": %llu,\n", static_cast<unsigned long long>(pre_q30));
        std::fprintf(jf, "      \"q20_rate\": %.6g,\n", rate(pre_q20, pre_bases));
        std::fprintf(jf, "      \"q30_rate\": %.6g,\n", rate(pre_q30, pre_bases));
        std::fprintf(jf, "      \"read1_mean_length\": %llu,\n", static_cast<unsigned long long>(mean_len(st.pre1)));
        if (paired)
            std::fprintf(jf, "      \"read2_mean_length\": %llu,\n", static_cast<unsigned long long>(mean_len(st.pre2)));
        std::fprintf(jf, "      \"gc_content\": %.6g\n", rate(pre_gc, pre_bases));
        std::fprintf(jf, "    },\n");
        std::fprintf(jf, "    \"after_filtering\": {\n");
        std::fprintf(jf, "      \"total_reads\": %llu,\n", static_cast<unsigned long long>(post_reads));
        std::fprintf(jf, "      \"total_bases\": %llu,\n", static_cast<unsigned long long>(post_bases));
        std::fprintf(jf, "      \"q20_bases\": %llu,\n", static_cast<unsigned long long>(post_q20));
        std::fprintf(jf, "      \"q30_bases\": %llu,\n", static_cast<unsigned long long>(post_q30));
        std::fprintf(jf, "      \"q20_rate\": %.6g,\n", rate(post_q20, post_bases));
        std::fprintf(jf, "      \"q30_rate\": %.6g,\n", rate(post_q30, post_bases));
        std::fprintf(jf, "      \"read1_mean_length\": %llu,\n", static_cast<unsigned long long>(mean_len(st.post1)));
        if (paired)
            std::fprintf(jf, "      \"read2_mean_length\": %llu,\n", static_cast<unsigned long long>(mean_len(st.post2)));
        std::fprintf(jf, "      \"gc_content\": %.6g\n", rate(post_gc, post_bases));
        std::fprintf(jf, "    }\n");
        std::fprintf(jf, "  },\n");

        std::fprintf(jf, "  \"filtering_result\": {\n");
        std::fprintf(jf, "    \"passed_filter_reads\": %llu,\n", static_cast<unsigned long long>(st.filter_counts[PASS_FILTER]));
        std::fprintf(jf, "    \"low_quality_reads\": %llu,\n", static_cast<unsigned long long>(st.filter_counts[FAIL_QUALITY]));
        std::fprintf(jf, "    \"too_many_N_reads\": %llu,\n", static_cast<unsigned long long>(st.filter_counts[FAIL_N_BASE]));
        if (adapter_enabled)
            std::fprintf(jf, "    \"adapter_dimer_reads\": %llu,\n", static_cast<unsigned long long>(st.filter_counts[FAIL_ADAPTER_DIMER]));
        std::fprintf(jf, "    \"too_short_reads\": %llu,\n", static_cast<unsigned long long>(st.filter_counts[FAIL_LENGTH]));
        std::fprintf(jf, "    \"too_long_reads\": %llu\n", static_cast<unsigned long long>(st.filter_counts[FAIL_TOO_LONG]));
        std::fprintf(jf, "  },\n");

        std::fprintf(jf, "  \"duplication\": {\n");
        std::fprintf(jf, "    \"rate\": %.6g\n", dup_rate);
        std::fprintf(jf, "  },\n");

        if (paired) {
            std::fprintf(jf, "  \"insert_size\": {\n");
            std::fprintf(jf, "    \"peak\": %d,\n", peak_isize);
            std::fprintf(jf, "    \"unknown\": %llu,\n", static_cast<unsigned long long>(st.insert_hist[INSERT_SIZE_MAX]));
            std::fprintf(jf, "    \"histogram\": [");
            for (int d = 0; d < INSERT_SIZE_MAX; ++d) {
                std::fprintf(jf, "%s%llu", d ? "," : "", static_cast<unsigned long long>(st.insert_hist[d]));
            }
            std::fprintf(jf, "]\n");
            std::fprintf(jf, "  },\n");
        }

        if (adapter_enabled && (paired || !adapter1.empty())) {
            std::fprintf(jf, "  \"adapter_cutting\": {\n");
            std::fprintf(jf, "    \"adapter_trimmed_reads\": %llu,\n", static_cast<unsigned long long>(st.adapter_trimmed_reads));
            std::fprintf(jf, "    \"adapter_trimmed_bases\": %llu,\n", static_cast<unsigned long long>(st.adapter_trimmed_bases));
            std::fprintf(jf, "    \"read1_adapter_sequence\": \"%s\",\n", adapter1.empty() ? "unspecified" : adapter1.c_str());
            if (paired)
                std::fprintf(jf, "    \"read2_adapter_sequence\": \"%s\",\n", adapter2.empty() ? "unspecified" : adapter2.c_str());
            std::fprintf(jf, "    \"read1_adapter_counts\": {");
            write_adapter_counts_json(jf, st.adapter1);
            std::fprintf(jf, "}%s\n", paired ? "," : "");
            if (paired) {
                std::fprintf(jf, "    \"read2_adapter_counts\": {");
                write_adapter_counts_json(jf, st.adapter2);
                std::fprintf(jf, "}\n");
            }
            std::fprintf(jf, "  },\n");
        }

        std::fprintf(jf, "  \"singletons_discarded\": %llu,\n", static_cast<unsigned long long>(st.singletons_discarded));
        std::fprintf(jf, "  \"command\": \"%s\"\n", json_escape(cmd).c_str());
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
    FastpOptions opt;
    AlignConfig config;
    std::string first_path, second_path;
    bool paired = false;
    bool adapter_enabled = true;
    bool poly_g_enabled = false;
    int min_length = 35;
    int front1 = 0, front2 = 0;
    std::string adapter1, adapter2;
    PreparedAdapter pa1, pa2;
    uint8_t base_lut[256]{};
    uint8_t pen_lut[256]{};

    std::atomic_bool cancelled{false};
    bool initialized = false;
    bool done = false;
    uint64_t raw_fragments = 0;

    std::unique_ptr<RawFastqSource> src1, src2;
    std::unique_ptr<DupBloom> dup_bloom;
    TrimStatsAcc total_stats;

    // Buffered initial chunks (used when streaming gzip needs up to 256K reads for auto adapter detection)
    struct SavedChunk {
        FastVec<char> buf;
        FastVec<RawRec> recs;
        size_t pos = 0;
    };
    std::vector<SavedChunk> saved1, saved2;
    size_t saved1_idx = 0, saved2_idx = 0;

    // Active chunk buffers for steady-state streaming
    FastVec<RawRec> cur1, cur2;
    size_t cur1_pos = 0, cur2_pos = 0;

    // Reusable per-thread scratch across batches
    std::vector<ReadBatch> t_a, t_b;
    std::vector<TrimStatsAcc> t_stats;
    FastVec<DupHashPair> batch_hashes;

    Impl(const FastpOptions& options, const AlignConfig& cfg, std::string first, std::string second)
        : opt(options), config(cfg), first_path(std::move(first)), second_path(std::move(second)),
          paired(!second_path.empty()), min_length(options.min_length.value()) {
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

        if (opt.front1) {
            front1 = *opt.front1;
            front2 = opt.front2.value();
        }
        if (opt.adapter == "none") {
            adapter_enabled = false;
        } else if (opt.adapter != "auto") {
            adapter1 = opt.adapter;
            pa1.init(adapter1);
            if (paired) {
                adapter2 = opt.adapter2.empty() ? opt.adapter : opt.adapter2;
                pa2.init(adapter2);
            }
        }
        if (opt.poly_g == "on") poly_g_enabled = true;
        else if (opt.poly_g == "off") poly_g_enabled = false;
    }

    // Lazily open inputs (decompressing R1 and R2 in parallel for single-member gzip),
    // detect two-color poly-G header and auto adapters on the producer thread so everything
    // overlaps Bowtie2 index loading!
    void init_if_needed() {
        if (initialized) return;
        initialized = true;

        const int nthreads = std::max(1, config.threads);
        if (paired) {
            std::exception_ptr err1;
            std::jthread th1([&] {
                try { src1 = std::make_unique<RawFastqSource>(first_path, nthreads); }
                catch (...) { err1 = std::current_exception(); }
            });
            src2 = std::make_unique<RawFastqSource>(second_path, nthreads);
            th1.join();
            if (err1) std::rethrow_exception(err1);
        } else {
            src1 = std::make_unique<RawFastqSource>(first_path, nthreads);
        }

        if (cancelled) return;

        const bool need_auto_adapter = adapter_enabled && opt.adapter == "auto";
        const bool need_poly_g_probe = (opt.poly_g == "auto");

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
                while (recs < EVAL_READ_LIMIT && bases < EVAL_BASE_LIMIT) {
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
            buffer_for_eval(*src1, saved1, cur1, cur1_pos, seqs1);
            if (paired) buffer_for_eval(*src2, saved2, cur2, cur2_pos, seqs2);

            if (need_poly_g_probe) {
                const RawRec* r0 = nullptr;
                if (!saved1.empty() && !saved1.front().recs.empty()) r0 = &saved1.front().recs.front();
                else if (!cur1.empty()) r0 = &cur1.front();
                if (r0) poly_g_enabled = is_two_color_header(std::string_view(r0->hdr, r0->hdr_len));
            }

            if (!cancelled) {
                if (paired && nthreads >= 2) {
                    const int half = std::max(1, nthreads / 2);
                    std::jthread th([&] {
                        adapter1 = detect_adapter_fastp(seqs1, half);
                        pa1.init(adapter1);
                    });
                    adapter2 = detect_adapter_fastp(seqs2, nthreads - half);
                    pa2.init(adapter2);
                } else {
                    adapter1 = detect_adapter_fastp(seqs1, nthreads);
                    pa1.init(adapter1);
                    if (paired && !cancelled) {
                        adapter2 = detect_adapter_fastp(seqs2, nthreads);
                        pa2.init(adapter2);
                    }
                }
            }
        } else if (need_poly_g_probe) {
            auto [p, n] = peek_mate(false, 65536);
            if (n > 0) poly_g_enabled = is_two_color_header(std::string_view(p[0].hdr, p[0].hdr_len));
        }

        dup_bloom = create_dup_bloom();
    }

    // Fetch next contiguous slice of raw records for mate 1 (or mate 2).
    // Returns pointer and available count, advancing only via consume_mate().
    std::pair<const RawRec*, size_t> peek_mate(bool is_r2, size_t want) {
        auto& saved = is_r2 ? saved2 : saved1;
        auto& sidx = is_r2 ? saved2_idx : saved1_idx;
        auto& cur = is_r2 ? cur2 : cur1;
        auto& cpos = is_r2 ? cur2_pos : cur1_pos;
        auto& src = is_r2 ? *src2 : *src1;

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

    void consume_mate(bool is_r2, size_t n, const RawRec* last_consumed) {
        auto& saved = is_r2 ? saved2 : saved1;
        auto& sidx = is_r2 ? saved2_idx : saved1_idx;
        auto& cpos = is_r2 ? cur2_pos : cur1_pos;
        auto& src = is_r2 ? *src2 : *src1;
        if (sidx < saved.size()) saved[sidx].pos += n;
        else cpos += n;
        if (last_consumed) src.advise_done_through(last_consumed->qual + last_consumed->qual_len);
    }

    uint32_t read_batch(ReadBatch& out_a, ReadBatch& out_b, uint32_t limit) {
        out_a.clear();
        if (paired) out_b.clear();
        if (done || cancelled) return 0;
        init_if_needed();
        if (cancelled) return 0;

        const int nthreads = std::max(1, config.threads);
        if (static_cast<int>(t_a.size()) != nthreads) {
            t_a.resize(nthreads);
            if (paired) t_b.resize(nthreads);
            t_stats.resize(nthreads);
            const size_t est = std::max<size_t>(4096, limit / static_cast<size_t>(nthreads) + 1024);
            for (int t = 0; t < nthreads; ++t) {
                t_a[t].reserve(static_cast<uint32_t>(est), 152, config.emit_sam);
                if (paired) t_b[t].reserve(static_cast<uint32_t>(est), 152, config.emit_sam);
            }
        }

        while (out_a.count < limit && !cancelled) {
            const uint32_t room = limit - out_a.count;
            const RawRec* p1 = nullptr;
            const RawRec* p2 = nullptr;
            size_t n1 = 0, n2 = 0;

            if (paired) {
                std::tie(p1, n1) = peek_mate(false, room);
                std::tie(p2, n2) = peek_mate(true, room);
                if (n1 == 0 && n2 == 0) {
                    done = true;
                    break;
                }
                if (n1 == 0 || n2 == 0) {
                    throw std::runtime_error("Paired-end FASTQ read count mismatch at pair " +
                                             std::to_string(raw_fragments + 1));
                }
            } else {
                std::tie(p1, n1) = peek_mate(false, room);
                if (n1 == 0) {
                    done = true;
                    break;
                }
            }

            const size_t n_chunk = std::min<size_t>(room, paired ? std::min(n1, n2) : n1);
            const uint64_t base_frag = raw_fragments;
            batch_hashes.resize(n_chunk);

            const int active_threads = (n_chunk >= 1024) ? nthreads : 1;
            std::atomic<int> first_err_idx{-1};
            std::vector<std::string> thread_errs(active_threads);

            #pragma omp parallel num_threads(active_threads)
            {
                const int tid = omp_get_thread_num();
                auto& la = t_a[tid];
                la.clear();
                if (paired) t_b[tid].clear();
                auto& st = t_stats[tid];

                const size_t beg = (n_chunk * static_cast<size_t>(tid)) / static_cast<size_t>(active_threads);
                const size_t end = (n_chunk * static_cast<size_t>(tid + 1)) / static_cast<size_t>(active_threads);

                std::string err;
                for (size_t i = beg; i < end; ++i) {
                    if (first_err_idx.load(std::memory_order_relaxed) >= 0) break;
                    const uint64_t frag_idx = base_frag + i;

                    if (!paired) {
                        const RawRec& r = p1[i];
                        RawBaseStats raw1{};
                        const auto name = parse_and_validate_name(std::string_view(r.hdr, r.hdr_len), 0, err);
                        if (!err.empty() || !validate_and_stat_raw(r, base_lut, st.pre1, raw1, err)) {
                            int expected = -1;
                            if (first_err_idx.compare_exchange_strong(expected, tid)) {
                                thread_errs[tid] = first_path + " (FASTQ record " +
                                                   std::to_string(frag_idx + 1) + "): " + err;
                            }
                            break;
                        }
                        uint32_t h0 = 0, h1 = 0;
                        dup_hash_accumulate(r.seq, r.seq_len, 0, h0, h1);
                        batch_hashes[i] = DupHashPair{h0, h1};

                        int rlen = static_cast<int>(r.seq_len) - front1;
                        const char* s = (rlen >= 0) ? (r.seq + front1) : nullptr;
                        const char* q = (rlen >= 0) ? (r.qual + front1) : nullptr;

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
                            encode_and_stat_passing(la, name, s, q, rlen, base_lut, pen_lut,
                                                    config.emit_sam, st.post1, untrimmed ? &raw1 : nullptr);
                        }
                    } else {
                        const RawRec& r1 = p1[i];
                        const RawRec& r2 = p2[i];
                        RawBaseStats raw1{}, raw2{};
                        const auto n1_sv = parse_and_validate_name(std::string_view(r1.hdr, r1.hdr_len), 1, err);
                        if (!err.empty() || !validate_and_stat_raw(r1, base_lut, st.pre1, raw1, err)) {
                            int expected = -1;
                            if (first_err_idx.compare_exchange_strong(expected, tid)) {
                                thread_errs[tid] = first_path + " (FASTQ record " +
                                                   std::to_string(frag_idx + 1) + "): " + err;
                            }
                            break;
                        }
                        const auto n2_sv = parse_and_validate_name(std::string_view(r2.hdr, r2.hdr_len), 2, err);
                        if (!err.empty() || !validate_and_stat_raw(r2, base_lut, st.pre2, raw2, err)) {
                            int expected = -1;
                            if (first_err_idx.compare_exchange_strong(expected, tid)) {
                                thread_errs[tid] = second_path + " (FASTQ record " +
                                                   std::to_string(frag_idx + 1) + "): " + err;
                            }
                            break;
                        }
                        if (n1_sv != n2_sv) {
                            int expected = -1;
                            if (first_err_idx.compare_exchange_strong(expected, tid)) {
                                thread_errs[tid] = "Paired-end FASTQ read names or per-file counts differ at pair " +
                                                   std::to_string(frag_idx + 1);
                            }
                            break;
                        }

                        uint32_t h0 = 0, h1 = 0;
                        dup_hash_accumulate(r1.seq, r1.seq_len, 0, h0, h1);
                        dup_hash_accumulate(r2.seq, r2.seq_len, r1.seq_len, h0, h1);
                        batch_hashes[i] = DupHashPair{h0, h1};

                        int len1 = static_cast<int>(r1.seq_len) - front1;
                        int len2 = static_cast<int>(r2.seq_len) - front2;
                        const char* s1 = (len1 >= 0) ? (r1.seq + front1) : nullptr;
                        const char* q1 = (len1 >= 0) ? (r1.qual + front1) : nullptr;
                        const char* s2 = (len2 >= 0) ? (r2.seq + front2) : nullptr;
                        const char* q2 = (len2 >= 0) ? (r2.qual + front2) : nullptr;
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
                            encode_and_stat_passing(la, n1_sv, s1, q1, len1, base_lut, pen_lut,
                                                    config.emit_sam, st.post1, ut1 ? &raw1 : nullptr);
                            encode_and_stat_passing(t_b[tid], n2_sv, s2, q2, len2, base_lut, pen_lut,
                                                    config.emit_sam, st.post2, ut2 ? &raw2 : nullptr);
                        } else if ((s1 && res1 == PASS_FILTER) || (s2 && res2 == PASS_FILTER)) {
                            ++st.singletons_discarded;
                        }
                    }
                }
            }

            if (const int bad_tid = first_err_idx.load(std::memory_order_relaxed); bad_tid >= 0) {
                throw std::runtime_error(thread_errs[bad_tid]);
            }

            dup_bloom->add_batch(batch_hashes.data(), n_chunk);

            merge_batch_parts(out_a, t_a, active_threads, config.emit_sam);
            if (paired) merge_batch_parts(out_b, t_b, active_threads, config.emit_sam);

            consume_mate(false, n_chunk, &p1[n_chunk - 1]);
            if (paired) consume_mate(true, n_chunk, &p2[n_chunk - 1]);
            raw_fragments += n_chunk;
        }
        return out_a.count;
    }

    void finish() {
        init_if_needed();
        total_stats = TrimStatsAcc{};
        for (const auto& ts : t_stats) total_stats.merge(ts);
        const double dup_rate = dup_bloom ? dup_bloom->rate() : 0.0;
        // Release 1 GiB Bloom VRAM/RAM immediately before peak calling / SPP.
        dup_bloom.reset();
        src1.reset();
        src2.reset();
        write_trim_reports(opt, paired, first_path, second_path, adapter_enabled,
                           adapter1, adapter2, poly_g_enabled, total_stats, dup_rate);
    }
};

NativeTrimStream::NativeTrimStream(const FastpOptions& options, const AlignConfig& config,
                                   const std::string& first, const std::string& second)
    : impl_(std::make_unique<Impl>(options, config, first, second)) {}

NativeTrimStream::~NativeTrimStream() { cancel(); }

uint32_t NativeTrimStream::read(ReadBatch& a, ReadBatch& b, uint32_t limit) {
    return impl_->read_batch(a, b, limit);
}

void NativeTrimStream::finish() { impl_->finish(); }

void NativeTrimStream::cancel() noexcept { impl_->cancelled = true; }

} // namespace nvichip
