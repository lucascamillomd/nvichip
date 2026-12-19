#include "nvichip/fastq_reader.hpp"
#include "fastp.hpp"
#include "native_trim.hpp"

#include <zlib.h>
#include <unistd.h>
#include "gzip_blocks.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <chrono>
#include <semaphore>
#include <filesystem>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace nvichip {
namespace {

constexpr size_t MAX_READ_LEN = 512;
constexpr size_t IO_BUF_SIZE = 4 * 1024 * 1024;
constexpr uint8_t INVALID_BASE = 255;

// gzread silently skips trailing bytes after a completed gzip stream. Decode
// members explicitly so that a corrupt subsequent member cannot hide lost reads.
struct GzipInput {
    z_stream stream{};
    std::vector<Bytef> compressed;
    bool member_done = false;

    GzipInput() : compressed(1 << 20) {
        if (inflateInit2(&stream, 16 + MAX_WBITS) != Z_OK)
            throw std::runtime_error("Cannot initialize gzip decoder");
    }
    GzipInput(const GzipInput&) = delete;
    GzipInput& operator=(const GzipInput&) = delete;
    ~GzipInput() { inflateEnd(&stream); }
};

struct Record {
    std::string_view header, seq, separator, qual;
};

// Only advance past complete records. All four views survive until the next refill.
inline bool take_line(const char*& pos, const char* end, std::string_view& line) {
    const char* nl = static_cast<const char*>(std::memchr(pos, '\n', end - pos));
    if (!nl) return false;
    line = {pos, static_cast<size_t>(nl - pos)};
    if (line.ends_with('\r')) line.remove_suffix(1);
    pos = nl + 1;
    return true;
}

inline std::string_view read_name(std::string_view header) {
    header.remove_prefix(1);
    size_t n = 0;
    while (n < header.size() && static_cast<unsigned char>(header[n]) > ' ') ++n;
    return header.substr(0, n);
}

#ifdef __AVX2__
// Shuffle the same lookup tables as the scalar path, 32 bases at a time.
bool encode_avx2(const Record& r, uint8_t* bases, uint8_t* penalties,
                 const uint8_t* base_lut, const uint8_t* pen_lut, uint16_t& quality_sum) {
    auto table = [](const uint8_t* src) {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
    };
    const auto base_lo = table(base_lut + 96), base_hi = table(base_lut + 112);
    const auto q0 = table(pen_lut + 32), q1 = table(pen_lut + 48), q2 = table(pen_lut + 64);
    auto bad = _mm256_setzero_si256();
    auto sum = _mm256_setzero_si256();
    const size_t last = r.seq.size() - 32;
    for (size_t i = 0; ; i = std::min(i + 32, last)) {
        // Fold case, treating legacy dot calls like N. The two tables contain
        // all IUPAC letters at indices 96..127, with 255 in every unused slot.
        auto s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r.seq.data() + i));
        s = _mm256_blendv_epi8(s, _mm256_set1_epi8('n'), _mm256_cmpeq_epi8(s, _mm256_set1_epi8('.')));
        s = _mm256_or_si256(s, _mm256_set1_epi8(32));
        const auto b = _mm256_blendv_epi8(_mm256_shuffle_epi8(base_lo, s),
                                         _mm256_shuffle_epi8(base_hi, s),
                                         _mm256_cmpgt_epi8(s, _mm256_set1_epi8(111)));
        bad = _mm256_or_si256(bad, _mm256_or_si256(b, _mm256_cmpgt_epi8(_mm256_set1_epi8(96), s)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bases + i), b);

        auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r.qual.data() + i));
        bad = _mm256_or_si256(bad, _mm256_cmpgt_epi8(_mm256_set1_epi8(33), q));
        bad = _mm256_or_si256(bad, _mm256_cmpgt_epi8(q, _mm256_set1_epi8(126)));
        // Count bases once, including non-multiple-of-32 tails.
        auto phred = _mm256_and_si256(_mm256_cmpgt_epi8(q, _mm256_set1_epi8(47)),
                                     _mm256_sub_epi8(q, _mm256_set1_epi8(33)));
        if (i == last && (i & 31)) {
            const auto lanes = _mm256_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
                                                16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
            phred = _mm256_and_si256(phred, _mm256_cmpgt_epi8(lanes, _mm256_set1_epi8(31 - (i & 31))));
        }
        sum = _mm256_add_epi64(sum, _mm256_sad_epu8(phred, _mm256_setzero_si256()));
        q = _mm256_min_epu8(q, _mm256_set1_epi8(73));
        auto p = _mm256_blendv_epi8(_mm256_shuffle_epi8(q0, q), _mm256_shuffle_epi8(q1, q),
                                   _mm256_cmpgt_epi8(q, _mm256_set1_epi8(47)));
        p = _mm256_blendv_epi8(p, _mm256_shuffle_epi8(q2, q), _mm256_cmpgt_epi8(q, _mm256_set1_epi8(63)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(penalties + i), p);
        // The final vector overlaps its predecessor for non-multiple lengths.
        if (i == last) break;
    }
    auto halves = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    quality_sum = _mm_cvtsi128_si32(_mm_add_epi64(halves, _mm_srli_si128(halves, 8)));
    return _mm256_movemask_epi8(bad) == 0;
}
#endif

} // namespace

struct FastqReader::Impl {
    std::vector<std::string> paths;
    size_t file_idx = 0;
    size_t record_no = 0;
    uint64_t replay_position = 0;
    bool keep_raw;
    ReadOptions options;
    std::vector<ReadBatch> decoded;
    uint8_t base_lut[256];
    uint8_t pen_lut[256];
    std::unique_ptr<FILE, decltype(&std::fclose)> file{nullptr, std::fclose};
    std::unique_ptr<GzipInput> gzip;
    std::unique_ptr<GzipBlocks> blocks;
    int threads;
    std::vector<char> buf;
    size_t buf_pos = 0;
    size_t buf_end = 0;

    // Compare the two streams byte for byte without allocating a string per read.
    int mate = 0;
    std::string pair_names;

    Impl(const std::vector<std::string>& p, int32_t mp_max, int32_t mp_min, bool raw, int nthreads, ReadOptions opts)
        : paths(p), keep_raw(raw), options(opts), threads(nthreads), buf(IO_BUF_SIZE + 1) {
        std::fill_n(base_lut, 256, INVALID_BASE);
        for (unsigned char c : std::string_view("ACGTURYSWKMBDHVNacgturyswkmbdhvn.")) base_lut[c] = 4;
        base_lut['A'] = base_lut['a'] = 0;
        base_lut['C'] = base_lut['c'] = 1;
        base_lut['G'] = base_lut['g'] = 2;
        base_lut['T'] = base_lut['t'] = 3;

        if (mp_min < 0 || mp_max > 255 || mp_max < mp_min) {
            throw std::invalid_argument("Invalid mismatch penalty range");
        }
        // Bowtie2 Phred+33 penalty, saturated at Q40.
        for (int i = 0; i < 256; ++i) {
            int q = opts.ignore_quals ? 40 : std::clamp(i - (opts.phred64 ? 64 : 33), 0, 40);
            pen_lut[i] = static_cast<uint8_t>(mp_min + ((mp_max - mp_min) * q) / 40);
        }
        open_next();
    }

    [[noreturn]] void fail(const std::string& reason) const {
        throw std::runtime_error(paths[file_idx - 1] + " (FASTQ record " +
                                 std::to_string(record_no + 1) + "): " + reason);
    }

    size_t read_bytes(void* dest, size_t capacity) const {
        const size_t n = std::fread(dest, 1, capacity, file.get());
        if (std::ferror(file.get())) fail("input read error");
        return n;
    }

    void open_next() {
        file.reset();
        gzip.reset();
        blocks.reset();
        buf_pos = buf_end = record_no = 0;
        if (file_idx >= paths.size()) return;
        const auto& path = paths[file_idx++];
        if (path == "-") {
            int fd = dup(fileno(stdin));
            if (fd >= 0) {
                file.reset(fdopen(fd, "rb"));
                if (!file) ::close(fd);
            }
        } else file.reset(std::fopen(path.c_str(), "rb"));
        if (!file) throw std::runtime_error("Cannot open FASTQ file: " + path);

        // Probe the magic bytes once without reopening or seeking in a pipe.
        buf_end = read_bytes(buf.data(), 2);
        if (buf_end == 2 && !std::memcmp(buf.data(), "\x1f\x8b", 2)) {
            gzip = std::make_unique<GzipInput>();
            std::memcpy(gzip->compressed.data(), buf.data(), 2);
            gzip->stream.next_in = gzip->compressed.data();
            gzip->stream.avail_in = 2;
            buf_end = 0;
            struct stat st{};
            if (threads > 1 && path != "-" && !fstat(fileno(file.get()), &st) && S_ISREG(st.st_mode) &&
                st.st_size >= 65536) {
                blocks = std::make_unique<GzipBlocks>(path, threads);
            }
        }
    }

    size_t read_chunk(char* dest, size_t capacity) {
        if (!gzip) return read_bytes(dest, capacity);
        auto& z = gzip->stream;
        if (blocks) {
            if (auto got = blocks->read(dest, capacity)) return *got;
            if (fseeko(file.get(), blocks->offset(), SEEK_SET) != 0) fail("cannot resume gzip stream");
            z.avail_in = 0;
            blocks.reset();
        }
        z.next_out = reinterpret_cast<Bytef*>(dest);
        z.avail_out = static_cast<uInt>(capacity);
        while (z.avail_out) {
            if (!z.avail_in) {
                z.next_in = gzip->compressed.data();
                z.avail_in = static_cast<uInt>(read_bytes(z.next_in, gzip->compressed.size()));
                if (!z.avail_in) {
                    if (!gzip->member_done) fail("truncated gzip member");
                    break;
                }
            }
            if (gzip->member_done && inflateReset(&z) != Z_OK) fail("cannot reset gzip decoder");
            const int status = inflate(&z, Z_NO_FLUSH);
            if (status != Z_OK && status != Z_STREAM_END)
                fail(z.msg ? z.msg : "invalid gzip member");
            gzip->member_done = status == Z_STREAM_END;
        }
        return capacity - z.avail_out;
    }

    void refill() {
        const size_t tail = buf_end - buf_pos;
        if (tail == IO_BUF_SIZE) fail("record exceeds the FASTQ input buffer");
        if (tail) std::memmove(buf.data(), buf.data() + buf_pos, tail);
        buf_pos = 0;
        buf_end = tail;

        const size_t got = read_chunk(buf.data() + tail, IO_BUF_SIZE - tail);
        if (got > 0) {
            buf_end += got;
        } else if (tail) {
            if (buf[tail - 1] == '\n') fail("truncated record");
            // Accept a missing final newline, but never join lines across files.
            buf[buf_end++] = '\n';
        } else {
            if (mate) pair_names.push_back('\n'); // Empty name marks a file boundary.
            open_next();
        }
    }

    bool next_record(Record& r) {
        while (file) {
            const char* pos = buf.data() + buf_pos;
            const char* end = buf.data() + buf_end;
            if (take_line(pos, end, r.header) && take_line(pos, end, r.seq) &&
                take_line(pos, end, r.separator) && take_line(pos, end, r.qual)) {
                buf_pos = static_cast<size_t>(pos - buf.data());
                return true;
            }
            refill();
        }
        return false;
    }

    void append(ReadBatch& batch, Record r) {
        if (r.header.size() < 2 || r.header[0] != '@' || static_cast<unsigned char>(r.header[1]) <= ' ')
            fail("expected @ followed by a read name");
        if (!r.separator.starts_with('+')) fail("expected + separator");
        if (r.seq.size() != r.qual.size()) fail("sequence/quality length mismatch");
        if (options.trim5 || options.trim3) {
            const size_t trim = size_t(options.trim5) + options.trim3;
            if (trim >= r.seq.size()) fail("trimming would remove the entire read");
            r.seq = r.seq.substr(options.trim5, r.seq.size() - trim);
            r.qual = r.qual.substr(options.trim5, r.qual.size() - trim);
        }
        const size_t len = r.seq.size();
        if (!len) fail("empty sequence");
        if (len > MAX_READ_LEN) fail("read exceeds " + std::to_string(MAX_READ_LEN) + " bases");

        const size_t off = batch.seq.size();
        if (off + len > std::numeric_limits<uint32_t>::max())
            fail("FASTQ batch exceeds 32-bit offsets, reduce --batch-size");
        batch.offsets.push_back(static_cast<uint32_t>(off));
        batch.lengths.push_back(static_cast<uint16_t>(len));
        batch.seq.resize(off + len);
        batch.pen.resize(off + len);

        uint16_t quality_sum = 0;
        uint8_t* bases = batch.seq.data() + off;
        uint8_t* penalties = batch.pen.data() + off;
#ifdef __AVX2__
        if (len >= 32 && !options.phred64) {
            if (!encode_avx2(r, bases, penalties, base_lut, pen_lut, quality_sum))
                fail("invalid nucleotide or Phred+33 quality");
        } else
#endif
        {
            const int offset = options.phred64 ? 64 : 33;
            for (size_t i = 0; i < len; ++i) {
                const auto b = base_lut[static_cast<unsigned char>(r.seq[i])];
                const auto q = static_cast<unsigned char>(r.qual[i]);
                if (b == INVALID_BASE || q < offset || q > 126)
                    fail("invalid nucleotide or quality encoding");
                bases[i] = b;
                penalties[i] = pen_lut[q];
                if (q >= offset + 15) quality_sum += q - offset;
            }
        }

        batch.quality_sums.push_back(quality_sum);
        if (keep_raw || mate) {
            auto name = read_name(r.header);
            if (mate) {
                if (options.check_mate_tags) {
                    const auto tag = r.header.substr(1 + name.size());
                    if (tag.size() >= 5 && tag[0] == ' ' && (tag[1] == '1' || tag[1] == '2') &&
                        tag[2] == ':' && (tag[3] == 'Y' || tag[3] == 'N') && tag[4] == ':' &&
                        tag[1] != '0' + mate) fail("wrong Illumina mate field");
                }
                if (name.ends_with("/1") || name.ends_with("/2")) {
                    if (name.back() != '0' + mate) fail("wrong mate suffix on paired-end read");
                    name.remove_suffix(2);
                }
                if (name.empty()) fail("empty paired-end read name");
                pair_names.append(name);
                pair_names.push_back('\n');
            }
            if (keep_raw) {
                batch.names.emplace_back(name);
                batch.raw_seqs.emplace_back(r.seq);
                batch.raw_quals.emplace_back(r.qual);
                if (options.phred64) for (char& c : batch.raw_quals.back()) c -= 31;
            }
        }
        ++batch.count;
    }

    // fastp usually finishes every gzip member on a record boundary. Parse
    // disjoint member groups against immutable input, then concatenate in file
    // order. Any split record or error falls back to the same serial parser
    // with the original file offset, record number and batch limit.
    bool parallel_records(ReadBatch& batch, uint32_t limit) {
        if (!blocks || mate || keep_raw || buf_pos || !buf_end || blocks->members() < 2 ||
            blocks->boundary(blocks->members()) != buf_end || limit - batch.count < 4096)
            return false;
        const int n = std::min<size_t>(threads, blocks->members());
        decoded.resize(n);
        int failed = 0;
        #pragma omp parallel for num_threads(n) schedule(static) reduction(|:failed)
        for (int i = 0; i < n; ++i) {
            auto& part = decoded[i];
            part.clear();
            auto edge = [&](int j) { return buf.data() + blocks->boundary(j * blocks->members() / n); };
            const char* pos = edge(i);
            const char* end = edge(i + 1);
            try {
                Record r;
                while (pos != end) {
                    if (!take_line(pos, end, r.header) || !take_line(pos, end, r.seq) ||
                        !take_line(pos, end, r.separator) || !take_line(pos, end, r.qual)) {
                        failed = 1;
                        break;
                    }
                    append(part, r);
                }
            } catch (...) { failed = 1; }
        }
        if (failed) return false;

        size_t count = batch.count, bytes = batch.seq.size();
        for (auto& part : decoded) {
            count += part.count;
            bytes += part.seq.size();
        }
        if (count > limit || bytes > UINT32_MAX) return false;
        for (auto& part : decoded) {
            const auto off = uint32_t(batch.seq.size());
            for (auto& offset : part.offsets) offset += off;
            auto copy = [](auto& out, const auto& in) { out.insert(out.end(), in.begin(), in.end()); };
            copy(batch.offsets, part.offsets);
            copy(batch.lengths, part.lengths);
            copy(batch.quality_sums, part.quality_sums);
            copy(batch.seq, part.seq);
            copy(batch.pen, part.pen);
        }
        record_no += count - batch.count;
        batch.count = count;
        buf_pos = buf_end;
        return true;
    }
};

FastqReader::FastqReader(const std::vector<std::string>& paths, int32_t mp_max, int32_t mp_min, bool keep_raw, int threads, ReadOptions options)
    : impl_(std::make_unique<Impl>(paths, mp_max, mp_min, keep_raw, threads, options)) {}

FastqReader::~FastqReader() = default;

bool FastqReader::eof() const { return !impl_->file; }

std::vector<std::string> FastqReader::copy_selected(std::span<const uint32_t> ordinals, FILE* output) {
    std::vector<std::string> names;
    names.reserve(ordinals.size());
    for (uint32_t id : ordinals) {
        const uint64_t target = impl_->options.skip + id;
        if (target < impl_->options.skip || target < impl_->replay_position || id >= impl_->options.upto)
            throw std::runtime_error("Invalid FASTQ replay order or range");
        Record r;
        while (impl_->replay_position <= target) {
            if (!impl_->next_record(r)) throw std::runtime_error("FASTQ ended during paired peak refinement");
            ++impl_->record_no;
            ++impl_->replay_position;
        }
        if (!r.header.starts_with('@') || !r.separator.starts_with('+') || r.seq.size() != r.qual.size())
            throw std::runtime_error("FASTQ changed during paired peak refinement");
        // Bowtie2 uses the full name, including the comment, to break ties.
        // Pass the original untrimmed reads and apply trim options just once.
        for (auto line : {r.header, r.seq, r.separator, r.qual}) {
            if (std::fwrite(line.data(), 1, line.size(), output) != line.size() || std::fputc('\n', output) == EOF)
                throw std::runtime_error("Cannot buffer selected FASTQ records");
        }
        auto name = read_name(r.header);
        if (name.ends_with("/1") || name.ends_with("/2")) name.remove_suffix(2);
        names.emplace_back(name);
    }
    if (std::fflush(output)) throw std::runtime_error("Cannot flush selected FASTQ records");
    return names;
}

uint32_t FastqReader::next_batch(ReadBatch& batch, uint32_t max_reads) {
    batch.clear();
    impl_->pair_names.clear();
    Record r;
    while (batch.count < max_reads && impl_->file) {
        if (impl_->buf_pos == impl_->buf_end) {
            impl_->refill();
            if (impl_->parallel_records(batch, max_reads)) continue;
        }
        if (!impl_->next_record(r)) break;
        impl_->append(batch, r);
        ++impl_->record_no;
    }
    return batch.count;
}

uint32_t FastqReader::next_interleaved(ReadBatch& a, ReadBatch& b, uint32_t max_pairs) {
    a.clear();
    b.clear();
    auto& in = *impl_;
    Record r;
    while (a.count < max_pairs && in.next_record(r)) {
        // append copies the normalized name before a refill can invalidate r.
        in.pair_names.clear();
        in.mate = 1;
        in.append(a, r);
        ++in.record_no;
        const auto mid = in.pair_names.size();
        const auto file = in.file_idx;
        if (!in.next_record(r) || file != in.file_idx)
            throw std::runtime_error("Interleaved FASTQ is missing mate 2");
        in.mate = 2;
        in.append(b, r);
        if (in.pair_names.compare(0, mid, in.pair_names, mid) != 0)
            in.fail("interleaved mate names differ");
        ++in.record_no;
    }
    return a.count;
}

PairedFastqReader::PairedFastqReader(const std::vector<std::string>& r1_paths,
                                     const std::vector<std::string>& r2_paths,
                                     int32_t mp_max, int32_t mp_min, bool keep_raw, int threads, ReadOptions options) {
    if (r1_paths.size() != r2_paths.size())
        throw std::runtime_error("Paired-end input must have equal numbers of R1 and R2 files");
    parallel_ = threads > 1;
    r1_ = std::make_unique<FastqReader>(r1_paths, mp_max, mp_min, keep_raw, std::max(1, threads / 2), options);
    r2_ = std::make_unique<FastqReader>(r2_paths, mp_max, mp_min, keep_raw, threads - threads / 2, options);
    r1_->impl_->mate = 1;
    r2_->impl_->mate = 2;
}

PairedFastqReader::~PairedFastqReader() = default;

uint32_t PairedFastqReader::next_batch(ReadBatch& b1, ReadBatch& b2, uint32_t max_pairs) {
    // The caller already runs on the pipeline's I/O thread. Only R1 needs a worker.
    std::exception_ptr error;
    std::jthread worker;
    if (parallel_) worker = std::jthread([&] {
        try { r1_->next_batch(b1, max_pairs); }
        catch (...) { error = std::current_exception(); }
    });
    else r1_->next_batch(b1, max_pairs);
    r2_->next_batch(b2, max_pairs);
    if (worker.joinable()) worker.join();
    if (error) std::rethrow_exception(error);
    if (b1.count != b2.count) {
        throw std::runtime_error("Paired-end FASTQ read count mismatch at pair " +
                                 std::to_string(pairs_read_ + std::min(b1.count, b2.count) + 1));
    }
    const auto& left = r1_->impl_->pair_names;
    const auto& right = r2_->impl_->pair_names;
    if (left != right) {
        // Locate the bad pair only on error. Skip the empty file-boundary markers.
        uint64_t pair = pairs_read_ + 1;
        for (size_t i = 0; i < std::min(left.size(), right.size()) && left[i] == right[i]; ++i) {
            if (left[i] == '\n' && i && left[i - 1] != '\n') ++pair;
        }
        throw std::runtime_error("Paired-end FASTQ read names or per-file counts differ at pair " +
                                 std::to_string(pair));
    }
    pairs_read_ += b1.count;
    return b1.count;
}

struct FastqPipeline::Impl {
    using Clock = std::chrono::steady_clock;
    struct Slot {
        Batch data;
        double seconds = 0;
        std::exception_ptr error;
    };
    std::vector<Slot> slots;
    uint32_t batch_size, capacity;
    uint64_t skip, remaining;
    std::unique_ptr<FastqReader> single;
    std::unique_ptr<PairedFastqReader> pair;
    std::unique_ptr<FastpStream> fastp;
    std::unique_ptr<NativeTrimStream> native_trim;
    bool paired;
    std::counting_semaphore<9> free_slots{0}; // one extra permit for shutdown
    std::counting_semaphore<8> ready{0};
    int current = -1;
    uint64_t batches_emitted = 0;
    bool finished = false;
    std::jthread worker;

    Impl(const AlignConfig& config, const std::vector<std::string>& first,
         const std::vector<std::string>& second, const FastpOptions* trim) : paired(!second.empty()) {
        skip = config.input.skip;
        remaining = config.input.upto;
        const int requested = config.batch_size > 0 ? config.batch_size : 524288;
        batch_size = paired ? std::min(requested, 262144) : requested;
        // Only emitted reads need GPU workspace. Keep the full decoder batch
        // size for large --skip values even when --upto is small.
        capacity = std::clamp<uint64_t>(remaining, 1, batch_size);
        if (trim) {
            if (trim->builtin) {
                if (first.empty() || (!second.empty() && first.size() != second.size()))
                    throw std::runtime_error("--trim requires matching non-empty FASTQ file lists");
                native_trim = std::make_unique<NativeTrimStream>(*trim, config, first, second);
            } else {
                if (first.size() != 1 || second.size() > 1)
                    throw std::runtime_error("--fastp requires one FASTQ file per mate");
                fastp = std::make_unique<FastpStream>(*trim, config, first.front(), paired ? second.front() : "");
            }
        } else if (!paired)
            single = std::make_unique<FastqReader>(first, config.mismatch_max, config.mismatch_min,
                                                    config.emit_sam, config.threads, config.input);
        else
            pair = std::make_unique<PairedFastqReader>(first, second, config.mismatch_max,
                                                       config.mismatch_min, config.emit_sam, config.threads, config.input);
        // Keep decoding during index startup. For single-end pretrimmed FASTQ
        // without raw strings, allow a queue of at most four million reads.
        // Native trimming, pairs and SAM export use a two-buffer pipeline to
        // keep memory tight and avoid cold page faults across unused slots.
        size_t depth = (paired || config.emit_sam || native_trim || remaining <= capacity)
                           ? 2 : std::clamp<size_t>((4 << 20) / capacity, 2, 8);
        slots.resize(depth);
        free_slots.release(depth);
        const size_t reserve_len = native_trim ? 152 : 100;
        for (auto& slot : slots) {
            slot.data.first.reserve(capacity, reserve_len, config.emit_sam);
            if (paired) slot.data.second.reserve(capacity, reserve_len, config.emit_sam);
        }
        const auto regular = [](const std::string& f) { return f != "-" && std::filesystem::is_regular_file(f); };
        if (std::all_of(first.begin(), first.end(), regular) && std::all_of(second.begin(), second.end(), regular)) {
            worker = std::jthread([this](std::stop_token stop) {
                for (size_t i = 0; ; i = (i + 1) % slots.size()) {
                    free_slots.acquire();
                    if (stop.stop_requested()) break;
                    auto& slot = slots[i];
                    try { read(slot); }
                    catch (...) { slot.error = std::current_exception(); }
                    const bool done = slot.error || !slot.data.first.count;
                    ready.release();
                    if (done) break;
                }
            });
        }
    }

    ~Impl() {
        if (worker.joinable()) {
            worker.request_stop();
            if (fastp) fastp->cancel();
            if (native_trim) native_trim->cancel();
            free_slots.release();
            worker.join();
        }
    }

    void read(Slot& slot) {
        const auto start = Clock::now();
        auto read_up_to = [&](uint64_t n) {
            uint32_t limit = std::min<uint64_t>(batch_size, n);
            // Emit a smaller first batch when native trimming so the GPU begins
            // aligning sooner while batch 1 trims in parallel.
            if (native_trim && batches_emitted == 0 && skip == 0) {
                limit = std::min<uint32_t>(limit, paired ? 65536u : 131072u);
            }
            if (native_trim) return native_trim->read(slot.data.first, slot.data.second, limit);
            if (fastp) return fastp->read(slot.data.first, slot.data.second, limit);
            return pair ? pair->next_batch(slot.data.first, slot.data.second, limit)
                        : single->next_batch(slot.data.first, limit);
        };
        while (skip) {
            uint32_t n = read_up_to(skip);
            if (!n) return;
            skip -= n;
        }
        remaining -= read_up_to(remaining);
        ++batches_emitted;
        slot.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }

    const Batch* next(double& io_seconds) {
        if (finished) return nullptr;
        if (worker.joinable()) {
            if (current >= 0) free_slots.release();
            ready.acquire();
        }
        current = (current + 1) % slots.size();
        auto& slot = slots[current];
        if (!worker.joinable()) read(slot);
        if (slot.error) {
            finished = true;
            std::rethrow_exception(slot.error);
        }
        io_seconds += slot.seconds;
        finished = !slot.data.first.count;
        if (finished && fastp) fastp->finish();
        if (finished && native_trim) native_trim->finish();
        return finished ? nullptr : &slot.data;
    }
};

FastqPipeline::FastqPipeline(const AlignConfig& config, const std::vector<std::string>& first,
                             const std::vector<std::string>& second, const FastpOptions* trim)
    : impl_(std::make_unique<Impl>(config, first, second, trim)) {}
FastqPipeline::~FastqPipeline() = default;
const FastqPipeline::Batch* FastqPipeline::next(double& io_seconds) { return impl_->next(io_seconds); }
uint32_t FastqPipeline::capacity() const { return impl_->capacity; }
bool FastqPipeline::paired() const { return impl_->paired; }

} // namespace nvichip
