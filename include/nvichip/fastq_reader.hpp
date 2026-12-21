#pragma once

#include "nvichip/types.hpp"
#include <cstdio>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nvichip {

struct FastpOptions;

// Allocator that default-initializes trivially constructible POD elements on resize(),
// avoiding single-threaded zero-fill before parallel overwrite.
template<typename T, typename A = std::allocator<T>>
class DefaultInitAlloc : public A {
    using Traits = std::allocator_traits<A>;
public:
    using A::A;
    template<typename U> struct rebind { using other = DefaultInitAlloc<U, typename Traits::template rebind_alloc<U>>; };
    template<typename U>
    void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(ptr)) U;
    }
    template<typename U, typename... Args>
    void construct(U* ptr, Args&&... args) {
        Traits::construct(static_cast<A&>(*this), ptr, std::forward<Args>(args)...);
    }
};

template<typename T>
using FastVec = std::vector<T, DefaultInitAlloc<T>>;

// A single mate batch in contiguous flat buffers (host memory, ready for H2D copy)
struct ReadBatch {
    uint32_t count = 0;                // Number of reads in this batch
    FastVec<uint32_t> offsets;         // [count] start offset in seq/pen
    FastVec<uint16_t> lengths;         // [count] read length (validated before encoding)
    FastVec<uint8_t>  seq;             // Packed bases: 0=A,1=C,2=G,3=T,4=N
    FastVec<uint8_t>  pen;             // Precomputed Bowtie2 mismatch penalty per base [MN..MX]
    FastVec<uint16_t> quality_sums;    // sum of Phred qualities >= 15, for duplicate selection
    // Optional fields populated only when SAM output is enabled
    std::vector<std::string> names;
    std::vector<std::string> raw_seqs;
    std::vector<std::string> raw_quals;

    void clear() {
        count = 0;
        offsets.clear();
        lengths.clear();
        seq.clear();
        pen.clear();
        quality_sums.clear();
        names.clear();
        raw_seqs.clear();
        raw_quals.clear();
    }

    void reserve(uint32_t max_reads, size_t avg_len = 100, bool keep_raw = false) {
        offsets.reserve(max_reads);
        lengths.reserve(max_reads);
        quality_sums.reserve(max_reads);
        seq.reserve(static_cast<size_t>(max_reads) * avg_len);
        pen.reserve(static_cast<size_t>(max_reads) * avg_len);
        if (keep_raw) {
            names.reserve(max_reads);
            raw_seqs.reserve(max_reads);
            raw_quals.reserve(max_reads);
        }
    }
};

// High-throughput FASTQ / FASTQ.GZ reader supporting multi-file concatenation and parallel PE reading
class FastqReader {
public:
    FastqReader(const std::vector<std::string>& paths, int32_t mp_max = 6, int32_t mp_min = 2, bool keep_raw = false, int threads = 8, ReadOptions options = {});
    ~FastqReader();

    FastqReader(const FastqReader&) = delete;
    FastqReader& operator=(const FastqReader&) = delete;

    // Read up to max_reads into batch. Returns number of reads read (0 on EOF).
    uint32_t next_batch(ReadBatch& batch, uint32_t max_reads);
    // Consecutive R1/R2 records from a single fastp output stream.
    uint32_t next_interleaved(ReadBatch& b1, ReadBatch& b2, uint32_t max_pairs);

    // Replay a validated input in increasing ordinal order. Use a fresh
    // reader for replay. Ordinal zero is the first record after --skip.
    std::vector<std::string> copy_selected(std::span<const uint32_t> ordinals, FILE* output);

    bool eof() const;

private:
    friend class PairedFastqReader;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Parallel paired-end FASTQ reader (decompresses R1 and R2 concurrently on 2 threads)
class PairedFastqReader {
public:
    PairedFastqReader(const std::vector<std::string>& r1_paths,
                      const std::vector<std::string>& r2_paths,
                      int32_t mp_max = 6, int32_t mp_min = 2, bool keep_raw = false, int threads = 8, ReadOptions options = {});
    ~PairedFastqReader();

    // Read up to max_pairs into b1 and b2 concurrently. Returns pair count (0 on EOF).
    uint32_t next_batch(ReadBatch& b1, ReadBatch& b2, uint32_t max_pairs);

private:
    std::unique_ptr<FastqReader> r1_;
    std::unique_ptr<FastqReader> r2_;
    uint64_t pairs_read_ = 0;
    bool parallel_;
};

// One producer owns the decoder and alternates two buffers. Calling next()
// releases the previous batch. Regular files may be prefetched during index
// loading. Pipes are consumed synchronously, avoiding a blocked worker on exit.
class FastqPipeline {
public:
    struct Batch {
        ReadBatch first, second;
    };

    FastqPipeline(const AlignConfig& config, const std::vector<std::string>& first,
                  const std::vector<std::string>& second = {}, const FastpOptions* trim = nullptr);
    ~FastqPipeline();
    FastqPipeline(const FastqPipeline&) = delete;
    FastqPipeline& operator=(const FastqPipeline&) = delete;

    const Batch* next(double& io_seconds);
    uint32_t capacity() const;
    bool paired() const;
    bool prefetches() const; // reads ahead from regular files

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nvichip
