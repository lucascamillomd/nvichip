#pragma once

#include "nvichip/types.hpp"
#include "nvichip/mapped_file.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nvichip {

// Unambiguous reference fragment mapping joined BWT offset -> (tid, contig_pos)
struct alignas(16) RefSegment {
    uint32_t joined_off;  // Start in .4.bt2 / BWT joined text
    uint32_t length;      // Length of unambiguous ACGT run
    uint32_t tid;         // Contig index [0, n_contigs)
    uint32_t contig_off;  // 0-based start on contig tid
};
static_assert(sizeof(RefSegment) == 16, "RefSegment must be 16 bytes");

// Half-open BWT interval of a k-mer. Alignment lets the GPU load both at once.
struct alignas(8) KmerRange {
    uint32_t lo, hi;
};

// POD device view passed by value to CUDA kernels
struct Bt2IndexDeviceView {
    const uint32_t* ebwt;           // Six pairs of bit planes + four cumulative checkpoints per side
    const uint32_t* offs;           // Sampled SA offsets (.2.bt2), stride = (1 << off_rate)
    const uint8_t*  ref4;           // 2-bit packed unambiguous genome (.4.bt2), LSB-first
    const KmerRange* kmers;         // 4^kmer_chars entries, first base in the high bits
    const RefSegment* segments;     // Sorted by joined_off (and by (tid, contig_off))
    const uint32_t* contig_seg_beg; // [n_contigs] start index in segments for contig tid
    const uint32_t* contig_seg_end; // [n_contigs] end index (exclusive) in segments
    const uint32_t* contig_lengths; // [n_contigs] full contig lengths including Ns

    uint32_t z_off;
    uint32_t length;                // Unambiguous genome length
    uint32_t bwt_len;               // length + 1
    uint32_t off_rate;              // Typically 4 (SA sampled every 16 rows)
    uint32_t off_mask;              // (1 << off_rate) - 1
    uint32_t n_segments;
    uint32_t n_contigs;
    uint32_t kmer_chars;            // 12 or 13, or Bowtie2's own table size
};

class Bt2Index {
public:
    Bt2Index() = default;
    ~Bt2Index();

    Bt2Index(const Bt2Index&) = delete;
    Bt2Index& operator=(const Bt2Index&) = delete;

    // Load Bowtie2 index (<prefix>.1.bt2 .. .4.bt2) and extend its k-mer table on the GPU
    void load(const std::string& prefix, bool extend_kmers = true);
    void release_gpu();

    const Bt2IndexDeviceView& device_view() const { return d_view_; }
    const std::vector<ContigInfo>& contigs() const { return contigs_; }
    const std::vector<RefSegment>& segments() const { return segments_; }
    uint32_t length() const { return length_; }
    uint32_t n_contigs() const { return static_cast<uint32_t>(contigs_.size()); }
    double load_time_s() const { return load_time_s_; }

    // Exact count of ACGT bases across specified contigs (empty = all contigs)
    int64_t effective_acgt_size(const std::vector<std::string>& calling_contigs) const;

    // Packed reference for optional host-side SAM traceback.
    // Call map_reference once before reading bases, which several threads may do.
    void map_reference() const;
    std::vector<uint8_t> reference_bases(int32_t tid, int32_t start, int32_t span) const;

    // Map contig name -> tid (-1 if not found)
    int32_t contig_id(const std::string& name) const;

private:
    std::vector<ContigInfo> contigs_;
    std::unordered_map<std::string, int32_t> contig_map_;
    std::vector<RefSegment> segments_;
    std::vector<uint32_t> contig_seg_beg_;
    std::vector<uint32_t> contig_seg_end_;
    std::vector<uint32_t> contig_lengths_;

    uint32_t length_ = 0;
    uint32_t bwt_len_ = 0;
    uint32_t off_rate_ = 4;
    uint32_t z_off_ = 0;
    uint32_t fchr_[5] = {0, 0, 0, 0, 0};
    double load_time_s_ = 0.0;

    std::string reference_path_;
    mutable std::unique_ptr<MappedFile> reference_;

    // Device pointers
    uint32_t* d_ebwt_ = nullptr;
    uint32_t* d_offs_ = nullptr;
    uint8_t*  d_ref4_ = nullptr;
    KmerRange* d_kmers_ = nullptr;
    RefSegment* d_segments_ = nullptr;
    uint32_t* d_contig_seg_beg_ = nullptr;
    uint32_t* d_contig_seg_end_ = nullptr;
    uint32_t* d_contig_lengths_ = nullptr;

    Bt2IndexDeviceView d_view_{};
};

} // namespace nvichip
