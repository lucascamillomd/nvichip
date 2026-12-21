#include "nvichip/bt2_index.hpp"
#include "nvichip/bwt.cuh"

#include "nvichip/cuda_support.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <limits>
#include <omp.h>

namespace nvichip {

namespace {

struct UniqueFd {
    int fd = -1;
    explicit UniqueFd(const std::string& path) : fd(::open(path.c_str(), O_RDONLY)) {
        if (fd < 0) throw std::runtime_error("Cannot open Bowtie2 index file: " + path);
    }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    ~UniqueFd() { if (fd >= 0) ::close(fd); }
    size_t size(const std::string& path) const {
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 0)
            throw std::runtime_error("Cannot stat Bowtie2 index file: " + path);
        return static_cast<size_t>(st.st_size);
    }
};

void pread_exact(int fd, void* dst, size_t bytes, size_t offset, const std::string& path) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t got = ::pread(fd, static_cast<uint8_t*>(dst) + done, bytes - done,
                              static_cast<off_t>(offset + done));
        if (got <= 0) {
            if (got < 0 && errno == EINTR) continue;
            throw std::runtime_error("Unexpected EOF reading " + path);
        }
        done += static_cast<size_t>(got);
    }
}

// Pipeline read-only index files through two bounded page-locked buffers using
// parallel pread. This avoids page-faulting gigabytes of mmap pages into host
// RSS while keeping PCIe transfers saturated.
struct IndexUploader {
    static constexpr size_t window = 8 << 20;
    uint8_t* staging = nullptr;
    cudaEvent_t done[2]{};
    cudaStream_t stream = nullptr;

    ~IndexUploader() {
        for (auto event : done) if (event) cudaEventDestroy(event);
        if (stream) cudaStreamDestroy(stream);
        if (staging) cudaFreeHost(staging);
    }

    void init() {
        if (staging) return;
        auto rc = cudaMallocHost(&staging, 2 * window);
        if (rc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return;
        }
        cuda_check(rc, "allocate index upload buffers");
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "upload stream");
        for (auto& event : done) cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "upload event");
    }

    void copy_fd(void* to, int fd, size_t file_offset, size_t bytes, const std::string& path) {
        if (!bytes) return;
        init();
        if (!staging) {
            std::vector<uint8_t> tmp(bytes);
            pread_exact(fd, tmp.data(), bytes, file_offset, path);
            cuda_check(cudaMemcpy(to, tmp.data(), bytes, cudaMemcpyHostToDevice), "upload index");
            return;
        }
        for (size_t offset = 0, i = 0; offset < bytes; offset += window, i ^= 1) {
            size_t n = std::min(window, bytes - offset);
            auto* buffer = staging + i * window;
            cuda_check(cudaEventSynchronize(done[i]), "wait for index buffer");
            constexpr size_t block = 2 << 20;
            const int workers = std::min(4, omp_get_max_threads());
            bool failed = false;
            #pragma omp parallel for schedule(static) num_threads(workers) if(n >= 2 * block)
            for (size_t pos = 0; pos < n; pos += block) {
                size_t chunk = std::min(n - pos, block);
                size_t got = 0;
                while (got < chunk) {
                    ssize_t r = ::pread(fd, buffer + pos + got, chunk - got,
                                        static_cast<off_t>(file_offset + offset + pos + got));
                    if (r <= 0) {
                        if (r < 0 && errno == EINTR) continue;
                        #pragma omp atomic write
                        failed = true;
                        break;
                    }
                    got += static_cast<size_t>(r);
                }
            }
            if (failed) throw std::runtime_error("Unexpected EOF reading " + path);
            cuda_check(cudaMemcpyAsync(static_cast<uint8_t*>(to) + offset, buffer, n, cudaMemcpyHostToDevice, stream), "upload index chunk");
            cuda_check(cudaEventRecord(done[i], stream), "record index transfer");
        }
        cuda_check(cudaStreamSynchronize(stream), "finish index upload");
    }
};

template <typename T>
void read_exact(std::ifstream& f, T* dst, size_t count, const std::string& path) {
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) {
        throw std::runtime_error("Unexpected EOF reading " + path);
    }
}

// Convert the uploaded index in place. Each thread owns eight bytes.
__global__ void prepare_bwt_kernel(uint2* data, uint32_t sides, uint4 fchr) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8 * sides) return;
    const uint2 raw = data[i];
    if ((i & 7u) < 6u) {
        data[i] = make_uint2(even_bits(raw.x) | (even_bits(raw.y) << 16),
                             even_bits(raw.x >> 1) | (even_bits(raw.y >> 1) << 16));
    } else {
        data[i] = make_uint2(raw.x + ((i & 1u) ? fchr.z : fchr.x),
                             raw.y + ((i & 1u) ? fchr.w : fchr.y));
    }
}

// Extend Bowtie2's 10-mer intervals to longer k-mers. The key holds the first
// base in its highest bits, so each added base prepends to the shorter k-mer.
__global__ void extend_kmers_kernel(const uint32_t* __restrict__ ebwt, uint32_t z_off,
                                    const KmerRange* __restrict__ shorter, uint32_t short_chars,
                                    KmerRange* __restrict__ longer, uint32_t long_chars) {
    const uint32_t key = blockIdx.x * blockDim.x + threadIdx.x;
    if (key >= 1u << (2 * long_chars)) return;
    KmerRange range = shorter[key & ((1u << (2 * short_chars)) - 1u)];
    for (uint32_t i = short_chars; i < long_chars && range.lo < range.hi; ++i) {
        const uint32_t base = (key >> (2 * i)) & 3u;
        range.lo = bwt_rank(ebwt, z_off, range.lo, base);
        range.hi = bwt_rank(ebwt, z_off, range.hi, base);
    }
    longer[key] = range;
}

} // namespace

Bt2Index::~Bt2Index() {
    release_gpu();
}

void Bt2Index::release_gpu() {
    auto free_ptr = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    free_ptr(d_ebwt_);
    free_ptr(d_offs_);
    free_ptr(d_ref4_);
    free_ptr(d_kmers_);
    free_ptr(d_segments_);
    free_ptr(d_contig_seg_beg_);
    free_ptr(d_contig_seg_end_);
    free_ptr(d_contig_lengths_);
    reference_.reset();
    reference_path_.clear();
    d_view_ = Bt2IndexDeviceView{};
}

void Bt2Index::load(const std::string& prefix, bool extend_kmers) {
    release_gpu();
    auto t0 = std::chrono::steady_clock::now();

    std::string p1 = prefix + ".1.bt2";
    std::string p2 = prefix + ".2.bt2";
    std::string p4 = prefix + ".4.bt2";

    std::ifstream f1(p1, std::ios::binary);
    if (!f1) {
        throw std::runtime_error("Cannot open Bowtie2 index file: " + p1 +
                                 ". Supply the prefix of a 32-bit .bt2 index.");
    }

    uint32_t one = 0, len = 0, n_pat = 0;
    int32_t line_rate = 0, lines_per_side = 0, off_rate = 0, ftab_chars = 0, flags = 0;
    read_exact(f1, &one, 1, p1);
    if (one != 1u) {
        throw std::runtime_error("Unsupported endianness or non-32bit .bt2 header in " + p1);
    }
    read_exact(f1, &len, 1, p1);
    read_exact(f1, &line_rate, 1, p1);
    read_exact(f1, &lines_per_side, 1, p1);
    read_exact(f1, &off_rate, 1, p1);
    read_exact(f1, &ftab_chars, 1, p1);
    read_exact(f1, &flags, 1, p1);
    read_exact(f1, &n_pat, 1, p1);

    if (line_rate != 6) {
        throw std::runtime_error("Unsupported Bowtie2 lineRate=" + std::to_string(line_rate) +
                                 " (expected 6, 64-byte sides)");
    }

    UniqueFd bwt_fd(p1);
    UniqueFd offsets_fd(p2);
    UniqueFd ref_fd(p4);
    const size_t bwt_size = bwt_fd.size(p1);
    const size_t offsets_size = offsets_fd.size(p2);
    const size_t ref_size = ref_fd.size(p4);
    if (len == 0 || len == UINT32_MAX || off_rate < 0 || off_rate >= 32 ||
        ftab_chars < 1 || ftab_chars > 15 || !n_pat || n_pat > bwt_size / 4) {
        throw std::runtime_error("Invalid or unsupported Bowtie2 header: " + p1);
    }
    length_ = len;
    bwt_len_ = len + 1u;
    off_rate_ = static_cast<uint32_t>(off_rate);

    contig_lengths_.resize(n_pat);
    read_exact(f1, contig_lengths_.data(), n_pat, p1);

    for (uint32_t length : contig_lengths_) {
        if (length > INT32_MAX) throw std::runtime_error("Contig too long for signed 32-bit coordinates");
    }

    uint32_t n_frag = 0;
    read_exact(f1, &n_frag, 1, p1);
    if (!n_frag || n_frag > bwt_size / 12) throw std::runtime_error("Invalid Bowtie2 segment count");
    std::vector<uint32_t> rstarts(static_cast<size_t>(n_frag) * 3u);
    read_exact(f1, rstarts.data(), rstarts.size(), p1);

    // Build RefSegment table (each unambiguous ACGT run)
    segments_.resize(n_frag);
    for (uint32_t i = 0; i < n_frag; ++i) {
        uint32_t j_off = rstarts[3u * i + 0u];
        uint32_t tid   = rstarts[3u * i + 1u];
        uint32_t c_off = rstarts[3u * i + 2u];
        uint32_t j_end = (i + 1u < n_frag) ? rstarts[3u * (i + 1u)] : length_;
        if (tid >= n_pat || j_end <= j_off || j_end > length_ ||
            uint64_t(c_off) + (j_end - j_off) > contig_lengths_[tid] ||
            (i && segments_[i-1].tid > tid)) {
            throw std::runtime_error("Invalid Bowtie2 reference segment in " + p1);
        }
        segments_[i] = RefSegment{j_off, j_end - j_off, tid, c_off};
    }

    // Index segment ranges per contig (rstarts is ordered by tid, then contig_off)
    contig_seg_beg_.assign(n_pat, 0u);
    contig_seg_end_.assign(n_pat, 0u);
    for (uint32_t i = 0; i < n_frag; ) {
        uint32_t tid = segments_[i].tid;
        uint32_t j = i + 1u;
        while (j < n_frag && segments_[j].tid == tid) ++j;
        if (tid < n_pat) {
            contig_seg_beg_[tid] = i;
            contig_seg_end_[tid] = j;
        }
        i = j;
    }

    // Each 64-byte BWT side holds 192 bases and four occurrence checkpoints.
    const size_t num_sides = (uint64_t(bwt_len_) + 191) / 192;
    const size_t ebwt_bytes = num_sides * 64;
    const bool sentinel = bwt_len_ % 192 == 0;
    const size_t ebwt_offset = static_cast<size_t>(f1.tellg());
    if (ebwt_offset > bwt_size || ebwt_bytes > bwt_size - ebwt_offset)
        throw std::runtime_error("Truncated Bowtie2 BWT array in " + p1);
    f1.seekg(ebwt_bytes, std::ios::cur);
    read_exact(f1, &z_off_, 1, p1);
    read_exact(f1, fchr_, 5, p1);
    if (fchr_[4] != length_) {
        throw std::runtime_error("Bowtie2 .1.bt2 parse mismatch: fchr[4]=" +
                                 std::to_string(fchr_[4]) + " != length=" + std::to_string(length_));
    }
    if (z_off_ >= bwt_len_ || !std::is_sorted(fchr_, fchr_ + 5)) {
        throw std::runtime_error("Invalid FM-index checkpoints: " + p1);
    }

    const uint32_t ftab_len = (1u << (2 * ftab_chars)) + 1u;
    const uint32_t eftab_len = static_cast<uint32_t>(ftab_chars) * 2u;
    const size_t ftab_offset = static_cast<size_t>(f1.tellg());
    const size_t ftab_total = size_t(ftab_len) * 4 + size_t(eftab_len) * 4;
    if (ftab_offset > bwt_size || ftab_total > bwt_size - ftab_offset)
        throw std::runtime_error("Truncated Bowtie2 ftab in " + p1);
    std::vector<uint32_t> ftab(ftab_len);
    std::vector<uint32_t> eftab(eftab_len);
    read_exact(f1, ftab.data(), ftab_len, p1);
    read_exact(f1, eftab.data(), eftab_len, p1);

    // Read newline-delimited reference names at the tail of .1.bt2
    std::string tail((std::istreambuf_iterator<char>(f1)), std::istreambuf_iterator<char>());
    f1.close();

    contigs_.clear();
    contigs_.reserve(n_pat);
    contig_map_.clear();
    size_t pos = 0;
    for (uint32_t i = 0; i < n_pat; ++i) {
        size_t nl = tail.find('\n', pos);
        std::string full_name = (nl == std::string::npos) ? tail.substr(pos) : tail.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? tail.size() : nl + 1;
        // Bowtie2 SAM contig name stops at first whitespace
        size_t ws = full_name.find_first_of(" \t\r");
        std::string short_name = (ws == std::string::npos) ? full_name : full_name.substr(0, ws);
        if (short_name.empty() || short_name.front() == '\0' || contig_map_.count(short_name)) {
            throw std::runtime_error("Missing or duplicate Bowtie2 contig name in " + p1);
        }
        contig_map_[short_name] = static_cast<int32_t>(i);
        contigs_.push_back(ContigInfo{short_name, static_cast<int64_t>(contig_lengths_[i])});
    }

    // Resolve ftab/eftab into clean [lo, hi) arrays
    const uint32_t n_k10 = 1u << (2 * ftab_chars);
    std::vector<KmerRange> kmers(n_k10);
    auto boundary = [&](uint32_t value, bool high) {
        if (value <= length_) return value;
        const size_t e = size_t(~value) * 2 + high;
        if (e >= eftab.size()) throw std::runtime_error("Invalid Bowtie2 eftab pointer");
        return eftab[e];
    };
    for (uint32_t k = 0; k < n_k10; ++k) {
        kmers[k] = {boundary(ftab[k], true), boundary(ftab[k + 1], false)};
        if (kmers[k].lo > kmers[k].hi || kmers[k].hi > bwt_len_)
            throw std::runtime_error("Invalid Bowtie2 k-mer interval");
    }

    const size_t offs_len = (uint64_t(bwt_len_) + (1ull << off_rate_) - 1) >> off_rate_;
    const size_t ref4_bytes = (uint64_t(length_) + 3) >> 2;
    uint32_t marker = 0;
    if (offsets_size < 4) throw std::runtime_error("Inconsistent .1.bt2, .2.bt2 or .4.bt2 for " + prefix);
    pread_exact(offsets_fd.fd, &marker, 4, 0, p2);
    if (marker != 1 || offsets_size != 4 + offs_len * 4 || ref_size != ref4_bytes)
        throw std::runtime_error("Inconsistent .1.bt2, .2.bt2 or .4.bt2 for " + prefix);
    reference_path_ = p4;

    cuda_check(cudaMalloc(&d_ebwt_, ebwt_bytes + (sentinel ? 64 : 0)), "malloc d_ebwt");
    IndexUploader upload;
    upload.copy_fd(d_ebwt_, bwt_fd.fd, ebwt_offset, ebwt_bytes, p1);
    if (sentinel) {
        // rank(row == bwt_len) lands just beyond the final full side.
        uint32_t last[16] = {};
        for (int c = 0; c < 4; ++c) last[12 + c] = fchr_[c + 1] - fchr_[c];
        cuda_check(cudaMemcpy(d_ebwt_ + num_sides * 16, last, sizeof(last), cudaMemcpyHostToDevice), "BWT sentinel");
    }

    const uint32_t sides = static_cast<uint32_t>(num_sides + sentinel);
    prepare_bwt_kernel<<<(8 * sides + 255) / 256, 256>>>(
        reinterpret_cast<uint2*>(d_ebwt_), sides, make_uint4(fchr_[0], fchr_[1], fchr_[2], fchr_[3]));
    cuda_check(cudaGetLastError(), "prepare_bwt_kernel");

    cuda_check(cudaMalloc(&d_segments_, segments_.size() * sizeof(RefSegment)), "malloc d_segments");
    cuda_check(cudaMemcpy(d_segments_, segments_.data(), segments_.size() * sizeof(RefSegment), cudaMemcpyHostToDevice), "memcpy d_segments");

    cuda_check(cudaMalloc(&d_contig_seg_beg_, contig_seg_beg_.size() * sizeof(uint32_t)), "malloc d_contig_seg_beg");
    cuda_check(cudaMemcpy(d_contig_seg_beg_, contig_seg_beg_.data(), contig_seg_beg_.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "memcpy d_contig_seg_beg");

    cuda_check(cudaMalloc(&d_contig_seg_end_, contig_seg_end_.size() * sizeof(uint32_t)), "malloc d_contig_seg_end");
    cuda_check(cudaMemcpy(d_contig_seg_end_, contig_seg_end_.data(), contig_seg_end_.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "memcpy d_contig_seg_end");

    cuda_check(cudaMalloc(&d_contig_lengths_, contig_lengths_.size() * sizeof(uint32_t)), "malloc d_contig_lengths");
    cuda_check(cudaMemcpy(d_contig_lengths_, contig_lengths_.data(), contig_lengths_.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "memcpy d_contig_lengths");

    // Build a longer k-mer table on the GPU, or keep Bowtie2's.
    uint32_t kmer_chars = static_cast<uint32_t>(ftab_chars);
    DeviceBuffer<KmerRange> d_ftab(n_k10);
    d_ftab.upload(kmers.data(), n_k10);
    if (extend_kmers && ftab_chars == 10) {
        // Longer k-mers pay off when most of them occur in the genome. Give the
        // table at most an eighth of the free memory. 13-mers need 512 MiB.
        size_t available = 0, total = 0;
        cuda_check(cudaMemGetInfo(&available, &total), "query GPU memory");
        kmer_chars = 12;
        while (kmer_chars < 13 && (1ull << (2 * kmer_chars + 2)) <= length_ &&
               (sizeof(KmerRange) << (2 * kmer_chars + 2)) <= available / 8) ++kmer_chars;
    }
    const size_t n_kmers = size_t(1) << (2 * kmer_chars);
    cuda_check(cudaMalloc(&d_kmers_, n_kmers * sizeof(KmerRange)), "allocate k-mer table");
    extend_kmers_kernel<<<(n_kmers + 255) / 256, 256>>>(d_ebwt_, z_off_, d_ftab, ftab_chars, d_kmers_, kmer_chars);
    cuda_check(cudaGetLastError(), "extend k-mer table");

    cuda_check(cudaMalloc(&d_offs_, offs_len * sizeof(uint32_t)), "malloc d_offs");
    upload.copy_fd(d_offs_, offsets_fd.fd, 4, offs_len * sizeof(uint32_t), p2);

    // Word-parallel comparison reads whole blocks past the end of a window.
    constexpr size_t ref4_padding = 32;
    cuda_check(cudaMalloc(&d_ref4_, ref4_bytes + ref4_padding), "malloc d_ref4");
    cuda_check(cudaMemset(d_ref4_ + ref4_bytes, 0, ref4_padding), "pad d_ref4");
    upload.copy_fd(d_ref4_, ref_fd.fd, 0, ref4_bytes, p4);
    cuda_check(cudaDeviceSynchronize(), "finish index load");

    d_view_.ebwt = d_ebwt_;
    d_view_.offs = d_offs_;
    d_view_.ref4 = d_ref4_;
    d_view_.kmers = d_kmers_;
    d_view_.segments = d_segments_;
    d_view_.contig_seg_beg = d_contig_seg_beg_;
    d_view_.contig_seg_end = d_contig_seg_end_;
    d_view_.contig_lengths = d_contig_lengths_;
    d_view_.z_off = z_off_;
    d_view_.length = length_;
    d_view_.bwt_len = bwt_len_;
    d_view_.off_rate = off_rate_;
    d_view_.off_mask = (1u << off_rate_) - 1u;
    d_view_.n_segments = static_cast<uint32_t>(segments_.size());
    d_view_.n_contigs = static_cast<uint32_t>(contigs_.size());
    d_view_.kmer_chars = kmer_chars;

    auto t1 = std::chrono::steady_clock::now();
    load_time_s_ = std::chrono::duration<double>(t1 - t0).count();
}

void Bt2Index::map_reference() const {
    if (!reference_ && !reference_path_.empty()) reference_ = std::make_unique<MappedFile>(reference_path_);
}

std::vector<uint8_t> Bt2Index::reference_bases(int32_t tid, int32_t start, int32_t span) const {
    if (!reference_ || tid < 0 || uint32_t(tid) >= n_contigs() || start < 0 ||
        span <= 0 || int64_t(start) + span > contigs_[tid].length)
        throw std::runtime_error("SAM alignment falls outside the reference");
    std::vector<uint8_t> bases(span, 4); // N outside the ACGT runs
    auto end = segments_.begin() + contig_seg_end_[tid];
    auto it = std::lower_bound(segments_.begin() + contig_seg_beg_[tid], end, uint32_t(start),
        [](const RefSegment& seg, uint32_t pos) { return seg.contig_off + seg.length <= pos; });
    for (; it != end && it->contig_off < uint32_t(start + span); ++it) {
        const auto stop = std::min(uint32_t(start + span), it->contig_off + it->length);
        for (auto p = std::max(uint32_t(start), it->contig_off); p < stop; ++p) {
            const uint32_t j = it->joined_off + (p - it->contig_off);
            bases[p - start] = (reference_->data()[j / 4] >> (2 * (j % 4))) & 3;
        }
    }
    return bases;
}

int32_t Bt2Index::contig_id(const std::string& name) const {
    auto it = contig_map_.find(name);
    return (it == contig_map_.end()) ? -1 : it->second;
}

int64_t Bt2Index::effective_acgt_size(const std::vector<std::string>& calling_contigs) const {
    if (calling_contigs.empty()) {
        return static_cast<int64_t>(length_);
    }
    std::vector<uint8_t> allowed(contigs_.size(), 0);
    for (const auto& name : calling_contigs) {
        int32_t tid = contig_id(name);
        if (tid >= 0) allowed[static_cast<size_t>(tid)] = 1;
    }
    int64_t total = 0;
    for (const auto& seg : segments_) {
        if (seg.tid < allowed.size() && allowed[seg.tid]) {
            total += static_cast<int64_t>(seg.length);
        }
    }
    return total;
}

} // namespace nvichip
