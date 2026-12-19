#pragma once

#include "nvichip/mapped_file.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <zlib.h>
#ifdef NVICHIP_LIBDEFLATE
#include <libdeflate.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace nvichip {

// fastp writes independent gzip members. Locate prospective boundaries and
// decode a bounded group directly into the parser buffer. An apparent header
// in compressed data is harmless: every member must consume its entire slice,
// verify its CRC and produce the advertised number of bytes. For large single-
// member gzip files within the RAM budget, decode once with libdeflate and
// release consumed pages incrementally. On any mismatch or oversize stream the
// streaming inflater resumes at the last verified boundary.
class GzipBlocks {
    // libdeflate skips the optional header CRC. Let streaming zlib verify it.
    static constexpr uint8_t FHCRC = 0x02;

    struct Slice {
        size_t src, size, dst, bytes;
    };

    static bool decode(const uint8_t* src, size_t size, char* dst, size_t bytes) {
#ifdef NVICHIP_LIBDEFLATE
        if (src[3] & FHCRC) return false;
        thread_local std::unique_ptr<libdeflate_decompressor, decltype(&libdeflate_free_decompressor)>
            decoder(libdeflate_alloc_decompressor(), &libdeflate_free_decompressor);
        size_t used = 0, produced = 0;
        return decoder && libdeflate_gzip_decompress_ex(decoder.get(), src, size, dst, bytes,
                                                        &used, &produced) == LIBDEFLATE_SUCCESS &&
               used == size && produced == bytes;
#else
        z_stream s{};
        s.next_in = const_cast<Bytef*>(src);
        s.avail_in = static_cast<uInt>(size);
        s.next_out = reinterpret_cast<Bytef*>(dst);
        s.avail_out = static_cast<uInt>(bytes);
        if (inflateInit2(&s, 16 + MAX_WBITS) != Z_OK) return false;
        bool ok = inflate(&s, Z_FINISH) == Z_STREAM_END && !s.avail_in && !s.avail_out;
        inflateEnd(&s);
        return ok;
#endif
    }

    std::unique_ptr<MappedFile> mapping;
    size_t mapping_size = 0;
    size_t pos = 0;
    int threads;
    std::vector<Slice> slices;
    char* single_buf = nullptr;
    size_t single_size = 0;
    size_t single_pos = 0;
    size_t single_advised = 0;
    bool single_active = false;
    bool probed_single_ = false;

    void release_single() noexcept {
        if (single_buf) {
            munmap(single_buf, single_size);
            single_buf = nullptr;
        }
        single_size = single_pos = single_advised = 0;
    }

    size_t drain_single(char* dest, size_t capacity) {
        const size_t n = std::min(capacity, single_size - single_pos);
        if (n) {
            std::memcpy(dest, single_buf + single_pos, n);
            single_pos += n;
            const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
            const size_t aligned = single_pos & ~(page - 1);
            if (aligned >= single_advised + (8 << 20)) {
                madvise(single_buf + single_advised, aligned - single_advised, MADV_DONTNEED);
                single_advised = aligned;
            }
        }
        if (single_pos == single_size) release_single();
        return n;
    }

    bool try_single_member(bool allow_zlib = false) {
#ifdef NVICHIP_LIBDEFLATE
        (void)allow_zlib;
        constexpr size_t MAX_COMPRESSED = 512ULL << 20;
        constexpr size_t MAX_UNCOMPRESSED = 1536ULL << 20;
        if (pos != 0 || !mapping || mapping_size < 18 || mapping_size > MAX_COMPRESSED) return false;
        const auto* data = mapping->data();
        if (data[3] & FHCRC) return false;
        uint32_t isize = 0;
        std::memcpy(&isize, data + mapping_size - 4, sizeof(isize));
        if (isize == 0 || (mapping_size > (64ULL << 10) && isize < mapping_size) || isize > MAX_UNCOMPRESSED)
            return false;
        void* mem = mmap(nullptr, isize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return false;
        std::unique_ptr<libdeflate_decompressor, decltype(&libdeflate_free_decompressor)>
            decoder(libdeflate_alloc_decompressor(), &libdeflate_free_decompressor);
        size_t used = 0, produced = 0;
        const auto rc = decoder
            ? libdeflate_gzip_decompress_ex(decoder.get(), data, mapping_size, mem, isize, &used, &produced)
            : LIBDEFLATE_BAD_DATA;
        if (rc != LIBDEFLATE_SUCCESS || produced != isize || used == 0) {
            munmap(mem, isize);
            return false;
        }
        single_buf = static_cast<char*>(mem);
        single_size = produced;
        single_pos = 0;
        single_advised = 0;
        single_active = true;
        pos = used;
        if (pos == mapping_size) mapping.reset();
        return true;
#else
        if (!allow_zlib) return false;
        constexpr size_t MAX_COMPRESSED = 256ULL << 20;
        constexpr size_t MAX_UNCOMPRESSED = 768ULL << 20;
        if (pos != 0 || !mapping || mapping_size < 18 || mapping_size > MAX_COMPRESSED) return false;
        const auto* data = mapping->data();
        uint32_t isize = 0;
        std::memcpy(&isize, data + mapping_size - 4, sizeof(isize));
        if (isize == 0 || (mapping_size > (64ULL << 10) && isize < mapping_size) || isize > MAX_UNCOMPRESSED)
            return false;
        void* mem = mmap(nullptr, isize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return false;
        z_stream s{};
        s.next_in = const_cast<Bytef*>(data);
        s.avail_in = static_cast<uInt>(mapping_size);
        s.next_out = reinterpret_cast<Bytef*>(mem);
        s.avail_out = static_cast<uInt>(isize);
        bool ok = false;
        if (inflateInit2(&s, 16 + MAX_WBITS) == Z_OK) {
            ok = (inflate(&s, Z_FINISH) == Z_STREAM_END && s.avail_in == 0 && s.avail_out == 0);
            inflateEnd(&s);
        }
        if (!ok) {
            munmap(mem, isize);
            return false;
        }
        single_buf = static_cast<char*>(mem);
        single_size = isize;
        single_pos = 0;
        single_advised = 0;
        single_active = true;
        pos = mapping_size;
        mapping.reset();
        return true;
#endif
    }

public:
    GzipBlocks(const std::string& path, int n)
        : mapping(std::make_unique<MappedFile>(path)), mapping_size(mapping->size()), threads(n) {}
    GzipBlocks(const GzipBlocks&) = delete;
    GzipBlocks& operator=(const GzipBlocks&) = delete;
    ~GzipBlocks() { release_single(); }

    size_t offset() const { return pos; }
    size_t members() const { return slices.size(); }
    size_t boundary(size_t i) const {
        return i == slices.size() ? slices.back().dst + slices.back().bytes : slices[i].dst;
    }

    // Fast 10-byte gzip header finder (uses AVX2 2-byte magic filter before 10-byte verify).
    static const uint8_t* find_gzip_header(const uint8_t* hay, size_t len, const uint8_t* needle10) {
        if (len < 10) return nullptr;
#ifdef __AVX2__
        const size_t limit = len - 10;
        const auto v0 = _mm256_set1_epi8(static_cast<char>(needle10[0]));
        const auto v1 = _mm256_set1_epi8(static_cast<char>(needle10[1]));
        size_t i = 0;
        for (; i + 32 <= limit; i += 32) {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hay + i));
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hay + i + 1));
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(
                _mm256_and_si256(_mm256_cmpeq_epi8(a, v0), _mm256_cmpeq_epi8(b, v1))));
            while (m) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(m));
                if (std::memcmp(hay + i + bit + 2, needle10 + 2, 8) == 0) return hay + i + bit;
                m &= m - 1u;
            }
        }
        return static_cast<const uint8_t*>(memmem(hay + i, len - i, needle10, 10));
#else
        return static_cast<const uint8_t*>(memmem(hay, len, needle10, 10));
#endif
    }

    // Zero-copy view for callers that can consume an entire single-member buffer directly.
    std::optional<std::pair<const char*, size_t>> whole_single_member(bool allow_zlib = false) {
        if (!single_active) {
            if (!mapping || mapping_size < 18) return {};
            const auto* data = mapping->data();
            const size_t probe_len = std::min<size_t>(mapping_size, 1ULL << 20);
            if (probe_len > 18 && find_gzip_header(data + 18, probe_len - 18, data) != nullptr) return {};
            probed_single_ = true;
            if (!try_single_member(allow_zlib)) return {};
        }
        if (!single_buf || pos != mapping_size) return {};
        return std::make_pair(static_cast<const char*>(single_buf), single_size);
    }

    void advise_single_consumed(size_t consumed) noexcept {
        if (!single_buf || single_size <= (256ULL << 20)) return;
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t aligned = std::min(consumed, single_size) & ~(page - 1);
        if (aligned >= single_advised + (64ULL << 20)) {
            madvise(single_buf + single_advised, aligned - single_advised, MADV_DONTNEED);
            single_advised = aligned;
        }
    }

    std::optional<size_t> read(char* dest, size_t capacity) {
        slices.clear();
        if (single_active) {
            if (single_buf) return drain_single(dest, capacity);
            if (pos == mapping_size) return 0;
            return {};
        }
        if (pos == 0 && probed_single_) return {};
        if (pos == mapping_size) return 0;
        const auto* data = mapping->data();
        size_t cursor = pos, total = 0;
        while (cursor < mapping_size && slices.size() < 1024) {
            const size_t left = mapping_size - cursor;
            if (left < 18) return {};
            // Stop probing large single-member streams after the first MiB.
            size_t limit = std::min<size_t>(left, 1 << 20);
            const auto* next = find_gzip_header(data + cursor + 18, limit - 18, data);
            if (!next && left > limit) {
                if (slices.empty() && try_single_member()) return drain_single(dest, capacity);
                return {};
            }
            const size_t end = next ? size_t(next - data) : mapping_size;
            uint32_t bytes;
            std::memcpy(&bytes, data + end - 4, sizeof(bytes));
            if (bytes == 0 || bytes > capacity - total) break;
            slices.push_back({cursor, end - cursor, total, bytes});
            total += bytes;
            cursor = end;
        }
        if (slices.empty()) return {};
        int failed = 0;
        const int n = static_cast<int>(slices.size());
        #pragma omp parallel for schedule(static) num_threads(std::min(threads, n)) reduction(|:failed)
        for (int i = 0; i < n; ++i) {
            const auto& s = slices[i];
            failed |= !decode(data + s.src, s.size, dest + s.dst, s.bytes);
        }
        if (failed) return {};
        pos = cursor;
        return total;
    }
};

} // namespace nvichip
