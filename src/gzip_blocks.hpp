#pragma once

#include "nvichip/mapped_file.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>
#include <zlib.h>
#ifdef NVICHIP_LIBDEFLATE
#include <libdeflate.h>
#endif

namespace nvichip {

// fastp writes independent gzip members. Locate prospective boundaries and
// decode a bounded group directly into the parser buffer. An apparent header
// in compressed data is harmless: every member must consume its entire slice,
// verify its CRC and produce the advertised number of bytes. On any mismatch
// the streaming inflater resumes at the last verified group boundary.
class GzipBlocks {
    struct Slice {
        size_t src, size, dst, bytes;
    };

    static bool decode(const uint8_t* src, size_t size, char* dst, size_t bytes) {
#ifdef NVICHIP_LIBDEFLATE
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

    MappedFile mapping;
    size_t pos = 0;
    int threads;
    std::vector<Slice> slices;

public:
    GzipBlocks(const std::string& path, int n) : mapping(path), threads(n) {}

    size_t offset() const { return pos; }
    size_t members() const { return slices.size(); }
    size_t boundary(size_t i) const {
        return i == slices.size() ? slices.back().dst + slices.back().bytes : slices[i].dst;
    }

    std::optional<size_t> read(char* dest, size_t capacity) {
        if (pos == mapping.size()) return 0;
        const auto* data = mapping.data();
        size_t cursor = pos, total = 0;
        slices.clear();
        while (cursor < mapping.size() && slices.size() < 1024) {
            const size_t left = mapping.size() - cursor;
            if (left < 18) return {};
            // Stop probing large single-member streams after the first MiB.
            size_t limit = std::min<size_t>(left, 1 << 20);
            const auto* next = static_cast<const uint8_t*>(
                memmem(data + cursor + 18, limit - 18, data, 10));
            if (!next && left > limit) return {};
            const size_t end = next ? size_t(next - data) : mapping.size();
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
