#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace nvichip {

struct DupHashPair {
    uint32_t h0;
    uint32_t h1;
};

// Exact fastp 1.3.6 duplication Bloom filter (2 x 512 MiB bitsets = 2 x 2^32 bits).
// Uses GPU VRAM when CUDA is linked and >= 2 GiB VRAM is free (~2 ms, 0 host RSS),
// with a demand-paged anonymous mmap CPU fallback for host-only builds or tight VRAM.
class DupBloom {
public:
    virtual ~DupBloom() = default;
    virtual void add_batch(const DupHashPair* hashes, size_t count) = 0;
    virtual void reset() = 0;
    virtual uint64_t total_reads() const = 0;
    virtual uint64_t duplicate_reads() const = 0;
    double rate() const {
        const uint64_t n = total_reads();
        return n ? static_cast<double>(duplicate_reads()) / static_cast<double>(n) : 0.0;
    }
};

std::unique_ptr<DupBloom> create_dup_bloom();

} // namespace nvichip
