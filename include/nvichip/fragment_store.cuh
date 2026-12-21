#pragma once

#include "nvichip/cuda_support.cuh"
#include "nvichip/types.hpp"
#include <algorithm>
#include <deque>

namespace nvichip {

// Filtered rows are contig/coordinate sorted, with only mapped, eligible
// fragments in the prefix [0, count). Ownership stays with the library.
struct DeviceLibrary {
    DeviceBuffer<AlignedFragment> rows;
    uint32_t count = 0;
};

// Keep input order across batches for stable duplicate tie breaking. Delay
// flattening until the aligner's seed, candidate and rescue buffers are free.
class FragmentStore {
    struct Chunk {
        DeviceBuffer<AlignedFragment> rows;
        DeviceBuffer<uint16_t> first, second;
        size_t capacity, used = 0;
        Chunk(size_t n, bool paired) : rows(n), first(n), second(paired ? n : 0), capacity(n) {}
    };
    std::deque<Chunk> chunks;
    size_t total = 0;

public:
    size_t size() const { return total; }

    // Qualities can be in host or device memory.
    void append(const AlignedFragment* rows, size_t n, const uint16_t* first, const uint16_t* second = nullptr) {
        if (total + n > INT32_MAX) throw std::runtime_error("Too many reads for CUB sort");
        if (chunks.empty() || chunks.back().capacity - chunks.back().used < n)
            chunks.emplace_back(std::max<size_t>(n, 1 << 18), second != nullptr);
        auto& c = chunks.back();
        cuda_check(cudaMemcpy(c.rows + c.used, rows, n * sizeof(*rows), cudaMemcpyDeviceToDevice), "buffer alignments");
        cuda_check(cudaMemcpy(c.first + c.used, first, n * sizeof(*first), cudaMemcpyDefault), "buffer qualities");
        if (second)
            cuda_check(cudaMemcpy(c.second + c.used, second, n * sizeof(*second), cudaMemcpyDefault), "buffer mate qualities");
        c.used += n;
        total += n;
    }

    void consume(AlignedFragment* rows, uint32_t* scores);
};

} // namespace nvichip
