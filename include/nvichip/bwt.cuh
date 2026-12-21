#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace nvichip {

// Compact the even bits of a packed 16-base word into the low half.
__device__ __forceinline__ uint32_t even_bits(uint32_t x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0f0f0f0fu;
    x = (x | (x >> 4)) & 0x00ff00ffu;
    return (x | (x >> 8)) & 0xffffu;
}

// A Bowtie2 side stores 192 symbols followed by four occurrence counts.
// On the GPU each group of 32 symbols uses one low and one high bit plane.
// Each checkpoint already includes the cumulative count of smaller symbols.
__device__ __forceinline__ uint32_t bwt_symbol(const uint32_t* bwt, uint32_t row) {
    const uint32_t side = row / 192u;
    const uint32_t off = row % 192u;
    const uint2 bits = reinterpret_cast<const uint2*>(bwt + side * 16u)[off >> 5];
    const uint32_t shift = off & 31u;
    return ((bits.x >> shift) & 1u) | (((bits.y >> shift) & 1u) << 1);
}

// FM-index backward step for the half-open prefix [0, row).
__device__ __forceinline__ uint32_t bwt_rank(const uint32_t* bwt, uint32_t z_off,
                                             uint32_t row, uint32_t c) {
    const uint32_t side = row / 192u;
    const uint32_t off = row % 192u;
    const uint32_t* s = bwt + side * 16u;
    uint32_t acc = s[12u + c];
    // The end marker is encoded as A but is absent from the checkpoints.
    if (c == 0u && z_off / 192u == side && z_off < row) --acc;

    const uint32_t lo = -(c & 1u), hi = -(c >> 1);
    const uint32_t tail = (1u << (off & 31u)) - 1u;
    const uint32_t full = off >> 5;
    #pragma unroll
    for (uint32_t j = 0; j < 6; ++j) {
        const uint2 bits = reinterpret_cast<const uint2*>(s)[j];
        const uint32_t matches = ~((bits.x ^ lo) | (bits.y ^ hi));
        const uint32_t mask = j < full ? ~0u : (j == full ? tail : 0u);
        acc += __popc(matches & mask);
    }
    return acc;
}

} // namespace nvichip
