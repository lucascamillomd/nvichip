#pragma once

#include <bit>
#include <cstdint>
#include <random>
#include <stdexcept>

namespace nvichip {

// Select rows in coordinate order with draws identical to Python's Random.randrange.
// Use independent streams so the calling cap and SPP cap select different rows.
enum class SamplingStream { Calling, Diagnostic };

class SelectionRandom {
public:
    SelectionRandom(uint64_t seed, SamplingStream stream);

    // Rejection sampling, including the extra bit at powers of two, reproduces
    // Python's draw sequence. The caller only draws while rows remain.
    uint64_t below(uint64_t remaining) {
        if (!remaining) throw std::invalid_argument("Cannot sample from an empty population");
        const unsigned bits = std::bit_width(remaining);
        for (;;) {
            uint64_t x = engine_();
            if (bits <= 32) x >>= 32 - bits;
            else x |= uint64_t(engine_() >> (64 - bits)) << 32;
            if (x < remaining) return x;
        }
    }

    // Selection sampling of ascending row indices, with the draws of
    // `below(total - i) < rows still needed` for each row i. Rejected draws
    // and rows are frequent and unpredictable, so neither takes a branch.
    void select(uint32_t total, uint32_t count, uint32_t* rows) {
        if (count > total) throw std::invalid_argument("Cannot select more rows than the population holds");
        uint32_t row = 0, needed = count;
        while (needed) {
            const unsigned bits = std::bit_width(total - row);
            const uint32_t last = total - (1u << (bits - 1)); // last row drawn with this many bits
            while (needed && row <= last) {
                const uint32_t x = uint32_t(engine_()) >> (32 - bits);
                const uint32_t remaining = total - row;
                const uint32_t accepted = (x < remaining) & (x < needed);
                *rows = row;
                rows += accepted;
                needed -= accepted;
                row += x < remaining;
            }
        }
    }

private:
    std::mt19937 engine_;
};

} // namespace nvichip
