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

private:
    std::mt19937 engine_;
};

} // namespace nvichip
