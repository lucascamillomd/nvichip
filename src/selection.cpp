#include "selection.hpp"

#include <openssl/sha.h>
#include <array>
#include <stdexcept>
#include <string>

namespace nvichip {
namespace {

// Seed std::mt19937 with the same initial state as Python's integer seed.
// The MT19937 init_by_array recurrence operates on 32-bit words even on LP64.
struct PythonSeed {
    using result_type = uint32_t;
    std::array<uint32_t, 8> key{};

    template<class Iterator>
    void generate(Iterator begin, Iterator end) const {
        constexpr size_t n = std::mt19937::state_size;
        if (end - begin != n) throw std::logic_error("Unexpected MT19937 state size");
        size_t words = key.size();
        while (words > 1 && !key[words - 1]) --words;
        std::array<uint32_t, n> state;
        state[0] = 19650218u;
        auto mix = [](uint32_t x) { return x ^ (x >> 30); };
        for (uint32_t i = 1; i < n; ++i)
            state[i] = 1812433253u * mix(state[i-1]) + i;

        uint32_t i = 1;
        auto advance = [&]() {
            if (++i == n) {
                state[0] = state[n-1];
                i = 1;
            }
        };
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t j = k % words;
            state[i] = (state[i] ^ (1664525u * mix(state[i-1]))) + key[j] + j;
            advance();
        }
        for (uint32_t k = 1; k < n; ++k) {
            state[i] = (state[i] ^ (1566083941u * mix(state[i-1]))) - i;
            advance();
        }
        state[0] = 1u << 31;
        for (auto value : state) *begin++ = value;
    }
};

} // namespace

SelectionRandom::SelectionRandom(uint64_t seed, SamplingStream stream) {
    const char* name = stream == SamplingStream::Calling ? "calling_cap_selection" : "cross_correlation_diagnostic";
    const std::string material = R"({"algorithm":"selection_sampling","seed":)" +
        std::to_string(seed) + R"(,"stream":")" + name + R"("})";
    unsigned char digest[SHA256_DIGEST_LENGTH];
    if (!SHA256(reinterpret_cast<const unsigned char*>(material.data()), material.size(), digest))
        throw std::runtime_error("Could not derive selection seed");
    // The SHA256 integer is big endian. Python seeds with the low word first.
    PythonSeed sequence;
    for (size_t i = 0; i < sizeof(digest); ++i) {
        auto& word = sequence.key[sequence.key.size() - 1 - i / 4];
        word = (word << 8) | digest[i];
    }
    engine_.seed(sequence);
}

} // namespace nvichip
