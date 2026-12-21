#include "../src/selection.hpp"
#include "../src/lag_support.hpp"

#include <array>
#include <cassert>
#include <cstdio>

using namespace nvichip;

void test_lag_support() {
    // Two equal-size contigs disagree on which side of a near tie is best.
    // The first curve favors bin 2, the second favors bin 3.
    const std::vector<LagCurve> curves{{50, {0, .4, .8, .73, .5, 0}},
                                       {50, {0, .4, .7, .75, .5, 0}}};
    const std::vector<double> mean{0, .4, .75, .74, .5, 0};
    auto lag = [&](int sample, double tolerance, bool near_tie) {
        return supported_lag(curves, mean, 100, sample, 2, tolerance, near_tie);
    };
    assert(lag(3, .02, false) == 3); // the sampled length remains supported
    assert(lag(1, .02, true) == 3);  // only the adjacent shoulder is supported
    assert(lag(1, .02, false) == 2); // clear full-depth mode
    assert(lag(1, .005, true) == 2); // insufficient relative support
    assert(lag(2, .02, true) == 2);  // stable length stays unchanged
    assert(supported_lag({curves[0]}, mean, 50, 3, 2, .02, true) == 2);
    assert(supported_lag({{95, curves[0].correlation}, {5, curves[1].correlation}},
                         mean, 100, 3, 2, .02, true) == 2);
}

int main() {
    test_lag_support();
    // Reference draws recorded from the Python selection-sampling implementation.
    const std::array<uint64_t, 10> sizes{32, 31, 17, 16, 15, 2026, 1, 1024, 1ull << 32, (1ull << 56) + 799};
    const std::array<uint64_t, 10> diagnostic{17, 12, 16, 2, 9, 988, 0, 178, 3110228632, 71727733119721585};
    const std::array<uint64_t, 10> calling{31, 30, 2, 4, 9, 793, 0, 688, 4092795639, 16370525884060544};
    SelectionRandom spp(42, SamplingStream::Diagnostic), cap(2026, SamplingStream::Calling);
    for (size_t i = 0; i < sizes.size(); ++i) {
        assert(spp.below(sizes[i]) == diagnostic[i]);
        assert(cap.below(sizes[i]) == calling[i]);
    }
    for (int i = 0; i < 1023; ++i) {
        spp.below(1000000);
        cap.below(1000000);
    }
    assert(spp.below(1000000) == 744944 && cap.below(1000000) == 24217);
    for (uint32_t total : {1u, 2u, 1000u, 4096u, 70001u}) {
        for (uint32_t count : {0u, 1u, total / 3, total - 1, total}) {
            SelectionRandom draws(total, SamplingStream::Diagnostic), batch(total, SamplingStream::Diagnostic);
            std::vector<uint32_t> expected, rows(count + 1, UINT32_MAX);
            for (uint32_t i = 0; expected.size() < count; ++i)
                if (draws.below(total - i) < count - expected.size()) expected.push_back(i);
            batch.select(total, count, rows.data());
            rows.pop_back();
            assert(rows == expected);
            assert(draws.below(1000) == batch.below(1000));
        }
    }
    std::puts("[PASS] Calling and SPP sampling streams");
}
