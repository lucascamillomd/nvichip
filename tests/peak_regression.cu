#include "nvichip/macs3_gpu.cuh"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace nvichip;

namespace {

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

AlignedFragment tag(int32_t start, int32_t span, bool reverse = false, int32_t tid = 0) {
    AlignedFragment f{};
    f.tid = tid;
    f.start = start;
    f.span = span;
    f.r1_5p = reverse ? start + span : start;
    f.flags = FRAG_MAPPED | (reverse ? FRAG_REVERSE : 0u);
    return f;
}

void test_template_lengths_and_flat_summit() {
    PeakConfig cfg;
    cfg.nolambda = true;
    std::vector<AlignedFragment> reads(40, tag(100, 100));
    reads.insert(reads.end(), 40, tag(220, 100));
    for (auto& f : reads) f.extra = 20;

    PeakCallStats stats;
    std::vector<Peak> peaks;
    call_peaks_gpu(reads, nullptr, {{"chr", 100000}}, true, cfg, peaks, stats);
    require(stats.d_used == 120 && std::abs(stats.lambda_bg - 0.096) < 1e-9,
            "BAMPE uses absolute template lengths, including the extra field");
    require(peaks.size() == 1 && peaks[0].start == 100 && peaks[0].end == 340,
            "BAMPE extends each template by its actual length");
    const Peak& pk = peaks[0];
    require(pk.summit_offset == 120 && pk.pileup == 40,
            "canceling starts and ends must not split a flat summit");
    require(std::abs(pk.neg_log10_q - (pk.neg_log10_p - std::log10(340))) < 1e-4,
            "q-values count tested positions through the final pileup breakpoint");
}

void test_broad_requires_a_strong_peak() {
    PeakConfig cfg;
    cfg.mark_class = MarkClass::Broad;
    cfg.broad_extension_bp = 100;
    cfg.minlen = 150;
    cfg.maxgap = 25;
    // Two 100 bp islands are too short for level 1. The 50 bp gap can be
    // bridged only by level 2. A different chromosome has a true strong peak.
    std::vector<AlignedFragment> reads(40, tag(100, 50));
    reads.insert(reads.end(), 40, tag(250, 50));
    reads.insert(reads.end(), 40, tag(100, 50, false, 1));
    reads.insert(reads.end(), 40, tag(170, 50, false, 1));
    PeakCallStats stats;
    std::vector<Peak> peaks;
    call_peaks_gpu(reads, nullptr, {{"chr1", 100000}, {"chr2", 100000}}, false, cfg, peaks, stats);
    require(peaks.size() == 1 && peaks[0].tid == 1 && peaks[0].start == 100 && peaks[0].end == 270,
            "a short strong interval cannot qualify a chromosome for broad peaks");
}

void test_large_coordinate_and_deep_pileup() {
    PeakConfig cfg;
    cfg.nolambda = true;
    cfg.extsize = 100;
    std::vector<AlignedFragment> reads(10000, tag(1500000000, 50));
    PeakCallStats stats;
    std::vector<Peak> peaks;
    call_peaks_gpu(reads, nullptr, {{"chr", 2000000000}}, false, cfg, peaks, stats);
    require(peaks.size() == 1 && peaks[0].summit_offset == 50,
            "summit midpoint must not overflow signed 32-bit coordinates");
    require(peaks[0].neg_log10_p > 40000 && std::isfinite(peaks[0].neg_log10_q),
            "deep pileups must not saturate at a quantized score of 40000");
}

void test_control_projection() {
    PeakConfig cfg;
    cfg.extsize = 101;
    cfg.minlen = 1;
    cfg.slocal = cfg.llocal = 0;
    std::vector<AlignedFragment> reads(100, tag(990, 50));
    std::vector<AlignedFragment> control(1, tag(1000, 50, true));
    control.insert(control.end(), 99, tag(3000, 50));
    PeakCallStats stats;
    std::vector<Peak> peaks;
    call_peaks_gpu(reads, &control, {{"chr", 10000000}}, false, cfg, peaks, stats);
    // The 101 bp reverse-strand window around 1050 is [999,1100).
    require(peaks.size() == 1 && peaks[0].summit_offset == 4,
            "odd control windows must mirror around minus-strand tags");
    require(std::abs(peaks[0].fold_enrichment - 101 / (1 + stats.lambda_bg)) < 1e-4,
            "use the local background at the lower median summit");
}

void test_shift_and_order() {
    PeakConfig cfg;
    cfg.extsize = 100;
    cfg.shift = 10;
    cfg.nolambda = true;
    std::vector<AlignedFragment> reads;
    for (int n = 0; n < 30; ++n) {
        reads.push_back(tag(100, 50));
        reads.push_back(tag(200, 50, true, 1));
    }
    PeakCallStats stats;
    std::vector<Peak> peaks;
    call_peaks_gpu(reads, nullptr, {{"chr2", 100000}, {"chr10", 100000}}, false, cfg, peaks, stats);
    require(peaks.size() == 2 && peaks[0].tid == 1 && peaks[1].tid == 0,
            "sort output by chromosome name for interleaved input");
    require(peaks[0].start == 140 && peaks[0].end == 240 &&
            peaks[1].start == 110 && peaks[1].end == 210,
            "positive shift acts towards each read's 3-prime end");
}

void test_invalid_controls() {
    std::vector<AlignedFragment> reads(10, tag(100, 50)), control;
    const std::vector<ContigInfo> contigs{{"chr1", 100000}, {"chr2", 100000}};
    for (int i = 0; i < 2; ++i) {
        PeakCallStats stats;
        std::vector<Peak> peaks;
        if (i) control.push_back(tag(100, 50, false, 1));
        bool rejected = false;
        try {
            call_peaks_gpu(reads, &control, contigs, false, PeakConfig{}, peaks, stats);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "empty or disjoint controls must not silently produce uncontrolled peaks");
    }
}

} // namespace

int main() {
    try {
        test_template_lengths_and_flat_summit();
        test_broad_requires_a_strong_peak();
        test_large_coordinate_and_deep_pileup();
        test_control_projection();
        test_shift_and_order();
        test_invalid_controls();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Peak regression failed: %s\n", e.what());
        return 1;
    }
    std::puts("[PASS] Peak calling regressions");
    return 0;
}
