#include "nvichip/bt2_index.hpp"
#include "nvichip/dedup_filter_gpu.cuh"
#include "nvichip/fragment_store.cuh"
#include "nvichip/macs3_gpu.cuh"
#include "nvichip/mask_overlap.hpp"
#include "nvichip/spp_gpu.cuh"
#include "nvichip/types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace nvichip;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

int test_poisson_pscore() {
    // Verify against exact MACS3 Prob.log10_poisson_cdf_Q_large_lambda values:
    // k=0, lam=1.0 -> P(X>0) = 1 - e^-1 = 0.63212 -> -log10 = 0.19920
    float p0 = macs3_poisson_pscore_host(0, 1.0);
    CHECK(std::fabs(p0 - 0.19920f) < 1e-4f, "poisson k=0 lam=1.0");

    // k=10, lam=1.0 -> P(X>=11) = 1.0048e-8 -> -log10 = 7.99793
    float p1 = macs3_poisson_pscore_host(10, 1.0);
    CHECK(std::fabs(p1 - 7.99793f) < 1e-3f, "poisson k=10 lam=1.0");

    // The MACS3 log-sum stopping criterion affects the last digit here.
    CHECK(macs3_poisson_pscore_host(16, 4.0) == 5.94584f, "MACS3 3.0.4 tail rounding");

    // k=50, lam=5.0 -> extreme enriched tail (no underflow)
    float p2 = macs3_poisson_pscore_host(50, 5.0);
    CHECK(p2 > 30.0f && p2 < 35.0f, "poisson k=50 lam=5.0");

    // k=500, lam=2.0 -> ultra-extreme tail (p < 1e-800)
    float p3 = macs3_poisson_pscore_host(500, 2.0);
    CHECK(p3 > 900.0f && p3 < 1050.0f, "poisson k=500 lam=2.0 no underflow");

    // k=2, lam=10.0 -> depleted tail (p ~ 0.99723 -> -log10 ~ 0.00120)
    float p4 = macs3_poisson_pscore_host(2, 10.0);
    CHECK(std::fabs(p4 - 0.00120f) < 5e-4f, "poisson k=2 lam=10.0 depleted");

    std::printf("[PASS] test_poisson_pscore (p0=%.5f p1=%.5f p2=%.5f p3=%.2f p4=%.5f)\n",
                p0, p1, p2, p3, p4);
    return 0;
}

int test_dedup_and_filter() {
    std::vector<ContigInfo> contigs = {{"chr1", 1000000}, {"chrM", 16500}};
    std::vector<AlignedFragment> frags;
    auto mk = [](int32_t tid, int32_t pos, int32_t span, int16_t score, uint8_t mq, bool rev) {
        AlignedFragment f{};
        f.tid = tid;
        f.start = pos;
        f.span = span;
        f.r1_5p = rev ? (pos + span) : pos;
        f.score = score;
        f.mapq_min = mq;
        f.mapq_max = mq;
        f.flags = FRAG_MAPPED | (rev ? FRAG_REVERSE : 0u);
        f.read_len = static_cast<uint16_t>(span);
        return f;
    };

    // Without base qualities, keep the duplicate with the higher alignment score.
    frags.push_back(mk(0, 1000, 50, -10, 42, false));
    frags.push_back(mk(0, 1000, 50, -2,  42, false));
    // A single-end read on the opposite strand is distinct.
    frags.push_back(mk(0, 950, 50, 0, 42, true));
    // Below the MAPQ threshold.
    frags.push_back(mk(0, 2000, 50, 0, 10, false));
    // Outside the requested calling contigs.
    frags.push_back(mk(1, 500, 50, 0, 42, false));

    FilterConfig fcfg;
    fcfg.min_mapq = 30;
    fcfg.duplicate_policy = DuplicatePolicy::Remove;
    fcfg.calling_contigs = {"chr1"};

    std::vector<AlignedFragment> calling;
    FilterStats fstats{};
    dedup_and_filter_gpu(frags, contigs, false, fcfg, calling, fstats, false);

    CHECK(fstats.examined == 5, "examined == 5");
    CHECK(fstats.excl_low_mapq == 1, "low_mapq == 1");
    CHECK(fstats.excl_outside_contigs == 1, "outside == 1");
    CHECK(fstats.qualified == 3, "qualified == 3");
    CHECK(fstats.duplicates == 1, "duplicates == 1");
    CHECK(fstats.usable == 2, "usable == 2");
    CHECK(calling.size() == 2, "calling.size == 2");
    bool found_best = false;
    for (const auto& f : calling) {
        if (f.start == 1000) found_best = (f.score == -2);
    }
    CHECK(found_best, "markdup kept highest-scoring representative");

    // Controls and --peaks-only skip complexity metrics but must select the
    // same fragments in the same order, including the duplicate winner.
    auto control_config = fcfg;
    control_config.complexity = false;
    std::vector<AlignedFragment> control;
    FilterStats control_stats{};
    dedup_and_filter_gpu(frags, contigs, false, control_config, control, control_stats, false);
    CHECK(control.size() == calling.size() &&
          !std::memcmp(control.data(), calling.data(), calling.size() * sizeof(AlignedFragment)),
          "disabling complexity changed filtered rows");
    CHECK(control_stats.qualified == fstats.qualified && control_stats.duplicates == fstats.duplicates &&
          control_stats.selected == fstats.selected && !control_stats.distinct_locations &&
          fstats.distinct_locations == 2, "control filter counts");

    // When base qualities are available, the best quality sum wins even
    // if the corresponding alignment has a lower alignment score.
    frags = {mk(0, 1000, 50, -10, 42, false), mk(0, 1000, 50, -2, 42, false)};
    std::vector<uint32_t> quality{2000, 1000};
    dedup_and_filter_gpu(frags, contigs, false, fcfg, calling, fstats, false, &quality);
    CHECK(calling.size() == 1 && calling[0].score == -10, "quality sum beats alignment score");

    std::printf("[PASS] test_dedup_and_filter (NRF=%.3f PBC1=%.3f)\n", fstats.nrf, fstats.pbc1);
    return 0;
}

int test_wide_coordinates_and_overlaps() {
    const std::vector<ContigInfo> contigs{{"chr", 2000000000}};
    auto pair = [](int32_t start, int32_t span, int score) {
        AlignedFragment f{};
        f.tid = 0;
        f.start = f.r1_5p = start;
        f.r2_5p = start + span;
        f.span = span;
        f.score = score;
        f.flags = FRAG_MAPPED | FRAG_R2_REVERSE;
        f.mapq_min = f.mapq_max = 42;
        return f;
    };
    // All three distinct locations collided under the old 30-bit start,
    // 16-bit span packing. The two true duplicates have different scores.
    std::vector<AlignedFragment> input{
        pair(10, 100, 0), pair(10 + (1 << 30), 100, -1),
        pair(10, 100 + 65536, -2), pair(10, 100, -3)};
    std::vector<AlignedFragment> selected;
    FilterStats filter{};
    dedup_and_filter_gpu(input, contigs, true, {}, selected, filter);
    CHECK(filter.distinct_locations == 3 && filter.once_locations == 2 &&
          filter.twice_locations == 1, "full-width complexity keys");
    CHECK(selected.size() == 3 && selected[0].score == 0, "exact 5-prime endpoint dedup");
    CHECK(input[2].flags & FRAG_DUPLICATE, "sorted copy retains duplicate flag");

    // samtools markdup treats the opposite read order as the same FR
    // template. Keep the highest-quality pair with its original R1 strand.
    input = {pair(1000, 170, 0), pair(1000, 170, -1), pair(1000, 171, -2)};
    std::swap(input[1].r1_5p, input[1].r2_5p);
    input[1].flags = FRAG_MAPPED | FRAG_REVERSE;
    const std::vector<uint32_t> qualities{400, 500, 450};
    dedup_and_filter_gpu(input, contigs, true, {}, selected, filter, true, &qualities);
    CHECK(filter.duplicates == 1 && selected.size() == 2, "mate order must not split duplicate groups");
    CHECK(selected[0].r1_5p == 1170 && selected[1].r2_5p == 1171, "retain R1 orientation and distinct endpoints");

    std::vector<Peak> peaks{{0, 150, 170}, {0, 100, 120}, {0, 300, 320}};
    std::vector<AlignedFragment> reads{pair(260, 10, 0), pair(160, 10, 0), pair(60, 10, 0)};
    reads[1].flags |= FRAG_REVERSE | FRAG_DUPLICATE;
    PeakCallStats stats{};
    count_peak_overlaps(reads, contigs, false, 80, peaks, stats, 20);
    CHECK(stats.overlapping_fragments == 3 && stats.overlapping_duplicates == 1, "shifted FRiP");
    CHECK(peaks[0].total_fragments == 1 && peaks[1].total_fragments == 2 &&
          peaks[1].duplicate_fragments == 1 && peaks[2].total_fragments == 1,
          "half-open shifted overlaps in original peak order");
    count_peak_overlaps({}, contigs, false, 80, peaks, stats);
    CHECK(stats.frip == 0 && peaks[1].total_fragments == 0, "empty overlap resets previous counts");
    std::puts("[PASS] wide coordinates and shifted overlaps");
    return 0;
}

int test_resident_counts() {
    // Include clipped ends, adjacent peaks, multi-peak fragments, duplicates
    // and partial warps. Compare every count in the caller's original order.
    const std::vector<ContigInfo> contigs{{"first", 1000}, {"second", 430}};
    const std::vector<Peak> peaks{{1, 0, 8}, {0, 950, 1000}, {0, 10, 15}, {0, 15, 18},
                                  {1, 99, 200}, {0, 110, 350}, {1, 429, 430}};
    std::mt19937 rng(15);
    std::vector<AlignedFragment> reads(10003);
    for (auto& f : reads) {
        f.tid = rng() % 2;
        f.start = rng() % contigs[f.tid].length;
        f.span = 1 + rng() % 500;
        f.flags = FRAG_MAPPED | (rng() % 2 ? FRAG_REVERSE : 0) | (rng() % 3 ? 0 : FRAG_DUPLICATE);
    }
    DeviceLibrary library;
    library.count = reads.size();
    library.rows.allocate(reads.size());
    library.rows.upload(reads.data(), reads.size());
    for (bool paired : {true, false}) for (int shift : {-50, 0, 70}) {
        auto host = peaks, gpu = peaks;
        PeakCallStats a{}, b{};
        count_peak_overlaps(reads, contigs, paired, 135, host, a, shift);
        count_peak_overlaps({}, contigs, paired, 135, gpu, b, shift, &library);
        CHECK(a.frip == b.frip && a.overlapping_fragments == b.overlapping_fragments &&
              a.overlapping_duplicates == b.overlapping_duplicates, "resident FRiP and duplicate totals");
        for (size_t i = 0; i < peaks.size(); ++i)
            CHECK(host[i].total_fragments == gpu[i].total_fragments &&
                  host[i].duplicate_fragments == gpu[i].duplicate_fragments, "resident per-peak counts");
        library.count = 0;
        count_peak_overlaps({}, contigs, paired, 135, gpu, b, shift, &library);
        CHECK(b.frip == 0 && !b.overlapping_fragments && !gpu[2].total_fragments, "empty device prefix");
        library.count = reads.size();
    }
    std::puts("[PASS] resident peak counts and FRiP");
    return 0;
}

int test_synthetic_peaks_and_spp() {
    std::vector<ContigInfo> contigs = {{"chr1", 5000000}};
    std::vector<AlignedFragment> frags;
    frags.reserve(30000);

    // 1. Uniform random background across 5 Mb
    std::mt19937_64 rng(12345);
    for (int i = 0; i < 20000; ++i) {
        AlignedFragment f{};
        f.tid = 0;
        f.start = static_cast<int32_t>(rng() % 4990000);
        f.span = 50;
        f.extra = 0;
        bool rev = (rng() & 1u) != 0u;
        f.flags = FRAG_MAPPED | (rev ? FRAG_REVERSE : 0u);
        f.r1_5p = rev ? (f.start + 50) : f.start;
        f.mapq_min = f.mapq_max = 42;
        f.read_len = 50;
        frags.push_back(f);
    }

    // Add ten clusters with 180 bp between the forward and reverse ends.
    for (int p = 0; p < 10; ++p) {
        int32_t center = 300000 + p * 400000;
        for (int k = 0; k < 120; ++k) {
            int32_t jitter = (k * 2) - 120;
            AlignedFragment ff{};
            ff.tid = 0;
            ff.start = center - 90 + jitter;
            ff.span = 50;
            ff.flags = FRAG_MAPPED;
            ff.r1_5p = ff.start;
            ff.mapq_min = ff.mapq_max = 42;
            ff.read_len = 50;
            frags.push_back(ff);

            AlignedFragment fr{};
            fr.tid = 0;
            int32_t end_pos = center + 90 + jitter;
            fr.start = end_pos - 50;
            fr.span = 50;
            fr.flags = FRAG_MAPPED | FRAG_REVERSE;
            fr.r1_5p = end_pos;
            fr.mapq_min = fr.mapq_max = 42;
            fr.read_len = 50;
            frags.push_back(fr);
        }
    }

    // Check the estimated fragment length against the simulated 180 bp shift.
    SppConfig scfg;
    SppResult sres = estimate_fragment_length_gpu(frags, 1, scfg);
    std::printf("  [SPP] valid=%d frag_len=%d read_len=%d phantom=%d nsc=%.3f rsc=%.3f\n",
                sres.valid, sres.fragment_length_bp, sres.read_length_bp, sres.phantom_peak, sres.nsc, sres.rsc);
    CHECK(sres.valid, "SPP valid on synthetic peaks");
    CHECK(std::abs(sres.fragment_length_bp - 180) <= 15, "SPP recovers ~180bp fragment length");

    // Test GPU MACS3 narrow peak calling
    PeakConfig pcfg;
    pcfg.mark_class = MarkClass::Narrow;
    pcfg.extsize = sres.fragment_length_bp;
    pcfg.qvalue = 0.01;
    pcfg.effective_genome_size = 5000000;

    std::vector<Peak> peaks;
    PeakCallStats pstats{};
    call_peaks_gpu(frags, nullptr, contigs, false, pcfg, peaks, pstats);
    CHECK(peaks.size() == 10, "MACS3 GPU recovered exactly 10 synthetic narrow peaks");

    // Test overlap scan & FRiP
    count_peak_overlaps(frags, contigs, false, pcfg.extsize, peaks, pstats);
    CHECK(pstats.frip > 0.08 && pstats.frip < 0.35, "FRiP matches injected ~2400/22400 signal");

    // Test artefact mask removing 2 peaks
    std::vector<BedRegion> mask = {{0, 299000, 301000}, {0, 699000, 701000}};
    std::vector<Peak> kept, removed;
    apply_artefact_mask(peaks, mask, kept, removed);
    CHECK(removed.size() == 2 && kept.size() == 8, "artefact mask removed 2/10 peaks whole");

    std::printf("[PASS] test_synthetic_peaks_and_spp (SPP=%dbp [true=180], peaks=%zu, FRiP=%.3f, call=%.4fs)\n",
                sres.fragment_length_bp, peaks.size(), pstats.frip, pstats.elapsed_s);
    return 0;
}

int main() {
    int rc = 0;
    rc |= test_poisson_pscore();
    rc |= test_dedup_and_filter();
    rc |= test_wide_coordinates_and_overlaps();
    rc |= test_resident_counts();
    rc |= test_synthetic_peaks_and_spp();
    if (rc == 0) std::printf("All unit tests passed.\n");
    return rc;
}
