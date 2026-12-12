# Performance and agreement

## Peaks and QC from trimmed FASTQ

We tested two mouse libraries on an RTX 4090 (24 GB) and a Core i9-14900KF (24 cores, 32 threads) with 64 GiB of RAM, Ubuntu 22.04 under WSL 2. Both libraries were used during development. Each comparison starts with identical trimmed, gzipped FASTQ files and a prebuilt GRCm39 index. It excludes downloading, sampling raw reads, trimming and building the index.

| Input and mode | nvichip peaks only | nvichip with QC | CPU with QC | Speedup with QC | Using earlier CPU stages¹ |
|---|---:|---:|---:|---:|---:|
| Single-end, default | 4.53 s | 4.70 s | 507.493 s | 108.1× | 107.3× |
| Paired-end, default | 12.90 s | 13.05 s | 1,398.753 s | 107.2× | 105.6× |

¹ The last column divides the [CPU time through peak calling](#inputs-and-reference-settings) by the nvichip time with QC. The speedup column includes the CPU's separate QC stage. We checked the paired-end peak-calling log and corrected its time from 97.113 to 97.123 s.

The [16 runs](docs/qc-runs.csv) alternate peaks alone and peaks with QC. Each time is the median of four fresh processes, reversing the order each round. Files may have been in the OS cache. Starting GPU load ranged from 49% to 97%. We built with HTSlib 1.20 and libdeflate 1.22. Paired runs used `--very-sensitive -p 14`. See the [separate refinement comparison](#paired-end-refinement) for the optional Bowtie2 pass.

The default `run` writes peaks, `metrics.json`, `per_peak_counts.tsv` and any masked peaks. It reports alignment rate, usable and duplicate counts, library complexity (NRF, PBC1 and PBC2), peak counts, fraction of reads in peaks (FRiP) and strand correlation for the single-end sample. It writes no SAM or BAM. All eight runs for each library produced identical retained peak files. Per-peak counts and non-timing QC fields matched across the four QC runs.

The CPU comparison uses one recorded Tree of Life Clock (ToLC) workflow per library. We summed successful stage times through `measure_qc`, including alignment files and container overhead. The CPU also measures fragment sizes and coverage by genomic region. nvichip does not produce ToLC's `measurements.json` or `peak_bundle.json`. These ratios compare the two workflows through their respective QC outputs. Neither includes downstream assessment or embedding.

| Library | CPU FRiP | Default nvichip FRiP | nvichip peaks | CPU peaks |
|---|---:|---:|---:|---:|
| Single-end | 9.2260% | 9.2276% | 30,194 | 30,187 |
| Paired-end | 0.0462% | 0.0449% | 31 | 31 |

The paired sample falls below ToLC's relaxed FRiP threshold of 0.1% and its embedding minimum of 200 peaks in both workflows. Agreement on these 31 peaks says little about other libraries.

## Earlier peaks-only benchmarks

We tested two mouse libraries used in development. Both nvichip binaries came from public checkouts built with Ubuntu 22.04 libraries for the same RTX 4090. We alternated the builds and reversed their order each round. Each GPU column gives the median of four runs.

| Input | CPU workflow | Earlier `7fbed24` | Reviewed `7cd8114` | CPU / reviewed | Peak Jaccard |
|---|---:|---:|---:|---:|---:|
| 29,291,220 single-end reads | 503.812 s | 5.813 s | 5.958 s | 84.6× | 99.79% |
| 9,442,493 read pairs | 1,377.713 s | 19.522 s | 19.665 s | 70.1× | 98.38% |

Median wall time rose 2.5% for single-end reads and 0.7% for pairs. Variation between runs exceeded both differences. GPU utilization was 93% to 100% immediately before launch.

The [16 timed runs](docs/benchmark-runs.csv) include execution order, wall time, stage times, starting GPU load and SHA-256 hashes of the peak files. Input decoding overlaps index loading and alignment, so the stage times do not add up to wall time.

Each GPU run started a fresh process, loaded the GRCm39 index, decoded gzipped FASTQ, aligned reads, marked duplicates, filtered fragments, estimated single-end fragment length when needed and wrote peaks. Files could be in the OS cache. For each input, all four reviewed runs produced the same peak file as a separate run with quality reports.

Speedup divides one recorded CPU workflow time on a Core i9-14900KF by the reviewed GPU median. The CPU workflow wrote intermediate alignments and quality reports and included container overhead. The GPU used `run --peaks-only` and kept fragments in memory. Both timings exclude downloads, raw read selection, trimming and index construction. These comparisons measure whole workflows. They do not establish biological accuracy or predict performance on another machine.

### Why earlier times differed

For the previous version, separate sessions suggested a large gap between a development build and a public checkout. Both used the same FASTQ decompression library and all 62 GPU functions had identical machine instructions. When we alternated the binaries on the same inputs, the gap largely disappeared.

| Earlier comparison | Single-end median | Paired-end median |
|---|---:|---:|
| Development, separate session | 4.45 s | 6.27 s |
| Public `7fbed24`, separate session | 5.85 s | 10.94 s |
| Development, eight alternating runs | 5.02 s | 6.56 s |
| Public `7fbed24`, eight alternating runs | 4.87 s | 6.38 s |

Every peak file matched between those two builds. Load varied during the tests. For example, the earlier public binary took 5.98 to 7.24 s on pairs during the alternating runs. Use timings from the same session to compare revisions.

The reviewed build reuses the buffers for seed hits and extension jobs during mate rescue. At the default batch of 262,144 pairs with `--very-sensitive`, this saves 120 MiB of GPU allocations relative to `7fbed24`. The total memory requirement also depends on the index, input lengths and library size.

### Inputs and reference settings

Both runs used the same nuclear contig list, effective genome size of 2,654,605,484 bases, MAPQ cutoff of 30 and q-value cutoff of 0.01. Each CPU total sums successful stage wall times. Tools that ran concurrently within a stage count once.

| Stage | Single-end | Paired-end |
|---|---:|---:|
| Alignment and samtools | 323.061 s | 1,213.833 s |
| Filtering | 22.016 s | 66.757 s |
| Fragment length estimation | 4.161 s | Uses observed fragments |
| Peak calling and output | 154.574 s | 97.123 s |
| **Through peaks** | **503.812 s** | **1,377.713 s** |
| QC measurement | 3.681 s | 21.040 s |
| **Through QC** | **507.493 s** | **1,398.753 s** |

- **Single-end** used the full 50-base SRR2922261 library, LIB002455. Both runs used the same artefact mask. nvichip estimated the fragment length without a supplied value.
- **Paired-end** used SRR6267315, LIB002300, an H3K27ac library. Tree of Life sampled 10 million of 26,973,935 raw pairs with seed 42. Repeating the selection and fastp trimming reproduced both production gzip files by SHA-256. Bowtie2 ran with 14 threads. Both aligners used `--very-sensitive`. Neither caller applied a mask.

### What matched

Base-pair Jaccard divides the intersection of covered bases by their union. The calculation merges overlaps on each contig first. An exact interval has the same contig, start and end. Precision is the share of GPU peaks that overlap a reference peak by at least one base. Recall is the share of reference peaks that overlap a GPU peak. The comparison script reports `null` for a zero denominator, including Jaccard when both files are empty.

| Input | GPU peaks | CPU peaks | Exact intervals | Precision | Recall | Shared bases | Union bases |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-end | 30,194 | 30,187 | 29,386 | 99.87% | 99.89% | 14,913,932 | 14,945,176 |
| Paired-end | 31 | 31 | 15 | 100% | 100% | 11,552 | 11,742 |

The paired run retained 6,061,418 GPU fragments and 6,040,567 CPU fragments. Every reference peak overlapped a GPU peak. Sixteen had different boundaries. This library yielded just 31 peaks, so a few bases can shift the score. Compared with `7fbed24`, the new mate search changed five paired intervals. Jaccard fell from 98.47% to 98.38%. The single-end file stayed identical.

## Paired-end refinement

[Refinement](docs/usage.md#refine-paired-end-peaks) is optional. Bowtie2 2.5.5 realigned every mapped pair overlapping the padded preliminary peaks, including weak placements and duplicates. The 10 kb local background window added 5 kb on each side. This covered 999,696 of 9,442,493 pairs (10.59%). Unmapped pairs and pairs placed outside those regions stayed unchanged. The reference peaks were used only for evaluation.

| Mode | Peaks and QC | CPU / nvichip | Filtered pairs | Shared / union bases | Jaccard | FRiP |
|---|---:|---:|---:|---:|---:|---:|
| Default | 12.99 s | 107.7× | 6,061,923 | 11,552 / 11,741 | 98.39% | 0.0449% |
| `--refine-peaks` | 197.48 s | 7.1× | 6,061,867 | 11,683 / 11,699 | 99.86% | 0.0461% |

These [two runs](docs/refinement-runs.csv) used the same trimmed SRR6267315 files, `--very-sensitive -p 14` and the 1,398.753 s CPU comparison through QC. We timed each mode once in this session. GPU load was 70% before the default run and 93% before refinement. The second pass took 184.35 s.

### What a boundary difference changes

Both modes found all 31 reference peaks, with one overlapping call per reference interval. We compared the absolute start and end differences across 62 boundaries. Exact intervals require both boundaries to match. An exact summit requires the same contig and genomic position, computed as the start plus the narrowPeak summit offset.

| Mode | Exact intervals | Ends within 1 bp | Mean shift | Max shift | Exact summits | Same fragment count |
|---|---:|---:|---:|---:|---:|---:|
| Default | 15/31 | 43/62 | 3.05 bp | 36 bp | 26/31 | 17/31 |
| `--refine-peaks` | 27/31 | 58/62 | 0.26 bp | 6 bp | 29/31 | 24/31 |

The median reference peak spanned 296 bp. By default, 36 of 62 boundaries matched exactly and 52 were within 5 bp. Of the 16 intervals with different boundaries, 11 kept the same summit. The other five summits moved 33, 103, 123, 155 and 475 bp. In the largest case the edges moved at most 7 bp. Both remaining summit differences after refinement (40 and 103 bp) occurred in intervals with exact boundaries.

ToLC centers a 1,152 bp sequence window on each narrow-peak summit. A boundary shift alone leaves that window unchanged. A summit shift can change the input sequence. Per-peak counts also depend on which fragments passed the filters. The paired library had too few peaks to enter embedding. In the larger single-end sample, 993 of the 1,000 highest-ranked summit coordinates were shared when ranking by narrowPeak column 8 and breaking ties by row order. Neither comparison measures downstream prediction accuracy.

## Alignment against known origins

The [simulation](tests/check_pair_origins.py) scores each aligner against the original genomic positions. We sampled uniform positions on GRCm39 and rejected incomplete fragments and those containing ambiguous bases. Fragment lengths ranged from 180 to 350 bp. We randomized mate order, introduced independent substitutions at 0.5% per base and assigned Phred 23 qualities. Both tools used `--very-sensitive --no-mixed --no-discordant --reorder -X 500`. We required proper pairs with MAPQ at least 30 on both mates, before duplicate removal. Both mates had to match their source contig, start and strand.

In repeats, one mate can have too many exact matches for nvichip to check them all. On a perfect tie the search now starts from the other mate and checks additional perfect placements for competing pairs. If both lists are incomplete, a perfect pair receives MAPQ 1.

After development we tested [six fresh sets of 100,000 pairs](docs/pair-origins.csv), three for each read length. Each aligner saw the same reads in the same order. The prior build used the search from `b0f8df6`.

| Test | Aligner | Correct pairs retained | Incorrect pairs retained | Rejected or unmapped |
|---|---|---:|---:|---:|
| 2×150 bp | nvichip, prior | 253,305 | 8 | 46,687 |
| | nvichip, current | 253,322 | 4 | 46,674 |
| | Bowtie2 2.5.5 | 252,534 | 0 | 47,466 |
| 2×50 bp | nvichip, prior | 258,977 | 339 | 40,684 |
| | nvichip, current | 259,005 | 213 | 40,782 |
| | Bowtie2 2.5.5 | 257,315 | 214 | 42,471 |

Across 600,000 pairs the update reduced incorrect placements from 347 to 217 and retained 45 more correct pairs. Compared with Bowtie2, nvichip retained 2,478 more correct pairs and three more incorrect ones. The difference in errors is too small to establish a precision advantage for either aligner. This test uses one MAPQ cutoff and includes no indels, sample-specific variants or ChIP enrichment. It cannot establish which method gives better biological peaks.

To repeat this check, install `pysam` and supply a FASTA with its `.fai` and matching Bowtie2 index. Add `--prior-binary /path/to/older/nvichip` to include another nvichip build.

```bash
for seed in 20261220 20261221 20261222; do
  python3 tests/check_pair_origins.py --fasta genome.fa -x index/genome --seed "$seed" --read-length 150
  python3 tests/check_pair_origins.py --fasta genome.fa -x index/genome --seed "$((seed + 3))" --read-length 50
done
```

## Paired alignment on real reads

On the first 200,000 trimmed pairs from SRR6267315, nvichip and Bowtie2 2.5.5 agreed on 99.40% of filter decisions. Only nvichip accepted 888 pairs and only Bowtie2 accepted 318. Of the 148,437 pairs both accepted, 148,435 matched in position and strand and 148,334 also matched in CIGAR. We used the settings and MAPQ cutoff above with `-u 200000` and [compared primary records](tests/compare_pairs.py) by read name and input order.

### Earlier paired comparisons

We ran Bowtie2 2.5.5 and builds `7fbed24` and `7cd8114` on a different set of 200,000 GRCm39 read pairs with the same filter.

| Pair count | Earlier build | Reviewed build |
|---|---:|---:|
| Only nvichip passed | 773 | 710 |
| Only Bowtie2 passed | 248 | 244 |
| Both passed | 130,852 | 130,856 |
| Both passed with identical positions and strands | 130,850 | 130,854 |
| Both passed with identical positions, strands and CIGARs | 130,764 | 130,768 |

The two tools agreed on the filter decision for 99.52% of the 200,000 pairs, up from 99.49%. This includes pairs rejected by both. The search can still miss competing placements in repeats. Better agreement on read filtering does not guarantee closer peak boundaries.

### Paired fragments after filtering

On a separate subset of 1,430,832 pairs from SRR6267315, we used `--sensitive` and compared filtered fragments because the subset yielded only one peak. Fragment Jaccard rose from 99.08% to 99.16%. The reviewed build and the Bowtie2 workflow shared 810,239 of 817,108 distinct fragments. The [fragment comparison](tests/compare_fragments.py) uses contig, start, footprint and first-read strand. It ignores read names and duplicate multiplicity.

### Earlier measurements

Before the fragment length and paired search changes, the same peak-only tests took 4.73 s and 8.95 s by median. Base-pair Jaccard was 93.34% and 84.05%. The earlier paired run recovered 26 of 31 peaks.

## Single-end fragment length

A 5 bp change in extension can affect thousands of boundaries. LIB002455 had nearly tied peaks in the sampled strand correlation curve at 165 and 195 bp. The full curve peaked at 200 bp. The automatic check selected 205 bp, which reproduced the peak file from an explicit `--extsize 205` run.

| Setting on LIB002455 | Length | Exact intervals | Peak Jaccard |
|---|---:|---:|---:|
| Explicit 15 million read sample | 165 bp | 148 | 78.26% |
| Strongest full-depth mode | 200 bp | 2,271 | 93.34% |
| Automatic recheck | 205 bp | 29,386 | 99.79% |
| Identical CPU-filtered fragments and automatic length | 205 bp | 30,187 | 100% |

For narrow FASTQ calls, nvichip checks the full library if the two strongest sampled modes differ by at most 1% of peak height above background. It compares lags on each contig and weights them by tag count. A sampled lag stays if its loss is within both 1% of peak height and one estimated standard error. When the full curve still has a near tie and the sample lacks support, nvichip picks the longest contiguous supported lag on the declining side of the strongest mode. This is a heuristic.

The metrics fields `spp.initial_estimate_bp`, `spp.estimates_bp[0]` and `spp.fragment_length_bp` record the initial sample, raw mode and selected extension. An explicit `--extsize` or `--spp-cap`, standalone SPP and broad calls bypass the recheck. On five other filtered libraries, replaying the rule preserved the sampled estimates of 195, 155, 190, 160 and 180 bp.

## Peak calling on identical filtered fragments

This check removes alignment and filtering differences. Both callers used the same `calling.npz` fragments and recorded settings. We compared every field in the raw peak rows, including names, printed scores and summit offsets. The reference combines retained and masked peaks. The last column compares total and duplicate fragment counts for each retained interval.

| Library | Layout and peak type | Exact peak rows | Matching count rows |
|---|---|---:|---:|
| Mouse LIB002455 | Single-end narrow | 30,777 / 30,777 | 30,187 / 30,187 |
| Mouse LIB002335 | Single-end narrow | 10,987 / 10,987 | 10,760 / 10,760 |
| Pig LIB003678 | Single-end broad | 63,675 / 63,675 | 63,675 / 63,675 |
| Mouse LIB003726 | Paired-end broad | 68,373 / 68,373 | 67,450 / 67,450 |
| Mouse LIB003715 | Paired-end narrow | 174,393 / 174,393 | 172,139 / 172,139 |
| **Total** | | **348,205 / 348,205** | **344,211 / 344,211** |

We also compared `macs3 callpeak` against MACS3 3.0.4 on 60 synthetic BED and BEDPE cases. They produced identical peak rows on 53 valid cases. Both rejected the other seven for invalid background windows. The cases covered duplicate limits, treatment and control scaling, narrow and broad calls, shifts, gaps and cutoffs.

## Run the checks

The regression tests use synthetic inputs. The alignment test needs `bowtie2-build`. Refinement tests need HTSlib and `bowtie2` on `PATH`. Run them in the repository with Python 3.

```bash
make test-host
make -j4 test
python3 tests/align_regression.py
```

To compare your own libraries, match the reference index, contigs, duplicate policy, effective genome size, mask and cutoffs. Replace the example paths and genome size. Run each timing in a fresh directory without `--profile` or alignment exports. For the QC comparison, omit `--peaks-only` and repeat the paired command with `--refine-peaks`. The [peak comparison](tests/compare_peaks.py) reads plain or gzipped narrowPeak, broadPeak and BED files.

```bash
/usr/bin/time -f '%e' ./build/nvichip run -x genome -U reads.fq.gz \
  --calling-contigs contigs.txt -g 2654605484 --mask mask.bed.gz --peaks-only -o single
/usr/bin/time -f '%e' ./build/nvichip run -x genome -1 r1.fq.gz -2 r2.fq.gz \
  --very-sensitive -p 14 --calling-contigs contigs.txt -g 2654605484 --peaks-only -o paired
python3 tests/compare_peaks.py paired/peaks.narrowPeak reference/peaks.narrowPeak
/usr/bin/time -f '%e' ./build/nvichip run -x genome -1 r1.fq.gz -2 r2.fq.gz \
  --very-sensitive -p 14 --calling-contigs contigs.txt -g 2654605484 --peaks-only --refine-peaks -o refined
python3 tests/compare_peaks.py refined/peaks.narrowPeak reference/peaks.narrowPeak
python3 tests/bench_revisions.py --baseline /path/to/previous/nvichip --repeats 4 \
  run -x genome -1 r1.fq.gz -2 r2.fq.gz --very-sensitive --peaks-only
```

To check mapping quality, keep unmapped pairs and write SAM files in input order. The [pair comparison](tests/compare_pairs.py) reads adjacent primary mates and counts disagreements at the selected threshold.

```bash
args=(-x genome -1 r1.fq.gz -2 r2.fq.gz --very-sensitive --no-mixed --no-discordant --reorder -X 500)
bowtie2 "${args[@]}" -p 12 -S reference.sam
./build/nvichip bowtie2 "${args[@]}" -S candidate.sam
python3 tests/compare_pairs.py candidate.sam reference.sam --min-mapq 30
```

The repository excludes FASTQ, reference indexes and production outputs. The five-library check requires the corresponding Tree of Life cache under `TOLC_ROOT`. Strict mode reports an error if a library is missing or any peak row or retained count differs.

```bash
TOLC_ROOT=/path/to/tree-of-life-clock python3 tests/validate_and_bench.py --part macs3 --strict
```
