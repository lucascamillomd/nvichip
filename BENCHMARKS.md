# Performance and agreement

## Peaks and QC from trimmed FASTQ

We tested two mouse libraries on an RTX 4090 (24 GB) and a Core i9-14900KF (24 cores, 32 threads) with 64 GiB of RAM, Ubuntu 22.04 under WSL 2. Both libraries were used during development. Each comparison starts with identical trimmed, gzipped FASTQ files and a prebuilt GRCm39 index. It excludes downloading, sampling raw reads, trimming and building the index.

| Input and mode | nvichip peaks only | nvichip with QC | CPU with QC | Speedup with QC | Using earlier CPU stages¹ |
|---|---:|---:|---:|---:|---:|
| Single-end, default | 4.51 s | 4.51 s | 507.493 s | 112.6× | 111.8× |
| Paired-end, default | 13.05 s | 13.04 s | 1,398.753 s | 107.3× | 105.7× |
| Paired-end, `--refine-peaks=gpu` | — | 15.34 s | 1,398.753 s | 91.2× | 89.8× |
| Paired-end, `--refine-peaks` | — | 19.34 s | 1,398.753 s | 72.3× | 71.2× |

¹ The last column divides the [CPU time through peak calling](#inputs-and-reference-settings) by the nvichip time with QC. The speedup column includes the CPU's separate QC stage. We checked the paired-end peak-calling log and corrected its time from 97.113 to 97.123 s.

We timed both output options for the default modes. Median times differed by less than 0.01 s in each case, well within the variation between runs. The two refinement modes were timed with QC only in this session.

The [24 timed runs](docs/qc-runs.csv) record process wall time, launch order, starting GPU load and SHA-256 checksums. Each nvichip time is the median of four fresh processes, reversing the order each round. The files may have been in the OS cache. The starting GPU load ranged from 69% to 99%. We built with HTSlib 1.20 and libdeflate 1.22. Paired runs used `--very-sensitive -p 14`. The Bowtie2 recheck used 2.5.5.

The default `run` writes peaks, `metrics.json` and `per_peak_counts.tsv`. The QC run also writes any masked peaks. It includes alignment rate, usable and duplicate counts, library complexity (NRF, PBC1 and PBC2), peak counts, fraction of reads in peaks (FRiP) and strand correlation for the single-end sample. It writes no SAM or BAM. For both libraries, `--peaks-only` produced the same retained peaks as the default. In all four modes, the GPU overlap counts, per-peak files and non-timing QC fields matched the previous host calculation.

The CPU comparison uses one recorded Tree of Life Clock (ToLC) workflow per library. We summed successful stage times through `measure_qc`, including alignment files and container overhead. The CPU also measures fragment sizes and coverage by genomic region. nvichip does not produce ToLC's `measurements.json` or `peak_bundle.json`. These ratios compare the two workflows through their respective QC outputs. Neither includes downstream assessment or embedding.

| Library | CPU FRiP | Default nvichip FRiP | nvichip peaks | CPU peaks |
|---|---:|---:|---:|---:|
| Single-end | 9.2260% | 9.2276% | 30,194 | 30,187 |
| Paired-end | 0.0462% | 0.0450% | 31 | 31 |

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

### Paired-end refinement

On the same 9,442,493 pairs from SRR6267315, we tested [GPU and Bowtie2 refinement](docs/usage.md#refine-paired-end-peaks). nvichip selected regions from its own preliminary calls. The reference peak file was used only for evaluation. All four modes produced 31 peaks with a one-to-one overlap against the reference, so we could measure the absolute difference at each of 62 endpoints.

| Mode | Pairs rechecked | Both ends exact | Starts exact | Ends exact | Within 1 bp | Mean difference | Largest difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU only | 0 | 15/31 | 16/31 | 20/31 | 43/62 | 3.06 bp | 36 bp |
| `--refine-peaks=gpu` | 34,101 | 16/31 | 18/31 | 22/31 | 45/62 | 2.66 bp | 36 bp |
| `--refine-peaks` | 34,101 | 25/31 | 27/31 | 25/31 | 56/62 | 0.48 bp | 12 bp |
| `--refine-peaks=all` | 999,702 | 27/31 | 27/31 | 29/31 | 58/62 | 0.26 bp | 6 bp |

Both selective modes rechecked 0.36% of the library. The GPU kept its index loaded and looked for competitors to exact and directly paired hits. It retained 6,061,405 pairs. The peaks shared 11,574 of 11,739 bases with the reference (98.59% Jaccard). See the [QC timings](#peaks-and-qc-from-trimmed-fastq) for this mode. The earlier peaks-only session below tested the two Bowtie2 modes.

| Mode | Filtered pairs | Shared bases | Union bases | Jaccard | Wall time | CPU workflow / wall time |
|---|---:|---:|---:|---:|---:|---:|
| GPU only | 6,061,418 | 11,552 | 11,742 | 98.38% | 12.91 s | 106.7× |
| `--refine-peaks` | 6,061,325 | 11,668 | 11,698 | 99.74% | 20.09 s | 68.6× |
| `--refine-peaks=all` | 6,061,342 | 11,683 | 11,699 | 99.86% | 213.94 s | 6.4× |

We timed this comparison in a separate session on the same Core i9-14900KF and RTX 4090 with `--very-sensitive -p 14 --peaks-only`. The first two rows are medians of [four runs each](docs/refinement-runs.csv), reversing order each round. GPU load before launch ranged from 68% to 97%. Each mode produced identical peak files each time. The last row is one run with 71% starting load. Ratios use the recorded 1,377.713 s CPU workflow through peak calling.

Bowtie2 2.5.5 realigned the selected pairs against the full index. The 10 kb local background window extended the search 5 kb on either side of each preliminary peak. Rechecking just 0.36% of pairs added 7.18 s to the median time. The cost can grow substantially on libraries with more peaks. Four intervals still differed even after rechecking all nearby pairs. Reads unmapped or placed elsewhere on the first pass are outside this search. These 31 peaks are a development example, too few to estimate agreement on new libraries.

### Paired alignment before filtering

We ran Bowtie2 2.5.5 and both nvichip builds on the same 200,000 GRCm39 read pairs. We used `--very-sensitive --no-mixed --no-discordant --reorder -X 500`. Both mates must map as a proper pair with MAPQ at least 30 to pass. We matched primary records by read name and input order before duplicate removal.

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

Selective refinement rechecked 168 pairs on this subset. The single peak's end moved 30 bp to match the reference exactly. The number of shared fragments rose to 810,241, leaving fragment Jaccard at 99.16% after rounding.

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

The regression tests use synthetic inputs. The alignment test needs `bowtie2-build`. The GPU refinement tests also run on a minimal build. The Bowtie2 refinement cases require HTSlib and `bowtie2` on `PATH`. Run them in the repository with Python 3.

```bash
make test-host
make -j4 test
python3 tests/align_regression.py
```

To compare your own libraries, match the reference index, contigs, duplicate policy, effective genome size, mask and cutoffs. Replace the example paths and genome size. Run each timing in a fresh directory without `--profile` or alignment exports. For the QC comparison, omit `--peaks-only` and repeat the paired command with `--refine-peaks=gpu` and `--refine-peaks`. The [peak comparison](tests/compare_peaks.py) reads plain or gzipped narrowPeak, broadPeak and BED files.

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
