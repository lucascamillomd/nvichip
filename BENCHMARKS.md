# Performance and agreement

## FASTQ to peaks

We built commit `7fbed24` from a public clone with Ubuntu 22.04 libraries. We compared it with a recorded Bowtie2, samtools and MACS3 workflow on two mouse libraries used in development. These comparisons measure agreement on those inputs. They do not establish biological accuracy or predict a speedup on another machine.

| Trimmed input | CPU wall time | Three GPU runs in seconds | GPU median | Speedup | Peak Jaccard |
|---|---:|---|---:|---:|---:|
| 29,291,220 single-end reads | 503.812 s | 5.85, 5.67, 7.80 | 5.85 s | 86.1× | 99.79% |
| 9,442,493 read pairs | 1,377.703 s | 10.28, 10.94, 12.66 | 10.94 s | 125.9× | 98.47% |

We used a Core i9-14900KF and a shared RTX 4090. Each GPU run started a fresh process, loaded the GRCm39 index, decoded gzipped FASTQ, aligned reads, marked duplicates, filtered fragments, estimated single-end length when needed, called peaks and wrote the retained file. Files could be in the OS cache. All three repeats produced identical peak files per input. We also checked the retained file against a full run with quality metrics.

The speedup divides one recorded CPU workflow time by the median GPU time. The CPU workflow wrote intermediate alignments and quality reports and included container overhead. The GPU used `run --peaks-only` and kept fragments in memory. Both timings exclude downloads, raw read selection, trimming and index construction. These ratios apply to the workflows as run. They do not measure an isolated alignment or peak calling kernel.

### Other builds and GPU load

GPU utilization immediately before the six launches above ranged from 1% to 69%. In an earlier development build, single-end runs took 4.51, 4.45 and 4.45 s (median speedup 113.2×). Paired runs took 6.33, 6.27 and 6.16 s (219.7×). All six peak files from the public checkout matched the development files byte for byte.

On the first public build, `09e5ec9`, we alternated peak-only runs with runs that also produced overlap counts, strand correlation diagnostics when applicable and quality metrics. All twelve outputs matched the corresponding retained peak file. GPU utilization immediately before nine of these twelve launches was at least 97%. Machine load and build dependencies varied across series, so the timings cannot isolate the effect of code changes.

| Input and output | Times in seconds | Median | CPU time divided by median |
|---|---|---:|---:|
| Single-end, peaks only | 4.81, 4.69, 4.74 | 4.74 s | 106.3× |
| Single-end, counts and quality reports | 6.25, 6.42, 6.41 | 6.41 s | 78.6× |
| Paired-end, peaks only | 13.59, 14.80, 14.62 | 14.62 s | 94.2× |
| Paired-end, counts and quality reports | 14.90, 14.76, 14.93 | 14.90 s | 92.5× |

The full GPU runs still skipped SAM and BAM export. For a library that needs intermediate alignments, time the export with the storage and compression settings you plan to use.

In a separate check, we alternated three peak-only runs of the development build and `09e5ec9` on the same machine. Median times were 4.84 and 4.91 s for single-end reads and 14.64 and 14.56 s for paired reads. All peak intervals matched between builds.

### Inputs and reference settings

Both runs used the same nuclear contig list, effective genome size of 2,654,605,484 bases, MAPQ cutoff of 30 and q-value cutoff of 0.01. Each CPU total sums successful stage wall times. Tools that ran concurrently within a stage count once.

| Stage | Single-end | Paired-end |
|---|---:|---:|
| Alignment and samtools | 323.061 s | 1,213.833 s |
| Filtering | 22.016 s | 66.757 s |
| Fragment length estimation | 4.161 s | Uses observed fragments |
| Peak calling and output | 154.574 s | 97.113 s |

- **Single-end** used the full 50-base SRR2922261 library, LIB002455. Both runs used the same artefact mask. nvichip estimated the fragment length without a supplied value.
- **Paired-end** used SRR6267315, LIB002300, an H3K27ac library. Tree of Life sampled 10 million of 26,973,935 raw pairs with seed 42. Repeating the selection and fastp trimming reproduced both production gzip files by SHA-256. Bowtie2 ran with 14 threads. Both aligners used `--very-sensitive`. Neither caller applied a mask.

### What matched

Base-pair Jaccard divides the intersection of covered bases by their union. The calculation merges overlaps on each contig first. An exact interval has the same contig, start and end. Precision is the share of GPU peaks that overlap a reference peak by at least one base. Recall is the share of reference peaks that overlap a GPU peak. The comparison script reports `null` for a zero denominator, including Jaccard when both files are empty.

| Input | GPU peaks | CPU peaks | Exact intervals | Precision | Recall | Shared bases | Union bases |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-end | 30,194 | 30,187 | 29,386 | 99.87% | 99.89% | 14,913,932 | 14,945,176 |
| Paired-end | 31 | 31 | 15 | 100% | 100% | 11,558 | 11,737 |

The paired run retained 6,064,459 GPU fragments and 6,040,567 CPU fragments. All 31 peaks overlapped, but 16 had different boundaries. The paired dataset has too few calls to generalize to other libraries. Check independent libraries and your reference settings before changing a production workflow.

### Earlier measurements

Before the fragment length and paired search changes, the same peak-only tests took 4.73 s and 8.95 s by median. Base-pair Jaccard was 93.34% and 84.05%. The earlier paired run recovered 26 of 31 peaks.

Short runs spend a larger fraction of time loading the index. In an earlier test on 1,430,832 pairs from SRR6267315, the CPU took 164.461 s and the GPU median was 2.03 s. This subset yielded one peak. Its filtered-fragment Jaccard was 99.08% after the paired search changes. The [fragment comparison](tests/compare_fragments.py) uses sets of contig, start, footprint and first-read strand after filtering. It ignores read names and duplicate multiplicity.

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

## Run the checks

The regression tests use synthetic inputs. The alignment test needs `bowtie2-build`. Run them in the repository with Python 3.

```bash
make test-host
make -j4 test
python3 tests/align_regression.py
```

To compare your own libraries, match the reference index, contigs, duplicate policy, effective genome size, mask and cutoffs. Replace the example paths and genome size. Run each timing in a fresh directory without `--profile` or alignment exports. The [peak comparison](tests/compare_peaks.py) reads plain or gzipped narrowPeak, broadPeak and BED files.

```bash
/usr/bin/time -f '%e' ./build/nvichip run -x genome -U reads.fq.gz \
  --calling-contigs contigs.txt -g 2654605484 --mask mask.bed.gz --peaks-only -o single
/usr/bin/time -f '%e' ./build/nvichip run -x genome -1 r1.fq.gz -2 r2.fq.gz \
  --very-sensitive --calling-contigs contigs.txt -g 2654605484 --peaks-only -o paired
python3 tests/compare_peaks.py paired/peaks.narrowPeak reference/peaks.narrowPeak
python3 tests/bench_revisions.py --baseline /path/to/previous/nvichip --repeats 3 \
  run -x genome -1 r1.fq.gz -2 r2.fq.gz --very-sensitive --peaks-only
```

The repository excludes FASTQ, reference indexes and production outputs. The five-library check requires the corresponding Tree of Life cache under `TOLC_ROOT`. Strict mode reports an error if a library is missing or any peak row or retained count differs.

```bash
TOLC_ROOT=/path/to/tree-of-life-clock python3 tests/validate_and_bench.py --part macs3 --strict
```
