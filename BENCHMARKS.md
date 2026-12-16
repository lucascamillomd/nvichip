# Performance and agreement

## Native in-process FASTQ trimming

We compared built-in [`--trim`](docs/usage.md#trim-raw-reads) (fastp 1.3.6-compatible in-process trimming, validation and QC reporting) with the file-based baseline (`fastp 1.3.6 --thread 8 --compression 1` followed by the same `nvichip` executable on the trimmed gzip files). All runs used the same four inputs, non-mitochondrial calling contigs, genome sizes, CPU affinity (logical CPUs 22–29 on a Core i9-14900KF) and RTX 4090 as the earlier streaming comparison.

| Input | Files | Native `--trim` | Speedup vs files | Speedup vs PR #11 stream¹ | CPU seconds, files / native | Peak RSS MiB, files / native | Peak GPU MiB, files / native | Temporary FASTQ MiB saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mouse, 1.5M raw pairs | 10.75 s | 2.36 s | 4.56× (78.0%) | 3.33× | 47.89 / 6.76 | 1,314 / 1,480 | 4,796 / 5,848 | 255.0 |
| Mouse, 1.5M raw R1 reads | 6.29 s | 1.58 s | 3.99× (74.9%) | 2.78× | 26.23 / 3.75 | 1,248 / 1,006 | 4,936 / 5,968 | 118.5 |
| Dog, 2M archived single reads | 6.18 s | 1.18 s | 5.25× (80.9%) | 4.64× | 13.18 / 2.35 | 1,195 / 611 | 4,700 / 5,742 | 64.8 |
| Fly, 9.94M archived pairs | 21.26 s | 3.31 s | 6.42× (84.4%) | 5.11× | 78.33 / 11.42 | 1,223 / 1,103 | 3,078 / 4,120 | 732.1 |

¹ Compares against the earlier [PR #11 external-fastp stream medians](docs/fastp-runs.csv) (`7.87 s`, `4.39 s`, `5.47 s`, `16.92 s`), measured in a separate session on the same machine and affinity.

The [individual runs](docs/native-trim-runs.csv) warmed up both paths and measured four alternating rounds per input (`file` first in rounds 1 and 4, `native` first in rounds 2 and 3), checking NVML compute apps to ensure no competing GPU job ran during any timed round. Times are medians; memory columns report the highest 40 ms sample. Device-wide VRAM started at 1,136–1,144 MiB.

### Why native trimming is 4.0×–6.4× faster

1. **Single-pass input and direct `ReadBatch` encoding**: Eliminates external `fastp`'s repeated input scans, pipe serialization, compressed intermediate FASTQ and redundant raw-validation pass. Single-member `.fq.gz` files decode once via `libdeflate` with `MAP_POPULATE` and incremental `MADV_DONTNEED`; multi-member gzip files decode in parallel 16 MiB batches with an AVX2 header finder and fused parallel AVX2 newline indexing.
2. **Exact algorithmic and SIMD acceleration**: Auto-adapter detection uses a pigeonhole 8-mer index over all 234 known adapters (exact for `floor(cmplen/16)` mismatches) and a single-pass parallel `NucTree` scan for de novo 10-mer seeds. Overlap analysis checks negative read-through offsets first on the 7/8 of pairs not sampled for insert size, verifying forward precedence only on a hit. Adapter matching uses AVX2 and a bit-parallel exact equivalent of `fastp 1.3.6`'s 1-indel scan. Base validation, Q15/Q20/Q30/GC/N counting and duplication hashing are fused and AVX2-vectorized.
3. **Two-phase GPU duplication Bloom filter**: Moves `fastp`'s 1 GiB 2-table (`2 × 2³²`-bit) duplication Bloom filter onto GPU VRAM (~1,040 MiB additional peak VRAM, released before peak calling and SPP, with automatic CPU fallback when `< 6 GiB` VRAM is free). A two-phase kernel split eliminates same-batch relaxed-memory races between identical reads and removes ~1 GiB of host RSS.
4. **Faster index upload and host transfers**: `Bt2Index::load` streams `.bt2` files into pinned double buffers with 4-thread `pread` overlapped with 12-mer LUT construction and maps `.4.bt2` lazily for SAM export only; `DeviceReads::upload` stages through pinned double buffers; `ReadBatch` uses default-initialized POD buffers to avoid single-threaded zero-fills.

### Scientific agreement and provenance

Across all four datasets (26,214,354 retained reads, 1,711,082,565 bases) and synthetic SE/PE/poly-G/Mint-ChIP/explicit-adapter suites:

* Every retained read matched pinned `fastp 1.3.6 --thread 8` in order, normalized name, sequence, quality string, mate assignment and duplicate-selection quality sum (0 mismatches).
* Every `fastp.json` scientific metric matched exactly: `summary.before_filtering`, `summary.after_filtering`, `filtering_result`, `singletons_discarded`, `adapter_cutting.{adapter_trimmed_reads,adapter_trimmed_bases,read1_adapter_sequence,read2_adapter_sequence}`, and the full 512-bin `insert_size` histogram (peak `192` on mouse PE, `50` on fly PE, `155` on Mint-ChIP prefixes).
* `duplication.rate` matched `fastp 1.3.6` within `3 × 10⁻⁶` and was completely deterministic across all four measured rounds (`0.136777` mouse PE, `0.194751` mouse R1, `0.23543` dog SE, `0.0576609` fly PE).
* Every timed round produced byte-identical peak files (`1` mouse peak, `27,873` dog broad peaks, `16,431` fly narrow peaks), byte-identical `per_peak_counts.tsv`, identical non-timing `metrics.json` fields (`815,447` / `859,164` / `1,381,568` / `7,276,951` usable fragments), and identical ToLC QC tier outcomes (`strict` on fly).
* Native reports explicitly record `"trimmer": "nvichip"`, `"fastp_compat_version": "1.3.6"` and `"summary.fastp_version": "nvichip-2.0"` so provenance is never conflated with an external `fastp` binary.

## Streaming raw FASTQ through fastp

We compared [streaming](docs/usage.md#trim-raw-reads) with writing compressed FASTQ between fastp and nvichip. Both paths used the same native fastp 1.3.6 and nvichip executables. Streaming overlapped trimming and raw input validation with index loading and GPU alignment.

| Input | Files | Stream | Time saved | CPU seconds, files / stream | Peak RSS MiB, files / stream | Temporary FASTQ MiB saved |
|---|---:|---:|---:|---:|---:|---:|
| Mouse, 1.5M raw pairs | 10.03 s | 7.87 s | 21.5% | 44.55 / 42.13 | 2,705 / 2,528 | 255.0 |
| Mouse, 1.5M raw R1 reads | 5.58 s | 4.39 s | 21.4% | 23.34 / 20.44 | 2,719 / 2,514 | 118.5 |
| Dog, 2M archived single reads | 6.08 s | 5.47 s | 10.0% | 12.49 / 11.33 | 2,216 / 2,200 | 64.8 |
| Fly, 9.94M archived pairs | 17.97 s | 16.92 s | 5.8% | 69.83 / 62.92 | 1,220 / 1,539 | 732.1 |

For raw mouse pairs, median times on the file path were 8.18 s in fastp and 1.79 s in nvichip. Streaming finished sooner in all 16 comparisons. Its extra validation pass reads the original files a second time. On the full fly library the overlapping processes used 319 MiB more peak host memory.

The [individual runs](docs/fastp-runs.csv) used an RTX 4090 and eight logical CPUs (22–29) on a Core i9-14900KF under WSL 2. Both process trees had the same CPU affinity. We warmed up both paths with files on local storage and measured four rounds per input. The file path ran first in rounds 1 and 4, the stream first in rounds 2 and 3. We paused for other GPU users, repeated interrupted trials and kept the completed runs across quiet periods. Times are medians and memory values are the highest samples.

The timer included fastp, index loading, alignment, duplicate removal, peak calling, reading both JSON reports and applying the Tree of Life Clock (ToLC) QC thresholds. It excluded downloading, building the index, scheduling and publication. The QC interpreter was already running. The file path omitted the extra scan to count discarded singletons. CPU time includes child processes. We sampled combined resident memory and device-wide NVML memory every 40 ms. Shared pages may count twice and sampling can miss short peaks. Device-wide usage started at 1,561 MiB and peaked at 5,353 MiB on both paths.

### Inputs and settings

* Mouse H3K27ac (SRR6267315, GRCm39) used the first 1.5 million raw 150 bp pairs, recompressed as one gzip member per mate. Of these, 1,430,817 pairs passed, with 418,542,139 bases, 44,001 discarded singletons and a 192 bp insert-size peak. We also used R1 alone as single-end input. fastp cut adapters from 129,193 single reads and retained 1,470,190.
* Dog H3K4me1 (ERR2731505, ROS_Cfam_1.0) used two million archived, previously trimmed 50 bp single reads. This measures a second pass with no reads removed.
* Fly H3K27ac (SRR20789460, BDGP6.54) used 9,941,265 archived, previously trimmed pairs. All passed, with a 50 bp insert-size peak and no singletons.

We built nvichip with CUDA 13.3 for SM 89 and libdeflate (1.22 headers, 1.10 runtime). The fastp executable came from the BioContainers image `quay.io/biocontainers/fastp@sha256:cbbe2402b6b6704df470d7d77dcb498eefd5bcd01f4c38be0ec69899e79ac134`. We ran it natively with eight workers, Phred 15, 40% unqualified bases, five Ns, a 35 bp minimum, automatic adapters and disabled poly-G. We used `--detect_adapter_for_pe` for pairs. The file path used gzip level 1 and separate uncompressed singleton files. The streaming path used `--fastp fastp --fastp-poly-g off`.

Both paths used `run --assay chip-seq --sensitive --end-to-end --min-mapq 30 --duplicate-policy remove --seed 42 -p 8 -q 0.01`, all non-mitochondrial calling contigs and no mask. Genome sizes were 2,654,605,484 for mouse, 2,384,195,665 for dog and 142,553,500 for fly. Pairs used `--fr --no-mixed --no-discordant -X 500 --batch-size 262144` and single reads used `--batch-size 524288`. Dog used `--broad --broad-cutoff 0.1 --broad-bg genome --broad-pileup fixed --extsize 2000`.

### Scientific agreement

Across the four inputs, we verified the normalized names, order, sequences, qualities, mates and duplicate-selection scores of 26,214,354 retained reads. Peak files and per-peak counts matched byte for byte, including 16,431 fly peaks and 27,873 dog peaks. All non-timing nvichip metrics and QC decisions matched. The mouse and dog subsets were below minimum depth. The fly library passed strict QC with 7,276,951 usable pairs. The same comparisons against nvichip 1.1 on the trimmed files also matched.

The fastp command line differs by construction. Of the original fastp statistics, only its duplication estimate varied across independent launches, for both layouts. Four file runs alone on the same dog input gave 0.235424 or 0.235425 with identical compressed reads. We separately captured the original fastp report for each streaming input and verified every field against the saved JSON. ToLC uses the duplicate fraction from alignments for QC.

### Cost of a GPU quality filter

A separate probe tested the Q15 and N limits on 262,144 raw 150 bp mouse R1 reads with adapter and poly-G trimming disabled. The CUDA and CPU decisions agreed with fastp on every read, retaining 258,059. Over 20 iterations after four warm-ups, the median kernel took 0.20 ms. Transferring the packed bases and qualities to the GPU and returning the mask brought that to 8.79 ms. The four-thread CPU filter took 5.32 ms. A simulated alignment upload took 18.56 ms while the filter ran in another CUDA stream, compared with 8.58 ms alone. This probe excludes parsing, packing, adapter detection and QC. The implementation keeps trimming on the CPU.

## Peaks and QC from trimmed FASTQ

We tested two mouse libraries on an RTX 4090 (24 GB) and a Core i9-14900KF (24 cores, 32 threads) with 64 GiB of RAM, Ubuntu 22.04 under WSL 2. Both libraries were used during development. Each comparison starts with identical trimmed, gzipped FASTQ files and a prebuilt GRCm39 index. It excludes downloading, sampling raw reads, trimming and building the index.

| Input and mode | nvichip peaks only | nvichip with QC | CPU with QC | Speedup with QC | Using earlier CPU stages¹ |
|---|---:|---:|---:|---:|---:|
| Single-end, default | 3.74 s | 3.70 s | 507.493 s | 137.2× | 136.2× |
| Paired-end, default | 5.89 s | 5.92 s | 1,398.753 s | 236.3× | 232.7× |

¹ The last column divides the [CPU time through peak calling](#inputs-and-reference-settings) by the nvichip time with QC. The speedup column includes the CPU's separate QC stage. We checked the paired-end peak-calling log and corrected its time from 97.113 to 97.123 s.

The [16 runs](docs/qc-runs.csv) alternate peaks alone and peaks with QC. Each time is the median of four fresh processes, reversing the order each round. Files may have been in the OS cache. Starting GPU load ranged from 0% to 38%. We built with HTSlib 1.20 and libdeflate 1.22. Paired runs used `--very-sensitive -p 14`. The small differences between peaks alone and peaks with QC fall within run-to-run variation. See the [separate refinement comparison](#paired-end-refinement) for the optional Bowtie2 pass.

The default `run` writes peaks, `metrics.json`, `per_peak_counts.tsv` and any masked peaks. It reports alignment rate, usable and duplicate counts, library complexity (NRF, PBC1 and PBC2), peak counts, fraction of reads in peaks (FRiP) and strand correlation for the single-end sample. It writes no SAM or BAM. All eight runs for each library produced identical retained peak files. Per-peak counts and non-timing QC fields matched across the four QC runs.

The CPU comparison uses one recorded Tree of Life Clock (ToLC) workflow per library. We summed successful stage times through `measure_qc`, including alignment files and container overhead. The CPU also measures fragment sizes and coverage by genomic region. nvichip does not produce ToLC's `measurements.json` or `peak_bundle.json`. These ratios compare the two workflows through their respective QC outputs. Neither includes downstream assessment or embedding.

| Library | CPU FRiP | Default nvichip FRiP | nvichip peaks | CPU peaks |
|---|---:|---:|---:|---:|
| Single-end | 9.2260% | 9.2276% | 30,194 | 30,187 |
| Paired-end | 0.0462% | 0.0449% | 31 | 31 |

The paired sample falls below ToLC's relaxed FRiP threshold of 0.1% and its embedding minimum of 200 peaks in both workflows. Agreement on these 31 peaks says little about other libraries.

### Comparing revisions

The previous benchmark measured 4.70 s for single reads and 13.05 s for pairs with QC. Starting GPU load then ranged from 49% to 97%. To compare the code on the same machine under similar load, we [alternated the previous and current builds](docs/revision-runs.csv). Each round ran both builds with QC, reversing the order each round. The last column takes the median of the percentage changes within rounds. Timing varied more than the typical improvement.

| Library | Rounds | `4eddc26` median | Current median | Time change within rounds |
|---|---:|---:|---:|---:|
| Single-end | 4 | 3.783 s | 3.745 s | −1.9% |
| Paired-end | 8 | 6.386 s | 6.309 s | −1.1% |

The GPU now splits the two bits of each indexed base into separate bit planes at load time. This keeps the original Bowtie2 files intact and lets the seed search and lookup-table builder share a population-count routine. On the first three million mouse pairs, median GPU time for exact matching, seed search and candidate enumeration together fell from 516 to 486 ms in four alternating runs per build. This measurement excludes index loading and the rest of the workflow.

## Paired-end H3K27ac replicates

We also compared four 2×49 bp libraries from adult male fly heads (GSE210427). We sampled 10 million raw pairs per library with seed 42. All eight gzipped FASTQ files after fastp trimming matched the archived ToLC inputs by SHA-256. Both workflows used the same fly reference (GCA_000001215.4), nuclear contigs, effective genome size of 142,553,500, `--very-sensitive`, duplicate removal, MAPQ ≥30 and q ≤0.01. Neither used a mask or control. We used these libraries during development.

| Adult day and replicate | Run | Trimmed pairs | nvichip / ToLC peaks | Base-pair Jaccard | Exact intervals | Exact top 1,000 summits |
|---|---|---:|---:|---:|---:|---:|
| 10, first | SRR20789460 | 9,941,265 | 16,429 / 16,431 | 99.832% | 16,207 | 998 |
| 10, second | SRR20789459 | 9,950,438 | 31,460 / 31,457 | 99.887% | 31,153 | 999 |
| 50, first | SRR20789458 | 9,956,010 | 16,690 / 16,689 | 99.801% | 16,463 | 995 |
| 50, second | SRR20789457 | 9,955,734 | 29,662 / 29,661 | 99.895% | 29,348 | 998 |

Across the four libraries, nvichip matched 93,171 of 94,238 reference intervals and 93,922 summit positions exactly. The previous build (`4eddc26`) matched 93,198 intervals and 93,948 summits. We ranked each file independently by decreasing narrowPeak column 8, keeping file order for ties. Of 4,000 top summits, 3,990 matched exactly and 3,994 were within 50 bp. [All comparisons](docs/replicate-checks.csv) count each summit at most once per file.

### Agreement between biological replicates

Here we compared the two replicates at each age within each workflow. The last two columns count one-to-one matches within 50 bp among each replicate's top 1,000 summits. The 50 bp distance is a descriptive tolerance.

| Adult day | ToLC Jaccard | nvichip Jaccard | ToLC matches | nvichip matches |
|---|---:|---:|---:|---:|
| 10 | 30.883% | 30.883% | 572 | 573 |
| 50 | 34.957% | 34.971% | 576 | 578 |

Differences between replicates were much larger than differences between workflows on the same reads. Two replicate pairs cannot establish a biological accuracy advantage.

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

[Refinement](docs/usage.md#refine-paired-end-peaks) is optional. Bowtie2 2.5.5 realigned every mapped pair overlapping the padded preliminary peaks, including weak placements and duplicates. The 10 kb local background window added 5 kb on each side. This covered 999,690 of 9,442,493 pairs (10.59%). Unmapped pairs and pairs placed outside those regions stayed unchanged. The reference peaks were used only for evaluation.

| Mode | Peaks and QC | CPU / nvichip | Filtered pairs | Shared / union bases | Jaccard | FRiP |
|---|---:|---:|---:|---:|---:|---:|
| Default | 5.89 s | 237.3× | 6,072,099 | 11,508 / 11,737 | 98.05% | 0.0449% |
| `--refine-peaks` | 196.24 s | 7.1× | 6,072,025 | 11,683 / 11,699 | 99.86% | 0.0461% |

These [two runs](docs/refinement-runs.csv) used the same trimmed SRR6267315 files, `--very-sensitive -p 14` and the 1,398.753 s CPU comparison through QC. We timed each mode once in this session. GPU load was 0% before both runs. The second pass took 190.27 s.

### What a boundary difference changes

Both modes found all 31 reference peaks, with one overlapping call per reference interval. We compared the absolute start and end differences across 62 boundaries. Exact intervals require both boundaries to match. An exact summit requires the same contig and genomic position, computed as the start plus the narrowPeak summit offset.

| Mode | Exact intervals | Ends within 1 bp | Mean shift | Max shift | Exact summits | Same fragment count |
|---|---:|---:|---:|---:|---:|---:|
| Default | 14/31 | 41/62 | 3.69 bp | 43 bp | 24/31 | 18/31 |
| `--refine-peaks` | 27/31 | 58/62 | 0.26 bp | 6 bp | 29/31 | 24/31 |

The median reference peak spanned 296 bp. By default, 35 of 62 boundaries matched exactly and 51 were within 5 bp. Of the 17 intervals with different boundaries, 10 kept the same summit. The seven summit shifts measured 23, 33, 35, 103, 123, 155 and 475 bp. In the largest case the edges moved at most 7 bp. Both remaining summit differences after refinement (40 and 103 bp) occurred in intervals with exact boundaries.

The previous default (`4eddc26`) matched 15 intervals and 26 summits at 98.39% Jaccard. On this library the new confidence rules moved the default slightly further from the CPU calls. The refined calls still matched 27 intervals and 29 summits.

ToLC centers a 1,152 bp sequence window on each narrow-peak summit. A boundary shift alone leaves that window unchanged. A summit shift can change the input sequence. Per-peak counts also depend on which fragments passed the filters. The paired library had too few peaks to enter embedding. In the larger single-end sample, 993 of the 1,000 highest-ranked summit coordinates were shared when ranking by narrowPeak column 8 and breaking ties by row order. Neither comparison measures downstream prediction accuracy.

## Alignment against known origins

The [simulation](tests/check_pair_origins.py) scores each aligner against the original genomic positions. We sampled uniform positions on GRCm39 and rejected incomplete fragments and those containing ambiguous bases. Fragment lengths ranged from 180 to 350 bp. We randomized mate order, introduced independent substitutions at 0.5% per base and assigned Phred 23 qualities. Both tools used `--very-sensitive --no-mixed --no-discordant --reorder -X 500`. We required proper pairs with MAPQ at least 30 on both mates, before duplicate removal. Both mates had to match their source contig, start and strand.

In repeats, one mate can have too many exact matches for nvichip to check them all. On a perfect tie the search now starts from the other mate and checks additional perfect placements for competing pairs. If both lists are incomplete, a perfect pair receives MAPQ 1.

We chose the [paired confidence rules](docs/usage.md#mapping-differences) before running [six fresh sets of 100,000 pairs](docs/pair-origins.csv), three for each read length. Each aligner saw the same reads in the same order. The prior build was `4eddc26`.

| Test | Aligner | Correct pairs retained | Incorrect pairs retained | Rejected or unmapped |
|---|---|---:|---:|---:|
| 2×150 bp | nvichip, prior | 253,084 | 3 | 46,913 |
| | nvichip, current | 254,606 | 3 | 45,391 |
| | Bowtie2 2.5.5 | 252,284 | 0 | 47,716 |
| 2×50 bp | nvichip, prior | 259,150 | 222 | 40,628 |
| | nvichip, current | 258,802 | 64 | 41,134 |
| | Bowtie2 2.5.5 | 257,431 | 207 | 42,362 |

Across 600,000 pairs, nvichip retained 3,693 more correct placements and 140 fewer incorrect placements than Bowtie2. The effect depended on read length. Relative to the previous build, nvichip retained 1,522 more correct long pairs with the same three errors. For short pairs it avoided 158 errors at the cost of rejecting 348 more correct placements. The simulation uses one MAPQ cutoff and includes no indels, sample-specific variants or ChIP enrichment. It cannot establish which method gives better biological peaks.

To repeat this check, install `pysam` and supply a FASTA with its `.fai` and matching Bowtie2 index. Add `--prior-binary /path/to/older/nvichip` to include another nvichip build.

```bash
for seed in 20261230 20261231 20261232; do
  python3 tests/check_pair_origins.py --fasta genome.fa -x index/genome --seed "$seed" --read-length 150
  python3 tests/check_pair_origins.py --fasta genome.fa -x index/genome --seed "$((seed + 3))" --read-length 50
done
```

### Varying base quality

For a [second simulation](docs/quality-profiles.csv) we drew two more sets of 100,000 fragments from the same mouse genome. We took the first 100,000 sufficiently long pairs of quality strings from each trimmed library, including the fly sample. Only the quality strings came from real reads. Each base had an independent substitution probability of 10<sup>−Q/10</sup> for its Phred score Q.

| Quality source | Read length | Prior correct / wrong | Current correct / wrong | Bowtie2 correct / wrong |
|---|---|---:|---:|---:|
| SRR6267315 | 2×150 bp | 88,008 / 1 | 88,259 / 1 | 87,784 / 0 |
| SRR20789460 | 2×49 bp | 88,286 / 33 | 88,307 / 24 | 87,944 / 34 |

Here both read lengths gained correct placements over the previous build. The difference in retained errors for short pairs was smaller than in the constant-quality test. To repeat, add `--quality-fastq R1.fastq.gz R2.fastq.gz` and set `--read-length` and `--seed` from the CSV.

## Paired alignment on real reads

On the first 200,000 trimmed pairs from SRR6267315, nvichip and Bowtie2 2.5.5 agreed on 99.32% of filter decisions, down from 99.40% with `4eddc26`. Only nvichip accepted 1,089 pairs and only Bowtie2 accepted 276. Of the 148,479 pairs both accepted, 148,477 matched in position and strand and 148,376 also matched in CIGAR. We used the settings and MAPQ cutoff above with `-u 200000` and [compared primary records](tests/compare_pairs.py) by read name and input order.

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

The two broad-peak libraries contributed 132,048 rows before masking. LIB003678 was pig H3K4me1 ChIP-seq (ERR2731933), processed as single-end. LIB003726 was paired-end mouse H3K27me3 CUT&Tag (SRR28400330). This comparison starts after alignment and filtering, so it does not measure broad-peak agreement or speed from FASTQ.

We also compared `macs3 callpeak` against MACS3 3.0.4 on 60 synthetic BED and BEDPE cases. They produced identical peak rows on 53 valid cases. Both rejected the other seven for invalid background windows. The cases covered duplicate limits, treatment and control scaling, narrow and broad calls, shifts, gaps and cutoffs.

## Reproduce the README figures

From the repository root, run these commands in a Python environment with Matplotlib. PyMuPDF and resvg-py are optional for the workflow PDF and PNG.

```bash
python3 -m pip install matplotlib pymupdf resvg-py
python3 scripts/draw_workflow.py
python3 scripts/plot_benchmarks.py
```

The [workflow](docs/workflow.svg) illustrates a paired-end narrow peak call. The script computes the pileup from the eight fragments drawn in blue. The background and peak interval illustrate the method and carry no measured significance. The SVG needs only the Python standard library. The script writes the PDF and PNG to `build/workflow/`.

The [benchmark plots](docs/FIGURE_CONTRACT.md) use the current nvichip and reference results. The script writes desktop and stacked SVGs to `docs/` and PDF, PNG and TIFF copies of the desktop figures to `build/figures/`.

- The timing and coverage panels use the [QC timings](docs/qc-runs.csv), [mouse comparisons](docs/mouse-comparison.csv) and [fly comparisons](docs/replicate-checks.csv).
- The [31 paired-end mouse peaks](docs/mouse-peak-positions.csv) each have one overlapping reference interval. Coordinates are zero-based with exclusive ends. Summit positions equal the start plus the narrowPeak offset. We sort by MACS3 width, preserving file order for ties, and subtract the MACS3 midpoint from both calls.
- The alignment panels pair the two aligners by [simulation seed](docs/pair-origins.csv). Each observation covers 100,000 input pairs before filtering.

## Run the checks

The regression tests use synthetic inputs. The alignment test needs `bowtie2-build`. Refinement tests need HTSlib and `bowtie2` on `PATH`. Run them in the repository with Python 3.

```bash
make test-host
make -j4 test
python3 tests/align_regression.py
```

To compare your own libraries, match the reference index, contigs, duplicate policy, effective genome size, mask and cutoffs. Replace the example paths and genome size. Run each timing in a fresh directory without `--profile` or alignment exports. For the QC comparison, omit `--peaks-only` and repeat the paired command with `--refine-peaks`. The [peak comparison](tests/compare_peaks.py) reads plain or gzipped narrowPeak, broadPeak and BED files. Use `--summits` with narrowPeak files to compare exact positions and the top 1,000 summits. It skips missing summits (offset −1). Use `--top N` to change the rank cutoff.

```bash
/usr/bin/time -f '%e' ./build/nvichip run -x genome -U reads.fq.gz \
  --calling-contigs contigs.txt -g 2654605484 --mask mask.bed.gz --peaks-only -o single
/usr/bin/time -f '%e' ./build/nvichip run -x genome -1 r1.fq.gz -2 r2.fq.gz \
  --very-sensitive -p 14 --calling-contigs contigs.txt -g 2654605484 --peaks-only -o paired
python3 tests/compare_peaks.py paired/peaks.narrowPeak reference/peaks.narrowPeak --summits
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

The repository excludes FASTQ, reference indexes and production outputs.
