# nvichip

nvichip aligns trimmed ChIP-seq reads and calls narrow or broad peaks on an NVIDIA GPU. It writes peaks, quality metrics and per-peak counts directly from FASTQ without intermediate SAM or BAM files.

**Contents** &nbsp; [Install](#install) · [Call peaks](#call-peaks) · [Outputs](#outputs) · [Performance](#performance) · [Peak agreement](#peak-agreement) · [Alignment accuracy](#alignment-accuracy)

<a href="docs/workflow.svg"><img src="docs/workflow.svg" width="100%" alt="nvichip uses a Bowtie2 index to align read pairs. It removes duplicates and pairs below MAPQ 30, builds a fragment pileup and calls narrow peaks at q ≤ 0.01 by default. Alignment, filtering and peak statistics feed the QC files."></a>

In this example, crosses mark excluded fragments, dots show expected background and the dashed arrow shows optional alignment export. The CPU decompresses reads, merges peaks and writes files.

## Install

On Linux or WSL 2, install the NVIDIA driver and [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). Check that `nvidia-smi` and `nvcc --version` work. The commands below use Ubuntu.

```bash
sudo apt update
sudo apt install git build-essential pkg-config libssl-dev \
  zlib1g-dev libdeflate-dev libhts-dev bowtie2
git clone https://github.com/lucascamillomd/nvichip.git
cd nvichip
make -j4 install
export PATH="$HOME/.local/bin:$PATH"
nvichip --version
```

The [default build](docs/usage.md#build-options) targets your GPU and installs to `~/.local/bin`.

## Call peaks

Use a Bowtie2 `.bt2` index or build one with `bowtie2-build reference.fa genome`. Pass its prefix to `-x`. Large `.bt2l` indexes are unsupported.

Supply trimmed FASTQ by default. For raw FASTQ, use [`--trim`](docs/usage.md#trim-raw-reads) for built-in fastp 1.3.6-compatible trimming (4.0×–6.4× faster end-to-end than separate fastp + nvichip, with no external trimmer required) or `--fastp EXE` to stream an external binary. See [timings and agreement](BENCHMARKS.md#native-in-process-fastq-trimming).

This paired-end H3K27ac example writes narrow peaks and QC to `acetylation/`.

```bash
nvichip run -x genome -1 chip_R1.fastq.gz -2 chip_R2.fastq.gz \
  --very-sensitive -p 14 -o acetylation
```

<details>
<summary>Single-end reads, broad peaks and input controls</summary>

```bash
nvichip run -x genome -U chip.fastq.gz --control-u input.fastq.gz \
  --broad --peaks-only -o methylation
```

`--broad` calls broad peaks, so this writes only `methylation/peaks.broadPeak`.

Use `--control-1` and `--control-2` for paired controls. For single-end narrow peaks, nvichip estimates fragment length unless you specify `--extsize N` in base pairs.

Paired-end broad calls use each observed fragment span by default (`--broad-pileup native`). For a comparison with MACS3 BEDPE and an input control, also set `--broad-bg local`. The default broad background is genome-wide.

To smooth paired-end broad calls in `run`, `batch` or `callpeaks`, use `--broad-pileup fixed`. This extends the first mate by 2,000 bp unless you supply `--extsize N`. With native paired spans, `--extsize` does not override the observed fragment and `--shift` must be zero. Single-end broad calls use fixed extension.

</details>

## Outputs

| File | Contents |
| --- | --- |
| `peaks.narrowPeak` or `peaks.broadPeak` | Retained peaks |
| `metrics.json` | Alignment rate, duplicates, fraction of reads in peaks (FRiP) and timings |
| `per_peak_counts.tsv` | Total fragments and marked duplicates per peak |

<details>
<summary>Save alignments or filtered fragments</summary>

Add `-S reads.sam` or `--emit-bam reads.bam` for unfiltered treatment alignments, or `--emit-cgf filtered.cgf` for filtered fragments. All work with `--peaks-only`, which skips QC and counts.

</details>

<details>
<summary>Refine paired-end peaks with Bowtie2</summary>

[`--refine-peaks`](docs/usage.md#refine-paired-end-peaks) uses Bowtie2 on the CPU to realign mapped pairs near preliminary peaks. It requires HTSlib and supports `--emit-cgf`. Omit refinement for SAM or BAM export.

</details>

The [command guide](docs/usage.md) covers [batch runs](docs/usage.md#batch-runs), `nvichip bowtie2`, `nvichip macs3 callpeak` and [differences from Bowtie2](docs/usage.md#mapping-differences).

## Performance

nvichip produced peaks and QC in **3.70 s for 29.29 million single-end reads** (137× speedup) and **5.92 s for 9.44 million pairs** (236×). Peaks alone took 3.74 s and 5.89 s.

Both workflows used the same trimmed mouse FASTQ files and index. The CPU workflow also wrote alignments and extra QC reports. We used an NVIDIA RTX 4090 (24 GB), an Intel Core i9-14900KF (24 cores, 32 threads) and 64 GiB of RAM under Ubuntu 22.04 on WSL 2.

<a href="docs/performance.svg">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/performance-mobile.svg">
    <img src="docs/performance.svg" width="100%" alt="Peaks and QC took 3.70 versus 507.5 seconds for single-end reads and 5.92 versus 1,398.8 seconds for pairs. The workflows shared at least 98% of called bases in each of six libraries. Peak boundaries and summits sometimes differed.">
  </picture>
</a>

**a** Wall time on a log scale. Circles and whiskers show the median and range of [four nvichip runs](docs/qc-runs.csv). Squares show one Bowtie2, samtools and MACS3 run per library. **b** Each dot shows one library's shared peak bases divided by the union. **c** Lines span peaks and symbols mark summits relative to the MACS3 midpoint.

### Peak agreement

Across [four paired-end fly H3K27ac libraries](BENCHMARKS.md#paired-end-h3k27ac-replicates), base-pair Jaccard ranged from 99.80% to 99.89%. Among the top 1,000 peaks per library, 3,990 of 4,000 summits matched exactly.

To test peak calling alone, we supplied [identical filtered fragments](BENCHMARKS.md#peak-calling-on-identical-filtered-fragments) from five libraries. nvichip reproduced all 348,205 MACS3 rows, including 132,048 broad peaks.

<details>
<summary>Paired-end mouse results and the cost of refinement</summary>

The paired-end mouse sample yielded 31 peaks (0.045% FRiP). All 31 overlapped a MACS3 peak. Both boundaries matched for 14 peaks and the summit matched for 24.

In a [separate timing test](BENCHMARKS.md#paired-end-refinement), refinement raised Jaccard from 98.05% to 99.86%, with 27 exact intervals and 29 exact summits. Runtime with QC rose from 5.89 s to 196.24 s.

</details>

## Alignment accuracy

At MAPQ ≥30, nvichip retained **3,693 more correct pairs and 140 fewer incorrect pairs** than Bowtie2 across [600,000 simulated pairs](BENCHMARKS.md#alignment-against-known-origins).

<a href="docs/alignment.svg">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/alignment-mobile.svg">
    <img src="docs/alignment.svg" width="100%" alt="Across three simulations per read length, nvichip retained more correct pairs. It retained 64 incorrect 2×50 bp pairs versus 207 for Bowtie2 and three incorrect 2×150 bp pairs versus zero.">
  </picture>
</a>

Each line connects results for the same 100,000 input pairs. Correct placements (**a**, axis starts at 83,750) match both mates' original contig, position and strand. At 2×150 bp, nvichip retained three incorrect pairs (**b**) and Bowtie2 retained none.

These simulations cannot establish which workflow finds more biologically accurate peaks. See the [benchmark methods](BENCHMARKS.md) and [tests with real FASTQ quality scores](BENCHMARKS.md#varying-base-quality).
