# nvichip

nvichip aligns trimmed ChIP-seq reads and calls peaks on an NVIDIA GPU. It accepts single-end or paired-end FASTQ and a Bowtie2 index. By default it writes peaks, quality metrics and per-peak counts. SAM and BAM are optional.

## Install

Use Linux or WSL 2 with an NVIDIA driver and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). Check that `nvidia-smi` and `nvcc --version` work. On Ubuntu, run these commands in a terminal.

```bash
sudo apt update
sudo apt install git build-essential pkg-config libssl-dev zlib1g-dev libdeflate-dev libhts-dev bowtie2
git clone https://github.com/lucascamillomd/nvichip.git
cd nvichip
make -j4 install
export PATH="$HOME/.local/bin:$PATH"
nvichip --version
```

This installs `nvichip` in `~/.local/bin` for the local GPU. See [build options](docs/usage.md#build-options) for a custom CUDA path, another GPU or a minimal build.

## Call peaks

Use an existing Bowtie2 `.bt2` index or build one once with `bowtie2-build reference.fa genome`. Pass the prefix `genome` to `-x`. Large `.bt2l` indexes are unsupported.

```bash
# Paired-end H3K27ac with QC
nvichip run -x genome -1 chip_R1.fastq.gz -2 chip_R2.fastq.gz \
  --mark H3K27ac --very-sensitive -p 14 -o acetylation

# Single-end H3K27me3 with an input control
nvichip run -x genome -U chip.fastq.gz --control-u input.fastq.gz \
  --mark H3K27me3 --peaks-only -o methylation
```

The first command writes `peaks.narrowPeak`, `metrics.json` and `per_peak_counts.tsv` in `acetylation/`. The second writes only `methylation/peaks.broadPeak`. For paired controls, pass `--control-1` and `--control-2`.

- For closer agreement with Bowtie2, add [`--refine-peaks`](docs/usage.md#refine-paired-end-peaks). It realigns every mapped pair near preliminary peaks on the CPU and can take much longer.
- To save alignments, omit refinement and add `-S reads.sam` or `--emit-bam reads.bam`. Use `--emit-cgf` to save filtered fragments with or without refinement.
- Use `--extsize N` for a known single-end fragment length. Otherwise nvichip estimates it for narrow peaks.

Run `nvichip --help` for supported options. The [command guide](docs/usage.md) covers `nvichip bowtie2`, `nvichip macs3 callpeak`, batch runs and differences from the original tools.

## Performance

We tested two mouse libraries on Ubuntu 22.04 under WSL 2. The workstation had an **Intel Core i9-14900KF** with 24 cores and 32 threads, **64 GiB of RAM** and an **NVIDIA GeForce RTX 4090** with 24 GB of VRAM.

Both workflows started with the same trimmed, gzipped FASTQ files. With peaks and QC, nvichip took **4.70 s for 29.29 million single-end reads** and **13.05 s for 9.44 million pairs**. Peaks alone took 4.53 s and 12.90 s.

![Peaks and QC ran 108.1× faster for single-end reads and 107.2× faster for pairs. All 31 paired-end reference peaks overlapped a call. Both boundaries matched for 15 peaks by default and 27 after refinement. Summit positions matched for 26 and 29 peaks.](docs/performance.svg)

Speedup compares the median of four nvichip runs with one recorded Tree of Life Clock (ToLC) run per library using Bowtie2, samtools and MACS3 through QC measurement. The CPU workflow also wrote alignments and additional QC reports. nvichip reports alignment, depth, duplicates, complexity and FRiP, but does not write ToLC’s full QC bundle.

### Paired-end refinement

In a [separate run with QC](docs/refinement-runs.csv), `--refine-peaks` sent 999,696 of 9,442,493 pairs to Bowtie2. Both runs found all 31 reference peaks.

| Mode | Peaks and QC | Base-pair Jaccard | Exact intervals | Exact summits |
|---|---:|---:|---:|---:|
| Default | 12.99 s | 98.39% | 15/31 | 26/31 |
| `--refine-peaks` | 197.48 s | 99.86% | 27/31 | 29/31 |

An exact interval needs both boundaries to match. By default, boundaries moved 3.05 bp on average and 11 of the 16 shifted intervals kept the same summit. Jaccard measures how much of the combined peak area the two workflows share.

We used both libraries during development. The paired H3K27ac sample had just 31 peaks and 0.045% FRiP. Agreement alone cannot establish which peaks are biologically more accurate.

### Alignment accuracy

On [600,000 simulated pairs with known origins](BENCHMARKS.md#alignment-against-known-origins), nvichip retained 2,478 more correctly placed pairs than Bowtie2 at MAPQ 30. It retained 217 incorrectly placed pairs and Bowtie2 retained 214. See the [benchmark methods](BENCHMARKS.md) and [individual timings](docs/qc-runs.csv).
