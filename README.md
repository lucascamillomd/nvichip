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

Starting from trimmed, gzipped FASTQ, nvichip produced peaks and QC in **3.70 s for 29.29 million single-end reads** and **5.92 s for 9.44 million pairs**. Peaks alone took 3.74 s and 5.89 s.

![Speedups through QC were 137.2× for single reads and 236.3× for pairs. Of 31 paired peaks, 14 intervals and 24 summits matched exactly by default. Refinement increased these to 27 intervals and 29 summits.](docs/performance.svg)

Speedup compares the [median of four nvichip runs](docs/qc-runs.csv) with one recorded Tree of Life Clock (ToLC) run per library using Bowtie2, samtools and MACS3 through QC measurement. The CPU workflow also wrote alignments and additional QC reports. GPU load was lower than in earlier benchmarks. See the [same-session comparison](BENCHMARKS.md#comparing-revisions) for the effect of this update.

### Paired-end peaks

Across [four paired-end fly H3K27ac libraries](BENCHMARKS.md#paired-end-h3k27ac-replicates), nvichip shared **99.80–99.89%** of peak coverage with ToLC. It matched both boundaries of 93,171 of 94,238 reference peaks and 3,990 of the 4,000 highest-ranked summit positions.

The paired mouse library had only 31 peaks and 0.045% FRiP. All 31 overlapped a reference peak. In a [separate comparison](docs/refinement-runs.csv), `--refine-peaks` sent 999,690 pairs to Bowtie2.

| Mode | Peaks and QC | Base-pair Jaccard | Exact intervals | Exact summits |
|---|---:|---:|---:|---:|
| Default | 5.89 s | 98.05% | 14/31 | 24/31 |
| `--refine-peaks` | 196.24 s | 99.86% | 27/31 | 29/31 |

Jaccard measures the share of the combined peak area covered by both workflows. By default the mouse peak boundaries moved 3.69 bp on average. The previous version matched one more interval and two more summits. Use refinement when close agreement with existing Bowtie2 calls matters.

### Alignment accuracy

On [600,000 simulated pairs with known origins](BENCHMARKS.md#alignment-against-known-origins), nvichip retained **3,693 more correct pairs and 140 fewer incorrect pairs** than Bowtie2 at MAPQ 30. Bowtie2 had zero errors on long pairs. Most of the reduction in errors came from short pairs.

![Correct and incorrect placements among 300,000 pairs at each read length. Compared with the previous version, nvichip retained 1,522 more correct long pairs. On short pairs it retained 348 fewer correct pairs and 158 fewer wrong ones.](docs/alignment.svg)

The [tests with real FASTQ quality scores](BENCHMARKS.md#varying-base-quality) also favored nvichip overall. These simulations test alignment. They cannot establish which workflow finds more biologically accurate peaks.
