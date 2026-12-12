# nvichip

nvichip aligns trimmed ChIP-seq reads and calls peaks on an NVIDIA GPU. It accepts single-end or paired-end FASTQ and a Bowtie2 index. Write just the peaks or keep SAM or BAM alignments too.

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
# Paired-end H3K27ac
nvichip run -x genome -1 chip_R1.fastq.gz -2 chip_R2.fastq.gz \
  --mark H3K27ac --peaks-only -o acetylation

# Single-end H3K27me3 with an input control
nvichip run -x genome -U chip.fastq.gz --control-u input.fastq.gz \
  --mark H3K27me3 --peaks-only -o methylation
```

These examples write `acetylation/peaks.narrowPeak` and `methylation/peaks.broadPeak`. For paired controls, pass `--control-1` and `--control-2`.

- Omit `--peaks-only` for quality metrics and per-peak counts.
- For closer agreement with Bowtie2 on paired reads, add [`--refine-peaks -p 14`](docs/usage.md#refine-paired-end-peaks). This step uses the CPU and requires regular input files.
- Add `-S reads.sam` or `--emit-bam reads.bam` to keep unfiltered alignments.
- Use `--extsize N` for a known single-end fragment length. Otherwise nvichip estimates it for narrow peaks.

Run `nvichip --help` for supported options. The [command guide](docs/usage.md) covers `nvichip bowtie2`, `nvichip macs3 callpeak`, batch runs and differences from the original tools.

## Performance

We tested two mouse libraries on Ubuntu 22.04 under WSL 2. The workstation had an **Intel Core i9-14900KF** with 24 cores and 32 threads, **64 GiB of RAM** and an **NVIDIA GeForce RTX 4090** with 24 GB of VRAM.

Both workflows started with the same trimmed, gzipped FASTQ files. The plots compare one recorded Bowtie2, samtools and MACS3 run with the median of four `nvichip run --peaks-only` runs without refinement. The CPU workflow also wrote alignments and quality reports. The shared GPU was at 93% to 100% utilization just before launch.

![Time to peaks and peak agreement. Single-end reads took 5.96 s with nvichip and 503.81 s on the CPU, an 84.6× speedup with 99.79% base-pair Jaccard. Paired-end reads took 19.67 s and 1,377.70 s, a 70.1× speedup with 98.38% Jaccard. Exact boundaries matched 97.35% and 48.39% of reference peaks, respectively.](docs/performance.svg)

Base-pair Jaccard is the fraction of bases in either peak set covered by both. Exact matches require the same contig, start and end.

### Paired-end refinement

We repeated the paired benchmark in a separate session. All three modes recovered all 31 reference peaks. Rechecking 34,101 of 9.44 million pairs with Bowtie2 reduced the mean boundary difference from 3.06 to 0.48 bp.

| Mode | Both ends exact | Base-pair Jaccard | Time to peaks |
|---|---:|---:|---:|
| GPU only | 15/31 (48.39%) | 98.38% | 12.91 s |
| `--refine-peaks` | 25/31 (80.65%) | 99.74% | 20.09 s |
| `--refine-peaks=all` | 27/31 (87.10%) | 99.86% | 213.94 s |

The first two times are medians of four alternating runs. The last is one run rechecking every mapped pair near the initial peaks. Refinement costs more when peaks cover more of the genome. It supports filtered fragment export with `--emit-cgf` and cannot be combined with SAM or BAM export.

We used both libraries during development. See the [benchmark methods and results](BENCHMARKS.md), [original timings](docs/benchmark-runs.csv) and [refinement timings](docs/refinement-runs.csv).
