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
- Add `-S reads.sam` or `--emit-bam reads.bam` to keep unfiltered alignments.
- Use `--extsize N` for a known single-end fragment length. Otherwise nvichip estimates it for narrow peaks.

Run `nvichip --help` for supported options. The [command guide](docs/usage.md) covers `nvichip bowtie2`, `nvichip macs3 callpeak`, batch runs and differences from the original tools.

## Performance

We tested two mouse libraries on Ubuntu 22.04 under WSL 2. The workstation had an **Intel Core i9-14900KF** with 24 cores and 32 threads, **64 GiB of RAM** and an **NVIDIA GeForce RTX 4090** with 24 GB of VRAM.

Both workflows started with the same trimmed, gzipped FASTQ files. Each speedup compares one recorded Bowtie2, samtools and MACS3 run with the median of four `nvichip run --peaks-only` runs. The CPU workflow also wrote alignments and quality reports. The shared GPU was at 93% to 100% utilization just before launch.

![Time to peaks and peak agreement. Single-end reads took 5.96 s with nvichip and 503.81 s on the CPU, an 84.6× speedup with 99.79% base-pair Jaccard. Paired-end reads took 19.67 s and 1,377.70 s, a 70.1× speedup with 98.38% Jaccard. Exact boundaries matched 97.35% and 48.39% of reference peaks, respectively.](docs/performance.svg)

Base-pair Jaccard is the fraction of bases in either peak set covered by both. Exact matches require the same contig, start and end. All 31 paired-end reference peaks overlapped an nvichip peak. Fifteen matched both boundaries.

We used both libraries during development. See the [benchmark methods and results](BENCHMARKS.md) and [individual timings](docs/benchmark-runs.csv).
