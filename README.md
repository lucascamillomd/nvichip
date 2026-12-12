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

We timed Bowtie2, samtools and MACS3 on a Core i9-14900KF and `nvichip run --peaks-only` on an RTX 4090. Both workflows started with the same trimmed, compressed mouse FASTQ.

| Input | CPU | nvichip | Speedup | Peak Jaccard |
|---|---:|---:|---:|---:|
| 29.29 million single-end reads | 503.81 s | 5.85 s | 86× | 99.79% |
| 9.44 million read pairs | 1,377.70 s | 10.94 s | 126× | 98.47% |

The CPU workflow wrote intermediate files and quality reports. GPU times are medians of three runs from a public checkout. Across three builds and varying GPU loads, median speedups ranged from 86× to 113× for single-end reads and 94× to 220× for pairs. All builds produced identical peak files.

Peak Jaccard measures the fraction of covered bases shared by both peak sets. We used both libraries during development. All 31 paired-end reference peaks overlapped a GPU peak. Fifteen matched both boundaries. See [raw times, settings and agreement checks](BENCHMARKS.md).
