# nvichip

nvichip aligns trimmed ChIP-seq reads on an NVIDIA GPU and calls peaks in the same process. It reads single-end or paired-end FASTQ and a Bowtie2 index. You can write just the peaks or keep SAM or BAM alignments too.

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

The build targets the local GPU. It installs the executable in `~/.local/bin`. See [build options](docs/usage.md#build-options) for a custom CUDA path, another GPU or a minimal build.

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

nvichip supports a subset of Bowtie2 and MACS3 options. It reports one placement and accepts concordant forward/reverse pairs. See the [command guide](docs/usage.md) for existing BAM files, batch runs, filtering and limitations. Run `nvichip --help` for the option list.

## Performance

We timed trimmed, compressed mouse FASTQ through the final peak file on an RTX 4090 and a Core i9-14900KF. Peak Jaccard measures the fraction of covered bases shared by both peak sets.

| Input | Bowtie2, samtools and MACS3 | nvichip | Speedup | Peak Jaccard |
|---|---:|---:|---:|---:|
| 29.29 million single-end reads | 503.81 s | 4.45 s | 113× | 99.79% |
| 9.44 million read pairs | 1,377.70 s | 6.27 s | 220× | 98.47% |

The CPU time includes intermediate files and quality checks. The GPU time is the median of three `--peaks-only` runs. We used both libraries during development. All 31 paired-end reference peaks overlapped a GPU peak, and 15 matched both boundaries. See the [benchmark methods, raw times and agreement checks](BENCHMARKS.md).
