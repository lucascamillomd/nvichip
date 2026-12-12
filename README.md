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

- For closer agreement with Bowtie2 on paired reads, add [`--refine-peaks`](docs/usage.md#refine-paired-end-peaks). Use `--refine-peaks=gpu` for a GPU recheck without the Bowtie2 executable.
- To save alignments, omit refinement and add `-S reads.sam` or `--emit-bam reads.bam`. Use `--emit-cgf` to save filtered fragments with or without refinement.
- Use `--extsize N` for a known single-end fragment length. Otherwise nvichip estimates it for narrow peaks.

Run `nvichip --help` for supported options. The [command guide](docs/usage.md) covers `nvichip bowtie2`, `nvichip macs3 callpeak`, batch runs and differences from the original tools.

## Performance

We tested two mouse libraries on Ubuntu 22.04 under WSL 2. The workstation had an **Intel Core i9-14900KF** with 24 cores and 32 threads, **64 GiB of RAM** and an **NVIDIA GeForce RTX 4090** with 24 GB of VRAM.

Both workflows started with the same trimmed, gzipped FASTQ files. With peaks and QC, nvichip took **4.51 s for 29.29 million single-end reads** and **13.04 s for 9.44 million pairs**. The peaks-only medians were within 0.01 s of these times.

![Peaks and QC ran 112.6× faster for single-end reads and 107.3× faster for pairs. All modes found all 31 paired-end reference peaks. Both boundaries matched for 15 by default, 16 with GPU refinement, 25 with selective Bowtie2 refinement and 27 with all nearby pairs rechecked.](docs/performance.svg)

Speedup compares the median of four nvichip runs with one recorded Tree of Life Clock (ToLC) run per library using Bowtie2, samtools and MACS3 through QC measurement. The CPU workflow also wrote alignments and additional QC reports. nvichip reports alignment, depth, duplicates, complexity and FRiP, but does not write ToLC’s full QC bundle.

### Paired-end refinement

Both selective modes realigned 34,101 pairs (0.36%) near preliminary peaks. Choose `--refine-peaks` for closer agreement with Bowtie2. The GPU recheck was faster and corrected one additional interval on this sample.

| Mode | Peaks and QC | Speedup | Base-pair Jaccard | Exact intervals |
|---|---:|---:|---:|---:|
| Default | 13.04 s | 107.3× | 98.38% | 15/31 |
| `--refine-peaks=gpu` | 15.34 s | 91.2× | 98.59% | 16/31 |
| `--refine-peaks` | 19.34 s | 72.3× | 99.74% | 25/31 |

Jaccard measures shared bases divided by the bases in either peak set. Exact intervals match both coordinates on the same contig. In a separate peaks-only run, `--refine-peaks=all` rechecked 999,702 pairs in a total of 213.94 s and matched 27/31 intervals.

We used both libraries during development. The paired H3K27ac sample had just 31 peaks and 0.045% FRiP. See the [benchmark methods](BENCHMARKS.md) and [individual runs](docs/qc-runs.csv) before applying these results to other libraries.
