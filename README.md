# nvichip

nvichip aligns trimmed ChIP-seq reads and calls peaks on an NVIDIA GPU. It accepts single-end or paired-end FASTQ and a Bowtie2 index. By default it writes peaks, quality metrics and per-peak counts without intermediate SAM or BAM files.

## Install

On Linux or WSL 2, install the NVIDIA driver and [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). Check that `nvidia-smi` and `nvcc --version` work. On Ubuntu, run the following commands.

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

Use an existing Bowtie2 `.bt2` index or build one with `bowtie2-build reference.fa genome`. Pass the index prefix to `-x`. Large `.bt2l` indexes are unsupported.

```bash
# Paired-end H3K27ac with QC
nvichip run -x genome -1 chip_R1.fastq.gz -2 chip_R2.fastq.gz \
  --mark H3K27ac --very-sensitive -p 14 -o acetylation

# Single-end H3K27me3 with an input control
nvichip run -x genome -U chip.fastq.gz --control-u input.fastq.gz \
  --mark H3K27me3 --peaks-only -o methylation
```

The first command writes `peaks.narrowPeak`, `metrics.json` and `per_peak_counts.tsv` in `acetylation/`. The second writes only `methylation/peaks.broadPeak`. For paired controls, pass `--control-1` and `--control-2`.

- [`--refine-peaks`](docs/usage.md#refine-paired-end-peaks) uses Bowtie2 on the CPU to realign mapped pairs near preliminary peaks.
- To save alignments, omit refinement and add `-S reads.sam` or `--emit-bam reads.bam`. Use `--emit-cgf` to save filtered fragments with or without refinement.
- Use `--extsize N` for a known single-end fragment length. Otherwise nvichip estimates it for narrow peaks.

Run `nvichip --help` for supported options. The [command guide](docs/usage.md) covers `nvichip bowtie2`, `nvichip macs3 callpeak`, batch runs and differences from the original tools.

## Performance

nvichip produced peaks and QC in **3.70 s for 29.29 million single-end reads** and **5.92 s for 9.44 million pairs**. Peaks alone took 3.74 s and 5.89 s.

The recorded Bowtie2, samtools and MACS3 workflow took 137× and 236× as long, respectively. Both workflows started with the same trimmed FASTQ files and index. The CPU workflow also wrote alignments and extra QC reports.

We tested two mouse libraries on an NVIDIA GeForce RTX 4090 with 24 GB of VRAM, an Intel Core i9-14900KF with 24 cores and 32 threads, and 64 GiB of RAM under Ubuntu 22.04 on WSL 2.

<img src="docs/performance.svg" width="100%" alt="For 29.29 million single reads nvichip took 3.70 seconds versus 507.5 seconds on CPU. For 9.44 million pairs it took 5.92 versus 1,398.8 seconds. Peak coverage overlapped by at least 98% across six libraries.">

**a** Wall time on a log scale. Circles and whiskers show the median and range of [four nvichip runs](docs/qc-runs.csv). Squares show one CPU run per library. **b** Each dot shows the fraction of bases in either peak set that both workflows called. **c** Lines span peak intervals. Symbols mark summits relative to the MACS3 interval midpoint.

### Peak agreement

Across [four paired-end fly H3K27ac libraries](BENCHMARKS.md#paired-end-h3k27ac-replicates), base-pair Jaccard ranged from 99.80% to 99.89%. Both boundaries matched for 93,171 of 94,238 reference peaks. Among the top 1,000 peaks per library, 3,990 of 4,000 summits matched exactly.

The paired-end mouse sample had only 31 peaks and 0.045% of fragments in peaks. All 31 overlapped a MACS3 peak, with 98.05% base-pair Jaccard. Both boundaries matched for 14 peaks and the summit matched for 24. At peak 27 in panel **c**, the boundaries differed by at most 7 bp but the summits were 475 bp apart.

On this sample, [`--refine-peaks`](BENCHMARKS.md#paired-end-refinement) raised agreement to 27 exact intervals, 29 exact summits and 99.86% Jaccard. Runtime rose to 196.24 s including QC.

## Alignment accuracy

At MAPQ ≥30, nvichip retained **3,693 more correct placements and 140 fewer errors** than Bowtie2 across [600,000 simulated pairs](BENCHMARKS.md#alignment-against-known-origins).

<img src="docs/alignment.svg" width="100%" alt="In three simulations per read length, nvichip retained more correct pairs than Bowtie2. It retained fewer incorrect 50 bp pairs, but three incorrect 150 bp pairs compared with zero for Bowtie2.">

Each line connects results for the same 100,000 simulated pairs. A placement counted as correct when both mates matched the source contig, position and strand. Across the three 2×50 bp simulations, nvichip retained 64 incorrect pairs and Bowtie2 retained 207. For 2×150 bp reads, the counts were three and zero.

These tests cannot establish which workflow finds more biologically accurate peaks. See the [benchmark methods](BENCHMARKS.md) for inputs, settings and [tests with real FASTQ quality scores](BENCHMARKS.md#varying-base-quality).
