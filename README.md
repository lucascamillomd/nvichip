<h1 align="center">nvichip</h1>

<p align="center">
  Align ChIP-seq reads and call peaks on an NVIDIA GPU.<br>
  <b>29 million reads to peaks and QC in 3.7 seconds</b> on an RTX 4090.
</p>

<p align="center">
  <img alt="Platform: Linux or WSL 2" src="https://img.shields.io/badge/platform-Linux%20%7C%20WSL%202-5C6470">
  <img alt="Requires an NVIDIA GPU with CUDA" src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA-006BA5">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-5C6470"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#call-peaks">Call peaks</a> ·
  <a href="#performance">Performance</a> ·
  <a href="docs/usage.md">Command guide</a>
</p>

<a href="docs/workflow.svg"><img src="docs/workflow.svg" width="100%" alt="nvichip aligns read pairs with a Bowtie2 index on an NVIDIA GPU, removes duplicates and pairs below MAPQ 30, and calls peaks from the fragment pileup at q ≤ 0.01. Reads come as trimmed FASTQ, or as raw FASTQ that nvichip trims on the CPU with --trim. It writes peaks, counts per peak and QC metrics, and can export SAM or BAM."></a>

## Install

You need Linux or WSL 2, the NVIDIA driver and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). On Ubuntu:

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

See [build options](docs/usage.md#build-options) for other GPUs and install paths.

## Call peaks

Supply trimmed FASTQ files and a Bowtie2 `.bt2` index. Large `.bt2l` indexes are unsupported.

```bash
bowtie2-build reference.fa genome  # skip if you have an index
nvichip run -x genome -1 chip_R1.fastq.gz -2 chip_R2.fastq.gz \
  --very-sensitive -p 14 -o acetylation
```

This writes `peaks.narrowPeak`, `metrics.json` and `per_peak_counts.tsv` to `acetylation/`.

| Goal | Option |
| --- | --- |
| Align single-end reads | `-U chip.fastq.gz` |
| Add an input control | `--control-u`, or `--control-1` and `--control-2` for pairs |
| Call [broad peaks](docs/usage.md#filter-and-call-peaks) | `--broad` |
| Trim [raw reads](docs/usage.md#trim-raw-reads) | `--trim` |
| [Realign pairs near peaks](docs/usage.md#refine-paired-end-peaks) with Bowtie2 | `--refine-peaks` |
| Save alignments | `-S reads.sam` or `--emit-bam reads.bam` |

`--refine-peaks` cannot be combined with `--trim`, `-S` or `--emit-bam`.

The [command guide](docs/usage.md) covers [batch runs](docs/usage.md#batch-runs), [output files](docs/usage.md#output-files) and [differences from Bowtie2](docs/usage.md#mapping-differences).

## Performance

| Mouse library | nvichip | Bowtie2 + samtools + MACS3 | Speedup | Shared peak bases (Jaccard) |
| --- | ---: | ---: | ---: | ---: |
| 29.29 million single-end reads | **3.70 s** | 507.5 s | **137×** | 99.79% |
| 9.44 million read pairs | **5.92 s** | 1,398.8 s | **236×** | 98.05% |

nvichip times are medians of four runs. Each CPU time is one run that also wrote alignments and extra QC reports. The paired-end library yielded only 31 peaks, so a few bases can shift its Jaccard score.

In 600,000 simulated mouse pairs at MAPQ ≥30, nvichip kept 3,693 more correct pairs and 140 fewer incorrect pairs than Bowtie2. See the [benchmark details](docs/usage.md#benchmarks).

## License

[MIT](LICENSE)
