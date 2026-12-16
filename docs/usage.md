# Command guide

The [quick start](../README.md) covers installation and FASTQ input. Run `nvichip --help` for the full option list.

## Build options

You need a CUDA Toolkit with CUB, a C++20 compiler with OpenMP, Make, zlib and OpenSSL development headers. We tested Ubuntu 22.04 on WSL 2 with GCC 11.4 and CUDA 13.3.

| Goal | Command |
|---|---|
| Build without installing | `make -j4` then `./build/nvichip --version` |
| Choose an installation directory | `make -j4 install PREFIX=/path/to/prefix` |
| Set the CUDA Toolkit path | `make -j4 CUDA_HOME=/usr/local/cuda` |
| Target a GPU with compute capability 8.9 | `make -j4 CUDA_ARCH=89` |
| Disable HTSlib and libdeflate | `make -j4 BUILD_DIR=build/minimal HTS_PREFIX= LIBDEFLATE_PREFIX=` |

The default build targets GPUs visible to `nvcc`. Set `CUDA_ARCH` when building on a host without the target GPU. Use a new `BUILD_DIR` when changing compiler options or dependencies.

The build uses `pkg-config` to find HTSlib and libdeflate. HTSlib enables SAM and BAM input and BAM output. SAM output always works. Libdeflate speeds up decoding of both single-member and multi-member gzip streams. To use libraries outside the system paths, set `HTS_PREFIX` or `LIBDEFLATE_PREFIX` in `config.local.mk` or on the make command line. Each prefix should contain `include` and `lib` directories (both prefixes embed runtime `rpath` entries).

## Choose a command

| Command | Input and output | Meaning of `-p` and `-q` |
|---|---|---|
| `run` | FASTQ to filtered fragments and peaks in one process | Host threads and false discovery rate cutoff |
| `batch` | A tab-separated manifest of libraries on one genome | Same as `run` |
| `bowtie2` | FASTQ to unfiltered SAM on stdout, or a file with `-S` or `--emit-bam` | Host threads and FASTQ input |
| `align` | FASTQ to alignment metrics and optional fragment or alignment files | Same as `bowtie2` |
| `macs3 callpeak` or `callpeak` | Tags or alignments to named peaks, summits for narrow peaks, counts and metrics | Unadjusted p-value or false discovery rate cutoff |
| `callpeaks` | Filtered fragments to peaks with the same defaults as `run` | Unadjusted p-value or false discovery rate cutoff |
| `spp` | Single-end fragments to strand correlation and fragment length estimates | Use `-t` for input |

The default q-value cutoff is **0.05** for `macs3 callpeak` and its alias `callpeak`. It is **0.01** for `run`, `batch` and `callpeaks`, a stricter cutoff for calling directly from FASTQ. For `run` and `batch`, use `--pvalue` for an unadjusted p-value. The default `--seed` is 42.

## Align reads

```bash
nvichip bowtie2 --sensitive -p 8 -x genome -U chip.fastq.gz -S chip.sam
nvichip bowtie2 --very-sensitive -x genome -1 chip_R1.fastq.gz -2 chip_R2.fastq.gz \
  --fr --no-mixed --no-discordant --no-unal -I 0 -X 500 -S paired.sam
```

The `bowtie2` subcommand is optional when the command starts with alignment options. Use regular 32-bit Bowtie2 indexes. Keep the `.1.bt2`, `.2.bt2` and `.4.bt2` files together. Positions must fit signed 32-bit integers.

- Supply adapter-trimmed four-line FASTQ, plain or gzipped. Use comma-separated lane lists in matching order. One stream can use `-` for stdin. Reads can have up to 512 bases after trimming.
- Use `--phred64` for Phred+64 input. The default is Phred+33. `--ignore-quals` uses the maximum mismatch penalty but preserves base qualities for duplicate selection.
- `-s` skips reads or pairs across lanes. `-u` limits how many to read after skipping. `-5` and `-3` trim the ends of each mate.
- `--very-fast`, `--fast`, `--sensitive` and `--very-sensitive` select search effort. Append `-local` for local alignment. The default is sensitive end-to-end alignment.
- `-N`, `-L` and `-i` set seed mismatches, length and spacing. `--score-min`, `--n-ceil`, `--mp`, `--np`, `--ma`, `--rdg`, `--rfg` and `--gbar` control scoring. `--nofw` and `--norc` restrict the strand of the read or first mate.
- Use `-I` and `-X` to bound fragment length. Use `--dovetail`, `--no-overlap` and `--no-contain` to change pair geometry. These restrictions also apply when a mapped mate guides a search for its partner. nvichip reports one placement and supports concordant forward/reverse pairs only.
- `--xeq` distinguishes matches and substitutions in CIGAR. Use `--rg-id` with repeated `--rg` fields for a read group. `--no-hd` and `--no-sq` suppress SAM headers or sequence lines. BAM requires a reference dictionary.

### Mapping differences

The GPU searches at most 16 seeds per strand. With `-N 1`, a missing exact seed can use the rarest interval found with one substitution. The paired search prioritizes whole-read matches. For dense end-to-end paired search, `--very-sensitive` uses up to 64 candidates per mate, including up to 20 further seed extensions.

In end-to-end mode, if only one mate has too many exact hits to list, nvichip first checks the other mate’s perfect matches for competing pairs. If both lists exceed the search budget, nvichip assigns MAPQ 1 to any perfect pair it finds. Such pairs fail the default MAPQ 30 filter.

The [paired search in Bowtie2](https://github.com/BenLangmead/bowtie2/blob/v2.5.5/aligner_sw_driver.cpp#L2428-L2454) informed the threshold for competing alignments. Search order, tie breaking, gap placement and mapping quality can differ.

With default end-to-end scoring, nvichip keeps competitors within four score points of a perfect pair when it calculates MAPQ. This reduces confidence in nearly identical copies. A single mismatch below Phred 30 can increase MAPQ relative to Bowtie2's scoring rule when both mates independently support the same placement and both score poorly at the alternative. Specifying `--score-min` bypasses these two adjustments. Overlapping mates that share a substitution can also support higher MAPQ. These checks preserve the alignment scores and mismatch tags. See [alignment accuracy](../README.md#alignment-accuracy) for results at MAPQ 30.

## Filter and call peaks

For FASTQ runs, the default minimum mapping quality is 30 on both mates. `--calling-contigs` accepts a comma-separated list or one contig per line. `--mask` removes whole peaks that overlap intervals in a BED file. Set `-g` to the effective genome size used by the reference workflow. If omitted for FASTQ, nvichip counts unambiguous bases on the selected contigs.

| Assay | Maximum span | Dovetail pairs | Duplicates |
|---|---:|---|---|
| `chip-seq` or `mint-chip` | 500 bp | Exclude | Remove |
| `cut-and-run` | 1,000 bp | Allow | Remove |
| `cut-and-tag` | 1,000 bp | Allow | Retain and mark |

ChIP-seq and Mint-ChIP fragments come from sonication and fit within 500 bp, so mates should not overhang. CUT&RUN and CUT&Tag cleave at a tethered enzyme, which yields longer fragments and mates that overhang each other. CUT&Tag keeps and marks duplicates because many are genuine, given Tn5 insertion bias and low input.

Duplicate selection groups single reads by strand and 5' coordinate and pairs by both 5' coordinates, regardless of mate order. The highest sum of Phred scores of at least 15 wins. Input order breaks ties. `--usable-cap` samples the filtered library.

- Narrow peaks use the paired fragment length or an estimated single-end extension. For dovetail pairs, the pileup uses the distance between aligned 5' ends. Overlap counts use the outer alignment span.
- `--broad` selects broad peaks. The defaults for `run`, `batch` and `callpeaks` are genome-wide background, a second cutoff of 0.10 and a 2,000 bp extension for fixed pileups. Use `--broad-bg local` for local background.
- Paired-end broad calls use observed fragment spans by default (`--broad-pileup native`). Specifying `--extsize` alone leaves this mode active. In `run`, `batch` or `callpeaks`, use `--broad-pileup fixed` to extend mate 1 instead. Single-end broad calls always use fixed extension and accept the same flags. The MACS3-compatible `callpeak` command retains native paired spans.
- Single-end strand cross-correlation uses a diagnostic sample of up to 15 million reads. Narrow FASTQ runs recheck ambiguous estimates at full depth. Use `--spp-cap 0` for one full-depth pass. A fixed `--extsize` skips automatic narrow peak length selection. The fallback is 200 bp. `--frip-extsize` sets the overlap length for broad single-end calls.

### Trim raw reads

Use `--trim` (recommended) or `--fastp EXE` only for raw input. Without either flag, nvichip consumes the supplied reads directly.

- **`--trim`** runs nvichip's built-in fastp 1.3.6-compatible trimmer, raw validator and QC reporter in process with zero extra build dependencies (no `nlohmann-json3-dev` or external `fastp` executable required). It uses a 1 GiB GPU-accelerated duplication Bloom filter when at least 6 GiB of VRAM is free (released before peak calling and SPP), falling back automatically to demand-paged host memory otherwise. Reports record `"trimmer": "nvichip"`, `"fastp_compat_version": "1.3.6"` and `"summary.fastp_version": "nvichip-2.0"`.
- **`--fastp EXE`** streams an external trusted fastp 1.3.6 executable over Linux pipes (`memfd_create` and `/proc/self/fd`). Building with `--fastp EXE` support requires `nlohmann-json3-dev` (`<nlohmann/json.hpp>`).

```bash
# Built-in fastp 1.3.6-compatible trimming (recommended, no external fastp needed)
nvichip run -x genome -1 raw_R1.fq.gz -2 raw_R2.fq.gz \
  --trim --assay chip-seq --trim-poly-g off -p 8 -o paired
nvichip run -x genome -U raw.fq.gz \
  --trim --assay cut-and-run --trim-adapter none -p 8 -o single

# External fastp 1.3.6 streaming (requires nlohmann-json3-dev at build time)
nvichip run -x genome -1 raw_R1.fq.gz -2 raw_R2.fq.gz \
  --fastp /path/to/fastp --assay chip-seq --fastp-poly-g off -o paired
```

Both modes apply the same fastp 1.3.6 filtering rules (Phred 15, at most 40% unqualified bases, at most five Ns), eight-worker paired insert-size sampling (`(pair_index / 1000) % 8 == 0`), and strict raw input validation over every record, including discarded mates. The GPU aligns retained reads as batches arrive.

| Setting (`--trim-*` or `--fastp-*`) | Behavior |
|---|---|
| `--trim-length N` / `--fastp-length N` | Default 35 bases, or 20 for CUT&RUN and CUT&Tag |
| `--trim-adapter auto` / `--fastp-adapter auto` | Default single-end detection or paired detection (`--detect_adapter_for_pe`) |
| `--trim-adapter none` / `--fastp-adapter none` | Disable adapter trimming |
| `--trim-adapter SEQ` / `--fastp-adapter SEQ` | Explicit uppercase ACGT sequence. Optionally add `--trim-adapter2 SEQ` / `--fastp-adapter2 SEQ` for R2 |
| `--trim-poly-g auto` / `--fastp-poly-g auto` | Default decision from the instrument header. Use `on` or `off` to force a policy |
| `--trim-front1 N --trim-front2 N` | Required only for paired Mint-ChIP (or `--fastp-front1 N --fastp-front2 N`). Supply both prefix lengths, including any zero |

Use one regular, four-line Phred+33 FASTQ or FASTQ.gz per mate, with reads up to 512 bases. `-U` always means single-end. Prepare split runs, interleaved input, barcode extraction and other protocols separately with fastp, then omit `--trim` and `--fastp`. Integrated trimming is incompatible with stdin, additional trimming (`-5`/`-3`), skipping (`-s`), read limits (`-u`), `--phred64`, `--refine-peaks` and `--peaks-only`.

Controls must also be raw and share the treatment's trim settings. A batch uses the same flags for all rows, with length defaults resolved per assay. Run separate commands when settings differ. For each library, nvichip writes `fastp.html` and `fastp.json`, with a `control.` prefix for control reports. The JSON keeps fastp's summary, filtering, duplication, insert-size and adapter-cutting fields and adds `singletons_discarded`. Only intact pairs enter alignment. No trimmed FASTQ is saved. Check the exit status before using any output.

The external eight-worker fastp duplication estimate can vary slightly between independent runs on identical inputs; `--trim` uses a deterministic two-phase Bloom filter. nvichip always calculates alignment duplicate counts separately from aligned fragments. To run the optional integration test, put fastp 1.3.6 and `bowtie2-build` on `PATH` and run `python3 tests/test_fastp.py --binary build/nvichip --mode native` (or `--mode both` when built with `nlohmann-json3-dev`).

### Refine paired-end peaks

Refinement is off by default. Use `--refine-peaks` without a value for paired end-to-end `run` or all-paired `batch` inputs. It requires an HTSlib build, `bowtie2` on `PATH`, a complete Bowtie2 index and regular FASTQ files that nvichip can read twice.

```bash
nvichip run -x genome -1 chip_R1.fastq.gz -2 chip_R2.fastq.gz \
  --very-sensitive --refine-peaks -p 14 -o refined
```

nvichip calls preliminary peaks on the GPU. It pads each interval by the largest applicable distance among the fragment span limit, peak gap, broad extension and half the local background window.

Bowtie2 realigns every mapped treatment and control pair that overlaps these regions against the full genome, including low-MAPQ pairs and duplicates. Set the number of Bowtie2 threads with `-p`. Unmapped pairs and pairs placed elsewhere stay unchanged. The cost grows with the number of pairs in the padded regions.

nvichip then repeats duplicate marking, filtering and peak calling across the entire library before masking. No reference peak file is needed.

Allow about 36 bytes of extra host memory per input pair, plus temporary buffers and the Bowtie2 index. Omit `--peaks-only` to see `refinement_backend`, `rechecked_pairs`, `rechecked_control_pairs` and `refinement_s` under `alignment` in `metrics.json`. The alignment stage counts describe the initial GPU search. Mapped totals and downstream metrics reflect the final placements. With `run`, use `--emit-cgf` to export the final fragments. Refinement cannot be combined with `-S` or `--emit-bam`.

### Existing alignments and fragments

```bash
nvichip macs3 callpeak -t chip.bam -c input.bam -f BAMPE --keep-dup all \
  -g mm -q 0.01 -n sample --outdir peaks
nvichip callpeak -t lane1.bam lane2.bam -f BAM --nomodel --extsize 180 \
  --broad --broad-cutoff 0.10 -g mm -n domain --outdir domains
```

Select `-f BAMPE` for paired fragments. It uses one proper first-mate record per pair and absolute template length. `-f BAM` and `-f SAM` use single tags. The reader skips unmapped, secondary, supplementary and QC-failed records. Apply your mapping quality filter before supplying alignments. Pool files after `-t` or `-c` with matching reference dictionaries.

`callpeak` defaults to one copy per position, local background and native paired spans for broad peaks. Use `--keep-dup all` after duplicate removal or `--keep-dup auto` for a limit based on treatment depth. The command writes `NAME_peaks.narrowPeak` or `NAME_peaks.broadPeak`.

- For single-end data, `callpeak` estimates fragment length by strand correlation. Use `--nomodel --extsize N` for a fixed length.
- For paired input, `callpeak` ignores `--tsize`. It sets the default minimum peak length and gap from the mean template length before applying duplicate limits. Control scaling uses the mean after filtering.
- With a control, each nonzero background window must cover at least the fragment length. When both are enabled, `--llocal` must be at least `--slocal`. Without a control, only `--llocal` sets the local background.

Some MACS3 formats, model fitting options and auxiliary reports are unavailable.

BED input uses zero-based, half-open intervals. Column six gives the strand and defaults to forward when omitted. MACS3-style BEDPE uses **three columns per fragment**, chromosome, start and end. Convert BEDTools mate records first. Specify `-g` for BED inputs. The fallback is the human genome preset `hs`. Other presets are `mm`, `ce` and `dm`.

```bash
nvichip align -x genome -U chip.fastq.gz --emit-cgf chip.cgf -o filtered
nvichip callpeaks -t chip.cgf -g mm -o recalled
nvichip spp -t chip.cgf
```

CGF stores the read layout.

## Batch runs

Use `batch` to load the index once for multiple libraries. Save this example as a tab-separated `manifest.tsv`. Use `-` for a missing field.

```text
sample_id	assay	peaks	layout	r1	r2	ctrl_r1	ctrl_r2
ac	chip-seq	narrow	pe	chip_R1.fastq.gz	chip_R2.fastq.gz	-	-
me	chip-seq	broad	se	chip.fastq.gz	-	input.fastq.gz	-
```

```bash
nvichip batch -x genome --manifest manifest.tsv --peaks-only -o results
```

The default output directories are `results/ac` and `results/me`. An optional ninth field overrides the output directory per library.

## Output files

Use a fresh directory for each run. `--peaks-only` writes the retained peak file and any explicit exports. In `run` and `align`, select one of `-S FILE` or `--emit-bam FILE` for the unfiltered treatment alignments. Both accept `-` for stdout. `--emit-cgf FILE` saves the filtered treatment fragments. Alignment exports add CPU traceback work.

By default, `run`, `batch` and `callpeaks` write per-library files.

| File | Contents |
|---|---|
| `peaks.narrowPeak` or `peaks.broadPeak` | Retained peaks in 10 or 9 columns |
| `masked_peaks.*Peak` | Removed peaks when a mask excludes calls |
| `per_peak_counts.tsv` | Total fragments and marked duplicates per retained peak |
| `metrics.json` | Alignment, filtering, strand correlation, peak statistics, fraction of reads in peaks and timings |

Counts use one-based retained row numbers. Peak IDs preserve the order before masking. The fraction of reads in peaks counts each fragment once. `--profile` adds synchronized GPU timings and increases wall time.

For paired-end peak calls, `peaks.median_span_bp` in `metrics.json` (or `NAME_metrics.json` for `callpeak`) reports the lower median of the selected treatment fragments. This includes fragments outside peaks and excludes controls. After filtering, duplicate handling and any depth sampling, sort the **observed outer spans** in bases and take zero-based index `(n - 1) // 2`. The calculation uses the stored span without adding the TLEN adjustment. For BAMPE input the reader stores the absolute template length as the span.

This QC value does not affect peak calling. It is absent for single-end libraries, alignment-only runs and empty treatments, and is written only when positive.

## Run the tests

The tests use synthetic inputs and Python 3. `make test` needs a GPU. The alignment test needs `bowtie2-build`, and its refinement cases need HTSlib and `bowtie2` on `PATH`.

```bash
make test-host
make -j4 test
python3 tests/align_regression.py
```
