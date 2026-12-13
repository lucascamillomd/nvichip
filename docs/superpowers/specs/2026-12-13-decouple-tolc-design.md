# Decouple nvichip from Tree of Life Clock (ToLC)

## Intent

nvichip will be described in a Nature Communications paper as a standalone tool. Its interface and
defaults currently copy ToLC conventions: mark-name presets, ToLC NPZ input, "Tree of Life defaults"
in help text and docs. A reviewer would ask why a general tool's defaults come from another
pipeline. This project removes ToLC-only interfaces and restates the remaining defaults as nvichip's
own, with reasons. It is the first of two projects; the second adopts `research-standard` for the
benchmark and paper layer and regenerates every benchmark on the release this project produces.

## Goals

- No ToLC-only interface remains in the tool, its tests, `docs/usage.md` or the README text.
- Every default that changes results is nvichip's own, documented with its reason.
- Runs that convert to the new flags give byte-identical peak and count files to nvichip 1.1.
- Ship as nvichip 2.0, the version the paper cites.

## Non-goals

- No change to alignment, filtering, sampling or peak-calling algorithms.
- No change to the row sampler (`src/selection.*`), fragment bitflags (`types.hpp`), mask overlap
  scan or `per_peak_counts.tsv` format. Only their comments change, to drop ToLC references.
- `BENCHMARKS.md` measurements, `docs/*.csv`, the README figures, `docs/FIGURE_CONTRACT.md` and
  `scripts/plot_benchmarks.py` stay as they are; project 2 regenerates them without ToLC and
  replaces these files. (Builder's call: `plot_benchmarks.py` keeps its `"ToLC"` label so the
  current figures still rebuild from the current CSVs.)

## Anti-goals

- Hidden output changes. A converted 1.1 command must give identical peaks, or the difference is
  explained and accepted before release.
- Compatibility shims. This is a clean break; ToLC keeps its pinned build
  (`~/tolc-archive/nvichip-pinned-9bc1e44d`).

## Decisions

1. **Mark presets removed.** Delete `is_tolc_broad_mark` and the unused `apply_tolc_mark`
   (`include/nvichip/types.hpp:361-385`) and the `--mark` option. `--broad` is the only way to call
   broad peaks and keeps the current broad defaults (`PeakConfig`): genome background with
   `nolambda`, broad cutoff 0.10, 2 kb fixed extension, native paired spans. Each stays overridable.
   A former `--mark H3K27me3` run is reproduced by `--broad`.
2. **Batch manifest.** The `mark` column becomes `peaks`, taking `narrow` or `broad`. Columns stay:
   `sample_id, assay, peaks, layout, r1, r2, ctrl_r1, ctrl_r2, outdir`. Any other value is an error
   naming the line.
3. **Assay presets kept as nvichip's.** Rename `apply_tolc_assay` to `apply_assay_preset`. Values
   are unchanged: ChIP-seq and Mint-ChIP 500 bp maximum span, no dovetail, duplicates removed;
   CUT&RUN 1,000 bp span, dovetail allowed, duplicates removed; CUT&Tag as CUT&RUN but duplicates
   retained and marked. Help text and `docs/usage.md` give the reason for each (longer fragments and
   mate overhang from tethered cleavage; CUT&Tag duplicates are frequently genuine because of
   Tn5 insertion bias and low input).
4. **NPZ input removed.** Delete `read_tolc_npz` and its ZIP/NPY reader (`src/io_outputs.cpp`), the
   `NPZ` format and `.npz` detection (`src/alignment_input.cpp`), `.npz` input to `spp`, and NPZ
   from help text. CGF, SAM, BAM, BAMPE, BED and BEDPE remain.
5. **Defaults text.** Replace "run and callpeaks retain Tree of Life defaults" (`src/cli.cpp:136`)
   with nvichip's defaults and reasons: q ≤ 0.01 for `run`, `batch` and `callpeaks`, chosen as a
   stricter cutoff for direct-from-FASTQ calling; q ≤ 0.05 for the `macs3 callpeak` alias to match
   MACS3.
6. **README and BENCHMARKS text.** The README quick start and prose switch from `--mark` to
   `--broad` (`README.md:36,44,47`); its figures and figure captions are unchanged. In
   `BENCHMARKS.md`, only reproduction instructions that point at deleted scripts or NPZ input are
   removed (builder's call); the measurements stay until project 2.
7. **`batch` and `--broad`.** The manifest's `peaks` column decides peak type per row, so `batch`
   rejects `--broad` on the command line (builder's call). This is an accepted change from 1.1 and
   gets a rejection test.
8. **Version.** `src/version.hpp` becomes `2.0`.
9. **Helpers and tests.**
   - Delete `scripts/tolc_preset.py`.
   - Delete `tests/validate_and_bench.py` and `tests/bench_extended.py`; they read ToLC run
     directories and are replaced by project 2's pipeline.
   - `tests/compare_fragments.py` drops NPZ input and keeps BAM.
   - `tests/test_cli.py` replaces NPZ cases with CGF and `--mark` cases with `--broad`, and adds
     rejection tests for `--mark`, `-f NPZ` and an invalid manifest `peaks` value.
   - `tests/align_regression.py` drops the `tolc/bowtie2` image name from its docstring and uses
     `--broad`.
   - `tests/test_selection.cpp` keeps its reference draws, described as Python `random` reference
     values.
10. **Comments.** ToLC references in comments (`types.hpp`, `selection.hpp`, `io_outputs.hpp`,
   `mask_overlap.hpp`) describe current behavior without naming ToLC.

## Verification

- `make test-host`, `make -j4 test` and `python3 tests/align_regression.py` pass.
- Equivalence, run by a one-off harness kept outside the repo (builder's call): 1.1 at `6ac403b`
  against 2.0, QC on, comparing SHA-256 of the peak file and `per_peak_counts.tsv`.
  - Synthetic regression inputs: narrow and broad, single- and paired-end, with and without control;
    1.1 `--mark <broad mark>` against 2.0 `--broad`.
  - Real narrow: SRR2922261 (single-end) and the SRR6267315 10M-pair sample (paired-end), unchanged
    flags.
  - Real broad: LIB003726 (mouse H3K27me3 CUT&Tag, paired-end, SRR28400330) and LIB003678 (pig
    H3K4me1 ChIP-seq, single-end, ERR2731933). Only their filtered `fragments.npz` survive on disk
    (`~/tree-of-life-clock/results/runs/20261212T234945Z-b5cfc6cd/work/align/LIB003726/broad/` and
    `.../20261212T234414Z-ab114230/work/align/LIB003678/broad/`); no FASTQ is kept. Convert each once,
    outside the repo, to a format both versions read (CGF if 1.1 can write it from NPZ, otherwise
    BEDPE or BED; builder's call), then call 1.1 `--mark H3K27me3` / `--mark H3K4me1` against 2.0
    `--broad` on the same converted file. This checks broad peak calling and counts, not alignment;
    the removed presets act only after alignment.
- `grep -ri "tolc\|tree.of.life\|npz"` finds nothing in `src/`, `include/`, `tests/`, `scripts/` and
  `docs/usage.md`. `BENCHMARKS.md`, `docs/*.csv`, figure files and `scripts/plot_benchmarks.py` are
  excluded until project 2.

## Approaches considered

- **`--broad` brings current broad defaults (chosen).** Same outputs, one flag, no mark list.
- `--broad` switches only the peak type and every broad setting must be passed. Rejected: four or
  five required flags, and omissions fall back silently to narrow-style background settings.
- An editable mark-to-peak-type table. Rejected: the same ToLC coupling in a data file.

## Left to the builder

Commit structure, error-message wording, and help-text wording within the reasons above.
