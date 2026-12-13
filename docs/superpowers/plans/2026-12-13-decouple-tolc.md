# Decouple nvichip from ToLC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship nvichip 2.0 with no ToLC-only interfaces, nvichip's own documented defaults, and byte-identical outputs for converted 1.1 commands.

**Architecture:** Remove the mark-name presets (`--broad` becomes the only broad switch, the batch manifest gets a `peaks` column), remove NPZ input, rename the assay presets as nvichip's own, rewrite help text, comments and docs, delete ToLC-bound scripts, then prove equivalence against 1.1 (`6ac403b`) with a one-off harness kept outside the repo.

**Tech Stack:** C++20, CUDA, GNU Make, Python 3 test scripts.

**Spec:** `docs/superpowers/specs/2026-12-13-decouple-tolc-design.md`

## Global Constraints

- Clean break: no compatibility shims, no deprecation path for `--mark`, `-f NPZ` or the manifest `mark` column.
- No change to alignment, filtering, sampling or peak-calling algorithms. `src/selection.*`, fragment bitflags, the mask overlap scan and `per_peak_counts.tsv` format are unchanged except comments.
- Broad defaults stay exactly as `PeakConfig` has them: genome background with `nolambda`, broad cutoff 0.10, 2 kb fixed extension, native paired spans.
- Assay preset values are unchanged: ChIP-seq/Mint-ChIP 500 bp span, no dovetail, remove duplicates; CUT&RUN 1,000 bp, dovetail, remove; CUT&Tag 1,000 bp, dovetail, retain and mark.
- q ≤ 0.01 for `run`, `batch`, `callpeaks`; q ≤ 0.05 for the `macs3 callpeak` / `callpeak` alias.
- Version string `2.0`.
- `BENCHMARKS.md` measurements, `docs/*.csv`, README figures and captions, `docs/FIGURE_CONTRACT.md` and `scripts/plot_benchmarks.py` are not edited, except removal of `BENCHMARKS.md` reproduction instructions that name deleted scripts.
- After the last task, `grep -rniE "tolc|tree.of.life|npz" src include tests scripts docs/usage.md README.md` matches only `scripts/plot_benchmarks.py`.
- Docs describe 2.0 as it is: drop "Starting in 1.1…", "To reproduce 1.0…" and "earlier" notes in the lines this plan touches.

## Review Focus

1. A manifest with the old `mark` value (e.g. `H3K27me3`) in column 3 must fail with the line number and the accepted values, not run as narrow. Test in Task 1.
2. `--mark` anywhere on the command line, including `batch`, must fail with "Unknown argument: --mark", never be ignored. Test in Task 1.
3. A `.npz` path given to `callpeaks` or `spp` must fail clearly instead of being parsed as CGF by auto-detection. Test in Task 2.
4. `--broad` passed to `batch` alongside a manifest must fail, so a `narrow` row is never silently called broad. Test in Task 1.
5. `--paired` must still work for SAM/BAM input after NPZ removal (it now only selects BAMPE). Existing `--paired conflicts` test plus help text in Task 2.

---

### Task 1: Remove mark presets; manifest `peaks` column

**Files:**
- Modify: `include/nvichip/types.hpp:361-385` (delete `is_tolc_broad_mark`, `apply_tolc_mark`)
- Modify: `src/cli.cpp` (help lines 46, 69-71, 117; `resolve_presets` line 170; parse line 257; batch check 607-608); remove `mark` from `CliArgs` (`src/cli.hpp`)
- Modify: `src/main.cpp:319-345` (`read_manifest`)
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces: manifest columns `sample_id, assay, peaks, layout, r1, r2, ctrl_r1, ctrl_r2, outdir`; `peaks` ∈ {`narrow`, `broad`}; `broad` sets `CliArgs::force_broad = true` before `resolve_presets`.

- [ ] **Step 1: Write the failing tests** in `check()` of `tests/test_cli.py`:

```python
run("callpeaks", "-t", "reads.cgf", "--mark", "H3K27me3", expect="Unknown argument: --mark")
(work / "oldmark.tsv").write_text("s\tchip-seq\tH3K27me3\tse\tr1\t-\n")
run("batch", "-x", "idx", "--manifest", "oldmark.tsv", expect="Manifest line 1")
run("batch", "-x", "idx", "--manifest", "oldmark.tsv", expect="narrow or broad")
(work / "ok.tsv").write_text("s\tchip-seq\tbroad\tse\tr1\t-\n")
run("batch", "-x", "idx", "--manifest", "ok.tsv", "--broad", expect="peak type in the batch manifest")
```

Change `bad.tsv` to `"sample\tchip-seq\tnarrow\ttypo\tr1\t-\n"` (still expects "Manifest line 1"). Replace `["--mark", "H3K27me3", "--broad-pileup", "native"]` with `["--broad", "--broad-pileup", "native"]`, and both `"--mark", "H3K9me3"` with `"--broad"`.

- [ ] **Step 2: Run** `make -j4 build/nvichip && python3 tests/test_cli.py build/nvichip` — Expected: FAIL at the `--mark` assertion (currently accepted).

- [ ] **Step 3: Implement.** Delete the two functions and the `--mark` option and field. `resolve_presets` tests only `a.force_broad`. In `read_manifest`: column 3 must be `narrow` or `broad`, else throw `"Peak type must be narrow or broad"` (wrapped by the existing "Manifest line N" handler); update the size/empty message to "including sample ID and peak type". Batch check at `cli.cpp:607`: add `|| a.force_broad`, message `"Provide reads, assay and peak type in the batch manifest"`. Help: `--manifest` line lists `peaks(narrow|broad)`; delete the `--mark` line; `--broad` line reads "Call broad peaks (genome background, cutoff 0.10, 2 kb extension)".

- [ ] **Step 4: Run** the Step 2 command — Expected: `[PASS]`.

- [ ] **Step 5: Commit** `git commit -am "Replace mark-name presets with --broad and a manifest peaks column"`

### Task 2: Remove NPZ input

**Files:**
- Modify: `src/io_outputs.cpp:262-520` (delete ZIP/NPY reader and `read_tolc_npz`), `include/nvichip/io_outputs.hpp:54-56`
- Modify: `src/alignment_input.cpp:84,196,212`, `src/alignment_input.hpp:7`
- Modify: `src/cli.cpp:37,42,54,105,283`; `src/main.cpp:35`; comment `src/macs3_gpu.cu:311`
- Modify: `tests/compare_fragments.py` (drop `.npz` branch, lines ~2 and 65-72)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests.** Delete `write_npz`, the `zipfile` import, `reads.npz`/`short.npz`/`empty.npz` creation and their two `expect` runs. Add:

```python
(work / "reads.npz").write_bytes(b"PK")
run("callpeaks", "-t", "reads.cgf", "-f", "NPZ", expect="Unsupported format: NPZ")
run("callpeaks", "-t", "reads.npz", expect="Unsupported input: reads.npz")
run("spp", "-t", "reads.npz", expect="Unsupported input: reads.npz")
```

Replace the `for suffix in ("npz", "cgf")` loop with the `cgf` case only and assert `peaks("cgf").startswith("a\t100\t300\t")`; change remaining `reads.npz` / `peaks("npz")` uses to `reads.cgf` / `peaks("cgf")`. Final print: `"[PASS] CLI validation, CGF, control remapping and masking"`.

- [ ] **Step 2: Run** `python3 tests/test_cli.py build/nvichip` — Expected: FAIL at `-f NPZ` (currently accepted).

- [ ] **Step 3: Implement.** Delete the NPZ reader. In `load_peak_input` AUTO detection, a path ending `.npz` throws `"Unsupported input: " + path + " (use CGF, SAM, BAM, BED or BEDPE)"` before the CGF fallback. Remove `NPZ` from the format whitelist and help. Help `--paired` reads "Treat SAM/BAM input in callpeaks as paired-end (BAMPE)"; `spp` line says "from .cgf". HTSlib error: "use CGF, BED or BEDPE". Drop `<zlib>` include from `io_outputs.cpp` only if nothing else there uses it.

- [ ] **Step 4: Run** `make -j4 test` — Expected: all binaries pass, `[PASS]` from `test_cli.py`.

- [ ] **Step 5: Commit** `git commit -am "Remove NPZ fragment input"`

### Task 3: nvichip's own presets, defaults text, comments, version

**Files:**
- Modify: `include/nvichip/types.hpp:10,41,65,331-332` (rename `apply_tolc_assay` → `apply_assay_preset(AssayType, AlignConfig&, FilterConfig&)`, comments)
- Modify: `src/cli.cpp:136,163`; `src/selection.hpp:10`; `include/nvichip/io_outputs.hpp:18`; `include/nvichip/mask_overlap.hpp:31`; `tests/test_selection.cpp:31`
- Modify: `src/version.hpp` → `"2.0"`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing test** — in the `--version` loop of `test_cli.py`: `assert result.stdout.startswith("nvichip 2.0")`.
- [ ] **Step 2: Run** `python3 tests/test_cli.py build/nvichip` — Expected: FAIL (`nvichip 1.1`).
- [ ] **Step 3: Implement.** Rename and update the one call site. Replace `cli.cpp:136` with: "run, batch and callpeaks call at q <= 0.01, a stricter cutoff for calling directly from FASTQ; callpeak matches MACS3 at q <= 0.05." Above `apply_assay_preset`, one comment line per assay giving the reason (CUT&RUN/CUT&Tag: tethered cleavage gives longer fragments and mate overhang; CUT&Tag: duplicates are often genuine given Tn5 insertion bias and low input). Comments that named ToLC describe the behavior: Python `random`-compatible selection sampling, fragment bitflags, exact per-peak overlap scan, per-peak counts table.
- [ ] **Step 4: Run** `make -j4 test` — Expected: PASS.
- [ ] **Step 5: Commit** `git commit -am "State assay presets and defaults as nvichip's own and release 2.0"`

### Task 4: Delete ToLC-bound scripts

**Files:**
- Delete: `scripts/tolc_preset.py`, `tests/validate_and_bench.py`, `tests/bench_extended.py`
- Modify: `tests/bench_revisions.py:11` (inline `NVICHIP_BIN = Path(__file__).resolve().parents[1] / "build/nvichip"` and a `run_cmd(cmd, *, cwd=None, check=True)` wrapper over `subprocess.run(..., capture_output=True, text=True)` with the same return value the callers use)
- Modify: `tests/align_regression.py:4,587` (generic image example `--docker-image <bowtie2-image>`; `--mark H3K27me3` → `--broad`)

- [ ] **Step 1: Delete and edit** as listed.
- [ ] **Step 2: Run** `python3 tests/bench_revisions.py --help` — Expected: usage text, no ImportError. Run `python3 tests/align_regression.py` — Expected: PASS (needs `bowtie2-build`).
- [ ] **Step 3: Commit** `git commit -am "Remove ToLC-bound helper and benchmark scripts"`

### Task 5: Documentation

**Files:**
- Modify: `README.md:36,44,47,51,53`
- Modify: `docs/usage.md:66-77,120-140` (assay table reasons, `--broad` bullet, NPZ paragraph, manifest example)
- Modify: `BENCHMARKS.md:300` (remove the `validate_and_bench.py` instruction only)

- [ ] **Step 1: Edit.**
  - README: drop `--mark H3K27ac` from the narrow example. Replace `--mark H3K27me3` with `--broad`. Line 47 becomes "`--broad` calls broad peaks, so this writes only `methylation/peaks.broadPeak`." Lines 51 and 53 state the current paired broad behavior and the `--broad-pileup fixed` option without "now" or "earlier".
  - usage.md: under the assay table, add a sentence per preset reason. The `--broad` bullet lists its defaults with no mark list. The pileup bullet drops the 1.0/1.1 history. Delete the NPZ example line and the NPZ/preset-helper sentence. Change the manifest header to `peaks` with rows `narrow` and `broad`.
- [ ] **Step 2: Run** `grep -rniE "tolc|tree.of.life|npz|--mark" src include tests scripts docs/usage.md README.md` — Expected: matches only in `scripts/plot_benchmarks.py`.
- [ ] **Step 3: Commit** `git commit -am "Document nvichip 2.0 flags and defaults"`

### Task 6: Release equivalence check (outside the repo)

Harness lives in the session scratchpad; nothing from it is committed. Results go in the PR description.

- [ ] **Step 1: Build 1.1.** `git worktree add <scratch>/v11 6ac403b && make -C <scratch>/v11 -j4`; confirm `nvichip --version` prints `1.1`.
- [ ] **Step 2: Convert broad inputs.** Write `<scratch>/npz_to_bed.py` (numpy) that reads each `fragments.npz` below and writes rows flagged mapped and not duplicate (bits from `include/nvichip/types.hpp`) as BEDPE `contig start end` (paired, LIB003726) or BED6 with strand (single-end, LIB003678). Both versions read the same file, so ToLC fidelity is irrelevant.
  - `~/tree-of-life-clock/results/runs/20261212T234945Z-b5cfc6cd/work/align/LIB003726/broad/fragments.npz`
  - `~/tree-of-life-clock/results/runs/20261212T234414Z-ab114230/work/align/LIB003678/broad/fragments.npz`
- [ ] **Step 3: Locate narrow inputs.** Trimmed FASTQs for SRR2922261 (single-end) and the SRR6267315 10M-pair sample plus the GRCm39 index and the SRR2922261 artefact mask; `~/nvichip/build/rev/pe/r{1,2}.fq.gz` is a candidate for the paired sample. If any cannot be found, stop and report; do not substitute other libraries.
- [ ] **Step 4: Run pairs, QC on** (no `--peaks-only`), and compare SHA-256 of the peak file and `per_peak_counts.tsv`:
  - synthetic: the `test_cli.py` CGF cases narrow/broad, single/paired, with and without control: 1.1 `--mark H3K27me3` vs 2.0 `--broad`, and unchanged narrow flags;
  - real narrow: commands from `BENCHMARKS.md` "Reproduce" section, identical flags minus `--peaks-only`;
  - real broad: `callpeaks -t <converted>` with 1.1 `--mark H3K27me3` / `--mark H3K4me1` vs 2.0 `--broad`, same `-g` (mouse 2654605484; pig from its run's `receipt.json`).

  Expected: every pair identical. Any difference: stop, investigate, and report it to the user before release.
- [ ] **Step 5: Full checks.** `make test-host && make -j4 test && python3 tests/align_regression.py` — Expected: all PASS. Re-run the Task 5 grep — Expected: matches only in `scripts/plot_benchmarks.py`.
- [ ] **Step 6: Remove** the `v11` worktree.
