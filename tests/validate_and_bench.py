#!/usr/bin/env python3
"""
Comprehensive accuracy validation and CPU vs GPU benchmark suite for nvichip
against tree-of-life-clock's pinned Bowtie2 2.5.5 + samtools + MACS3 3.0.4.
"""

import argparse
import gzip
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from compare_peaks import interval_jaccard_and_overlap, load_peaks

TOLC_ROOT = Path(os.getenv("TOLC_ROOT", Path.home() / "tree-of-life-clock"))
MACS3_BIN = TOLC_ROOT / ".venv/bin/macs3"
NVICHIP_BIN = Path(os.getenv("NVICHIP_BIN", Path(__file__).resolve().parent.parent / "build/nvichip"))


def run_cmd(cmd, *, cwd=None, check=True):
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt = time.perf_counter() - t0
    if check and res.returncode != 0:
        print("CMD FAILED:", " ".join(map(str, cmd)), file=sys.stderr)
        print("STDOUT:", res.stdout[-2000:], file=sys.stderr)
        print("STDERR:", res.stderr[-2000:], file=sys.stderr)
        raise RuntimeError(f"Command exited with {res.returncode}")
    return dt, res.stdout, res.stderr


def check_peak_rows(gpu, *references):
    """Count exact MACS3 rows, including IDs, printed scores and summit offsets."""
    def rows(paths):
        for path in paths:
            if path.is_file():
                with path.open("rb") as stream:
                    for row in stream:
                        if row.strip() and not row.startswith((b"track ", b"#")):
                            yield row.rstrip(b"\r\n")

    reference = Counter(rows(references))
    return sum((Counter(rows([gpu])) & reference).values()), sum(reference.values())


def check_peak_counts(gpu, reference):
    """Compare retained intervals by coordinate, allowing masked rows in the GPU file."""
    def rows(path):
        with path.open() as stream:
            next(stream)
            for line in stream:
                _, chrom, start, end, count, duplicates = line.rstrip().split("\t")
                yield (chrom, start, end), (int(count), int(duplicates))

    observed = dict(rows(gpu))
    matched = total = 0
    for interval, counts in rows(reference):
        total += 1
        matched += observed.get(interval) == counts
    return matched, total


def test_real_tolc_macs3(strict=False):
    """Compare calls with the five recorded Tree of Life libraries."""
    failed = []
    print("\n" + "=" * 78)
    print("1. Peak calling on filtered Tree of Life libraries")
    print("=" * 78)

    cases = [
        {
            "name": "Real Mouse SE Narrow (LIB002455, 24.67M frags, GRCm39)",
            "run": "20261212T044918Z-251a6106",
            "lib": "LIB002455",
            "kind": "narrow",
            "paired": False,
        },
        {
            "name": "Real Mouse SE Narrow (LIB002335, 7.84M frags, GRCm39)",
            "run": "20261211T204408Z-c9e2cec7",
            "lib": "LIB002335",
            "kind": "narrow",
            "paired": False,
        },
        {
            "name": "Real Pig SE Broad (LIB003678, 44.16M frags)",
            "run": "20261208T102228Z-8cdb1d80",
            "lib": "LIB003678",
            "kind": "broad",
            "paired": False,
        },
        {
            "name": "Real Mouse PE Broad (LIB003726, 8.06M frags)",
            "run": "20261209T001009Z-5077fcf1",
            "lib": "LIB003726",
            "kind": "broad",
            "paired": True,
        },
        {
            "name": "Real Mouse PE Narrow (LIB003715, 40.86M frags, GRCm39)",
            "run": "20261208T204240Z-82acc801",
            "lib": "LIB003715",
            "kind": "narrow",
            "paired": True,
        },
    ]

    for c in cases:
        rdir = TOLC_ROOT / "results/runs" / c["run"] / "work"
        caller_json = rdir / "call_peaks" / c["lib"] / "caller.json"
        npz_path = rdir / "filter" / c["lib"] / c["kind"] / "calling.npz"
        if not npz_path.exists():
            # Try alternate subdir
            cands = list((rdir / "filter" / c["lib"]).glob("*/calling.npz")) if (rdir / "filter" / c["lib"]).exists() else []
            if cands:
                npz_path = cands[0]
        if not caller_json.exists() or not npz_path.exists():
            if strict:
                failed.append(c["lib"])
            print(f"[SKIP] {c['name']} (files evicted/missing: {npz_path})")
            continue

        meta = json.loads(caller_json.read_text())
        fmt = meta["peak_format"]
        ref_peak_file = rdir / "call_peaks" / c["lib"] / f"peaks.{fmt}"
        ref_masked_file = rdir / "call_peaks" / c["lib"] / f"masked_peaks.{fmt}"
        ref_peaks = load_peaks(ref_peak_file)
        if ref_masked_file.exists():
            # Compare the raw calls before masking.
            ref_peaks.extend(load_peaks(ref_masked_file))

        cpu_macs3_s = meta["caller"]["elapsed_s"]
        gsize = meta["effective_genome_size"]["value"]

        with tempfile.TemporaryDirectory(prefix="nvichip_macs_") as td:
            cmd = [
                str(NVICHIP_BIN), "callpeaks",
                "-t", str(npz_path),
                "-g", str(gsize),
                "-q", str(meta["qvalue"]),
                "-o", td,
                "-n", "peaks",
            ]
            if c["paired"]:
                cmd.append("--paired")
            if c["kind"] == "broad":
                bc = meta["broad"]
                cmd += ["--broad", "--broad-cutoff", str(bc["cutoff"]),
                        "--extsize", str(bc["extension_bp"]), "--broad-bg", bc["background"]]
                if not c["paired"]:
                    cmd += ["--frip-extsize", str(meta["extension"]["fragment_length_bp"])]
            elif not c["paired"]:
                ext = meta["extension"]["fragment_length_bp"]
                cmd += ["--extsize", str(ext), "--no-spp"]
                dt_spp, spp_out, _ = run_cmd([str(NVICHIP_BIN), "spp", "-t", str(npz_path)])
                print(f"  [SPP] {c['lib']} recorded={ext}bp | GPU SPP ({dt_spp:.3f}s): {spp_out.strip()}")

            dt_gpu, _, _ = run_cmd(cmd)
            gpu_peaks = load_peaks(Path(td) / f"peaks.{fmt}")
            metrics = json.loads((Path(td) / "metrics.json").read_text())
            ov = interval_jaccard_and_overlap(gpu_peaks, ref_peaks)
            gpu_call_s = metrics["peaks"]["elapsed_s"]
            speedup_call = cpu_macs3_s / gpu_call_s if gpu_call_s > 0 else 0
            speedup_wall = cpu_macs3_s / dt_gpu if dt_gpu > 0 else 0

            print(f"\n>>> {c['name']}")
            print(f"    CPU MACS3 3.0.4: {cpu_macs3_s:7.2f} s  |  GPU peak call: {gpu_call_s:6.3f} s ({speedup_call:5.1f}x)  |  GPU wall (incl. NPZ load+scan): {dt_gpu:6.3f} s ({speedup_wall:5.1f}x)")
            print(f"    Exactly matching intervals: {ov['exact_intervals']} / {ov['n_ref']}")
            rows, total = check_peak_rows(Path(td) / f"peaks.{fmt}", ref_peak_file, ref_masked_file)
            print(f"    Exactly matching complete peak rows: {rows} / {total}")
            matches = rows == total == len(gpu_peaks)
            counts = ref_peak_file.parent / "per_peak_counts.tsv"
            if counts.exists():
                same, total = check_peak_counts(Path(td) / "per_peak_counts.tsv", counts)
                matches &= same == total
                print(f"    Matching retained peak counts (total and duplicate): {same} / {total}")
            if strict and (not matches or not counts.exists()):
                failed.append(c["lib"])
            print(f"    Peaks: GPU={ov['n_gpu']} vs MACS3={ov['n_ref']} | bp-Jaccard={ov['bp_jaccard']:.4f} | Recall={ov['peak_recall_vs_ref']:.4f} | Precision={ov['peak_precision_vs_ref']:.4f}")

    if failed:
        raise SystemExit("Missing inputs or mismatched peak rows/counts: " + ", ".join(failed))


def revcomp(s):
    return s.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def mutate_read(seq, rng, sub_rate=0.005, indel_rate=0.0005):
    bases = "ACGT"
    out = []
    quals = []
    i = 0
    n = len(seq)
    while i < n:
        r = rng.random()
        if 4 <= i < n - 4 and r < indel_rate:
            if rng.random() < 0.5 and len(out) < n:
                # 1bp insertion
                out.append(bases[rng.randrange(4)])
                quals.append("I")
            else:
                # 1bp deletion
                i += 1
                continue
        b = seq[i]
        if r < sub_rate and b in "ACGT":
            alts = [x for x in bases if x != b]
            out.append(alts[rng.randrange(3)])
            quals.append(chr(33 + rng.choice([20, 30, 35, 37])))
        else:
            out.append(b)
            quals.append(chr(33 + rng.choice([35, 37, 40, 40])))
        i += 1
    s = "".join(out[:n])
    q = "".join(quals[:n])
    while len(s) < n:
        s += bases[rng.randrange(4)]
        q += "I"
    return s, q


def load_fasta_contigs(fa_path, max_contigs=None):
    contigs = []
    name = None
    chunks = []
    with open(fa_path) as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    contigs.append((name, "".join(chunks).upper()))
                    if max_contigs and len(contigs) >= max_contigs:
                        return contigs
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if name is not None:
            contigs.append((name, "".join(chunks).upper()))
    return contigs


def simulate_chipseq_fastq(
    fa_path,
    out_r1,
    out_r2,
    *,
    n_frags=500000,
    read_len=50,
    paired=False,
    broad=False,
    dovetail_short=False,
    background_only=False,
    dup_rate=0.15,
    sub_rate=0.006,
    indel_rate=0.0005,
    seed=12345,
):
    """Simulate realistic ChIP-seq / CUT&Tag reads from a real reference genome."""
    rng = random.Random(seed)
    contigs = load_fasta_contigs(fa_path, max_contigs=8)
    # Filter to contigs >= 200kb with valid ACGT regions
    usable = []
    for name, seq in contigs:
        if len(seq) >= 200000:
            usable.append((name, seq))
    if not usable:
        usable = [(n, s) for n, s in contigs if len(s) >= 20000]

    # Pick valid non-N peak centers
    n_peaks = 0 if background_only else (40 if broad else 150)
    peaks = []
    attempts = 0
    while len(peaks) < n_peaks and attempts < 50000:
        attempts += 1
        ci = rng.randrange(len(usable))
        name, seq = usable[ci]
        w = rng.randint(4000, 12000) if broad else rng.randint(250, 600)
        pos = rng.randint(5000, len(seq) - w - 5000)
        sub = seq[pos:pos + w]
        if sub.count("N") == 0:
            peaks.append((ci, name, pos, pos + w))

    # Signal libraries draw every fourth fragment from a peak before adding duplicates.
    n_unique = int(n_frags * (1.0 - dup_rate))
    f1 = gzip.open(out_r1, "wt", compresslevel=1) if str(out_r1).endswith(".gz") else open(out_r1, "w")
    f2 = (gzip.open(out_r2, "wt", compresslevel=1) if str(out_r2).endswith(".gz") else open(out_r2, "w")) if paired else None

    saved_for_dups = []
    frag_idx = 0
    for i in range(n_unique):
        in_peak = (i % 4 == 0) and peaks
        if in_peak:
            ci, cname, ps, pe = peaks[rng.randrange(len(peaks))]
            seq = usable[ci][1]
            if broad:
                fstart = rng.randint(ps, max(ps, pe - 250))
                flen = rng.randint(140, 260)
            else:
                center = (ps + pe) // 2
                flen = rng.randint(55, 110) if dovetail_short else rng.randint(150, 220)
                fstart = center - flen // 2 + rng.randint(-50, 50)
        else:
            ci = rng.randrange(len(usable))
            cname, seq = usable[ci]
            flen = rng.randint(55, 140) if dovetail_short else rng.randint(150, 260)
            # Sample until non-N region
            for _ in range(20):
                fstart = rng.randint(200, len(seq) - max(flen, read_len) - 200)
                if "N" not in seq[fstart:fstart + max(flen, read_len)]:
                    break

        fstart = max(0, min(fstart, len(seq) - max(flen, read_len) - 1))
        if not paired:
            rev = (rng.random() < 0.5)
            rpos = (fstart + flen - read_len) if rev else fstart
            if rpos < 0 or rpos + read_len > len(seq):
                continue
            raw = seq[rpos:rpos + read_len]
            if rev:
                raw = revcomp(raw)
            rseq, rqual = mutate_read(raw, rng, sub_rate, indel_rate)
            f1.write(f"@r{frag_idx}\n{rseq}\n+\n{rqual}\n")
            if len(saved_for_dups) < 50000:
                saved_for_dups.append((raw, None))
            frag_idx += 1
        else:
            fend = min(len(seq), fstart + flen)
            # Short fragments allow dovetailing mates.
            if fend - fstart < read_len:
                r1_raw = seq[fstart:fstart + read_len]
                r2_start = max(0, fend - read_len)
                r2_raw = revcomp(seq[r2_start:r2_start + read_len])
            else:
                r1_raw = seq[fstart:fstart + read_len]
                r2_raw = revcomp(seq[fend - read_len:fend])
            if rng.random() < 0.5:
                r1_raw, r2_raw = r2_raw, r1_raw
            if len(r1_raw) != read_len or len(r2_raw) != read_len:
                continue
            s1, q1 = mutate_read(r1_raw, rng, sub_rate, indel_rate)
            s2, q2 = mutate_read(r2_raw, rng, sub_rate, indel_rate)
            f1.write(f"@r{frag_idx}/1\n{s1}\n+\n{q1}\n")
            f2.write(f"@r{frag_idx}/2\n{s2}\n+\n{q2}\n")
            if len(saved_for_dups) < 50000:
                saved_for_dups.append((r1_raw, r2_raw))
            frag_idx += 1

    # Emit PCR duplicates
    while frag_idx < n_frags and saved_for_dups:
        raw1, raw2 = saved_for_dups[rng.randrange(len(saved_for_dups))]
        s1, q1 = mutate_read(raw1, rng, sub_rate * 0.5, 0.0)
        if not paired:
            f1.write(f"@r{frag_idx}\n{s1}\n+\n{q1}\n")
        else:
            s2, q2 = mutate_read(raw2, rng, sub_rate * 0.5, 0.0)
            f1.write(f"@r{frag_idx}/1\n{s1}\n+\n{q1}\n")
            f2.write(f"@r{frag_idx}/2\n{s2}\n+\n{q2}\n")
        frag_idx += 1

    f1.close()
    if f2:
        f2.close()
    return [(cname, ps, pe) for _, cname, ps, pe in peaks]


def compare_sam_vs_bowtie2(gpu_sam, bt2_sam):
    """Compare read-by-read alignment coordinates and MAPQ>=30 decisions between nvichip and Bowtie2."""
    def parse_sam(p):
        d = {}
        with open(p) as f:
            for line in f:
                if line.startswith("@"):
                    continue
                c = line.split("\t")
                qname = c[0]
                flag = int(c[1])
                rname = c[2]
                pos = int(c[3])
                mapq = int(c[4])
                unmapped = (flag & 4) != 0
                rev = (flag & 16) != 0
                if qname in d:
                    raise ValueError(f"Duplicate single-end read name {qname} in {p}")
                d[qname] = (unmapped, rname, pos, rev, mapq, c[5])
        return d

    g = parse_sam(gpu_sam)
    b = parse_sam(bt2_sam)
    if not g or g.keys() != b.keys():
        raise ValueError("SAM files must contain the same nonempty set of read names")
    common = g.keys()
    both_mapped = 0
    coord_exact = 0
    coord_close = 0
    hi_both = hi_exact = hi_close = hi_cigar = 0
    mq30_tp = mq30_fp = mq30_fn = mq30_tn = 0
    g_mapped = sum(1 for k in common if not g[k][0])
    b_mapped = sum(1 for k in common if not b[k][0])
    for k in common:
        gu, gr, gp, grev, gmq, gc = g[k]
        bu, br, bp, brev, bmq, bc = b[k]
        g_hi = (not gu) and (gmq >= 30)
        b_hi = (not bu) and (bmq >= 30)
        if g_hi and b_hi: mq30_tp += 1
        elif g_hi and not b_hi: mq30_fp += 1
        elif not g_hi and b_hi: mq30_fn += 1
        else: mq30_tn += 1

        if not gu and not bu:
            both_mapped += 1
            same_e = (gr == br and grev == brev and gp == bp)
            same_c = (gr == br and grev == brev and abs(gp - bp) <= 5)
            if same_e: coord_exact += 1
            if same_c: coord_close += 1
            if g_hi and b_hi:
                hi_both += 1
                if same_e:
                    hi_exact += 1
                    hi_cigar += gc == bc
                if same_c: hi_close += 1
    mq30_agree = (mq30_tp + mq30_tn) / len(common) if common else 1.0
    mq30_rec = mq30_tp / (mq30_tp + mq30_fn) if (mq30_tp + mq30_fn) else 1.0
    mq30_prec = mq30_tp / (mq30_tp + mq30_fp) if (mq30_tp + mq30_fp) else 1.0
    return {
        "n_reads": len(common),
        "gpu_mapped_pct": round(100 * g_mapped / len(common), 2),
        "bt2_mapped_pct": round(100 * b_mapped / len(common), 2),
        "coord_exact_pct": round(100 * coord_exact / max(1, both_mapped), 2),
        "coord_within5bp_pct": round(100 * coord_close / max(1, both_mapped), 2),
        "hi_mapq_both": hi_both,
        "hi_mapq_coord_and_cigar": hi_cigar,
        "hi_mapq_coord_exact_pct": round(100 * hi_exact / max(1, hi_both), 2),
        "mapq30_agreement_pct": round(100 * mq30_agree, 2),
        "mapq30_recall_vs_bt2_pct": round(100 * mq30_rec, 2),
        "mapq30_precision_vs_bt2_pct": round(100 * mq30_prec, 2),
    }


def filter_sam_to_bam_cpu(sam_path, bam_path, *, paired, min_mapq=30, remove_dups=True, read1_only_for_broad=False):
    """Use samtools via pysam, marking duplicates before MAPQ selection.

    The Bowtie2 command below provides query-grouped SAM with only concordant
    paired placements. Both mates share the reported concordant pair MAPQ.
    """
    import pysam

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=Path(bam_path).parent) as tmp:
        tmp = Path(tmp)
        src = sam_path
        if paired:
            src = tmp / "fixed.bam"
            pysam.fixmate("-@", "11", "-m", "-u", str(sam_path), str(src))
        sorted_bam, marked = tmp / "sorted.bam", tmp / "marked.bam"
        pysam.sort("-@", "11", "-l", "1", "-o", str(sorted_bam), str(src))
        options = ["-r"] if remove_dups else []
        pysam.markdup("-@", "11", *options, str(sorted_bam), str(marked))
        exclude = 0x4 | 0x100 | 0x200 | 0x800 | (0x400 if remove_dups else 0)
        include = 0x2 if paired else 0
        if paired and read1_only_for_broad:
            include |= 0x40
        pysam.view("-@", "11", "-q", str(min_mapq), "-F", str(exclude), "-f", str(include),
                   "-b", "-o", str(bam_path), str(marked), catch_stdout=False)
    return time.perf_counter() - t0


def run_cpu_bowtie2_docker(index_dir, work_dir, r1_name, r2_name, sam_name, *, threads=12, extra_args=()):
    cmd = [
        "docker", "run", "--rm", "--network", "none", "--pull", "never",
        "-u", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{index_dir}:/idx:ro",
        "-v", f"{work_dir}:/work",
        "tolc/bowtie2:2.5.5-v256",
        "bowtie2", "-p", str(threads), "--sensitive", "--end-to-end", "--reorder",
        "-x", "/idx/genome",
    ]
    if r2_name:
        cmd += ["-1", f"/work/{r1_name}", "-2", f"/work/{r2_name}", "--fr", "--no-mixed", "--no-discordant"]
    else:
        cmd += ["-U", f"/work/{r1_name}"]
    cmd += list(extra_args) + ["-S", f"/work/{sam_name}"]
    return run_cmd(cmd)


def test_end_to_end_benchmarks(scale=1.0):
    print("\n" + "=" * 78)
    print("2. Alignment and peak calling on simulated reads")
    print("=" * 78)

    # Locate Fly (BDGP6, 146Mb) and Mouse (GRCm39, 2.77Gb) real references
    fly_dir = next((TOLC_ROOT / "data/references/parts/alignment").glob("a7b08052e822*"))
    mouse_dir = next((TOLC_ROOT / "data/references/parts/alignment").glob("776c0fb789c2*"))

    # 1. Accuracy check on Fly SE (100k reads, SAM-to-SAM vs Bowtie2 2.5.5)
    with tempfile.TemporaryDirectory(prefix="nvichip_e2e_acc_") as td:
        td = Path(td)
        fq = td / "fly_se.fastq"
        gt_peaks = simulate_chipseq_fastq(
            fly_dir / "genome.fa", fq, None,
            n_frags=int(100000 * scale), read_len=50, paired=False, broad=False, seed=101
        )
        t_bt2, _, _ = run_cpu_bowtie2_docker(fly_dir / "index", td, fq.name, None, "bt2.sam", threads=12)
        t_gpu, _, _ = run_cmd([
            str(NVICHIP_BIN), "run",
            "-x", str(fly_dir / "index/genome"),
            "-U", str(fq),
            "--assay", "chip-seq", "--mark", "H3K27ac",
            "--emit-sam", str(td / "gpu.sam"),
            "-o", str(td / "gpu_out"), "-n", "peaks",
        ])
        cmp = compare_sam_vs_bowtie2(td / "gpu.sam", td / "bt2.sam")
        g_peaks = load_peaks(td / "gpu_out/peaks.narrowPeak")
        gt_ov = interval_jaccard_and_overlap(g_peaks, gt_peaks)
        print(f"\n>>> Accuracy Parity (Drosophila BDGP6, {cmp['n_reads']} SE 50bp reads w/ errors+indels+dups):")
        print(f"    Mapped: GPU={cmp['gpu_mapped_pct']}% vs Bowtie2={cmp['bt2_mapped_pct']}%")
        print(f"    Coord Agreement: MAPQ>=30 exact={cmp['hi_mapq_coord_exact_pct']}% (all mapped incl. multi-hits={cmp['coord_exact_pct']}%)")
        print(f"    MAPQ>=30 vs Bowtie2: agreement={cmp['mapq30_agreement_pct']}% (recall={cmp['mapq30_recall_vs_bt2_pct']}%, prec={cmp['mapq30_precision_vs_bt2_pct']}%)")
        print(f"    Simulated {len(gt_peaks)} H3K27ac peaks: {gt_ov['n_gpu']} called, recall={gt_ov['peak_recall_vs_ref']:.3f}, prec={gt_ov['peak_precision_vs_ref']:.3f}")
        print(f"    Timings ({cmp['n_reads']:,} reads): Bowtie2-12T={t_bt2:.2f}s vs nvichip end-to-end={t_gpu:.2f}s")

    # Mouse GRCm39 benchmarks across library layouts and peak models.
    bench_cases = [
        {
            "label": "Mouse GRCm39 SE Narrow H3K27ac",
            "n_frags": int(2000000 * scale), "read_len": 50, "paired": False, "broad": False,
            "assay": "chip-seq", "mark": "H3K27ac", "bt2_extra": [],
        },
        {
            "label": "Mouse GRCm39 PE Narrow H3K4me3",
            "n_frags": int(1000000 * scale), "read_len": 100, "paired": True, "broad": False,
            "assay": "chip-seq", "mark": "H3K4me3", "bt2_extra": ["-X", "500"],
        },
        {
            "label": "Mouse GRCm39 SE Broad H3K27me3 (genome background)",
            "n_frags": int(2000000 * scale), "read_len": 75, "paired": False, "broad": True,
            "assay": "chip-seq", "mark": "H3K27me3", "bt2_extra": [],
        },
        {
            "label": "Mouse GRCm39 CUT&Tag PE H3K27ac (dovetail, -X 1000, retain duplicates)",
            "n_frags": int(1000000 * scale), "read_len": 75, "paired": True, "broad": False,
            "assay": "cut-and-tag", "mark": "H3K27ac", "dovetail_short": True,
            "bt2_extra": ["-X", "1000", "--dovetail"],
        },
    ]

    for bc in bench_cases:
        with tempfile.TemporaryDirectory(prefix="nvichip_bench_") as td:
            td = Path(td)
            r1 = td / "R1.fastq"
            r2 = (td / "R2.fastq") if bc["paired"] else None
            gt_peaks = simulate_chipseq_fastq(
                mouse_dir / "genome.fa", r1, r2,
                n_frags=bc["n_frags"], read_len=bc["read_len"], paired=bc["paired"],
                broad=bc["broad"], dovetail_short=bc.get("dovetail_short", False), seed=2026
            )

            # CPU Bowtie2 (12 threads, Bowtie2 2.5.5)
            t_bt2, _, bt2_err = run_cpu_bowtie2_docker(
                mouse_dir / "index", td, r1.name, r2.name if r2 else None,
                "bt2.sam", threads=12, extra_args=bc["bt2_extra"]
            )
            # Include MAPQ filtering and duplicate removal in the CPU time.
            remove_dups = (bc["assay"] != "cut-and-tag")
            t_bam_cpu = filter_sam_to_bam_cpu(
                td / "bt2.sam", td / "bt2.bam",
                paired=bc["paired"], min_mapq=30, remove_dups=remove_dups,
                read1_only_for_broad=(bc["paired"] and bc["broad"]),
            )
            macs_cmd = [
                str(MACS3_BIN), "callpeak",
                "-t", str(td / "bt2.bam"),
                "-f", "BAMPE" if (bc["paired"] and not bc["broad"]) else "BAM",
                "-g", "2654605484", "-q", "0.01", "--keep-dup", "all",
                "--outdir", str(td / "cpu_macs"), "-n", "peaks",
            ]
            if bc["broad"]:
                macs_cmd += ["--broad", "--broad-cutoff", "0.1", "--nolambda", "--nomodel", "--extsize", "2000", "--shift", "0"]
            elif not bc["paired"]:
                macs_cmd += ["--nomodel", "--extsize", "185", "--shift", "0"]
            (td / "cpu_macs").mkdir(exist_ok=True)
            t_macs_cpu, _, _ = run_cmd(macs_cmd)
            t_cpu_full = t_bt2 + t_bam_cpu + t_macs_cpu

            # Include counts and QC in the GPU run.
            gpu_cmd = [
                str(NVICHIP_BIN), "run",
                "-x", str(mouse_dir / "index/genome"),
                "--assay", bc["assay"], "--mark", bc["mark"],
                "-g", "2654605484",
                "-o", str(td / "gpu_out"), "-n", "peaks",
            ]
            if bc["paired"]:
                gpu_cmd += ["-1", str(r1), "-2", str(r2)]
            else:
                gpu_cmd += ["-U", str(r1)]
            if not bc["broad"] and not bc["paired"]:
                gpu_cmd += ["--extsize", "185"]  # Match the CPU extension in this comparison.
            t_gpu_wall, _, gpu_err = run_cmd(gpu_cmd)
            m = json.loads((td / "gpu_out/metrics.json").read_text())

            fmt = "broadPeak" if bc["broad"] else "narrowPeak"
            gpu_peaks = load_peaks(td / "gpu_out" / f"peaks.{fmt}")
            cpu_peaks = load_peaks(td / "cpu_macs" / f"peaks_peaks.{fmt}")
            vs_cpu = interval_jaccard_and_overlap(gpu_peaks, cpu_peaks)
            gt_ov = interval_jaccard_and_overlap(gpu_peaks, gt_peaks)

            print(f"\n>>> {bc['label']}  {bc['n_frags']:,} {'pairs' if bc['paired'] else 'reads'} x {bc['read_len']} bp")
            print(f"    CPU: Bowtie2-12T={t_bt2:.2f}s + BAM/dedup={t_bam_cpu:.2f}s + MACS3={t_macs_cpu:.2f}s | Total={t_cpu_full:.2f}s")
            print(f"    GPU: nvichip wall={t_gpu_wall:.2f}s (idx={m['timing']['index_load_s']:.2f}s, align={m['alignment']['elapsed_s']:.2f}s, dedup={m['filter']['elapsed_s']:.2f}s, spp={m['spp']['elapsed_s']:.2f}s, peaks={m['peaks']['elapsed_s']:.2f}s)")
            print(f"    Workflow speedup including index loading: {t_cpu_full / t_gpu_wall:.1f}x")
            print(f"    Peaks vs CPU BT2+MACS3: GPU={vs_cpu['n_gpu']} vs CPU={vs_cpu['n_ref']} | bp-Jaccard={vs_cpu['bp_jaccard']:.4f} | Recall={vs_cpu['peak_recall_vs_ref']:.4f} | Prec={vs_cpu['peak_precision_vs_ref']:.4f}")
            print(f"    Aln rate={m['alignment']['alignment_rate_pct']:.2f}% | usable={m['filter']['usable']} | GT recall={gt_ov['peak_recall_vs_ref']:.3f} | FRiP={m['peaks']['frip']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "macs3", "e2e"], default="all")
    ap.add_argument("--strict", action="store_true",
                    help="Fail on missing libraries or mismatched MACS3 rows and retained counts")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    if not 0.00002 <= args.scale < float("inf"):
        ap.error("--scale must be finite and large enough to generate at least two reads")
    if args.part in ("all", "macs3"):
        test_real_tolc_macs3(strict=args.strict)
    if args.part in ("all", "e2e"):
        test_end_to_end_benchmarks(scale=args.scale)
