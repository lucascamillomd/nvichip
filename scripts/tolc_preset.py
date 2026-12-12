#!/usr/bin/env python3
"""
Translate tree-of-life-clock library and reference settings into a nvichip command.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

NARROW_MARKS = {"H3ac", "H3K27ac", "H3K4me2", "H3K4me3", "H3K9ac"}
BROAD_MARKS = {
    "H3K27me3", "H3K36me3", "H3K4me1", "H3K79me2", "H3K79me3",
    "H3K9me1", "H3K9me2", "H3K9me3", "H4K16ac", "H4K20me1",
}

ASSAY_MAP = {
    "ChIP-seq": "chip-seq",
    "chip-seq": "chip-seq",
    "CUT&RUN": "cut-and-run",
    "cut-and-run": "cut-and-run",
    "CUT&Tag": "cut-and-tag",
    "cut-and-tag": "cut-and-tag",
    "Mint-ChIP-seq": "mint-chip",
    "mint-chip": "mint-chip",
    "mint-chip-seq": "mint-chip",
}


def build_nvichip_cmd(
    *,
    nvichip_bin: str = "nvichip",
    bt2_index_prefix: str,
    assay: str,
    mark: str,
    outdir: str,
    r1: list[str],
    r2: list[str] | None = None,
    ctrl_r1: list[str] | None = None,
    ctrl_r2: list[str] | None = None,
    calling_contigs_file: str | None = None,
    effective_genome_size: int | None = None,
    mask_bed: str | None = None,
    min_mapq: int = 30,
    fragment_length_bp: int | None = None,
) -> list[str]:
    norm_assay = ASSAY_MAP.get(assay)
    if norm_assay is None:
        raise ValueError(f"Unsupported assay {assay!r}; expected {sorted(ASSAY_MAP)}")
    if mark not in NARROW_MARKS and mark not in BROAD_MARKS:
        raise ValueError(f"Unknown histone mark {mark!r}")
    if not r1 or (r2 and len(r1) != len(r2)):
        raise ValueError("Provide SE files or equal numbers of R1 and R2 files")
    if ctrl_r1 or ctrl_r2:
        if not ctrl_r1 or bool(ctrl_r2) != bool(r2) or (ctrl_r2 and len(ctrl_r1) != len(ctrl_r2)):
            raise ValueError("The control must match the treatment layout and have complete pairs")
    for paths in (r1, r2, ctrl_r1, ctrl_r2):
        if paths and any(not path or "," in path for path in paths):
            raise ValueError("FASTQ paths must be nonempty and cannot contain commas")

    cmd = [
        nvichip_bin, "run",
        "-x", bt2_index_prefix,
        "--assay", norm_assay,
        "--mark", mark,
        "--min-mapq", str(min_mapq),
        "-o", outdir,
        "-n", "peaks",
    ]
    if fragment_length_bp is not None:
        if r2 or type(fragment_length_bp) is not int or fragment_length_bp <= 0:
            raise ValueError("A recorded fragment length requires SE input and a positive integer length")
        option = "--frip-extsize" if mark in BROAD_MARKS else "--extsize"
        cmd += [option, str(fragment_length_bp)]
    if r2:
        cmd += ["-1", ",".join(r1), "-2", ",".join(r2)]
    else:
        cmd += ["-U", ",".join(r1)]
    if ctrl_r1:
        if ctrl_r2:
            cmd += ["--control-1", ",".join(ctrl_r1), "--control-2", ",".join(ctrl_r2)]
        else:
            cmd += ["--control-u", ",".join(ctrl_r1)]
    if calling_contigs_file:
        cmd += ["--calling-contigs", calling_contigs_file]
    if effective_genome_size:
        cmd += ["-g", str(effective_genome_size)]
    if mask_bed:
        cmd += ["--mask", mask_bed]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Print nvichip command matching tree-of-life-clock settings")
    ap.add_argument("--tolc-align-part", required=True, help="Path to tolc alignment reference part directory")
    ap.add_argument("--tolc-mask-part", help="Optional path to tolc mask reference part directory")
    ap.add_argument("--tolc-gsize-part", help="Optional path to tolc genome_size reference part directory")
    ap.add_argument("--tolc-artefact-part", help="Optional path to tolc artefact_mask reference part directory")
    ap.add_argument("--tolc-fragment-length", type=Path,
                    help="Reuse this SE library's Tree of Life fragment_length.json for a matched comparison")
    ap.add_argument("--assay", default="ChIP-seq")
    ap.add_argument("--mark", required=True)
    ap.add_argument("--r1", required=True, help="Comma-separated R1 (or SE) FASTQ(.gz)")
    ap.add_argument("--r2", help="Comma-separated R2 FASTQ(.gz) for PE")
    ap.add_argument("--control-r1", help="Control R1 or SE files, comma-separated")
    ap.add_argument("--control-r2", help="Control R2 files, comma-separated")
    ap.add_argument("--peaks-only", action="store_true", help="Omit QC files and keep the retained peak file")
    export = ap.add_mutually_exclusive_group()
    export.add_argument("-S", "--emit-sam", help="Optional raw SAM output")
    export.add_argument("--emit-bam", help="Optional raw BAM output")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    align_dir = Path(args.tolc_align_part)
    align_meta = json.loads((align_dir / "part.json").read_text())
    idx_prefix = str(align_dir / align_meta["bowtie2_index_prefix"])

    gsize = None
    if args.tolc_gsize_part:
        gm = json.loads((Path(args.tolc_gsize_part) / "part.json").read_text())
        gsize = int(gm["effective_genome_size"])

    mask_bed = None
    if args.tolc_artefact_part:
        am = json.loads((Path(args.tolc_artefact_part) / "part.json").read_text())
        if am.get("mask"):
            mask_bed = str(Path(args.tolc_artefact_part) / am["mask"])

    calling_file = None
    if args.tolc_mask_part:
        mm = json.loads((Path(args.tolc_mask_part) / "part.json").read_text())
        cf = Path(args.outdir) / "calling_contigs.txt"
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text("\n".join(mm["calling_contigs"]) + "\n")
        calling_file = str(cf)

    length = None
    if args.tolc_fragment_length:
        doc = json.loads(args.tolc_fragment_length.read_text())
        length = (doc.get("documented_bp") or (doc.get("cross_correlation") or {}).get("fragment_length")
                  or (doc.get("extension") or {}).get("fragment_length_bp"))
        if type(length) is not int or length <= 0:
            ap.error("No valid recorded SE fragment length")

    cmd = build_nvichip_cmd(
        bt2_index_prefix=idx_prefix,
        assay=args.assay,
        mark=args.mark,
        outdir=args.outdir,
        r1=args.r1.split(","),
        r2=args.r2.split(",") if args.r2 else None,
        ctrl_r1=args.control_r1.split(",") if args.control_r1 else None,
        ctrl_r2=args.control_r2.split(",") if args.control_r2 else None,
        calling_contigs_file=calling_file,
        effective_genome_size=gsize,
        mask_bed=mask_bed,
        fragment_length_bp=length,
    )
    if args.peaks_only:
        cmd.append("--peaks-only")
    if args.emit_sam:
        cmd += ["-S", args.emit_sam]
    if args.emit_bam:
        cmd += ["--emit-bam", args.emit_bam]
    print(shlex.join(cmd))


if __name__ == "__main__":
    main()
