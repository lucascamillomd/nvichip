#!/usr/bin/env python3
"""Benchmark simulated mouse, zebrafish and fly reads on local references."""

import json
import tempfile
from pathlib import Path

import validate_and_bench as vb


def bench_mouse_pe():
    print("\n" + "=" * 78)
    print("1. Mouse GRCm39 H3K4me3, one million 100 bp read pairs")
    print("=" * 78)
    mouse_dir = next((vb.TOLC_ROOT / "data/references/parts/alignment").glob("776c0fb789c2*"))
    with tempfile.TemporaryDirectory(prefix="nvichip_pe_opt_") as td:
        td = Path(td)
        r1, r2 = td / "R1.fastq", td / "R2.fastq"
        vb.simulate_chipseq_fastq(
            mouse_dir / "genome.fa", r1, r2, n_frags=1000000, read_len=100, paired=True, broad=False, seed=2026
        )
        t_bt2, _, _ = vb.run_cpu_bowtie2_docker(
            mouse_dir / "index", td, r1.name, r2.name, "bt2.sam", threads=12, extra_args=["-X", "500"]
        )
        t_bam = vb.filter_sam_to_bam_cpu(td / "bt2.sam", td / "bt2.bam", paired=True, min_mapq=30, remove_dups=True)
        (td / "cpu_macs").mkdir()
        t_macs, _, _ = vb.run_cmd([
            str(vb.MACS3_BIN), "callpeak", "-t", str(td / "bt2.bam"), "-f", "BAMPE",
            "-g", "2654605484", "-q", "0.01", "--keep-dup", "all",
            "--outdir", str(td / "cpu_macs"), "-n", "peaks",
        ])
        t_cpu = t_bt2 + t_bam + t_macs

        t_gpu, _, _ = vb.run_cmd([
            str(vb.NVICHIP_BIN), "run", "-x", str(mouse_dir / "index/genome"),
            "-1", str(r1), "-2", str(r2),
            "--assay", "chip-seq", "--mark", "H3K4me3", "-g", "2654605484",
            "-o", str(td / "gpu_out"), "-n", "peaks",
        ])
        m = json.loads((td / "gpu_out/metrics.json").read_text())
        ov = vb.interval_jaccard_and_overlap(
            vb.load_peaks(td / "gpu_out/peaks.narrowPeak"),
            vb.load_peaks(td / "cpu_macs/peaks_peaks.narrowPeak"),
        )
        print(f"  CPU Full: {t_cpu:.2f}s (BT2-12T={t_bt2:.2f}s + BAM/dedup={t_bam:.2f}s + MACS3={t_macs:.2f}s)")
        print(f"  GPU Wall: {t_gpu:.2f}s (idx={m['timing']['index_load_s']:.2f}s, align={m['alignment']['elapsed_s']:.2f}s, dedup={m['filter']['elapsed_s']:.2f}s, peaks={m['peaks']['elapsed_s']:.2f}s)")
        print(f"  Workflow speedup including index loading: {t_cpu / t_gpu:.1f}x")
        print(f"  Peaks vs CPU: GPU={ov['n_gpu']} vs CPU={ov['n_ref']} | bp-Jaccard={ov['bp_jaccard']:.4f} | Recall={ov['peak_recall_vs_ref']:.4f}")


def bench_zebrafish_repeat_h3k9me3():
    print("\n" + "=" * 78)
    print("2. Zebrafish GRCz11 H3K9me3, two million 50 bp reads")
    print("=" * 78)
    z_dir = next((vb.TOLC_ROOT / "data/references/parts/alignment").glob("c4bcc8d8691f*"))
    with tempfile.TemporaryDirectory(prefix="nvichip_zfish_") as td:
        td = Path(td)
        fq = td / "zfish_h3k9me3.fastq"
        vb.simulate_chipseq_fastq(
            z_dir / "genome.fa", fq, None, n_frags=2000000, read_len=50, paired=False, broad=True, seed=777
        )
        t_bt2, _, _ = vb.run_cpu_bowtie2_docker(z_dir / "index", td, fq.name, None, "bt2.sam", threads=12)
        t_bam = vb.filter_sam_to_bam_cpu(td / "bt2.sam", td / "bt2.bam", paired=False, min_mapq=30, remove_dups=True)
        (td / "cpu_macs").mkdir()
        t_macs, _, _ = vb.run_cmd([
            str(vb.MACS3_BIN), "callpeak", "-t", str(td / "bt2.bam"), "-f", "BAM",
            "-g", "1345101833", "-q", "0.01", "--keep-dup", "all",
            "--broad", "--broad-cutoff", "0.1", "--nolambda", "--nomodel", "--extsize", "2000", "--shift", "0",
            "--outdir", str(td / "cpu_macs"), "-n", "peaks",
        ])
        t_cpu = t_bt2 + t_bam + t_macs

        t_gpu, _, _ = vb.run_cmd([
            str(vb.NVICHIP_BIN), "run", "-x", str(z_dir / "index/genome"),
            "-U", str(fq), "--assay", "chip-seq", "--mark", "H3K9me3",
            "-g", "1345101833", "-o", str(td / "gpu_out"), "-n", "peaks",
        ])
        m = json.loads((td / "gpu_out/metrics.json").read_text())
        ov = vb.interval_jaccard_and_overlap(
            vb.load_peaks(td / "gpu_out/peaks.broadPeak"),
            vb.load_peaks(td / "cpu_macs/peaks_peaks.broadPeak"),
        )
        print(f"  CPU Full: {t_cpu:.2f}s (BT2-12T={t_bt2:.2f}s + BAM/dedup={t_bam:.2f}s + MACS3={t_macs:.2f}s)")
        print(f"  GPU Wall: {t_gpu:.2f}s (idx={m['timing']['index_load_s']:.2f}s, align={m['alignment']['elapsed_s']:.2f}s, dedup={m['filter']['elapsed_s']:.2f}s, peaks={m['peaks']['elapsed_s']:.2f}s)")
        print(f"  Workflow speedup including index loading: {t_cpu / t_gpu:.1f}x")
        print(f"  Multi-exact fast-path hits: {m['alignment']['multi_exact_fast']} ({100*m['alignment']['multi_exact_fast']/max(1,m['alignment']['input_fragments']):.1f}%)")
        print(f"  Broad Peaks vs CPU: GPU={ov['n_gpu']} vs CPU={ov['n_ref']} | bp-Jaccard={ov['bp_jaccard']:.4f} | Recall={ov['peak_recall_vs_ref']:.4f}")


def bench_matched_control_and_batch():
    print("\n" + "=" * 78)
    print("3. Drosophila BDGP6, single-end reads with a matched control")
    print("=" * 78)
    fly_dir = next((vb.TOLC_ROOT / "data/references/parts/alignment").glob("a7b08052e822*"))
    with tempfile.TemporaryDirectory(prefix="nvichip_ctrl_") as td:
        td = Path(td)
        ip_fq = td / "ip.fastq.gz"
        ctrl_fq = td / "input.fastq.gz"
        vb.simulate_chipseq_fastq(fly_dir / "genome.fa", ip_fq, None, n_frags=300000, read_len=50, paired=False, broad=False, seed=11)
        # Draw the input control from background regions without planted peaks.
        vb.simulate_chipseq_fastq(fly_dir / "genome.fa", ctrl_fq, None, n_frags=300000, read_len=50, paired=False, background_only=True, seed=22)

        t_bt2_ip, _, _ = vb.run_cpu_bowtie2_docker(fly_dir / "index", td, ip_fq.name, None, "ip.sam", threads=12)
        t_bt2_c, _, _ = vb.run_cpu_bowtie2_docker(fly_dir / "index", td, ctrl_fq.name, None, "ctrl.sam", threads=12)
        t_ip_bam = vb.filter_sam_to_bam_cpu(td / "ip.sam", td / "ip.bam", paired=False, min_mapq=30, remove_dups=True)
        t_ctrl_bam = vb.filter_sam_to_bam_cpu(td / "ctrl.sam", td / "ctrl.bam", paired=False, min_mapq=30, remove_dups=True)
        (td / "cpu_macs").mkdir()
        t_macs, _, _ = vb.run_cmd([
            str(vb.MACS3_BIN), "callpeak", "-t", str(td / "ip.bam"), "-c", str(td / "ctrl.bam"),
            "-f", "BAM", "-g", "142553500", "-q", "0.01", "--keep-dup", "all",
            "--nomodel", "--extsize", "185", "--shift", "0",
            "--outdir", str(td / "cpu_macs"), "-n", "peaks",
        ])

        t_gpu, _, _ = vb.run_cmd([
            str(vb.NVICHIP_BIN), "run", "-x", str(fly_dir / "index/genome"),
            "-U", str(ip_fq), "--control-u", str(ctrl_fq),
            "--assay", "chip-seq", "--mark", "H3K27ac", "-g", "142553500",
            "--extsize", "185", "--no-spp",
            "-o", str(td / "gpu_out"), "-n", "peaks",
        ])
        ov = vb.interval_jaccard_and_overlap(
            vb.load_peaks(td / "gpu_out/peaks.narrowPeak"),
            vb.load_peaks(td / "cpu_macs/peaks_peaks.narrowPeak"),
        )
        print(f"  Matched-Control Peaks vs CPU BT2+MACS3 -c: GPU={ov['n_gpu']} vs CPU={ov['n_ref']} | bp-Jaccard={ov['bp_jaccard']:.4f} | Recall={ov['peak_recall_vs_ref']:.4f} | Prec={ov['peak_precision_vs_ref']:.4f}")
        t_cpu = t_bt2_ip + t_bt2_c + t_ip_bam + t_ctrl_bam + t_macs
        print(f"  Workflow time including both BAM filters: CPU={t_cpu:.2f}s GPU={t_gpu:.2f}s")

    print("\n" + "=" * 78)
    print("4. Batch mode with four mouse libraries and one GRCm39 index")
    print("=" * 78)
    mouse_dir = next((vb.TOLC_ROOT / "data/references/parts/alignment").glob("776c0fb789c2*"))
    with tempfile.TemporaryDirectory(prefix="nvichip_batch_") as td:
        td = Path(td)
        manifest = td / "manifest.tsv"
        rows = ["sample_id\tassay\tmark\tlayout\tr1\tr2\tctrl_r1\tctrl_r2\toutdir"]
        specs = [
            ("LIB_H3K27ac_SE", "chip-seq", "H3K27ac", "se", 1000000, 50, False, False, 1),
            ("LIB_H3K4me3_PE", "chip-seq", "H3K4me3", "pe", 500000,  75, True,  False, 2),
            ("LIB_H3K27me3_SE", "chip-seq", "H3K27me3", "se", 1000000, 75, False, True, 3),
            ("LIB_CUTTag_PE", "cut-and-tag", "H3K27ac", "pe", 500000, 75, True, False, 4),
        ]
        for sid, assay, mark, lay, nf, rl, pe, br, sd in specs:
            f1 = td / f"{sid}_1.fastq.gz"
            f2 = (td / f"{sid}_2.fastq.gz") if pe else None
            vb.simulate_chipseq_fastq(mouse_dir / "genome.fa", f1, f2, n_frags=nf, read_len=rl, paired=pe, broad=br, dovetail_short=(assay=="cut-and-tag"), seed=sd)
            rows.append(f"{sid}\t{assay}\t{mark}\t{lay}\t{f1}\t{f2 if f2 else '-'}\t-\t-\t{td / sid}")
        manifest.write_text("\n".join(rows) + "\n")

        t_batch, _, err = vb.run_cmd([
            str(vb.NVICHIP_BIN), "batch",
            "-x", str(mouse_dir / "index/genome"),
            "--manifest", str(manifest),
            "-g", "2654605484",
        ])
        print(err.strip())
        print(f"  Wall time for four libraries including index loading: {t_batch:.2f} s")


if __name__ == "__main__":
    bench_mouse_pe()
    bench_zebrafish_repeat_h3k9me3()
    bench_matched_control_and_batch()
