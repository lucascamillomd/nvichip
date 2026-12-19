"""Optional GPU integration test. Requires fastp 1.3.6 and bowtie2-build on PATH."""

import argparse
import gzip
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from align_regression import build_index, rc


FASTP_VERSION = "1.3.6"
ADAPTERS = ("AGATCGGAAGAGCACACGTCTGAACTCCAGTCA", "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT")


def inputs(work):
    rng = random.Random(5)
    reference = "".join(rng.choices("ACGT", k=50000))
    (work / "ref.fa").write_text(">chr1\n" + reference + "\n")
    build_index(work, None)
    for mate, adapter in enumerate(ADAPTERS, 1):
        with gzip.open(work / f"r{mate}.fq.gz", "wt") as out:
            for i, length in enumerate([0, 20, 34, 35, 45, 60] + [85] * 450):
                fragment = reference[20000 + i:20000 + i + length]
                sequence = ((fragment if mate == 1 else rc(fragment)) + adapter + "A" * 60)[:60]
                quality = "I" * 60
                if mate == 1 and i in (6, 7):
                    n = i - 1  # 5 Ns pass, 6 fail
                    sequence = "N" * n + sequence[n:]
                if mate == 2 and i in (8, 9):
                    n = i + 16  # 24/60 unqualified bases pass, 25/60 fail
                    quality = "/" * n + "0" * (60 - n)
                if i == 10:
                    sequence = sequence[:40] + "G" * 20
                out.write(f"@NS123:{i}/{mate} description\n{sequence}\n+\n{quality}\n")


def scientific(path):
    data = json.loads(path.read_bytes())
    data.pop("timing")
    for section in ("alignment", "filter", "spp", "peaks"):
        data[section].pop("elapsed_s")
    data["alignment"].pop("io_time_s")
    return data


def check_reads(work, mode, paired):
    def records(mate):
        with gzip.open(work / f"t{mate}.fq.gz", "rt") as stream:
            for header in stream:
                name = header[1:].split()[0]
                sequence = next(stream).strip()
                assert next(stream).startswith("+")
                yield name.removesuffix(f"/{mate}") if paired else name, sequence, next(stream).strip()

    first, second = records(1), records(2)
    for line in (work / f"{mode}/out.sam").read_text().splitlines():
        if line.startswith("@"):
            continue
        fields = line.split("\t")
        flag, seq, qual = int(fields[1]), fields[9], fields[10]
        if flag & 16:
            seq, qual = rc(seq), qual[::-1]
        assert (fields[0], seq, qual) == next(second if flag & 128 else first)
    assert next(first, None) is None and (not paired or next(second, None) is None)


def check_native_report(original, native, singles, paired, is_file_entry=False):
    if not is_file_entry:
        assert native["trimmer"] == "nvichip"
        assert native["fastp_compat_version"] == FASTP_VERSION
        assert native["summary"]["fastp_version"].startswith("nvichip-")
    assert native["summary"]["sequencing"] == original["summary"]["sequencing"]
    for stage in ("before_filtering", "after_filtering"):
        rs, ns = original["summary"][stage], native["summary"][stage]
        for k in ("total_reads", "total_bases", "q20_bases", "q30_bases", "read1_mean_length"):
            assert ns[k] == rs[k], (stage, k, rs[k], ns[k])
        if paired:
            assert ns["read2_mean_length"] == rs["read2_mean_length"]
        for k in ("q20_rate", "q30_rate", "gc_content"):
            assert abs(ns[k] - rs[k]) <= 1e-5, (stage, k, rs[k], ns[k])
    assert native["filtering_result"] == original["filtering_result"]
    assert native["singletons_discarded"] == singles
    assert abs(native["duplication"]["rate"] - original["duplication"]["rate"]) <= 1e-4
    if paired:
        assert native["insert_size"] == original["insert_size"]
    if "adapter_cutting" in original:
        assert native["adapter_cutting"] == original["adapter_cutting"]
    else:
        assert "adapter_cutting" not in native


def check_multifile_and_prefix(work, binary, fastp):
    """Compare multi-file --trim, per-file poly-G (treat/control) and --trim-prefix against fastp 1.3.6."""
    def run(*cmd):
        result = subprocess.run(cmd, cwd=work, capture_output=True, timeout=120)
        assert result.returncode == 0, (cmd, result.stderr.decode())

    ref = (work / "ref.fa").read_text().splitlines()[1]
    ad1, ad2 = ADAPTERS

    # Build 3 SE treatment files + 2 SE control files with distinct headers, adapters, and poly-G tails.
    def write_se_run(name, hdr, start_pos, adapter, n_reads, prefix=""):
        with gzip.open(work / name, "wt") as out:
            for i in range(n_reads):
                pos = start_pos + (i % 160)
                if i == 0:
                    seq = prefix + ref[pos:pos + 38] + "G" * 22
                elif i == 1:
                    seq = prefix + "AC" + adapter + "A" * 25
                elif i % 5 == 0 and adapter:
                    seq = prefix + ref[pos:pos + 40] + adapter[:20]
                else:
                    seq = prefix + ref[pos:pos + 60]
                seq = seq[:60 + len(prefix)]
                qual = "I" * len(seq)
                if i == 2:
                    qual = "/" * 26 + "0" * (len(seq) - 26)
                out.write(f"@{hdr}:{i}\n{seq}\n+\n{qual}\n")

    se_treat = ["m_t0.fq.gz", "m_t1.fq.gz", "m_t2.fq.gz"]
    se_ctrl = ["m_c0.fq.gz", "m_c1.fq.gz"]
    write_se_run(se_treat[0], "SRR1", 10000, ad1, 200)
    write_se_run(se_treat[1], "NS1", 10050, ad2, 200)
    write_se_run(se_treat[2], "SRR2", 10100, "", 200)
    write_se_run(se_ctrl[0], "NS9", 30000, ad1, 150)
    write_se_run(se_ctrl[1], "SRR9", 35000, ad1, 150)

    treat_pg = ["on", "off", "on"]
    ctrl_pg = ["off", "on"]
    t_pre, t_exp = [], []
    for k, (fn, pg) in enumerate(zip(se_treat, treat_pg)):
        out_fq = f"m_t{k}_trim.fq.gz"
        out_js = f"m_t{k}_exp.json"
        pg_flag = ["--trim_poly_g"] if pg == "on" else ["--disable_trim_poly_g"]
        run(fastp, "-i", fn, "-o", out_fq, "--thread", "8", "--compression", "1",
            "--qualified_quality_phred", "15", "--unqualified_percent_limit", "40",
            "--n_base_limit", "5", "--length_required", "35",
            "--adapter_sequence", ad1, *pg_flag, "--json", out_js, "--html", f"m_t{k}.html")
        t_pre.append(out_fq)
        t_exp.append(json.loads((work / out_js).read_bytes()))
    c_pre, c_exp = [], []
    for k, (fn, pg) in enumerate(zip(se_ctrl, ctrl_pg)):
        out_fq = f"m_c{k}_trim.fq.gz"
        out_js = f"m_c{k}_exp.json"
        pg_flag = ["--trim_poly_g"] if pg == "on" else ["--disable_trim_poly_g"]
        run(fastp, "-i", fn, "-o", out_fq, "--thread", "8", "--compression", "1",
            "--qualified_quality_phred", "15", "--unqualified_percent_limit", "40",
            "--n_base_limit", "5", "--length_required", "35",
            "--adapter_sequence", ad1, *pg_flag, "--json", out_js, "--html", f"m_c{k}.html")
        c_pre.append(out_fq)
        c_exp.append(json.loads((work / out_js).read_bytes()))

    for label, opts in (
        ("mf_se_pre", ["-U", ",".join(t_pre), "--control-u", ",".join(c_pre)]),
        ("mf_se_nat", ["-U", ",".join(se_treat), "--control-u", ",".join(se_ctrl),
                       "--trim", "--trim-adapter", ad1,
                       "--trim-poly-g", ",".join(treat_pg),
                       "--control-trim-poly-g", ",".join(ctrl_pg)]),
    ):
        (work / label).mkdir(exist_ok=True)
        run(binary, "run", "-x", "ref", *opts, "--batch-size", "127",
            "-o", label, "-S", f"{label}/out.sam", "--emit-cgf", f"{label}/out.cgf")
    assert scientific(work / "mf_se_pre/metrics.json") == scientific(work / "mf_se_nat/metrics.json")
    for name in ("out.sam", "out.cgf", "per_peak_counts.tsv", "peaks.narrowPeak"):
        assert (work / "mf_se_pre" / name).read_bytes() == (work / "mf_se_nat" / name).read_bytes(), name
    nat_t = json.loads((work / "mf_se_nat/fastp.json").read_bytes())
    nat_c = json.loads((work / "mf_se_nat/control.fastp.json").read_bytes())
    assert len(nat_t["files"]) == 3 and len(nat_c["files"]) == 2
    for exp, got in zip(t_exp, nat_t["files"]):
        check_native_report(exp, got, 0, False, is_file_entry=True)
    for exp, got in zip(c_exp, nat_c["files"]):
        check_native_report(exp, got, 0, False, is_file_entry=True)

    # Multi-file PE: 2 pairs with independent auto adapter detection, poly-G header decision, and insert-size sampling.
    pe_r1, pe_r2, pe_t1, pe_t2, pe_exp, pe_singles = [], [], [], [], [], []
    for k, (hdr, isize) in enumerate([("NS5", 80), ("SRR5", 86)]):
        r1n, r2n = f"mp{k}_1.fq.gz", f"mp{k}_2.fq.gz"
        t1n, t2n = f"mp{k}_t1.fq.gz", f"mp{k}_t2.fq.gz"
        with gzip.open(work / r1n, "wt") as f1, gzip.open(work / r2n, "wt") as f2:
            for i in range(1200):
                pos = 15000 + (i % 150)
                if i == 0:
                    s1 = ref[pos:pos + 40] + "G" * 20
                    s2 = rc(ref[pos + 20:pos + 80])
                elif i % 10 == 0:
                    sh = ref[pos:pos + 45]
                    s1 = (sh + ad1)[:60]
                    s2 = (rc(sh) + ad2)[:60]
                else:
                    frag = ref[pos:pos + isize]
                    s1, s2 = frag[:60], rc(frag[isize - 60:isize])
                q2 = "#" * 60 if i == 5 else "I" * 60
                f1.write(f"@{hdr}:p{k}_{i}/1\n{s1}\n+\n{'I' * 60}\n")
                f2.write(f"@{hdr}:p{k}_{i}/2\n{s2}\n+\n{q2}\n")
        run(fastp, "-i", r1n, "-I", r2n, "-o", t1n, "-O", t2n,
            "--unpaired1", f"mpu{k}_1.fq", "--unpaired2", f"mpu{k}_2.fq",
            "--detect_adapter_for_pe", "--thread", "8", "--compression", "1",
            "--qualified_quality_phred", "15", "--unqualified_percent_limit", "40",
            "--n_base_limit", "5", "--length_required", "35",
            "--json", f"mp{k}_exp.json", "--html", f"mp{k}_exp.html")
        pe_r1.append(r1n); pe_r2.append(r2n)
        pe_t1.append(t1n); pe_t2.append(t2n)
        pe_exp.append(json.loads((work / f"mp{k}_exp.json").read_bytes()))
        # Above 1,000 pairs fastp's workers race on its duplication filter, so take that rate from one worker.
        run(fastp, "-i", r1n, "-I", r2n, "--thread", "1", "--json", "one_worker.json", "--html", "one_worker.html")
        pe_exp[-1]["duplication"] = json.loads((work / "one_worker.json").read_bytes())["duplication"]
        pe_singles.append(sum(len((work / f"mpu{k}_{m}.fq").read_bytes().splitlines()) // 4 for m in (1, 2)))

    for label, opts in (
        ("mf_pe_pre", ["-1", ",".join(pe_t1), "-2", ",".join(pe_t2)]),
        ("mf_pe_nat", ["-1", ",".join(pe_r1), "-2", ",".join(pe_r2), "--trim"]),
    ):
        (work / label).mkdir(exist_ok=True)
        run(binary, "run", "-x", "ref", *opts, "--batch-size", "127",
            "-o", label, "-S", f"{label}/out.sam", "--emit-cgf", f"{label}/out.cgf")
    assert scientific(work / "mf_pe_pre/metrics.json") == scientific(work / "mf_pe_nat/metrics.json")
    for name in ("out.sam", "out.cgf", "per_peak_counts.tsv", "peaks.narrowPeak"):
        assert (work / "mf_pe_pre" / name).read_bytes() == (work / "mf_pe_nat" / name).read_bytes(), name
    nat_pe = json.loads((work / "mf_pe_nat/fastp.json").read_bytes())
    assert len(nat_pe["files"]) == 2
    for exp, got, sing in zip(pe_exp, nat_pe["files"], pe_singles):
        check_native_report(exp, got, sing, True, is_file_entry=True)

    # --trim-prefix GATC (SE treatment only; matches fastp --trim_front1 4 on treatment and normal fastp on control)
    write_se_run("pfx_t0.fq.gz", "NS7", 20000, ad1, 200, prefix="GATC")
    write_se_run("pfx_t1.fq.gz", "SRR7", 20050, ad1, 200, prefix="GATC")
    pfx_pre, pfx_exp = [], []
    for k in range(2):
        out_fq = f"pfx_t{k}_trim.fq.gz"
        out_js = f"pfx_t{k}_exp.json"
        run(fastp, "-i", f"pfx_t{k}.fq.gz", "-o", out_fq, "--thread", "8", "--compression", "1",
            "--qualified_quality_phred", "15", "--unqualified_percent_limit", "40",
            "--n_base_limit", "5", "--length_required", "35", "--trim_front1", "4",
            "--adapter_sequence", ad1, "--json", out_js, "--html", f"pfx_t{k}.html")
        pfx_pre.append(out_fq)
        pfx_exp.append(json.loads((work / out_js).read_bytes()))
    run(fastp, "-i", se_ctrl[0], "-o", "pfx_c0_trim.fq.gz", "--thread", "8", "--compression", "1",
        "--qualified_quality_phred", "15", "--unqualified_percent_limit", "40",
        "--n_base_limit", "5", "--length_required", "35",
        "--adapter_sequence", ad1, "--json", "pfx_c0_exp.json", "--html", "pfx_c0.html")
    for label, opts in (
        ("pfx_se_pre", ["-U", ",".join(pfx_pre), "--control-u", "pfx_c0_trim.fq.gz"]),
        ("pfx_se_nat", ["-U", "pfx_t0.fq.gz,pfx_t1.fq.gz", "--control-u", se_ctrl[0],
                        "--trim", "--trim-prefix", "GATC", "--trim-adapter", ad1]),
    ):
        (work / label).mkdir(exist_ok=True)
        run(binary, "run", "-x", "ref", *opts, "--batch-size", "127",
            "-o", label, "-S", f"{label}/out.sam", "--emit-cgf", f"{label}/out.cgf")
    assert scientific(work / "pfx_se_pre/metrics.json") == scientific(work / "pfx_se_nat/metrics.json")
    for name in ("out.sam", "out.cgf", "per_peak_counts.tsv", "peaks.narrowPeak"):
        assert (work / "pfx_se_pre" / name).read_bytes() == (work / "pfx_se_nat" / name).read_bytes(), name
    nat_pfx = json.loads((work / "pfx_se_nat/fastp.json").read_bytes())
    assert nat_pfx["trim_prefix"] == "GATC" and len(nat_pfx["files"]) == 2
    for exp, got in zip(pfx_exp, nat_pfx["files"]):
        check_native_report(exp, got, 0, False, is_file_entry=True)
    nat_pfx_c = json.loads((work / "pfx_se_nat/control.fastp.json").read_bytes())
    assert "trim_prefix" not in nat_pfx_c
    check_native_report(json.loads((work / "pfx_c0_exp.json").read_bytes()), nat_pfx_c["files"][0], 0, False, is_file_entry=True)
    # Non-matching read stops with exact record number
    (work / "bad_pfx.fq").write_text("@a\nGATC" + "A" * 40 + "\n+\n" + "I" * 44 + "\n@b\nTTTT" + "A" * 40 + "\n+\n" + "I" * 44 + "\n")
    res = subprocess.run([binary, "run", "-x", "ref", "-U", "bad_pfx.fq", "--trim", "--trim-prefix", "GATC", "-o", "bad_pfx"],
                         cwd=work, capture_output=True, text=True, timeout=30)
    assert res.returncode == 1 and "FASTQ record 2" in res.stderr, res.stderr


def compare(work, binary, fastp, paired, settings, switches, *alignment,
            minimum=35, control=False, test_external=True, test_native=True):
    def run(*cmd):
        result = subprocess.run(cmd, cwd=work, capture_output=True, timeout=60)
        assert result.returncode == 0, (cmd, result.stderr.decode())

    def reads(prefix):
        return ["-1", prefix + "1.fq.gz", "-2", prefix + "2.fq.gz"] if paired else ["-U", prefix + "1.fq.gz"]

    args = ["-i", "r1.fq.gz", "-o", "t1.fq.gz"]
    if paired:
        args += ["-I", "r2.fq.gz", "-O", "t2.fq.gz", "--unpaired1", "u1.fq", "--unpaired2", "u2.fq"]
    run(fastp, *args, "--thread", "8", "--compression", "1", "--qualified_quality_phred", "15",
        "--unqualified_percent_limit", "40", "--n_base_limit", "5", "--length_required", str(minimum),
        "--json", "expected.json", "--html", "expected.html", *settings)
    runs = [("file", "t", [])]
    if test_external:
        runs.append(("stream", "r", ["--fastp", fastp, *switches]))
    if test_native:
        runs.append(("native", "r", ["--trim", *switches]))
    for mode, prefix, options in runs:
        if (work / mode).exists():
            shutil.rmtree(work / mode)
        (work / mode).mkdir()
        if control:
            options = [*options, "--control-1", prefix + "1.fq.gz", "--control-2", prefix + "2.fq.gz"]
        run(binary, "run", "-x", "ref", *reads(prefix), *options, *alignment, "--batch-size", "127",
            "-o", mode, "-S", mode + "/out.sam", "--emit-cgf", mode + "/out.cgf")
    original = json.loads((work / "expected.json").read_bytes())
    singles = sum(len((work / f"u{i}.fq").read_bytes().splitlines()) // 4 for i in (1, 2)) if paired else 0
    original.pop("command")
    peaks = "peaks.broadPeak" if "--broad" in alignment else "peaks.narrowPeak"
    for mode in ([m for m, _, _ in runs if m != "file"]):
        for name in (["fastp", "control.fastp"] if control else ["fastp"]):
            report = json.loads((work / f"{mode}/{name}.json").read_bytes())
            assert (work / f"{mode}/{name}.html").stat().st_size > 0
            if mode == "stream":
                assert report.pop("singletons_discarded") == singles
                report.pop("command")
                assert original == report, [k for k in original if original[k] != report.get(k)]
            else:
                check_native_report(original, report, singles, paired)
        assert not list((work / mode).glob("*.fq*"))
        check_reads(work, mode, paired)
        assert scientific(work / "file/metrics.json") == scientific(work / f"{mode}/metrics.json")
        for name in ("out.sam", "out.cgf", "per_peak_counts.tsv", peaks):
            assert (work / "file" / name).read_bytes() == (work / mode / name).read_bytes(), (mode, name)
    return original


def check(work, binary, fastp, test_external=True, test_native=True):
    inputs(work)
    kw = dict(test_external=test_external, test_native=test_native)
    single = compare(work, binary, fastp, False, [], [], **kw)
    compare(work, binary, fastp, False, ["--adapter_sequence", ADAPTERS[0]],
            ["--fastp-adapter", ADAPTERS[0], "--fastp-length", "20"], minimum=20, **kw)
    report = compare(work, binary, fastp, False, ["--disable_adapter_trimming", "--trim_poly_g"],
                     ["--fastp-adapter", "none", "--fastp-poly-g", "on"], "--assay", "cut-and-run", "--broad", minimum=20, **kw)
    assert report["summary"]["after_filtering"]["total_bases"] == 455 * 60 - 24
    compare(work, binary, fastp, True, ["--detect_adapter_for_pe"], [], control=True, **kw)
    explicit = ["--adapter_sequence", ADAPTERS[0], "--adapter_sequence_r2", ADAPTERS[1], "--disable_trim_poly_g"]
    switches = ["--fastp-adapter", ADAPTERS[0], "--fastp-adapter2", ADAPTERS[1], "--fastp-poly-g", "off"]
    report = compare(work, binary, fastp, True, explicit, switches, **kw)
    assert report["insert_size"]["peak"] == 85
    for key in ("adapter_dimer_reads", "too_short_reads", "low_quality_reads", "too_many_N_reads"):
        assert report["filtering_result"][key] > 0, key
    compare(work, binary, fastp, True, explicit + ["--trim_front1", "4", "--trim_front2", "2"],
            switches + ["--fastp-front1", "4", "--fastp-front2", "2"], "--assay", "mint-chip", **kw)
    # A shared index must not leak a previous row's assay settings or reports.
    (work / "batch.tsv").write_text(
        "one\tchip-seq\tnarrow\tpe\tr1.fq.gz\tr2.fq.gz\tr1.fq.gz\tr2.fq.gz\n"
        "two\tcut-and-tag\tbroad\tse\tr1.fq.gz\t-\n"
    )
    active_modes = []
    if test_external:
        active_modes.append(("batch-ext", ["--fastp", fastp]))
    if test_native:
        active_modes.append(("batch-nat", ["--trim"]))
    for outdir, flag in active_modes:
        subprocess.run([binary, "batch", "-x", "ref", *flag, "--manifest", "batch.tsv",
                        "--batch-size", "127", "-o", outdir], cwd=work, check=True, timeout=60)
        for path, length in (("one/fastp", 35), ("one/control.fastp", 35), ("two/fastp", 20)):
            data = json.loads((work / f"{outdir}/{path}.json").read_bytes())
            assert f"--length_required {length} " in data["command"]
            assert data["summary"]["before_filtering"]["total_reads"] == (912 if length == 35 else 456)
        assert (work / f"{outdir}/two/peaks.broadPeak").exists()
    # Valid pairs can all fail length filtering.
    (work / "bad1.fq").write_text("@x/1\nACTG\n+\nIIII\n")
    (work / "bad2.fq").write_text("@x/2\nACTG\n+\nIIII\n")
    for label, flag in active_modes:
        empty_dir = f"empty-{label}"
        subprocess.run([binary, "run", "-x", "ref", "-1", "bad1.fq", "-2", "bad2.fq", *flag,
                        "--fastp-adapter", "none", "-o", empty_dir], cwd=work, check=True, timeout=30)
        assert json.loads((work / f"{empty_dir}/metrics.json").read_bytes())["alignment"]["input_fragments"] == 0
    # A bad pair must fail even if both mates are too short to reach stdout.
    for contents in ("@y/2\nACTG\n+\nIIII\n", "", "@x/2\nACTG\n+\nII", "@x/2\nAC!G\n+\nIIII\n"):
        (work / "bad2.fq").write_text(contents)
        for _, flag in active_modes:
            result = subprocess.run([binary, "run", "-x", "ref", "-1", "bad1.fq", "-2", "bad2.fq",
                                     *flag, "-o", "bad"], cwd=work, capture_output=True, timeout=30)
            assert result.returncode == 1 and not (work / "bad/metrics.json").exists(), result.stderr
    (work / "corrupt.gz").write_bytes((work / "r1.fq.gz").read_bytes()[:-1])
    for _, flag in active_modes:
        result = subprocess.run([binary, "run", "-x", "ref", "-U", "corrupt.gz", *flag,
                                 "-o", "bad"], cwd=work, capture_output=True, timeout=30)
        assert result.returncode == 1 and not (work / "bad/metrics.json").exists(), result.stderr
    if test_native:
        check_multifile_and_prefix(work, binary, fastp)
    if not test_external:
        return
    # A producer can fail after writing valid data, or exit zero without a report.
    stub = work / "bad-fastp"
    for status in (0, 7):
        stub.write_text(f"#!/bin/sh\ngzip -dc r1.fq.gz\nexit {status}\n")
        stub.chmod(0o755)
        result = subprocess.run([binary, "run", "-x", "ref", "-U", "r1.fq.gz", "--fastp", stub,
                                 "-o", "bad"], cwd=work, capture_output=True, timeout=30)
        assert result.returncode == 1 and not (work / "bad/metrics.json").exists(), result.stderr
    # Simulate a version mismatch, lost raw reads, and incorrect output totals.
    stub.write_text('#!/bin/sh\nwhile [ "$1" != --json ]; do shift; done\ncat fake.json > "$2"\n')
    for field, value, error in (("fastp_version", "0.0.0", f"requires fastp {FASTP_VERSION}"),
                                ("before_filtering", {"total_reads": 0, "total_bases": 0}, "before_filtering"),
                                ("after_filtering", single["summary"]["after_filtering"], "after_filtering")):
        (work / "fake.json").write_text(json.dumps({"summary": {**single["summary"], field: value}}))
        result = subprocess.run([binary, "run", "-x", "ref", "-U", "r1.fq.gz", "--fastp", stub,
                                 "-o", "bad"], cwd=work, capture_output=True, text=True, timeout=30)
        assert result.returncode == 1 and error in result.stderr, result.stderr
        assert not (work / "bad/metrics.json").exists() and not (work / "bad/fastp.json").exists()
    # The producer can be blocked waiting to write when index loading fails.
    stub.write_text("#!/bin/sh\nexec sleep 60\n")
    result = subprocess.run([binary, "run", "-x", "missing", "-U", "r1.fq.gz", "--fastp", stub,
                             "-o", "bad"], cwd=work, capture_output=True, timeout=10)
    assert result.returncode == 1 and not (work / "bad/metrics.json").exists(), result.stderr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/nvichip"))
    parser.add_argument("--fastp", default="fastp")
    parser.add_argument("--mode", choices=("both", "native", "external"), default="both")
    args = parser.parse_args()
    fastp = str(Path(shutil.which(args.fastp) or args.fastp).resolve())
    try:
        probe = subprocess.run([fastp, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        parser.error(f"Cannot run {args.fastp} --version ({exc})")
    if probe.returncode or f"fastp {FASTP_VERSION}" not in probe.stdout.splitlines():
        parser.error(f"Expected fastp {FASTP_VERSION}, got {probe.stdout.strip()!r} from {fastp}")
    if not shutil.which("bowtie2-build"):
        parser.error("bowtie2-build is required on PATH")
    with tempfile.TemporaryDirectory(prefix="nvichip-fastp-") as folder:
        check(Path(folder), args.binary.resolve(), fastp,
              test_external=args.mode in ("both", "external"),
              test_native=args.mode in ("both", "native"))
    print(f"[PASS] fastp {FASTP_VERSION} comparison (--mode {args.mode}), reports, alignment, peaks and QC")
