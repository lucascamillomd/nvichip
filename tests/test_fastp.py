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


def check_reads(work, paired):
    def records(mate):
        with gzip.open(work / f"t{mate}.fq.gz", "rt") as stream:
            for header in stream:
                name = header[1:].split()[0]
                sequence = next(stream).strip()
                assert next(stream).startswith("+")
                yield name.removesuffix(f"/{mate}") if paired else name, sequence, next(stream).strip()

    first, second = records(1), records(2)
    for line in (work / "stream/out.sam").read_text().splitlines():
        if line.startswith("@"):
            continue
        fields = line.split("\t")
        flag, seq, qual = int(fields[1]), fields[9], fields[10]
        if flag & 16:
            seq, qual = rc(seq), qual[::-1]
        assert (fields[0], seq, qual) == next(second if flag & 128 else first)
    assert next(first, None) is None and (not paired or next(second, None) is None)


def compare(work, binary, fastp, paired, settings, switches, *alignment, minimum=35, control=False):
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
    for mode, prefix, options in (("file", "t", []), ("stream", "r", ["--fastp", fastp, *switches])):
        if (work / mode).exists():
            shutil.rmtree(work / mode)
        (work / mode).mkdir()
        if control:
            options += ["--control-1", prefix + "1.fq.gz", "--control-2", prefix + "2.fq.gz"]
        run(binary, "run", "-x", "ref", *reads(prefix), *options, *alignment, "--batch-size", "127",
            "-o", mode, "-S", mode + "/out.sam", "--emit-cgf", mode + "/out.cgf")
    original = json.loads((work / "expected.json").read_bytes())
    singles = sum(len((work / f"u{i}.fq").read_bytes().splitlines()) // 4 for i in (1, 2)) if paired else 0
    original.pop("command")
    for name in (["fastp", "control.fastp"] if control else ["fastp"]):
        streamed = json.loads((work / f"stream/{name}.json").read_bytes())
        assert (work / f"stream/{name}.html").stat().st_size > 0
        assert streamed.pop("singletons_discarded") == singles
        streamed.pop("command")
        assert original == streamed, [k for k in original if original[k] != streamed.get(k)]
    assert not list((work / "stream").glob("*.fq*"))
    check_reads(work, paired)
    assert scientific(work / "file/metrics.json") == scientific(work / "stream/metrics.json")
    peaks = "peaks.broadPeak" if "--broad" in alignment else "peaks.narrowPeak"
    for name in ("out.sam", "out.cgf", "per_peak_counts.tsv", peaks):
        assert (work / "file" / name).read_bytes() == (work / "stream" / name).read_bytes(), name
    return original


def check(work, binary, fastp):
    inputs(work)
    single = compare(work, binary, fastp, False, [], [])
    compare(work, binary, fastp, False, ["--adapter_sequence", ADAPTERS[0]],
            ["--fastp-adapter", ADAPTERS[0], "--fastp-length", "20"], minimum=20)
    report = compare(work, binary, fastp, False, ["--disable_adapter_trimming", "--trim_poly_g"],
                     ["--fastp-adapter", "none", "--fastp-poly-g", "on"], "--assay", "cut-and-run", "--broad", minimum=20)
    assert report["summary"]["after_filtering"]["total_bases"] == 455 * 60 - 24
    compare(work, binary, fastp, True, ["--detect_adapter_for_pe"], [], control=True)
    explicit = ["--adapter_sequence", ADAPTERS[0], "--adapter_sequence_r2", ADAPTERS[1], "--disable_trim_poly_g"]
    switches = ["--fastp-adapter", ADAPTERS[0], "--fastp-adapter2", ADAPTERS[1], "--fastp-poly-g", "off"]
    report = compare(work, binary, fastp, True, explicit, switches)
    assert report["insert_size"]["peak"] == 85
    for key in ("adapter_dimer_reads", "too_short_reads", "low_quality_reads", "too_many_N_reads"):
        assert report["filtering_result"][key] > 0, key
    compare(work, binary, fastp, True, explicit + ["--trim_front1", "4", "--trim_front2", "2"],
            switches + ["--fastp-front1", "4", "--fastp-front2", "2"], "--assay", "mint-chip")
    # A shared index must not leak a previous row's assay settings or reports.
    (work / "batch.tsv").write_text(
        "one\tchip-seq\tnarrow\tpe\tr1.fq.gz\tr2.fq.gz\tr1.fq.gz\tr2.fq.gz\n"
        "two\tcut-and-tag\tbroad\tse\tr1.fq.gz\t-\n"
    )
    subprocess.run([binary, "batch", "-x", "ref", "--fastp", fastp, "--manifest", "batch.tsv",
                    "--batch-size", "127", "-o", "batch"], cwd=work, check=True, timeout=60)
    for path, length in (("one/fastp", 35), ("one/control.fastp", 35), ("two/fastp", 20)):
        data = json.loads((work / f"batch/{path}.json").read_bytes())
        assert f"--length_required {length} " in data["command"]
        assert data["summary"]["before_filtering"]["total_reads"] == (912 if length == 35 else 456)
    assert (work / "batch/two/peaks.broadPeak").exists()
    # Valid pairs can all fail length filtering.
    (work / "bad1.fq").write_text("@x/1\nACTG\n+\nIIII\n")
    (work / "bad2.fq").write_text("@x/2\nACTG\n+\nIIII\n")
    subprocess.run([binary, "run", "-x", "ref", "-1", "bad1.fq", "-2", "bad2.fq", "--fastp", fastp,
                    "--fastp-adapter", "none", "-o", "empty"], cwd=work, check=True, timeout=30)
    assert json.loads((work / "empty/metrics.json").read_bytes())["alignment"]["input_fragments"] == 0
    # A bad pair must fail even if both mates are too short to reach stdout.
    for contents in ("@y/2\nACTG\n+\nIIII\n", "", "@x/2\nACTG\n+\nII", "@x/2\nAC!G\n+\nIIII\n"):
        (work / "bad2.fq").write_text(contents)
        result = subprocess.run([binary, "run", "-x", "ref", "-1", "bad1.fq", "-2", "bad2.fq",
                                 "--fastp", fastp, "-o", "bad"], cwd=work, capture_output=True, timeout=30)
        assert result.returncode == 1 and not (work / "bad/metrics.json").exists(), result.stderr
    (work / "corrupt.gz").write_bytes((work / "r1.fq.gz").read_bytes()[:-1])
    result = subprocess.run([binary, "run", "-x", "ref", "-U", "corrupt.gz", "--fastp", fastp,
                             "-o", "bad"], cwd=work, capture_output=True, timeout=30)
    assert result.returncode == 1 and not (work / "bad/metrics.json").exists(), result.stderr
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
    for field, value, error in (("fastp_version", "0.0.0", "requires fastp 1.3.6"),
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
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="nvichip-fastp-") as folder:
        check(Path(folder), args.binary.resolve(), str(Path(shutil.which(args.fastp) or args.fastp).resolve()))
    print("[PASS] fastp streaming, reports, alignment, peaks and QC")
