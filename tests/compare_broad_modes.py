"""GPU compatibility test. Pass the 9bc1e44d binary and the candidate binary."""
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from align_regression import build_index, fastq, rc


def fixture(work):
    rng = random.Random(42)
    ref = "".join(rng.choices("ACGT", k=200000))
    (work / "ref.fa").write_text(">chr1\n" + ref + "\n")
    (work / "contigs").write_text("chr1\n")
    (work / "mask.bed").write_text("chr1\t10000\t11000\n")
    starts = [pos + i for pos in (10000, 60000, 120000) for i in range(120)]
    # Include duplicates and both orientations of mate 1.
    pairs = []
    for i, start in enumerate(starts):
        end = start + 180 + i % 41
        pair = (ref[start:start + 75], rc(ref[end - 75:end]))
        pairs.append(pair if i % 2 else pair[::-1])
    pairs.extend(pairs[:20])
    for mate in (0, 1):
        fastq(work / f"r{mate + 1}.fq", [(str(i), p[mate]) for i, p in enumerate(pairs)])
    build_index(work, None)


def stable(data):
    if isinstance(data, dict):
        return {k: stable(v) for k, v in data.items() if not k.endswith("_s")}
    return data


def check(work, binary, name, command, layout, broad, fixed):
    paired = layout == "pe"
    out = work / name
    args = [binary, command, "-x", "ref", "-p", "2", "--calling-contigs", "contigs",
            "-g", "200000", "-q", "0.01", "--batch-size", "262144" if paired else "524288",
            "--sensitive", "--end-to-end", "--min-mapq", "30", "--duplicate-policy", "remove",
            "--seed", "42", "--fr", "--no-mixed", "--no-discordant", "-X", "500"]
    if broad:
        args += ["--broad", "--broad-cutoff", "0.1", "--broad-bg", "genome", "--extsize", "2000"]
    if fixed:
        args += ["--broad-pileup", "fixed"]
    args += ["--mask", "mask.bed", "-o", out]
    if command == "batch":
        mark = "H3K27me3" if broad else "H3K27ac"
        mate = "r2.fq" if paired else "-"
        (work / "manifest.tsv").write_text(f"sample\tchip-seq\t{mark}\t{layout}\tr1.fq\t{mate}\n")
        args += ["--manifest", "manifest.tsv"]
        out /= "sample"
    else:
        args += ["-1", "r1.fq", "-2", "r2.fq"] if paired else ["-U", "r1.fq"]
    subprocess.run(args, cwd=work, check=True)
    metrics = json.loads((out / "metrics.json").read_text())
    assert ("median_span_bp" in metrics["peaks"]) == paired
    if broad:
        assert metrics["peaks"]["d_used"] == 2000
    files = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "metrics.json"}
    assert files["peaks.broadPeak" if broad else "peaks.narrowPeak"]
    assert files["per_peak_counts.tsv"]
    return files, stable(metrics)


def main(old, new):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        fixture(work)
        for command in ("run", "batch"):
            for layout in ("pe", "se"):
                for broad in (True, False):
                    label = f"{command}-{layout}-{'broad' if broad else 'narrow'}"
                    before = check(work, old, label, command, layout, broad, False)
                    modes = (True, False) if broad and layout == "se" else (broad,)
                    for fixed in modes:
                        case = label + ("-fixed" if fixed else "-default")
                        after = check(work, new, case, command, layout, broad, fixed)
                        assert before[0] == after[0], (case, "output files differ")
                        assert before[1] == after[1], (case, before[1], after[1])
                        print("PASS", case, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
