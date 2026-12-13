#!/usr/bin/env python3
"""Compare two nvichip binaries on identical inputs, including process startup and output."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

from compare_peaks import interval_jaccard_and_overlap, load_peaks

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


def compare(baseline, candidate, repeats, args, peaks_only=False):
    if repeats < 1 or not args or args[0] not in ("run", "callpeaks"):
        raise ValueError("Pass a positive run count and a nvichip run or callpeaks command")
    for argument in args:
        option = argument.partition("=")[0]
        if option in ("-o", "--outdir", "--emit-cgf", "--emit-sam", "--emit-bam", "-S", "-n", "--name") or (
            len(option) > 2 and option.startswith(("-S", "-n"))
        ):
            raise ValueError(f"The benchmark manages its own outputs, remove {option}")
    versions = [("baseline", baseline), ("candidate", candidate)]
    times = {name: [] for name, _ in versions}
    peaks = {}
    with tempfile.TemporaryDirectory(prefix="nvichip-compare-") as folder:
        for run in range(repeats):
            # Alternate execution order to reduce cache and thermal bias.
            for name, binary in versions[:: -1 if run % 2 else 1]:
                out = Path(folder) / f"{run}-{name}"
                extra = ["--peaks-only"] if peaks_only and name == "candidate" else []
                wall, _, _ = run_cmd([binary, *args, *extra, "-o", out])
                peak_file, = out.glob("peaks.*Peak")
                calls = load_peaks(peak_file)
                if calls != peaks.setdefault(name, calls):
                    raise RuntimeError(f"Non-reproducible peak intervals in {name}, run {run + 1}")
                times[name].append(wall)
                detail = ""
                if (out / "metrics.json").exists():
                    m = json.loads((out / "metrics.json").read_text())
                    detail = (f"  index={m['timing']['index_load_s']:.3f}s"
                              f"  align={m['alignment']['elapsed_s']:.3f}s  caller={m['peaks']['elapsed_s']:.3f}s"
                              f"  selected={m['filter']['selected']}")
                print(f"{name} {run + 1}  wall={wall:.3f}s{detail}  peaks={len(calls)}", flush=True)
    old, new = median(times["baseline"]), median(times["candidate"])
    print(f"Median wall time  baseline={old:.3f}s  candidate={new:.3f}s  speedup={old/new:.2f}x")
    print("Candidate vs baseline", interval_jaccard_and_overlap(peaks["candidate"], peaks["baseline"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=NVICHIP_BIN)
    parser.add_argument("--candidate-peaks-only", action="store_true",
                        help="Use peak-only mode for the candidate and full QC for the baseline")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    compare(options.baseline, options.candidate, options.repeats, options.command, options.candidate_peaks_only)
