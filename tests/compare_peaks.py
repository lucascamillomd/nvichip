#!/usr/bin/env python3
"""Compare two narrowPeak, broadPeak or BED files using their first three columns."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path


def load_peaks(path):
    """Read zero-based, half-open intervals. Accept track lines and gzip files."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    peaks = []
    with opener(path, "rt") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            try:
                chrom, start, end = line.split("\t", 3)[:3]
                start, end = int(start), int(end)
                if not chrom or not 0 <= start < end:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{path}:{number}: invalid BED interval") from None
            peaks.append((chrom, start, end))
    return peaks


def _merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def _hits(queries, merged):
    starts = [start for start, _ in merged]
    count = 0
    for start, end in queries:
        index = bisect_left(starts, end) - 1
        if index >= 0 and merged[index][1] > start:
            count += 1
    return count


def _exact_boundaries(a, b, side):
    """Count matching starts or ends independently, using each coordinate once per copy."""
    left = Counter((row[0], row[side]) for row in a)
    right = Counter((row[0], row[side]) for row in b)
    return sum((left & right).values())


def interval_jaccard_and_overlap(a, b):
    """Use merged coverage for Jaccard and original rows for interval counts.

    A missing denominator means that the metric is undefined.
    """
    by_a, by_b = defaultdict(list), defaultdict(list)
    for chrom, start, end in a:
        by_a[chrom].append((start, end))
    for chrom, start, end in b:
        by_b[chrom].append((start, end))

    intersection = total = hits_a = hits_b = 0
    for chrom in by_a.keys() | by_b.keys():
        left, right = _merge(by_a[chrom]), _merge(by_b[chrom])
        total += sum(end - start for start, end in left)
        total += sum(end - start for start, end in right)
        hits_a += _hits(by_a[chrom], right)
        hits_b += _hits(by_b[chrom], left)
        i = j = 0
        while i < len(left) and j < len(right):
            start = max(left[i][0], right[j][0])
            end = min(left[i][1], right[j][1])
            intersection += max(0, end - start)
            if left[i][1] < right[j][1]:
                i += 1
            else:
                j += 1

    union = total - intersection
    return {
        "n_gpu": len(a),
        "n_ref": len(b),
        "exact_intervals": sum((Counter(a) & Counter(b)).values()),
        "exact_starts": _exact_boundaries(a, b, 1),
        "exact_ends": _exact_boundaries(a, b, 2),
        "intersection_bp": intersection,
        "union_bp": union,
        "bp_jaccard": intersection / union if union else None,
        "peak_precision_vs_ref": round(hits_a / len(a), 4) if a else None,
        "peak_recall_vs_ref": round(hits_b / len(b), 4) if b else None,
    }


def format_ratio(value):
    return "n/a" if value is None else f"{value:.4f}"


def peak_summary(result):
    return (f"GPU={result['n_gpu']} vs reference={result['n_ref']} | "
            f"bp-Jaccard={format_ratio(result['bp_jaccard'])} | "
            f"Recall={format_ratio(result['peak_recall_vs_ref'])} | "
            f"Precision={format_ratio(result['peak_precision_vs_ref'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(interval_jaccard_and_overlap(load_peaks(args.candidate), load_peaks(args.reference)), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
