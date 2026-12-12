#!/usr/bin/env python3
"""Compare coverage and intervals in two peak files, optionally including narrowPeak summits."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path


def _rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for number, line in enumerate(stream, 1):
            line = line.rstrip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            fields = line.split("\t")
            try:
                chrom, start, end = fields[:3]
                start, end = int(start), int(end)
                if not chrom or not 0 <= start < end:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{path}:{number}: invalid BED interval") from None
            yield number, (chrom, start, end), fields


def load_peaks(path):
    """Read zero-based, half-open intervals. Accept track lines and gzip files."""
    return [peak for _, peak, _ in _rows(path)]


def load_summits(path):
    """Rank reported summits by decreasing -log10(p), preserving input order on ties."""
    ranked = []
    for number, (chrom, start, end), fields in _rows(path):
        try:
            score, offset = float(fields[7]), int(fields[9])
            if offset == -1:  # narrowPeak uses -1 for a missing summit.
                continue
            if not math.isfinite(score) or score < 0 or not 0 <= offset < end - start:
                raise ValueError
        except (IndexError, ValueError):
            raise ValueError(f"{path}:{number}: invalid narrowPeak score or summit") from None
        ranked.append((score, (chrom, start + offset)))
    ranked.sort(key=lambda row: row[0], reverse=True)
    return [summit for _, summit in ranked]


def _matches(a, b, distance):
    """Maximum one-to-one matches. Pair the earliest compatible coordinates."""
    a, b = sorted(a), sorted(b)
    i = j = count = 0
    while i < len(a) and j < len(b):
        if a[i][0] == b[j][0] and abs(a[i][1] - b[j][1]) <= distance:
            count += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return count


def summit_concordance(a, b, top=1000):
    if top < 1:
        raise ValueError("The number of top summits must be positive")
    return {
        "exact_summits": sum((Counter(a) & Counter(b)).values()),
        "top_gpu": min(top, len(a)),
        "top_ref": min(top, len(b)),
        "top_exact_summits": _matches(a[:top], b[:top], 0),
        "top_summits_within_50bp": _matches(a[:top], b[:top], 50),
    }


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
    parser.add_argument("--summits", action="store_true", help="Compare reported narrowPeak summits")
    parser.add_argument("--top", type=int, help="Compare the top N summits ranked by column 8 (default 1000)")
    args = parser.parse_args()
    try:
        result = interval_jaccard_and_overlap(load_peaks(args.candidate), load_peaks(args.reference))
        if args.summits or args.top is not None:
            result.update(summit_concordance(load_summits(args.candidate), load_summits(args.reference),
                                             1000 if args.top is None else args.top))
        print(json.dumps(result, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
