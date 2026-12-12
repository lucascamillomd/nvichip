#!/usr/bin/env python3
"""Compare filtered CGF placements to a Tree of Life NPZ or a prefiltered paired BAM.

The comparison uses sets of (contig, start, footprint, read-1 strand).
For paired inputs the footprint is absolute TLEN, as used for BAMPE.
This intentionally ignores read names and duplicate multiplicity.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import struct

import numpy as np

CGF = np.dtype([
    ("tid", "<i4"), ("start", "<i4"), ("span", "<i4"), ("extra", "<i4"),
    ("r1", "<i4"), ("r2", "<i4"), ("score", "<i2"), ("mapq_min", "u1"),
    ("mapq_max", "u1"), ("flags", "u1"), ("pad", "u1"), ("read_len", "<u2"),
])


def keys(start, length, strand):
    # Start and length each occupy 31 bits, leaving room for strand.
    start = np.asarray(start, dtype=np.int64)
    length = np.asarray(length, dtype=np.int64)
    if np.any((start < 0) | (start >= 2**31) | (length <= 0) | (length >= 2**31)):
        raise ValueError("Invalid coordinate or template length")
    return np.unique((start << 32) | (length << 1) | (strand & 1))


def groups(names, tid, starts, span, flags, extra, delta=False):
    if np.any(tid[:-1] > tid[1:]) or (tid.size and (tid[0] < 0 or tid[-1] >= len(names))):
        raise ValueError("Expected fragments grouped in reference order")
    boundaries = np.cumsum(np.bincount(tid.astype(np.intp), minlength=len(names)))
    for i, name in enumerate(names):
        first, last = boundaries[i-1] if i else 0, boundaries[i]
        sl = slice(first, last)
        start = np.cumsum(starts[sl], dtype=np.int64) if delta else starts[sl]
        length = span[sl].astype(np.int64)
        if extra is not None:
            length += extra[sl]
        yield name, keys(start, length, flags[sl])


def read_cgf(path):
    with path.open("rb") as f:
        magic, layout, nrefs, n = struct.unpack("<8sIIQ", f.read(24))
        if magic != b"CGFRAG01" or layout not in (0, 1):
            raise ValueError("Invalid CGF header")
        names = []
        for _ in range(nrefs):
            size, = struct.unpack("<I", f.read(4))
            names.append(f.read(size).decode())
            f.seek(8, 1)
        if f.tell() + n * CGF.itemsize != path.stat().st_size:
            raise ValueError("CGF record count mismatch")
        rows = np.memmap(path, mode="r", dtype=CGF, offset=f.tell()) if n else np.empty(0, dtype=CGF)
    return bool(layout), groups(names, rows["tid"], rows["start"], rows["span"],
                                rows["flags"], rows["extra"] if layout else None)


def reference(path, paired):
    if path.suffix == ".npz":
        with np.load(path) as data:
            names = data["contig_names"].astype(str).tolist()
            yield from groups(names, data["tid"], data["start"], data["span"], data["flags"],
                              data["extra"] if paired else None, delta=True)
        return
    if not paired or path.suffix != ".bam":
        raise ValueError("Use a matching NPZ or a filtered paired BAM")
    import pysam

    by_contig = defaultdict(list)
    with pysam.AlignmentFile(path) as bam:
        for r in bam:
            if not r.is_read1 or not r.is_proper_pair or r.is_secondary or r.is_supplementary:
                continue
            start = min(r.reference_start, r.next_reference_start)
            length = abs(r.template_length)
            if start < 0 or not 0 < length < 2**31:
                raise ValueError("Invalid BAM pair")
            by_contig[r.reference_name].append((start << 32) | (length << 1) | int(r.is_reverse))
    for name in list(by_contig):
        yield name, np.unique(np.asarray(by_contig.pop(name), dtype=np.int64))


def compare(path, ref):
    paired, observations = read_cgf(path)
    actual = dict(observations)
    gpu = sum(len(values) for values in actual.values())
    cpu = shared = 0
    for chrom, expected in reference(ref, paired):
        cpu += len(expected)
        if chrom in actual:
            shared += np.intersect1d(actual.pop(chrom), expected, assume_unique=True).size
    union = gpu + cpu - shared
    if not union:
        raise ValueError("Both inputs are empty")
    return dict(gpu=gpu, reference=cpu, shared=shared, gpu_only=gpu-shared,
                reference_only=cpu-shared, jaccard=shared/union)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cgf", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.cgf, args.reference), indent=2))
