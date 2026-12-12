#!/usr/bin/env python3
"""Compare primary pairs in two SAM files in input order, including unmapped reads."""

import argparse
from itertools import zip_longest
import json


def pairs(path):
    first = None
    with open(path, "rb") as stream:
        for number, line in enumerate(stream, 1):
            if line.startswith(b"@"):
                continue
            fields = line.split(b"\t", 10)
            if len(fields) < 11:
                raise ValueError(f"{path}:{number}: incomplete SAM record")
            name, flag, chrom, pos, mq, cigar = fields[:6]
            flag = int(flag)
            if flag & 0x900:  # Secondary or supplementary alignment
                continue
            if not (flag & 0x1) or (flag & 0xc0) not in (0x40, 0x80):
                raise ValueError(f"{path}:{number}: expected a paired primary alignment")
            proper = bool(flag & 0x2) and not (flag & 0xc)
            record = (name, bool(flag & 0x40), int(mq) if proper else -1,
                      (chrom, int(pos), bool(flag & 0x10)), cigar)
            if first is None:
                first = record
                continue
            if name != first[0] or first[1] == record[1]:
                raise ValueError(f"{path}:{number}: primary mates must be adjacent")
            a, b = (first, record) if first[1] else (record, first)
            yield name, min(a[2], b[2]), (a[3], b[3]), (a[4], b[4])
            first = None
    if first is not None:
        raise ValueError(f"{path}: missing final mate")


def compare_pairs(candidate, reference, min_mapq=30):
    if not 0 <= min_mapq <= 255:
        raise ValueError("MAPQ must be between 0 and 255")
    result = dict(pairs=0, candidate_only=0, reference_only=0, both_pass=0,
                  same_positions_and_strands=0, same_positions_strands_and_cigars=0)
    for gpu, ref in zip_longest(pairs(candidate), pairs(reference)):
        if gpu is None or ref is None or gpu[0] != ref[0]:
            raise ValueError(f"Input order or read names differ at pair {result['pairs'] + 1}")
        result["pairs"] += 1
        a, b = gpu[1] >= min_mapq, ref[1] >= min_mapq
        result["candidate_only"] += a and not b
        result["reference_only"] += b and not a
        if a and b:
            result["both_pass"] += 1
            result["same_positions_and_strands"] += gpu[2] == ref[2]
            result["same_positions_strands_and_cigars"] += gpu[2:] == ref[2:]
    if not result["pairs"]:
        raise ValueError("No pairs to compare")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("reference")
    parser.add_argument("--min-mapq", type=int, default=30)
    args = parser.parse_args()
    try:
        print(json.dumps(compare_pairs(args.candidate, args.reference, args.min_mapq), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
