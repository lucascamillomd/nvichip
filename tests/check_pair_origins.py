"""Compare both aligners to known paired-read origins. Requires pysam and bowtie2."""

import argparse
from collections import Counter
from itertools import accumulate
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

import pysam

from compare_pairs import pairs


def simulate(reference, directory, count, seed, read_length=150):
    """Sample FR pairs by genomic length, with independent substitution errors."""
    rng = random.Random(seed)
    complement = str.maketrans("ACGT", "TGCA")
    quality = "8" * read_length  # Phred 23, approximately 0.5% errors
    truth = []
    with (
        pysam.FastaFile(str(reference)) as fasta,
        (directory / "1.fq").open("w") as r1,
        (directory / "2.fq").open("w") as r2,
    ):
        names = fasta.references
        cumulative = list(accumulate(fasta.lengths))
        for _ in range(100 * count):
            chrom = rng.choices(names, cum_weights=cumulative)[0]
            start = rng.randrange(fasta.get_reference_length(chrom))
            end = start + rng.randint(180, 350)
            fragment = fasta.fetch(chrom, start, end).upper()
            if len(fragment) != end - start or set(fragment) - set("ACGT"):
                continue
            # compare_pairs reads SAM positions, which start at one.
            reverse = fragment[-read_length:].translate(complement)[::-1]
            mates = [(fragment[:read_length], (chrom.encode(), start + 1, False)),
                     (reverse, (chrom.encode(), end - read_length + 1, True))]
            rng.shuffle(mates)
            for out, (sequence, _) in zip((r1, r2), mates):
                read = "".join(rng.choice("ACGT".replace(base, "")) if rng.random() < 0.005 else base
                               for base in sequence)
                out.write(f"@r{len(truth)}\n{read}\n+\n{quality}\n")
            truth.append((mates[0][1], mates[1][1]))
            if len(truth) == count:
                return truth
    raise ValueError("Too few unambiguous fragments of 180 to 350 bp in the FASTA")


def evaluate(path, truth):
    calls = []
    for i, (name, mq, position, _) in enumerate(pairs(path)):
        if name != f"r{i}".encode() or i >= len(truth):
            raise ValueError(f"Unexpected primary pair in {path} at index {i}")
        if mq < 30:
            calls.append("rejected")
        else:
            calls.append("correct" if position == truth[i] else "wrong")
    if len(calls) != len(truth):
        raise ValueError(f"Missing pairs in {path}")
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, type=Path, help="Indexed FASTA used to build -x")
    parser.add_argument("-x", required=True, help="Bowtie2 index prefix")
    parser.add_argument("--binary", default=Path(__file__).resolve().parents[1] / "build/nvichip", type=Path)
    parser.add_argument("--prior-binary", type=Path, help="Also evaluate a previous nvichip build")
    parser.add_argument("--pairs", type=int, default=100000)
    parser.add_argument("--read-length", type=int, default=150, help="Bases per mate (default 150)")
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    if args.pairs < 1 or not Path(str(args.fasta) + ".fai").is_file():
        parser.error("Supply a positive pair count and an indexed FASTA")
    if not 1 <= args.read_length <= 180:
        parser.error("Read length must fit the shortest simulated fragment (180 bp)")
    with TemporaryDirectory(prefix="nvichip-origins-") as tmp:
        directory = Path(tmp)
        truth = simulate(args.fasta, directory, args.pairs, args.seed, args.read_length)
        flags = ["-x", args.x, "-1", directory / "1.fq", "-2", directory / "2.fq", "--very-sensitive",
                 "--no-mixed", "--no-discordant", "--reorder", "-X", "500", "-p", "14", "--quiet"]
        commands = {"nvichip": [args.binary, "bowtie2"], "bowtie2": ["bowtie2"]}
        if args.prior_binary:
            commands["prior"] = [args.prior_binary, "bowtie2"]
        results = {}
        for name, command in commands.items():
            sam = directory / (name + ".sam")
            subprocess.run([*command, *flags, "-S", sam], check=True)
            results[name] = evaluate(sam, truth)
        counts = {name: dict(Counter(calls, correct=0, wrong=0, rejected=0)) for name, calls in results.items()}
        counts["nvichip_vs_bowtie2"] = Counter(f"{a}/{b}" for a, b in zip(results["nvichip"], results["bowtie2"]))
        print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
