"""GPU alignment regression cases using a tiny deterministic Bowtie2 index.

Run with python tests/align_regression.py when bowtie2-build is on PATH.
Alternatively pass --docker-image tolc/bowtie2:2.5.5-v256 to use a local image.
"""

import argparse
import gzip
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import tempfile

from compare_pairs import compare_pairs, pairs as primary_pairs


def rc(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def fastq(path, records, quality="I"):
    with path.open("w") as stream:
        for name, sequence in records:
            stream.write(f"@{name}\n{sequence}\n+\n{quality * len(sequence)}\n")


def build_index(work, docker_image, *options):
    command = []
    if docker_image:
        command = [
            "docker", "run", "--rm", "--pull", "never", "--network", "none",
            "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{work}:/test",
            "-w", "/test", docker_image,
        ]
    subprocess.run(command + ["bowtie2-build", "-q", *options, "ref.fa", "ref"], cwd=work, check=True)


def read_pairs(path):
    """Map fragment starts to (span, MAPQ) in this test's single-hit records."""
    with path.open("rb") as stream:
        magic, paired, contigs, count = struct.unpack("<8sIIQ", stream.read(24))
        assert (magic, paired, contigs) == (b"CGFRAG01", 1, 2)
        for _ in range(contigs):
            length, = struct.unpack("<I", stream.read(4))
            stream.seek(length + 8, 1)
        pairs = {}
        for tid, start, span, extra, p1, p2, _, mq, *_ in struct.iter_unpack("<6ih4BH", stream.read()):
            assert tid == 0 and start not in pairs
            assert span + extra == abs(p1 - p2), "BAMPE TLEN must match fixmate for dovetail pairs"
            if start == 735:
                assert span == 65 and span + extra == 35
            pairs[start] = (span, mq)
        assert len(pairs) == count
        return pairs


def lower_median_span(pairs):
    spans = sorted(span for span, _ in pairs.values())
    return spans[(len(spans) - 1) // 2]


def read_sam(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith("@"):
            continue
        name, flag, contig, pos, mq, cigar, *others = line.split("\t")
        assert name not in rows
        score = next((int(t[5:]) for t in others if t.startswith("AS:i:")), None)
        rows[name] = (int(flag), contig, int(pos) - 1, int(mq), score, cigar)
    return rows


def compare_qc(first, second):
    assert (first / "per_peak_counts.tsv").read_bytes() == (second / "per_peak_counts.tsv").read_bytes()
    a = json.loads((first / "metrics.json").read_text())
    b = json.loads((second / "metrics.json").read_text())
    for section in ("alignment", "filter", "spp", "peaks"):
        for key, value in a[section].items():
            if not key.endswith("_s"):
                assert b[section][key] == value, (second, section, key, value, b[section][key])


def test_refinement(binary, work, reference):
    # The last pair lies outside the preliminary peak's background window.
    # Keep the original FASTQ comments, skip one pair and trim both reads.
    # The duplicate at 301 has weak first-pass MAPQ. It must be rechecked
    # along with the high-quality duplicate at 300, before filtering.
    starts = [500, *range(300, 360), 300, 301, 13000]
    nearby = len(starts) - 2
    for mate in (1, 2):
        rows = []
        for i, start in enumerate(starts):
            # A distinct span makes the final median observable if only the distant pair survives.
            end = start + (260 if start == 13000 else 180)
            seq = reference[start:start+50] if mate == 1 else rc(reference[end-50:end])
            if i == len(starts) - 2:
                seq = "".join(rc(c) if k in (8, 14, 20) else c for k, c in enumerate(seq))
            rows.append((f"pair{i}/{mate} {mate}:N:0:ACGT", "C" + seq))
        fastq(work / f"refine{mate}.fq", rows)
    args = [binary, "run", "-xref", "-1refine1.fq", "-2refine2.fq", "-s1", "-5", "1",
            "--very-sensitive", "--batch-size", "17", "--nolambda", "-g", "30000",
            "--min-length", "30", "-p2"]
    subprocess.run(args + ["--refine-peaks", "--emit-cgf", "refined.cgf", "-o", "refined"],
                   cwd=work, check=True)
    metrics = json.loads((work / "refined/metrics.json").read_text())
    assert metrics["alignment"]["refinement_backend"] == "bowtie2"
    assert metrics["alignment"]["rechecked_pairs"] == nearby
    assert metrics["filter"]["excluded_low_mapq"] == 1
    assert metrics["filter"]["duplicates"] == 1
    assert metrics["peaks"]["called"] == 1
    pairs = read_pairs(work / "refined.cgf")
    assert set(pairs) == set(starts[1:])
    assert all(span == (260 if start == 13000 else 180) for start, (span, _) in pairs.items())
    assert metrics["peaks"]["median_span_bp"] == lower_median_span(pairs)
    subprocess.run(args + ["--refine-peaks", "--peaks-only", "-o", "resident-refined"],
                   cwd=work, check=True)
    subprocess.run(args + ["--refine-peaks", "--batch-size", "64", "-o", "refined-qc"], cwd=work, check=True)
    compare_qc(work / "refined", work / "refined-qc")
    data = (work / "refined/peaks.narrowPeak").read_bytes()
    assert data and (work / "resident-refined/peaks.narrowPeak").read_bytes() == data
    assert len(list((work / "resident-refined").iterdir())) == 1

    subprocess.run(args + ["--refine-peaks", "--control-1", "refine1.fq", "--control-2", "refine2.fq",
                           "-o", "refined-control"], cwd=work, check=True)
    control = json.loads((work / "refined-control/metrics.json").read_text())
    assert control["alignment"]["rechecked_pairs"] == control["alignment"]["rechecked_control_pairs"] == nearby
    assert control["peaks"]["control_fragments"] == 61
    assert control["peaks"]["median_span_bp"] == lower_median_span(pairs)

    missing = subprocess.run(args + ["--refine-peaks", "-o", "missing-aligner"], cwd=work,
                             env={**os.environ, "PATH": str(work)}, capture_output=True)
    assert missing.returncode != 0 and b"bowtie2 on PATH" in missing.stderr, missing.stderr
    assert not (work / "missing-aligner/peaks.narrowPeak").exists()

    # A successful child exit with only a SAM header must not publish first-pass peaks.
    stub = work / "bowtie2"
    stub.write_text("#!/bin/sh\nwhile [ \"$1\" != '-S' ]; do shift; done\n"
                    "/bin/cat response.sam > \"$2\"\n")
    stub.chmod(0o755)
    response = work / "response.sam"
    response.write_text("@SQ\tSN:a\tLN:15000\n@SQ\tSN:b\tLN:15000\n")
    truncated = subprocess.run(args + ["--refine-peaks", "-o", "truncated"], cwd=work,
                               env={**os.environ, "PATH": str(work)}, capture_output=True)
    assert truncated.returncode != 0 and b"out-of-order" in truncated.stderr, truncated.stderr
    assert not (work / "truncated/peaks.narrowPeak").exists()

    # If Bowtie2 rejects every selected pair, only the distant pair should survive.
    # This verifies that both the exported fragments and peaks use the new placements.
    with response.open("a") as stream:
        for i in range(1, len(starts) - 1):
            for flag in (77, 141):
                stream.write(f"pair{i}\t{flag}\t*\t0\t0\t*\t*\t0\t0\t*\t*\n")
    subprocess.run(args + ["--refine-peaks", "-o", "rejected", "--emit-cgf", "rejected.cgf"],
                   cwd=work, env={**os.environ, "PATH": str(work)}, check=True)
    rejected = json.loads((work / "rejected/metrics.json").read_text())
    assert rejected["alignment"]["mapped_fragments"] == 1
    assert rejected["alignment"]["unmapped"] == nearby
    assert set(read_pairs(work / "rejected.cgf")) == {13000}
    assert rejected["peaks"]["median_span_bp"] == 260
    assert not (work / "rejected/peaks.narrowPeak").read_bytes()


def test_repetitive_anchors(binary, docker_image, work):
    # One mate has 128 exact hits. Its partner resolves to one or two
    # blocks, with extra decoys outside the concordance window.
    rng = random.Random(86)

    def bases(n):
        return "".join(rng.choices("ACGT", k=n))

    first = bases(100)
    blocks = [first + bases(600) for _ in range(128)]
    reads, expected = [], []
    # The final case exceeds the placement budget on both mates.
    for copies, decoys in [((33, 81), 0), ((6,), 0), ((12, 43), 9), ((17, 69), 128)]:
        second = bases(100)
        for i in copies:
            blocks[i] = blocks[i][:180] + second + blocks[i][280:]
        blocks.extend(bases(180) + second + bases(420) for _ in range(decoys))
        starts = [block * len(blocks[0]) + 1 for block in copies]
        positions = [((b"repeat", pos, False), (b"repeat", pos + 180, True)) for pos in starts]
        for step in (1, -1):
            # Vary the input ordinal to sample different subsets of copies.
            reads.extend([(first, rc(second))[::step]] * 96)
            expected.extend([(1 if len(copies) > 1 else 42, [p[::step] for p in positions], decoys)] * 96)
    (work / "ref.fa").write_text(">repeat\n" + "".join(blocks) + "\n")
    build_index(work, docker_image)

    for i in range(2):
        fastq(work / f"repeat{i}.fq", ((f"pair{j}", pair[i]) for j, pair in enumerate(reads)))
    subprocess.run([binary, "bowtie2", "-xref", "-1repeat0.fq", "-2repeat1.fq", "--very-sensitive",
                    "--reorder", "--batch-size", "17", "-S", "repeat.sam"], cwd=work, check=True)
    placements = list(primary_pairs(work / "repeat.sam"))
    assert len(placements) == len(reads)
    sampled_hits = 0
    for i, (name, mq, positions, _) in enumerate(placements):
        assert name == f"pair{i}".encode()
        expected_mq, allowed, decoys = expected[i]
        if decoys == 128:
            # Both candidate lists can miss the two concordant pairs.
            if mq < 0:
                continue
            sampled_hits += 1
        assert mq == expected_mq and positions in allowed, (i, mq, positions)
    assert sampled_hits > 0


def test_index_boundaries(binary, docker_image, work):
    # Including the end marker the BWT fills exactly three 192-symbol sides.
    # Exercise the original lookup table as well as the expanded 12-mer table.
    seq = "".join(random.Random(72).choices("ACGT", k=3 * 192 - 1))
    (work / "ref.fa").write_text(f">tiny\n{seq}\n")
    reads = [(f"{i}_{strand}", read) for i in range(len(seq) - 49)
             for strand, read in enumerate((seq[i:i+50], rc(seq[i:i+50])))]
    fastq(work / "tiles.fq", reads)
    for width in (8, 10):
        build_index(work, docker_image, "--ftabchars", str(width))
        subprocess.run([binary, "bowtie2", "-xref", "-Utiles.fq", "-S", "tiles.sam"], cwd=work, check=True)
        rows = read_sam(work / "tiles.sam")
        assert len(rows) == len(reads)
        for name, _ in reads:
            offset, strand = map(int, name.split("_"))
            flag, chrom, pos, _, score, cigar = rows[name]
            assert (flag, chrom, pos, score, cigar) == (strand * 16, "tiny", offset, 0, "50M")


def test_pair_confidence(binary, docker_image, work):
    rng = random.Random(27)
    ref = rng.choices("ACGT", k=12000)

    def changed(seq, *sites):
        return "".join("CGTA"["ACGT".index(c)] if i in sites else c for i, c in enumerate(seq))

    def place(start, left, right):
        ref[start:start+50] = left
        ref[start+150:start+200] = right

    # Depending on mate order, a two-mismatch decoy can be visited before
    # the closer one. Both orders should recognize the near-perfect copy.
    a, b = ("".join(rng.choices("ACGT", k=50)) for _ in range(2))
    place(500, a, b)
    place(1500, a, changed(b, 21, 28))
    place(2500, changed(a, 24), b)
    reads = [(a, rc(b)), (rc(b), a)]

    # One low-quality mismatch at the primary, five on each competing mate.
    # Two ambiguous bases must not be treated as a single substitution.
    a, b = ("".join(rng.choices("ACGT", k=50)) for _ in range(2))
    place(3500, changed(a, 24), b)
    weak = (5, 12, 37, 43, 46)
    place(4500, changed(a, *weak), changed(b, *weak))
    reads.extend([(a, rc(b)), (rc(b), a), (a[:23] + "NN" + a[25:], rc(b))])
    (work / "ref.fa").write_text(">chr\n" + "".join(ref) + "\n")
    build_index(work, docker_image)
    for i in (0, 1):
        fastq(work / f"r{i}.fq", ((f"pair{j}", pair[i]) for j, pair in enumerate(reads)), quality="8")

    def align(*options):
        subprocess.run([binary, "bowtie2", "-xref", "-1r0.fq", "-2r1.fq", "--very-sensitive",
                        "--reorder", *options, "-S", "out.sam"], cwd=work, check=True)
        return list(primary_pairs(work / "out.sam"))

    default = align()
    explicit = align("--score-min", "L,-0.6,-0.6")
    assert [r[1] for r in default] == [6, 6, 36, 36, 22]
    assert [r[1] for r in explicit] == [30, 6, 25, 25, 22]
    assert [r[2:] for r in default] == [r[2:] for r in explicit]


def test_align(binary, docker_image, work):
    rng = random.Random(45)

    def sequence(n):
        return "".join(rng.choices("ACGT", k=n))

    a, b = sequence(15000), sequence(15000)
    a = a[:2500] + a[2300:2350] + a[2550:]  # Two exact placements for the reverse mate.
    a = a[:3600] + "ACGT" * 14 + a[3656:]  # Two exact 52-base windows four bases apart.
    a = a[:5000] + "N" * 80 + a[5080:]
    for position in range(12000, 14500, 500):
        a = a[:position] + a[7500:7550] + a[position + 50:]
    # Decoy copies of each mate have no concordant partner. Include more
    # short-seed decoys than the extension budget to exercise whole-read hits.
    for source, offset in ((10100, 1000), (10250, 8000)):
        read = a[source:source + 50]
        for i in range(50):
            pos = offset + 100 * i
            copy = read if i % 5 == 0 else read[:25] + rc(read[25]) + read[26:]
            b = b[:pos] + copy + b[pos + 50:]

    # An overlapping pair has one alternative with weak scores on both mates.
    # Its first and last seeds still anchor that alternative.
    template = a[6700:6800]
    alternative = "".join(rc(c) if i in range(25, 80, 8) else c for i, c in enumerate(template))
    b = b[:14000] + alternative + b[14100:]
    # Mate rescue cases on contig b. A second copy of one mate inside the pair
    # window, a homopolymer that ends three bases short of another window, and
    # fourteen exact decoys of a read whose true placement has three mismatches.
    b = b[:6350] + b[6250:6300] + b[6400:]
    b = b[:6599] + "C" + "A" * 150 + "CGTCGT" + b[6756:]
    decoy = "".join(rc(c) if i in (14, 27, 40) else c for i, c in enumerate(b[7300:7350]))
    b = b[:14150] + decoy * 14 + b[14850:]
    # Better-scoring copies inside a long anchor can hide a valid placement
    # on either side when the pair geometry excludes the internal copies.
    repeat = b[100:150]
    for offset in (9100, 9160, 9220, 9350, 8960):
        copy = repeat if offset in (9100, 9160, 9220) else rc(repeat[0]) + repeat[1:]
        b = b[:offset] + copy + b[offset + 50:]
    (work / "ref.fa").write_text(f">a\n{a}\n>b\n{b}\n")
    build_index(work, docker_image)

    def align(*args, batch_size=32):
        subprocess.run(
            [binary, "align", "-x", "ref", "--min-mapq", "0", "--batch-size", str(batch_size),
             "-o", "out", *args], cwd=work, check=True,
        )

    fastq(work / "se.fq", [
        ("central_n", a[3000:3015] + "N" + a[3016:3036]),
        ("central_mismatch", a[5500:5515] + rc(a[5515]) + a[5516:5536]),
        ("too_many_n", a[3300:3341] + "N" * 9),
        ("ref_n", a[4976:5000] + sequence(26)),
        ("left", a[:30] + "GTC" + a[30:60]),
        ("right", a[-60:-30] + "AGT" + a[-30:]),
        ("deletion", rc(a[6000:6030] + a[6033:6063])),
        ("repeat", a[2300:2350]),
        ("long", a[8000:8450]),
    ])
    align("-U", "se.fq", "--emit-sam", "se.sam", batch_size=1)
    rows = read_sam(work / "se.sam")
    align("-U", "se.fq", "--emit-sam", "batched.sam")
    assert rows == read_sam(work / "batched.sam"), "Batch size changed placement"
    assert len(rows) == 9
    assert rows["central_n"] == (0, "a", 3000, 42, -1, "36M")
    assert rows["central_mismatch"] == (0, "a", 5500, 40, -6, "36M")
    assert rows["too_many_n"][0] & 4 and rows["ref_n"][0] & 4
    assert rows["long"] == (0, "a", 8000, 42, 0, "450M")
    tags = {r[0]: r[11:] for r in (line.split("\t") for line in (work / "se.sam").read_text().splitlines()
                                   if not line.startswith("@"))}
    assert "MD:Z:450" in tags["long"] and "NM:i:0" in tags["long"]
    assert "NM:i:1" in tags["central_n"] and "XM:i:1" in tags["central_mismatch"]
    for name in ("left", "right", "deletion"):
        assert {"NM:i:3", "XO:i:1", "XG:i:3", "XM:i:0"} <= set(tags[name])
    assert any(tag.startswith("MD:Z:") and "^" in tag for tag in tags["deletion"])
    assert rows["repeat"][2] in (2300, 2500) and rows["repeat"][3] == 1
    for name, start, flag, op in (("left", 0, 0, "I"), ("right", 14940, 0, "I"),
                                   ("deletion", 6000, 16, "D")):
        row = rows[name]
        assert row[:5] == (flag, "a", start, 24, -14), row
        match = re.fullmatch(rf"(\d+)M3{op}(\d+)M", row[5])
        assert match is not None, row
        left, right = map(int, match.groups())
        # An equivalent left-shifted gap can tie in a short run of matching bases.
        assert left + right == 60 and 27 <= left <= 33, row

    # A central mismatch breaks both fallback 12-mers of this 20-base read.
    short = a[11100:11120]
    fastq(work / "one.fq", [("short", short[:10] + rc(short[10]) + short[11:])])
    subprocess.run([binary, "bowtie2", "-xref", "-Uone.fq", "-N1", "-L20", "-Sone.sam", "--xeq",
                    "--quiet", "--norc"], cwd=work, check=True)
    hit = read_sam(work / "one.sam")["short"]
    assert hit[:3] == (0, "a", 11100) and hit[4:] == (-6, "10=1X9="), hit
    subprocess.run([binary, "bowtie2", "-xref", "-Use.fq", "-u1", "--n-ceil", "C,0,0", "-Snone.sam"],
                   cwd=work, check=True)
    assert read_sam(work / "none.sam")["central_n"][0] & 4
    result = subprocess.run([binary, "-xref", "-Use.fq", "-s8", "-u1", "-51", "-32", "--quiet"],
                            cwd=work, check=True, capture_output=True, text=True)
    record = result.stdout.strip().splitlines()[-1].split("\t")
    assert result.stderr == "" and record[0] == "long" and record[9] == a[8001:8448], record


    # Bowtie2 syntax emits unfiltered SAM and reserves stdout for data.
    args = ["-q", "-x", "ref", "-U", "se.fq", "-p", "2", "--reorder", "--phred33",
            "-L", "22", "-N", "0", "-i", "S,1,1.15", "--score-min=L,-0.6,-0.6",
            "--sensitive", "--mp", "6,2", "--np", "1", "--rdg", "5,3", "--rfg", "5,3",
            "--gbar", "4", "--batch-size", "3", "--rg-id", "R1", "--rg", "SM:mouse"]
    stdout = subprocess.run([binary, *args], cwd=work, check=True, capture_output=True).stdout
    assert b"@RG\tID:R1\tSM:mouse\n" in stdout and b"[nvichip" not in stdout
    version = subprocess.check_output([binary, "--version"], cwd=work).strip().split()[1]
    assert b"@PG\tID:nvichip\tPN:nvichip\tVN:" + version + b"\n" in stdout
    (work / "stdout.sam").write_bytes(stdout)
    assert rows == read_sam(work / "stdout.sam")
    piped = subprocess.run([binary, "bowtie2", "-x", "ref", "-U", "-", "--batch-size", "2", "--no-sq"],
                           cwd=work, input=gzip.compress((work / "se.fq").read_bytes()), capture_output=True, check=True)
    assert b"@SQ" not in piped.stdout
    (work / "piped.sam").write_bytes(piped.stdout)
    assert rows == read_sam(work / "piped.sam")
    subprocess.run([binary, "bowtie2", *args, "--no-unal", "--no-hd", "--score-min", "C,-5,0",
                    "-S", "strict.sam"], cwd=work, check=True)
    strict = read_sam(work / "strict.sam")
    assert "central_n" in strict and "central_mismatch" not in strict
    assert not (work / "strict.sam").read_text().startswith("@")
    # Bowtie2 evaluates an explicit --score-min in double precision, which
    # puts the 24-base threshold at -14 instead of the default -15.
    edge = a[11200:11224]
    (work / "edge.fq").write_text(f"@edge\n{rc(edge[:3])[::-1]}{edge[3:]}\n+\nII+{'I' * 21}\n")
    for options, mapped in (([], True), (["--score-min", "L,-0.6,-0.6"], False)):
        subprocess.run([binary, "bowtie2", "-xref", "-Uedge.fq", "--very-sensitive", "--quiet",
                        "-Sedge.sam", *options], cwd=work, check=True)
        hit = read_sam(work / "edge.sam")["edge"]
        assert hit == ((0, "a", 11200, hit[3], -15, "24M") if mapped else (4, "*", -1, 0, None, "*")), hit

    # Perfect 60bp core with mismatching tails on both sides.
    clipped = "".join(rc(x) for x in a[8995:9000]) + a[9000:9060] + "".join(rc(x) for x in a[9060:9064])
    fastq(work / "local.fq", [("clipped", clipped)])
    align("--local", "-U", "local.fq", "--emit-sam", "local.sam")
    local = read_sam(work / "local.sam")["clipped"]
    assert local[:3] == (0, "a", 9000) and local[4:] == (120, "5S60M4S"), local

    pairs = {
        "valid": (a[100:150], rc(a[250:300])),
        "cross_contig": (a[400:450], rc(b[550:600])),
        "dovetail": (a[750:800], rc(a[735:785])),
        "outward": (a[1000:1050], rc(a[900:950])),
        "outward_abutting": (a[1250:1300], rc(a[1200:1250])),
        "forward_longer": (a[1400:1500], rc(a[1420:1470])),
        "reverse_longer": (a[1620:1670], rc(a[1600:1700])),
        "ambiguous": (a[1800:1850], "N" * 50),
        "two_mate_hits": (a[2150:2200], rc(a[2300:2350])),
        "tandem": (a[3450:3500], rc(a[3600:3652])),
        "too_far": (a[2650:2700], rc(a[3149:3199])),
    }
    for i in range(2):
        fastq(work / f"r{i + 1}.fq", ((name, pair[i]) for name, pair in pairs.items()))
    for dovetail in (False, True):
        options = ["--dovetail"] if dovetail else []
        align("-1", "r1.fq", "-2", "r2.fq", "--emit-cgf", "pe.cgf", *options, batch_size=3)
        hits = read_pairs(work / "pe.cgf")
        assert hits.pop(2150) in ((200, 1), (400, 1)), "A tied mate must get low MAPQ"
        assert hits.pop(3450) in ((202, 1), (206, 1)), "Nearby tied mates must get low MAPQ"
        expected = {100: (200, 42)}
        if dovetail:
            expected.update({735: (65, 42), 1400: (100, 42), 1600: (100, 42)})
        assert hits == expected, hits

    paired = [binary, "bowtie2", "-x", "ref", "-1", "r1.fq", "-2", "r2.fq", "--fr",
              "--no-mixed", "--no-discordant", "--minins", "100", "--maxins", "500",
              "--no-contain", "--no-overlap", "--batch-size", "3", "-S", "paired.sam"]
    subprocess.run(paired, cwd=work, check=True)
    raw = [line.split("\t") for line in (work / "paired.sam").read_text().splitlines() if not line.startswith("@")]
    assert len(raw) == 2 * len(pairs)
    assert raw[0][:9] == ["valid", "99", "a", "101", "42", "50M", "=", "251", "200"]
    assert raw[1][:9] == ["valid", "147", "a", "251", "42", "50M", "=", "101", "-200"]
    assert raw[1][9] == a[250:300] and "YS:i:0" in raw[1]
    assert raw[2][1] == "77" and raw[3][1] == "141"
    for r1, r2 in zip(raw[::2], raw[1::2]):
        assert r1[0] == r2[0] and int(r1[8]) == -int(r2[8])

    # Compare pairs in read order. The lower of the mate MAPQs controls
    # filtering. A changed CIGAR need not change the reported coordinates.
    def compare_first_pair(rows):
        (work / "candidate.sam").write_text("".join("\t".join(row) + "\n" for row in rows))
        return compare_pairs(work / "candidate.sam", work / "reference.sam")

    first = [row.copy() for row in raw[:2]]
    (work / "reference.sam").write_text("".join("\t".join(row) + "\n" for row in first))
    assert compare_first_pair(first[::-1])["same_positions_strands_and_cigars"] == 1
    first[1][5] = "50="
    comparison = compare_first_pair(first)
    assert comparison["same_positions_and_strands"] == 1 and comparison["same_positions_strands_and_cigars"] == 0
    first[1][4] = "29"
    assert compare_first_pair(first)["reference_only"] == 1
    try:
        compare_first_pair(first[:1])
    except ValueError as error:
        assert "missing final mate" in str(error)
    else:
        raise AssertionError("Truncated SAM comparison succeeded")

    reverse = subprocess.run(paired[:-2] + ["--nofw", "-u1"], cwd=work, check=True, capture_output=True)
    assert [int(row.split(b"\t")[1]) for row in reverse.stdout.splitlines()
            if not row.startswith(b"@")] == [77, 141]
    bam_args = paired[:-2] + ["--emit-bam", "pairs.bam"]
    bam = subprocess.run(bam_args, cwd=work, capture_output=True)
    if bam.returncode == 0:
        if shutil.which("bowtie2"):
            test_refinement(binary, work, a)
        assert not bam.stdout
        decoded = gzip.decompress((work / "pairs.bam").read_bytes())
        assert decoded.startswith(b"BAM\x01") and b"@SQ\tSN:a" in decoded
        subprocess.run([binary, "callpeak", "-t", "pairs.bam", "-f", "BAMPE", "-o", "retag"],
                       cwd=work, check=True)
        peaks = json.loads((work / "retag/NA_metrics.json").read_text())["peaks"]
        assert peaks["treatment_fragments"] >= 1
    else:
        assert b"requires a build with HTSlib" in bam.stderr, bam.stderr

    variant, different = [template[:50] + c + template[51:] for c in "ACGT" if c != template[50]][:2]
    cases = {
        "both_repeated": (a[10100:10150], rc(a[10250:10300])),
        "mates_swapped": (rc(a[10250:10300]), a[10100:10150]),
        "shared_substitution": (variant, rc(variant)),
        "different_substitutions": (variant, rc(different)),
    }
    for i in range(2):
        fastq(work / f"repeat{i}.fq", ((name, pair[i]) for name, pair in cases.items()))
    command = [binary, "bowtie2", "-x", "ref", "-1", "repeat0.fq", "-2", "repeat1.fq",
               "--very-sensitive", "--reorder"]
    def paired_records(batch_size):
        output = subprocess.run([*command, "--batch-size", str(batch_size)], cwd=work,
                                check=True, capture_output=True, text=True).stdout
        return [line.split("\t") for line in output.splitlines() if not line.startswith("@")]

    records = paired_records(1)
    assert records == paired_records(4), "Repeat resolution changed with batch size"
    assert len(records) == 8
    for record, pos in zip(records[:4], [10101, 10251, 10251, 10101]):
        assert record[2:4] == ["a", str(pos)] and int(record[1]) & 2 and "AS:i:0" in record, record
    for record in records[4:]:
        assert record[2:4] == ["a", "6701"] and record[5] == "100M", record
        assert "AS:i:-6" in record and "NM:i:1" in record, record
        assert (int(record[4]) >= 30) == (record[0] == "shared_substitution"), record

    # These substitutions break every regular and fallback seed on mate 2.
    # One pair needs six anchor searches in a one-pair batch, the other a
    # second tile in the reference window. Both must be recovered by rescue.
    def unseedable(start):
        return rc("".join(rc(c) if i in (14, 27, 40) else c
                          for i, c in enumerate(a[start:start + 50])))

    fastq(work / "r1.fq", [("many", a[7500:7550]), ("far", a[9500:9550])])
    fastq(work / "r2.fq", [("many", unseedable(7650)), ("far", unseedable(11300))])
    align("-1", "r1.fq", "-2", "r2.fq", "-X", "2000", "--emit-cgf", "rescue.cgf", batch_size=1)
    rescued = read_pairs(work / "rescue.cgf")
    assert rescued == {7500: (200, 40), 9500: (1850, 40)}, rescued
    stats = json.loads((work / "out/metrics.json").read_text())
    assert stats["alignment"]["mate_rescued"] == 2

    # Bowtie2 aligns a mate inside the window of its partner and reports every
    # distinct placement there. No seed finds the second mate of "copies" and
    # both copies tie. The best alignment of "edge" starts before the window,
    # where the next two offsets still score above the minimum. The decoys of
    # "starved" would spend the whole anchor budget before the unique mate.
    # The only alignment of "overlong" inside the window lies on the diagonal
    # of a better gapped one that makes the fragment 501 bases long.
    def broken(sequence):
        return "".join(rc(c) if i in (14, 27, 40) else c for i, c in enumerate(sequence))

    window = {
        "copies": (b[6100:6150], rc(broken(b[6250:6300]))),
        "edge": (rc(b[7153:7203]), "A" * 50),
        "starved": (decoy, rc(b[7450:7500])),
        "overlong": (rc(b[470:515] + b[516:521]), b[20:70]),
    }
    for i in range(2):
        fastq(work / f"window{i}.fq", ((name, pair[i]) for name, pair in window.items()))
    output = subprocess.run([binary, "bowtie2", "-x", "ref", "-1", "window0.fq", "-2", "window1.fq",
                             "--no-mixed", "--no-discordant", "--reorder", "--quiet"],
                            cwd=work, check=True, capture_output=True, text=True).stdout
    found = {}
    for row in (line.split("\t") for line in output.splitlines() if not line.startswith("@")):
        score = next((int(tag[5:]) for tag in row[11:] if tag.startswith("AS:i:")), None)
        found.setdefault(row[0], []).append((row[2], int(row[3]) - 1, int(row[4]), score))
    assert found["copies"][0] == ("b", 6100, found["copies"][0][2], 0) and found["copies"][0][2] <= 1, found["copies"]
    assert found["copies"][1][1] in (6250, 6350) and found["copies"][1][3] == -18, found["copies"]
    assert found["edge"] == [("b", 7153, 6, 0), ("b", 6703, 6, -18)], found["edge"]
    assert found["starved"] == [("b", 7300, 40, -18), ("b", 7450, 40, 0)], found["starved"]
    assert found["overlong"] == [("*", -1, 0, None)] * 2, found["overlong"]

    anchor = b[9090:9300]
    fastq(work / "anchor.fq", [("right", anchor), ("left", rc(anchor))])
    fastq(work / "mate.fq", [("right", rc(broken(repeat))), ("left", broken(repeat))])
    for geometry in (["-I", "300"], ["--no-overlap"], ["--no-contain"]):
        output = subprocess.check_output(
            [binary, "bowtie2", "-xref", "-1anchor.fq", "-2mate.fq", "--dovetail",
             "--quiet", *geometry], cwd=work, text=True)
        mates = [row.split("\t") for row in output.splitlines() if not row.startswith("@")][1::2]
        assert [(r[2], int(r[3]) - 1) for r in mates] == [("b", 9350), ("b", 8960)], (geometry, mates)

    # A batch reuses the index, but each row gets its own preset. Command line
    # overrides must take precedence in either order and survive both rows.
    (work / "se.fq.gz").write_bytes(gzip.compress((work / "se.fq").read_bytes()))
    (work / "manifest.tsv").write_text(
        "single\tcut-and-tag\tH3K27me3\tse\tse.fq.gz\t-\n"
        "pair\tchip-seq\tH3K4me3\tpe\tr1.fq\tr2.fq\n"
    )
    flags = ["--extsize", "100", "--duplicate-policy", "remove", "-X", "2000"]
    subprocess.run([binary, "batch", "-x", "ref", "--manifest", "manifest.tsv", "-o", "batch",
                    *flags], cwd=work, check=True)
    subprocess.run([binary, "run", "-x", "ref", "-U", "se.fq", "-o", "single", *flags,
                    "--assay", "cut-and-tag", "--mark", "H3K27me3"], cwd=work, check=True)
    single = json.loads((work / "batch/single/metrics.json").read_text())
    paired = json.loads((work / "batch/pair/metrics.json").read_text())
    assert single["duplicate_policy"] == "remove" and single["peaks"]["d_used"] == 100
    assert single["mark_class"] == "broad" and paired["mark_class"] == "narrow"
    assert paired["alignment"]["mate_rescued"] == 2
    assert "median_span_bp" not in single["peaks"]
    assert paired["peaks"]["median_span_bp"] == lower_median_span(rescued)
    assert (work / "single/peaks.broadPeak").read_bytes() == (work / "batch/single/peaks.broadPeak").read_bytes()
    direct = json.loads((work / "single/metrics.json").read_text())
    for key in ("alignment", "filter", "peaks"):
        for name, value in single[key].items():
            if not name.endswith("_s"):
                assert direct[key][name] == value, (key, name)


    # CGF export forces a host copy. Compare it with resident QC and
    # peaks-only runs, including duplicates and a diagnostic sample.
    fastq(work / "pile.fq", [(f"p{i}", a[300+i%100:350+i%100]) for i in range(200)])
    for suffix, opts in [
        ("fixed", ["--extsize", "130"]),
        ("auto", ["--spp-cap", "60"]),
        ("control", ["--extsize", "130", "--control-u", "se.fq"]),
        ("broad", ["--broad", "--extsize", "130"]),
        ("retained", ["--duplicate-policy", "retain_marked"]),
        ("retained-broad", ["--broad", "--duplicate-policy", "retain_marked"]),
    ]:
        destination = "only-" + suffix
        common = [binary, "run", "-xref", "-Upile.fq", "--batch-size", "17", "--min-mapq", "0",
                  "--min-length", "30", "--nolambda", "-g", "1000000", *opts]
        subprocess.run(common + ["-o", "full-" + suffix], cwd=work, check=True)
        subprocess.run(common + ["-o", "host-" + suffix, "--emit-cgf", suffix + ".cgf"], cwd=work, check=True)
        compare_qc(work / ("host-" + suffix), work / ("full-" + suffix))
        subprocess.run(common + ["-o", destination, "--peaks-only"], cwd=work, check=True)
        files = list((work / destination).iterdir())
        assert len(files) == 1 and files[0].name.endswith("Peak")
        assert files[0].read_bytes() == (work / ("full-" + suffix) / files[0].name).read_bytes()
        assert files[0].read_bytes() == (work / ("host-" + suffix) / files[0].name).read_bytes()
        if suffix == "fixed":
            assert files[0].stat().st_size > 0
    subprocess.run([binary, "run", "-xref", "-Upile.fq", "--peaks-only", "-S", "raw.sam",
                    "--emit-cgf", "pile.cgf", "--extsize", "130", "-o", "export"], cwd=work, check=True)
    assert len(read_sam(work / "raw.sam")) == 200 and (work / "pile.cgf").stat().st_size > 24
    assert [f.name for f in (work / "export").iterdir()] == ["peaks.narrowPeak"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "build/nvichip")
    parser.add_argument("--docker-image", help="Use this local Bowtie2 image instead of the PATH executable")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="nvichip-align-") as directory:
        test_align(args.binary.resolve(), args.docker_image, Path(directory))
        for test in (test_repetitive_anchors, test_index_boundaries, test_pair_confidence):
            work = Path(directory) / test.__name__
            work.mkdir()
            test(args.binary.resolve(), args.docker_image, work)
    print("PASS: single-end, local, paired-end and dovetail alignment regressions")
