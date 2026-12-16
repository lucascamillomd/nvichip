"""Self-contained regression checks for the command line and fragment readers."""

import gzip
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def write_cgf(path, names=("a", "b"), paired=False, tid=0, copies=40):
    with path.open("wb") as out:
        out.write(struct.pack("<8sIIQ", b"CGFRAG01", paired, len(names), 2 * copies))
        for name in names:
            out.write(struct.pack("<I", len(name)) + name.encode() + struct.pack("<q", 1000000))
        for pos in [100, 200] * copies:
            out.write(struct.pack("<6ih4BH", tid, pos, 50, 0, pos, 0, 0, 42, 42, 16, 0, 50))


def check(binary, work):
    for prefix in ([], ["bowtie2"], ["macs3"]):
        result = subprocess.run([binary, *prefix, "--version"], cwd=work, check=True,
                                capture_output=True, text=True)
        assert result.stdout.startswith("nvichip 2.0") and not result.stderr
    usage = subprocess.run([binary, "--help"], cwd=work, check=True, capture_output=True, text=True).stderr
    broad = next(line for line in usage.splitlines() if line.lstrip().startswith("--broad "))
    assert "run, batch and callpeaks" in broad, broad
    assert "tethered cleavage" in usage and "Tn5" in usage
    assert "run, batch and callpeaks to 0.01" in usage

    def run(*args, expect=None):
        proc = subprocess.run([binary, *args], cwd=work, capture_output=True, text=True)
        if expect:
            assert proc.returncode == 1 and expect in proc.stderr, (args, proc.returncode, proc.stderr)
        else:
            assert proc.returncode == 0, (args, proc.returncode, proc.stderr)

    run("run", "-xidx", "-Uone", "--emit-cgf", "./one", expect="overwrite an input FASTQ")
    run("run", "-xidx", "-Uone", "-Sout", "--emit-cgf", "./out", expect="different output paths")
    (work / "contigs.txt").write_text("chr1\n")
    run("run", "-xidx", "-Uone", "--calling-contigs", "contigs.txt", "-Scontigs.txt",
        expect="overwrite a calling contig list")
    (work / "future.sam").symlink_to("not_created_yet")
    run("run", "-xidx", "-Uone", "-Sfuture.sam", "--emit-cgf", "not_created_yet",
        expect="different output paths")
    run("run", "-xidx", "-Uone", "-Speaks.narrowPeak", "--peaks-only", expect="pipeline output")
    # Check implicit reports as well as explicit exports, before any I/O can
    # replace the input. Multiple names can refer to the same existing file.
    summits = work / "old_summits.bed"
    original = "chr1\t100\t150\n"
    summits.write_text(original)
    run("callpeak", "-t", summits, "-f", "BED", "-n", "old", expect="overwrite a treatment")
    (work / "hardlink.bed").hardlink_to(summits)
    run("callpeak", "-t", "hardlink.bed", "-f", "BED", "-n", "old", expect="overwrite a treatment")
    (work / "alias.bed").symlink_to(summits)
    run("callpeak", "-t", "alias.bed", "-f", "BED", "-n", "old", expect="overwrite a treatment")
    assert summits.read_text() == original
    # A disabled report cannot clobber this input.
    run("callpeak", "-t", summits, "-f", "BED", "-n", "old", "--peaks-only", "--nomodel")
    assert summits.read_text() == original
    (work / "collision.tsv").write_text(
        "one\tchip-seq\tnarrow\tse\tinput.fq\t-\n"
        "two\tchip-seq\tnarrow\tse\tone/peaks.narrowPeak\t-\n"
    )
    run("batch", "-xidx", "--manifest", "collision.tsv", expect="overwrite an input FASTQ")
    run("bowtie2", "-xidx", "-Uone", "--nofw", "--norc", expect="Cannot combine")
    run("bowtie2", "-xidx", "-Uone", "-u0", expect="--upto")
    run("bowtie2", "-xidx", "-Uone", "-5", "-1", expect="Invalid value")
    run("bowtie2", "-xidx", "-Uone", "--peaks-only", expect="peak command")
    run("align", "-xidx", "-1a", "-2b", "--refine-peaks", expect="requires run or batch")
    run("align", "-xidx", "-Uone", "--fastp", "fastp", expect="requires run or batch")
    run("align", "-xidx", "-Uone", "--trim", expect="requires run or batch")
    run("run", "-xidx", "-Uone", "--trim", "--fastp", "fastp", expect="Choose either --trim or --fastp")
    run("run", "-xidx", "-Uone", "--trim=yes", expect="Unexpected value for --trim")
    run("run", "-xidx", "-Uone", "--fastp-poly-g", "on", expect="require --fastp")
    run("run", "-xidx", "-Uone", "--trim-poly-g", "on", expect="require --fastp")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-poly-g", "no", expect="auto, on or off")
    run("run", "-xidx", "-Uone", "--trim", "--trim-poly-g", "no", expect="auto, on or off")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-front1", "0", expect="Mint-ChIP")
    run("run", "-xidx", "-Uone", "--trim", "--trim-front1", "0", expect="Mint-ChIP")
    run("run", "-xidx", "-1a", "-2b", "--fastp", "fastp", "--assay", "mint-chip", expect="--fastp-front2")
    run("run", "-xidx", "-1a", "-2b", "--trim", "--assay", "mint-chip", expect="--fastp-front2")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-adapter2", "ACTG", expect="paired reads")
    run("run", "-xidx", "-Uone", "--trim", "--trim-adapter2", "ACTG", expect="paired reads")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-adapter", "AGATN", expect="Invalid adapter")
    run("run", "-xidx", "-Uone", "--trim", "--trim-adapter", "AGATN", expect="Invalid adapter")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-length", "0", expect="Invalid --fastp-length")
    run("run", "-xidx", "-Uone", "--trim", "--trim-length", "0", expect="Invalid --trim-length")
    for extra in (["-u2"], ["-s2"], ["--phred64"], ["-51"], ["--peaks-only"]):
        run("run", "-xidx", "-Uone", "--fastp", "fastp", *extra, expect="full Phred+33")
        run("run", "-xidx", "-Uone", "--trim", *extra, expect="full Phred+33")
    for path in ("-", "a,b"):
        run("run", "-xidx", "-U", path, "--fastp", "fastp", expect="one regular FASTQ")
        run("run", "-xidx", "-U", path, "--trim", expect="one regular FASTQ")
    (work / "fastp.json").write_text("protected")
    run("run", "-xidx", "-1fastp.json", "-2fastp.json", "--fastp", "fastp", expect="distinct R1 and R2")
    run("run", "-xidx", "-1fastp.json", "-2fastp.json", "--trim", expect="distinct R1 and R2")
    run("run", "-xidx", "-Ufastp.json", "--fastp", "fastp", expect="overwrite an input FASTQ")
    run("run", "-xidx", "-Ufastp.json", "--trim", expect="overwrite an input FASTQ")
    assert (work / "fastp.json").read_text() == "protected"
    run("run", "-xidx", "-Uone", "--refine-peaks", expect="paired-end")
    for value in ("gpu", "all", "bad", ""):
        run("run", "-xidx", "-1a", "-2b", f"--refine-peaks={value}", expect="Unexpected value for --refine-peaks")
    run("run", "-xidx", "-1a", "-2b", "--local", "--refine-peaks", expect="end-to-end")
    run("run", "-xidx", "-1a", "-2b", "-Sout.sam", "--refine-peaks", expect="--emit-cgf")
    run("run", "-xidx", "-1-", "-2b", "--refine-peaks",
        expect="regular FASTQ" if "--htslib" in sys.argv else "HTSlib")
    run("bowtie2", "-xidx", "-Uone", "-Sout.sam", "--emit-bam", "out.bam", expect="one SAM")
    if "--htslib" in sys.argv:
        run("bowtie2", "-xidx", "-Uone", "--no-sq", "--emit-bam", "out.bam", expect="requires the reference")
    else:
        run("bowtie2", "-xidx", "-Uone", "--emit-bam", "out.bam", expect="HTSlib")
    run("callpeak", "-t", "reads.cgf", "--fe-cutoff", "-1", expect="--fe-cutoff")
    run("callpeak", "-t", "reads.cgf", "--ratio", "3", expect="requires a control")

    # Pinned MACS3 3.0.4 callpeak outputs, including track lines and scores.
    bed = "".join(f"chr1\t{100+i}\t{150+i}\tr\t0\t+\nchr1\t{230+i}\t{280+i}\tr\t0\t-\n" for i in range(55))
    bedpe = "".join(f"chr1\t{100+i}\t{280+i}\n" for i in range(55))
    (work / "one.bed.gz").write_bytes(gzip.compress(bed.encode()))
    (work / "one.bedpe").write_text(bedpe)
    for fmt, file, expected in (
        ("BED", "one.bed.gz", "chr1\t102\t332\tchip_peak_1\t1456\t.\t37.2483\t148.169\t145.645\t115"),
        ("BEDPE", "one.bedpe", "chr1\t103\t331\tchip_peak_1\t729\t.\t28.1407\t75.5186\t72.9949\t114"),
    ):
        run("macs3", "callpeak", "-t" + file, "-f" + fmt, "-g1e6", "-nchip", "--nomodel",
            "--extsize", "180", "--keep-dup", "all", "-q.01", "--trackline", "--peaks-only", "-o", fmt)
        out = work / fmt / "chip_peaks.narrowPeak"
        assert list(out.parent.iterdir()) == [out]
        header, row = out.read_text().splitlines()
        assert header == 'track type=narrowPeak name="chip" description="chip" nextItemButton=on'
        assert row == expected, row
    # The default duplicate limit drops 39 long templates. MACS3 still sizes
    # control windows and the minimum length from the 268 bp mean it parsed.
    (work / "long.bedpe").write_text(
        "".join(f"chr1\t{100+2*i}\t{280+2*i}\n" for i in range(150)) + "chr1\t3000\t3600\n" * 40)
    (work / "near.bedpe").write_text("".join(f"chr1\t{600+9*i}\t{780+9*i}\n" for i in range(30)))
    run("macs3", "callpeak", "-tlong.bedpe", "-cnear.bedpe", "-g1e6", "-nchip", "-q.01", "--peaks-only", "-o", "kept")
    row = (work / "kept/chip_peaks.narrowPeak").read_text()
    assert row == "chr1\t130\t454\tchip_peak_1\t98\t.\t3.63002\t10.8416\t9.88213\t208\n", row
    # MACS3 ignores --tsize on paired input and only uses the large window
    # when no control is present. Its default q differs from the run preset.
    run("callpeak", "-tlong.bedpe", "-g1e6", "-s25", "--llocal", "150", "-o", "paired-auto")
    report = json.loads((work / "paired-auto/NA_metrics.json").read_text())["peaks"]
    assert report["qvalue"] == .05 and report["tsize_used"] == report["maxgap_used"] == 268
    assert report["median_span_bp"] == 180
    # Limiting the 600 bp duplicates leaves [100, 120, 140, 600].
    # Neither the parsed mean nor the 30 control spans enter the median.
    (work / "skew.bedpe").write_text("chr1\t3000\t3600\n" * 10 + "".join(
        f"chr1\t100\t{end}\n" for end in (200, 220, 240)))
    run("callpeak", "-tskew.bedpe", "-cnear.bedpe", "-g1e6", "-o", "skew")
    report = json.loads((work / "skew/NA_metrics.json").read_text())["peaks"]
    assert report["treatment_fragments"] == 4 and report["median_span_bp"] == 120
    for opts in (["--slocal", "268"], ["--slocal", "0", "--llocal", "100"]):
        run("callpeak", "-tlong.bedpe", "-cnear.bedpe", "-g1e6", *opts, expect="background window")
    # Masking retains each original MACS3 peak ID, while source_row
    # indexes the retained intervals in the count table.
    (work / "two.bedpe").write_text("chr1\t100\t300\n" * 40 + "chr1\t10000\t10200\n" * 40)
    (work / "first.mask").write_text("chr1\t105\t110\n")
    run("callpeak", "-t", "two.bedpe", "-g1e6", "--keep-dup", "all", "--nolambda", "-nchip",
        "--mask", "first.mask", "-o", "masked")
    output = work / "masked"
    for file, suffix in [("chip_peaks.narrowPeak", 2), ("chip_summits.bed", 2), ("masked_chip_peaks.narrowPeak", 1)]:
        row, = (output / file).read_text().splitlines()
        assert row.split("\t")[3] == f"chip_peak_{suffix}", row
    header, row = (output / "chip_per_peak_counts.tsv").read_text().splitlines()
    assert header == "source_row\tcontig\tstart\tend\ttotal_fragments\tduplicate_marked_fragments"
    assert row == "1\tchr1\t10000\t10200\t40\t0", row
    (work / "dup.bed").write_text("chr1\t100\t200\n" * 100 + "chr1\t101\t201\n" * 30)
    run("callpeak", "-t", "dup.bed", "-g1e6", "--nomodel", "--extsize", "180", "--keep-dup", "auto",
        "--fe-cutoff", "1000", "-o", "auto")
    assert json.loads((work / "auto/NA_metrics.json").read_text())["peaks"]["treatment_fragments"] == 2
    assert not (work / "auto/NA_peaks.narrowPeak").read_bytes()
    (work / "bad.bedpe").write_text("chr1\t1\t2\tchr1\t10\t20\n")
    run("callpeak", "-t", "bad.bedpe", expect="three-column BEDPE")
    (work / "bad.bed").write_text("chr1\t10\t20\tname\t0\t.\n")
    run("callpeak", "-t", "bad.bed", expect="Invalid BED")
    (work / "ctrl.bed").write_text("chr2\t10\t20\nchr1\t2000\t2100\n")
    run("callpeak", "-t", "one.bed.gz", "dup.bed", "-c", "ctrl.bed", "-g1e6", "--ratio", "1.5",
        "--keep-dup", "all", "--nomodel", "--to-large", "--verbose", "0", "-o", "pooled-bed")
    report = json.loads((work / "pooled-bed/NA_metrics.json").read_text())["peaks"]
    assert report["treatment_fragments"] == 240 and report["control_fragments"] == 2

    # The SAM/BAM reader is an optional HTSlib build feature.
    if "--htslib" in sys.argv:
        header = "@HD\tVN:1.6\n@SQ\tSN:a\tLN:1000000\n"
        def record(name, flag, pos, mate, span):
            return (f"{name}\t{flag}\ta\t{pos}\t42\t50M\t=\t{mate}\t{span}\t"
                    + "A" * 50 + "\t" + "I" * 50 + "\n")

        pair = record("pair", 99, 101, 251, 200) + record("pair", 147, 251, 101, -200)
        excluded = "".join(record("skip", 99 | flag, 101, 251, 200) for flag in (256, 512, 2048))
        (work / "data.sam").write_text(header + pair * 30 + excluded)
        run("macs3", "callpeak", "-t", "data.sam", "-f", "BAMPE", "-n", "pairs", "--keep-dup", "all",
            "-g", "1e6", "-q", ".01", "--outdir", "sam", "--tempdir", ".")
        m = json.loads((work / "sam/pairs_metrics.json").read_text())
        assert m["layout"] == "paired" and m["peaks"]["treatment_fragments"] == 30
        assert (work / "sam/pairs_peaks.narrowPeak").read_text().startswith("a\t100\t300\t")
        run("callpeak", "-t", "data.sam", "-f", "SAM", "-n", "tags", "--keep-dup", "all",
            "--outdir", "sam", "--nomodel", "--extsize", "120")
        assert (work / "sam/tags_peaks.narrowPeak").read_text().startswith("a\t100\t220\t")
        (work / "broken.sam").write_text(header + pair + "truncated\n")
        run("callpeak", "-t", "broken.sam", expect="decoding alignment records")

    write_cgf(work / "reads.cgf")
    write_cgf(work / "paired.cgf", paired=True)
    write_cgf(work / "ctrl.cgf", ("b", "a"), tid=1)
    write_cgf(work / "wrong.cgf", ("a", "c"))
    (work / "broken.cgf").write_bytes((work / "reads.cgf").read_bytes()[:-1])
    (work / "reads.npz").write_bytes(b"PK")
    (work / "bad.tsv").write_text("sample\tchip-seq\tnarrow\ttypo\tr1\t-\n")

    run("bowtie2", "-x", "idx", "-1", "-", "-2", "-", expect="stdin")
    (work / "protect.fq").write_text("@r\nACGT\n+\nIIII\n")
    run("bowtie2", "-x", "idx", "-U", "protect.fq", "-S", "protect.fq", expect="overwrite")
    assert (work / "protect.fq").read_text().startswith("@r")
    run("run", "-U", "one", "-1", "a", "-2", "b", "-x", "idx", expect="either -U")
    run("run", "-1", "one", "-2", "two", "--control-1", "ctrl", "-x", "idx", expect="paired controls")
    run("run", "-x", "idx", "-U", "a", "--min-mapq", "30bad", expect="Invalid value")
    run("batch", "-x", "idx", "--manifest", "bad.tsv", expect="Manifest line 1")
    run("callpeaks", "-t", "reads.cgf", "--mark", "H3K27me3", expect="Unknown argument: --mark")
    (work / "oldmark.tsv").write_text("s\tchip-seq\tH3K27me3\tse\tr1\t-\n")
    run("batch", "-x", "idx", "--manifest", "oldmark.tsv", expect="Manifest line 1")
    run("batch", "-x", "idx", "--manifest", "oldmark.tsv", expect="narrow or broad")
    (work / "ok.tsv").write_text("s\tchip-seq\tbroad\tse\tr1\t-\n")
    run("batch", "-x", "idx", "--manifest", "ok.tsv", "--broad", expect="peak type in the batch manifest")
    run("callpeaks", "-t", "reads.cgf", "-q", "nan", expect="cutoffs")
    run("callpeaks", "-t", "reads.cgf", "--paired", expect="conflicts")
    run("callpeaks", "-t", "reads.cgf", "-U", "a", expect="FASTQ")
    run("align", "-x", "idx", "-U", "a", "--paired", expect="paired FASTQ")
    run("callpeaks", "-t", "reads.cgf", "--calling-contigs", "a", expect="during alignment")
    run("callpeaks", "-t", "reads.cgf", "-c", "paired.cgf", expect="layouts differ")
    run("callpeaks", "-t", "reads.cgf", "-c", "wrong.cgf", expect="reference differs")
    run("callpeaks", "-t", "reads.cgf", "-f", "NPZ", expect="Unsupported format: NPZ")
    run("callpeaks", "-t", "reads.npz", expect="Unsupported input: reads.npz")
    run("spp", "-t", "reads.npz", expect="Unsupported input: reads.npz")
    run("callpeaks", "-t", "broken.cgf", expect="record count")

    run("bowtie2", "-x", "idx", "-U", "one", "-N", "2", expect="-N")
    run("bowtie2", "-x", "idx", "-U", "one", "-L", "100", expect="-L")
    run("bowtie2", "-x", "idx", "-U", "one", "--threads=0", expect="--threads")
    run("bowtie2", "-x", "idx", "-U", "one", "--mp", "2,6", expect="scoring penalties")
    run("bowtie2", "--score-min=L,0,1", expect="--score-min")
    run("align", "-I", "300", "-X", "100", expect="fragment limits")
    run("callpeak", "-t", "reads.cgf", "-g", "bad", expect="--gsize")
    run("callpeak", "-t", "reads.cgf", "-p", ".05", "-q", ".1", expect="mutually exclusive")
    run("macs3", "callpeak", "-t", "reads.cgf", "-f", "BG", expect="Unsupported format")
    run("callpeak", "-t", "reads.cgf", "--keep-dup", "0", expect="--keep-dup")
    run("callpeak", "-t", "paired.cgf", "--shift", "1", expect="--shift")
    run("callpeak", "-t", "reads.cgf", "paired.cgf", expect="layouts differ")
    run("macs3", "callpeak", "--treatment", "reads.cgf", "reads.cgf", "--format", "CGF",
        "--keep-dup", "all", "--gsize=mm", "--outdir", "macs", "--name", "pooled",
        "-p", "1e-3", "--nomodel", "--extsize", "100", "-s", "50", "--min-length", "75",
        "--max-gap", "50", "--slocal", "500", "--llocal", "5000", "--scale-to", "large")
    info = json.loads((work / "macs/pooled_metrics.json").read_text())["peaks"]
    assert info["treatment_fragments"] == 160 and info["effective_genome_size"] == 2652783500
    assert info["minlen_used"] == 75 and info["pvalue"] == .001
    pk = (work / "macs/pooled_peaks.narrowPeak").read_text().split()
    summit = (work / "macs/pooled_summits.bed").read_text().split()
    assert pk[:4] == ["a", "100", "300", "pooled_peak_1"] and int(summit[1]) == 100 + int(pk[9])
    run("callpeak", "-t", "reads.cgf", "-c", "ctrl.cgf", "-g", "2.5e6", "--keep-dup", "2",
        "-q", ".05", "-n", "limit", "--nomodel", "--outdir", "macs")
    info = json.loads((work / "macs/limit_metrics.json").read_text())["peaks"]
    assert info["treatment_fragments"] == info["control_fragments"] == 4
    assert info["effective_genome_size"] == 2500000 and info["qvalue"] == .05
    run("callpeak", "-t", "paired.cgf", "--broad", "--nolambda", "-n", "pe", "-o", "macs")
    info = json.loads((work / "macs/pe_metrics.json").read_text())["peaks"]
    assert info["d_used"] == 50 and info["treatment_fragments"] == 2
    assert info["median_span_bp"] == 50
    assert (work / "macs/pe_peaks.broadPeak").exists()
    write_cgf(work / "empty.cgf", paired=True, copies=0)
    run("callpeaks", "-t", "empty.cgf", "-o", "empty")
    assert "median_span_bp" not in json.loads((work / "empty/metrics.json").read_text())["peaks"]
    for label, flags, expected in (
        ("default", ["--broad"], 50),
        ("native", ["--broad", "--broad-pileup", "native"], 50),
        ("fixed", ["--broad-pileup", "fixed", "--broad"], 2000),
        ("custom", ["--broad", "--extsize", "130", "--broad-pileup", "fixed"], 130),
    ):
        run("callpeaks", "-t", "paired.cgf", *flags, "-o", "paired-" + label)
        info = json.loads((work / ("paired-" + label) / "metrics.json").read_text())["peaks"]
        assert info["d_used"] == expected and info["minlen_used"] == expected
    run("callpeaks", "-t", "paired.cgf", "--broad", "--broad-pileup", "other", expect="native or fixed")
    run("callpeak", "-t", "paired.cgf", "--broad", "--broad-pileup", "fixed", expect="native paired spans")
    run("run", "-xidx", "-1one", "-2two", "--broad", "--shift", "1", expect="--shift")

    def peaks(path):
        return (work / path / "peaks.broadPeak").read_text()

    run("callpeaks", "-t", "reads.cgf", "--extsize", "100",
        "--frip-extsize", "40", "--broad", "-o", "cgf")
    stats = json.loads((work / "cgf" / "metrics.json").read_text())["peaks"]
    assert "median_span_bp" not in stats
    assert stats["d_used"] == 100 and stats["frip"] == 1 and stats["called"] == 1
    assert stats["qvalue"] == .01
    assert stats["overlap_extension_bp"] == 40
    assert peaks("cgf").startswith("a\t100\t300\t")
    run("callpeaks", "-t", "reads.cgf", "-c", "ctrl.cgf", "--extsize", "100", "-o", "ctrl")
    assert not (work / "ctrl/peaks.narrowPeak").read_text()

    (work / "bad.bed").write_text("a\t150\t4294967297\n")
    run("callpeaks", "-t", "reads.cgf", "--mask", "bad.bed", expect="Invalid BED interval")
    (work / "mask.bed.gz").write_bytes(gzip.compress(
        b"#mask\ntrack name=mask\nb\t11\t12\t" + b"n" * 9000 + b"\na\t150\t151"))
    run("callpeaks", "-t", "reads.cgf", "--broad", "--extsize", "100",
        "--mask", "mask.bed.gz", "-o", "masked")
    assert not peaks("masked") and (work / "masked/masked_peaks.broadPeak").read_text() == peaks("cgf")
    run("callpeaks", "-t", "reads.cgf", "--broad", "--extsize", "100", "-o", "masked")
    assert peaks("masked") == peaks("cgf") and not (work / "masked/masked_peaks.broadPeak").read_text()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="nvichip-cli-") as folder:
        check(Path(sys.argv[1]).resolve(), Path(folder))
    print("[PASS] CLI validation, CGF, control remapping and masking")
