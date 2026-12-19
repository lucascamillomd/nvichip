"""Self-contained regression checks for the command line and fragment readers."""

import gzip
import json
from pathlib import Path
import random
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
    run("run", "-xidx", "-Uone,two", "-Uthree", "--emit-cgf", "./one", expect="overwrite an input FASTQ")
    for mate in ("ctrl1", "ctrl2"):
        run("run", "-xidx", "-1a", "-2b", "--control-1", "ctrl1", "--control-2", "ctrl2",
            "--control-1", "ctrl3", "--control-2", "ctrl4", "-S", mate, expect="overwrite an input FASTQ")
    run("run", "-xidx", "-Uone", "-Sout", "--emit-cgf", "./out", expect="different output paths")
    # Check the actual redirected files before opening the index or truncating any output.
    redirected = work / "redirected.fq"
    redirected.write_text("@r\nACGT\n+\nIIII\n")
    with redirected.open("rb") as source, redirected.open("ab") as target:
        for opts, streams in [
            (["-U-", "-S", redirected], {"stdin": source}),
            (["-U", redirected, "-S-"], {"stdout": target}),
            (["-Uone", "-S-", "--emit-cgf", redirected], {"stdout": target}),
        ]:
            proc = subprocess.run([binary, "run", "-xidx", *opts], cwd=work, **streams,
                                  stderr=subprocess.PIPE, text=True)
            assert proc.returncode == 1 and "overwrite" in proc.stderr, proc.stderr
    assert redirected.read_text() == "@r\nACGT\n+\nIIII\n"
    # Creating the output directory would turn this into an alias of the input.
    (work / "metrics.json").hardlink_to(redirected)
    run("run", "-xidx", "-U", redirected, "-o", "new/..", expect="overwrite an input FASTQ")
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
    header = "sample_id\tassay\tpeaks\tlayout\tr1\tr2\n"
    (work / "id.tsv").write_text(header + "sample_id\tchip-seq\tnarrow\tse\tsample_id/metrics.json\t-\n")
    run("batch", "-xidx", "--manifest", "id.tsv", expect="overwrite an input FASTQ")
    for sample in ("..", "../other", "/other"):
        (work / "id.tsv").write_text(f"{sample}\tchip-seq\tnarrow\tse\treads.fq\t-\n")
        run("batch", "-xidx", "--manifest", "id.tsv", expect="sample ID")
    (work / "id.tsv").write_text("../other\tchip-seq\tnarrow\tse\tout/metrics.json\t-\t-\t-\tout\n")
    run("batch", "-xidx", "--manifest", "id.tsv", expect="overwrite an input FASTQ")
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
    run("run", "-xidx", "-1a", "-2b", "--trim", "--assay", "mint-chip", expect="--trim-front2")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-adapter2", "ACTG", expect="paired reads")
    run("run", "-xidx", "-Uone", "--trim", "--trim-adapter2", "ACTG", expect="--trim-adapter2 requires paired reads")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-adapter", "AGATN", expect="Invalid adapter")
    run("run", "-xidx", "-Uone", "--trim", "--trim-adapter", "AGATN", expect="Invalid adapter")
    run("run", "-xidx", "-Uone", "--fastp", "fastp", "--fastp-length", "0", expect="Invalid --fastp-length")
    run("run", "-xidx", "-Uone", "--trim", "--trim-length", "0", expect="Invalid --trim-length")
    for extra in (["-u2"], ["-s2"], ["--phred64"], ["-51"], ["--peaks-only"]):
        run("run", "-xidx", "-Uone", "--fastp", "fastp", *extra, expect="full Phred+33")
        run("run", "-xidx", "-Uone", "--trim", *extra, expect="--trim requires full Phred+33")
    for path in ("-", "a,b"):
        run("run", "-xidx", "-U", path, "--fastp", "fastp", expect="one regular FASTQ")
    run("run", "-xidx", "-U", "-", "--trim", expect="regular FASTQ")
    (work / "fq_a.fq").write_text("@r1\nACGT\n+\nIIII\n")
    (work / "fq_b.fq").write_text("@r2\nACGT\n+\nIIII\n")
    (work / "fq_c.fq").write_text("@r3\nACGT\n+\nIIII\n")
    run("run", "-xidx", "-U", "fq_a.fq,fq_b.fq", "--trim", "--trim-poly-g", "on,off,on",
        expect="expects 1 value or 2 values")
    run("run", "-xidx", "-U", "fq_a.fq,fq_b.fq", "--trim", "--trim-poly-g", "on,",
        expect="Empty entry")
    run("run", "-xidx", "-U", "fq_a.fq,fq_b.fq", "--trim", "--trim-poly-g", "on,bad",
        expect="auto, on or off")
    run("run", "-xidx", "-U", "fq_a.fq", "--trim", "--control-trim-poly-g", "on",
        expect="requires control FASTQ")
    run("run", "-xidx", "-U", "fq_a.fq,fq_b.fq", "--control-u", "fq_c.fq", "--trim",
        "--trim-poly-g", "on,off", expect="requires --control-trim-poly-g")
    run("run", "-xidx", "-U", "fq_a.fq,fq_b.fq", "--control-u", "fq_c.fq", "--trim",
        "--trim-poly-g", "on,off", "--control-trim-poly-g", "off,on",
        expect="expects 1 value for control, got 2")
    run("run", "-xidx", "-U", "fq_a.fq", "--fastp", "fastp", "--fastp-poly-g", "on,off",
        expect="single poly-G mode")
    run("run", "-xidx", "-1", "fq_a.fq,fq_b.fq", "-2", "fq_c.fq,fq_b.fq", "--trim",
        expect="distinct R1 and R2")
    run("run", "-xidx", "-U", "fq_a.fq", "--trim-prefix", "ACGT", expect="require --fastp")
    run("run", "-xidx", "-U", "fq_a.fq", "--fastp", "fastp", "--trim-prefix", "ACGT",
        expect="--trim-prefix requires --trim")
    run("run", "-xidx", "-1", "fq_a.fq", "-2", "fq_b.fq", "--trim", "--trim-prefix", "ACGT",
        expect="--trim-prefix requires single-end")
    run("run", "-xidx", "-U", "fq_a.fq", "--trim", "--trim-prefix", "ACGN",
        expect="Invalid sequence for --trim-prefix")
    run("run", "-xidx", "-U", "fq_a.fq", "--trim", "--trim-prefix", "",
        expect="Invalid sequence for --trim-prefix")
    run("align", "-xidx", "-U", "fq_a.fq", "--trim-prefix", "ACGT", expect="requires run or batch")
    (work / "pe_pref.tsv").write_text("s\tchip-seq\tnarrow\tpe\tfq_a.fq\tfq_b.fq\n")
    run("batch", "-xidx", "--manifest", "pe_pref.tsv", "--shift", "-3", expect="--shift")
    run("batch", "-xidx", "--manifest", "pe_pref.tsv", "--trim", "--trim-prefix", "ACGT",
        expect="--trim-prefix requires single-end")
    (work / "noctrl.tsv").write_text("s\tchip-seq\tnarrow\tse\tfq_a.fq\t-\n")
    run("batch", "-xidx", "--manifest", "noctrl.tsv", "--ratio", "2", expect="requires a control")
    run("batch", "-xidx", "--manifest", "noctrl.tsv", "--trim", "--control-trim-poly-g", "off",
        expect="requires control FASTQ")
    (work / "fastp.json").write_text("protected")
    run("run", "-xidx", "-1fastp.json", "-2fastp.json", "--fastp", "fastp", expect="distinct R1 and R2")
    run("run", "-xidx", "-1fastp.json", "-2fastp.json", "--trim", expect="--trim requires distinct R1 and R2")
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
    # Keep the first two tags per strand and 5' position. The last member
    # of each group is longer, so the mean also checks which rows survived.
    plus = [f"chr1\t100\t{end}\tr\t0\t+\n" for end in (130, 150, 190)]
    minus = [f"chr1\t{start}\t100\tr\t0\t-\n" for start in (60, 40, 10)]
    for label, tags in (("sorted", plus + minus), ("mixed", [t for pair in zip(plus, minus) for t in pair])):
        (work / "strands.bed").write_text("".join(tags))
        run("callpeak", "-tstrands.bed", "--keep-dup", "2", "--nomodel", "-o", label)
        info = json.loads((work / label / "NA_metrics.json").read_text())["peaks"]
        assert info["treatment_fragments"] == 4 and info["tsize_used"] == 45, info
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
    run("run", "-xidx", "-1one", "-2two", "--shift", "1", expect="--shift")
    run("run", "-xidx", "-1one", "-2two", "--broad", "--broad-pileup", "fixed", "--shift", "1",
        "-Sone", expect="overwrite an input FASTQ")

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

    check_trim_gpu_end_to_end(binary, work)


def build_tiny_bt2_index(work, prefix, sequence):
    """Build a valid 32-bit Bowtie2 index (.1.bt2, .2.bt2, .4.bt2) for a small ACGT contig."""
    n = len(sequence)
    code = {"A": 0, "C": 1, "G": 2, "T": 3}
    vals = [code[c] for c in sequence]
    # Suffix array with Bowtie2 sentinel '$' sorting after 'T' (encoded as '~' > 'T').
    s_str = sequence + "~"
    sa = sorted(range(n + 1), key=lambda i: s_str[i:i + 48])
    bwt_len = n + 1
    z_off = sa.index(0)
    bwt = [0 if pos == 0 else vals[pos - 1] for pos in sa]
    fchr = [0, 0, 0, 0, 0]
    counts = [vals.count(c) for c in range(4)]
    for c in range(4):
        fchr[c + 1] = fchr[c] + counts[c]

    # Pack 64-byte sides (192 bases = 48 bytes + 4 uint32 occurrence checkpoints)
    num_sides = (bwt_len + 191) // 192
    ebwt = bytearray(num_sides * 64)
    occ = [0, 0, 0, 0]
    for s in range(num_sides):
        base_off = s * 64
        struct.pack_into("<4I", ebwt, base_off + 48, *occ)
        for j in range(192):
            row = s * 192 + j
            if row >= bwt_len:
                break
            sym = bwt[row]
            ebwt[base_off + (j >> 2)] |= (sym << ((j & 3) * 2))
            if row != z_off:
                occ[sym] += 1

    # 6-mer ftab (ftab_chars = 6 -> 4097 entries, no eftab redirects needed when last 6 bases don't match)
    ftab_chars = 6
    n_k = 1 << (2 * ftab_chars)
    ftab = [0] * (n_k + 1)
    # Count exact 6-mer occurrences across positions 0..n-6; pad suffixes in n-5..n-1 using sentinel
    # Actually scan SA directly to find exact lexicographic lower bounds.
    kmer_vals = []
    for row in range(n):
        pos = sa[row]
        kv = 0
        for d in range(ftab_chars):
            c = vals[pos + d] if pos + d < n else 3
            kv = (kv << 2) | c
        kmer_vals.append(kv)
    # Note: suffixes starting at pos > n - ftab_chars sort after any complete 6-mer with same prefix
    # because sentinel (4) > T (3). Keep the last ftab_chars bases unique ('T'*6) so no suffix has '$'<prefix issue.
    cur = 0
    for k in range(n_k):
        while cur < n and kmer_vals[cur] < k:
            cur += 1
        ftab[k] = cur
    ftab[n_k] = n
    eftab = [0] * (ftab_chars * 2)

    with (work / f"{prefix}.1.bt2").open("wb") as f1:
        # one, len, lineRate=6, linesPerSide=1, offRate=0, ftabChars=6, flags=0, nPat=1
        f1.write(struct.pack("<IIiiiiiI", 1, n, 6, 1, 0, ftab_chars, 0, 1))
        f1.write(struct.pack("<I", n))             # contig_lengths
        f1.write(struct.pack("<I", 1))             # n_frag
        f1.write(struct.pack("<3I", 0, 0, 0))      # rstarts: j_off=0, tid=0, c_off=0
        f1.write(ebwt)
        f1.write(struct.pack("<I", z_off))
        f1.write(struct.pack("<5I", *fchr))
        f1.write(struct.pack(f"<{len(ftab)}I", *ftab))
        f1.write(struct.pack(f"<{len(eftab)}I", *eftab))
        f1.write(b"chr1\n")

    with (work / f"{prefix}.2.bt2").open("wb") as f2:
        f2.write(struct.pack("<I", 1))
        f2.write(struct.pack(f"<{len(sa)}I", *sa))

    ref4 = bytearray((n + 3) // 4)
    for i, v in enumerate(vals):
        ref4[i >> 2] |= (v << ((i & 3) * 2))
    (work / f"{prefix}.4.bt2").write_bytes(ref4)


def check_trim_gpu_end_to_end(binary, work):
    """End-to-end GPU verification: multi-file --trim, per-file poly-G (treat/ctrl), and --trim-prefix."""
    rng = random.Random(17)
    ref = "".join(rng.choices("ACGT", k=24000)) + "T" * 16
    build_tiny_bt2_index(work, "tiny", ref)

    def rc(s):
        return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

    def scientific(path):
        data = json.loads(path.read_bytes())
        data.pop("timing")
        for sec in ("alignment", "filter", "spp", "peaks"):
            data[sec].pop("elapsed_s")
        data["alignment"].pop("io_time_s")
        return data

    def run(*args, expect=None):
        proc = subprocess.run([binary, *args], cwd=work, capture_output=True, text=True, timeout=60)
        if expect:
            assert proc.returncode == 1 and expect in proc.stderr, (args, proc.returncode, proc.stderr)
        else:
            assert proc.returncode == 0, (args, proc.returncode, proc.stderr)

    ad1 = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCA"
    ad2 = "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT"

    # Build 3 SE treatment files + 2 SE control files forming a clear enriched peak around 5000..5300.
    # Poly-G is forced against each header's default. Files this small cannot auto-detect an
    # adapter, so the run names one.
    t_raw, t_trimmed = [], []
    for k, (hdr, pg_on) in enumerate([("SRR1", True), ("NS1", False), ("SRR2", True)]):
        raw_path = work / f"se_t{k}.fq.gz"
        trim_path = work / f"se_t{k}_pre.fq.gz"
        with gzip.open(raw_path, "wt") as rf, gzip.open(trim_path, "wt") as tf:
            for i in range(60):
                pos = 5000 + (k * 60 + i) % 140
                frag = ref[pos:pos + 40] if i % 2 == 0 else rc(ref[pos + 120:pos + 160])
                if i == 0:
                    # Poly-G tail: trimmed only when pg_on is True
                    raw_seq = frag[:36] + "AC" + "G" * 22
                    trimmed_seq = frag[:36] + "AC" if pg_on else raw_seq
                elif i % 3 == 0:
                    raw_seq = frag + ad1[:20]
                    trimmed_seq = frag
                else:
                    raw_seq = ref[pos:pos + 60] if i % 2 == 0 else rc(ref[pos + 100:pos + 160])
                    trimmed_seq = raw_seq
                rf.write(f"@{hdr}:t{k}_{i}\n{raw_seq}\n+\n{'I' * len(raw_seq)}\n")
                tf.write(f"@{hdr}:t{k}_{i}\n{trimmed_seq}\n+\n{'I' * len(trimmed_seq)}\n")
        t_raw.append(str(raw_path))
        t_trimmed.append(str(trim_path))

    c_raw, c_trimmed = [], []
    for k, (hdr, pg_on) in enumerate([("NS9", False), ("SRR9", True)]):
        raw_path = work / f"se_c{k}.fq.gz"
        trim_path = work / f"se_c{k}_pre.fq.gz"
        with gzip.open(raw_path, "wt") as rf, gzip.open(trim_path, "wt") as tf:
            for i in range(30):
                pos = 1000 + (k * 30 + i) * 300
                frag = ref[pos:pos + 38]
                if i == 0:
                    raw_seq = frag[:36] + "AC" + "G" * 22
                    trimmed_seq = frag[:36] + "AC" if pg_on else raw_seq
                else:
                    raw_seq = ref[pos:pos + 60]
                    trimmed_seq = raw_seq
                rf.write(f"@{hdr}:c{k}_{i}\n{raw_seq}\n+\n{'I' * len(raw_seq)}\n")
                tf.write(f"@{hdr}:c{k}_{i}\n{trimmed_seq}\n+\n{'I' * len(trimmed_seq)}\n")
        c_raw.append(str(raw_path))
        c_trimmed.append(str(trim_path))

    # Repeated FASTQ options append lanes in the same order as a single comma-separated list.
    run("run", "-x", "tiny", "-U", ",".join(t_trimmed), "--control-u", ",".join(c_trimmed),
        "--no-spp", "--extsize", "160", "-g", "24000", "--nolambda",
        "-o", "se_pre", "-S", "se_pre/out.sam", "--emit-cgf", "se_pre/out.cgf")
    run("run", "-x", "tiny", "-U", ",".join(t_raw[:2]), "-U", t_raw[2],
        "--control-u", c_raw[0], "--control-u", c_raw[1],
        "--trim", "--trim-adapter", ad1, "--trim-poly-g", "on,off,on", "--control-trim-poly-g", "off,on",
        "--no-spp", "--extsize", "160", "-g", "24000", "--nolambda",
        "-o", "se_trim", "-S", "se_trim/out.sam", "--emit-cgf", "se_trim/out.cgf")

    assert scientific(work / "se_pre/metrics.json") == scientific(work / "se_trim/metrics.json")
    for fname in ("peaks.narrowPeak", "per_peak_counts.tsv", "out.sam", "out.cgf"):
        assert (work / "se_pre" / fname).read_bytes() == (work / "se_trim" / fname).read_bytes(), fname
    assert (work / "se_trim/peaks.narrowPeak").read_text().strip() != ""
    frep = json.loads((work / "se_trim/fastp.json").read_bytes())
    crep = json.loads((work / "se_trim/control.fastp.json").read_bytes())
    assert len(frep["files"]) == 3 and [f["poly_g_enabled"] for f in frep["files"]] == [True, False, True]
    assert [f["summary"]["before_filtering"]["total_reads"] for f in frep["files"]] == [60, 60, 60]
    assert frep["summary"]["before_filtering"]["total_reads"] == 180
    assert len(crep["files"]) == 2 and [f["poly_g_enabled"] for f in crep["files"]] == [False, True]
    assert crep["summary"]["before_filtering"]["total_reads"] == 60

    # Multi-file PE: 2 treatment pairs (different insert peaks 80 vs 86) + 2 control pairs
    pe_t1, pe_t2, pe_p1, pe_p2 = [], [], [], []
    for k, (hdr, isize) in enumerate([("NS1", 80), ("SRR1", 86)]):
        r1p, r2p = work / f"pe_t{k}_1.fq.gz", work / f"pe_t{k}_2.fq.gz"
        p1p, p2p = work / f"pe_t{k}_pre1.fq.gz", work / f"pe_t{k}_pre2.fq.gz"
        with gzip.open(r1p, "wt") as f1, gzip.open(r2p, "wt") as f2, \
             gzip.open(p1p, "wt") as g1, gzip.open(p2p, "wt") as g2:
            for i in range(60):
                pos = 8000 + (k * 60 + i) % 100
                frag = ref[pos:pos + isize]
                s1, s2 = frag[:60], rc(frag[isize - 60:isize])
                if i == 0:
                    # 45 bp read-through pair -> overlap trims both mates to 45 bp
                    sh = ref[pos:pos + 45]
                    f1.write(f"@{hdr}:p{k}_{i}/1\n{sh + ad1[:15]}\n+\n{'I' * 60}\n")
                    f2.write(f"@{hdr}:p{k}_{i}/2\n{rc(sh) + ad2[:15]}\n+\n{'I' * 60}\n")
                    g1.write(f"@{hdr}:p{k}_{i}/1\n{sh}\n+\n{'I' * 45}\n")
                    g2.write(f"@{hdr}:p{k}_{i}/2\n{rc(sh)}\n+\n{'I' * 45}\n")
                else:
                    f1.write(f"@{hdr}:p{k}_{i}/1\n{s1}\n+\n{'I' * 60}\n")
                    f2.write(f"@{hdr}:p{k}_{i}/2\n{s2}\n+\n{'I' * 60}\n")
                    g1.write(f"@{hdr}:p{k}_{i}/1\n{s1}\n+\n{'I' * 60}\n")
                    g2.write(f"@{hdr}:p{k}_{i}/2\n{s2}\n+\n{'I' * 60}\n")
        pe_t1.append(str(r1p)); pe_t2.append(str(r2p))
        pe_p1.append(str(p1p)); pe_p2.append(str(p2p))

    run("run", "-x", "tiny", "-1", ",".join(pe_p1), "-2", ",".join(pe_p2),
        "-g", "24000", "--nolambda", "-o", "pe_pre", "-S", "pe_pre/out.sam", "--emit-cgf", "pe_pre/out.cgf")
    run("run", "-x", "tiny", "-1", pe_t1[0], "-2", pe_t2[0], "-1", pe_t1[1], "-2", pe_t2[1],
        "--trim", "--trim-adapter", ad1, "--trim-adapter2", ad2, "--trim-poly-g", "auto",
        "-g", "24000", "--nolambda", "-o", "pe_trim", "-S", "pe_trim/out.sam", "--emit-cgf", "pe_trim/out.cgf")
    assert scientific(work / "pe_pre/metrics.json") == scientific(work / "pe_trim/metrics.json")
    for fname in ("peaks.narrowPeak", "per_peak_counts.tsv", "out.sam", "out.cgf"):
        assert (work / "pe_pre" / fname).read_bytes() == (work / "pe_trim" / fname).read_bytes(), fname
    prep = json.loads((work / "pe_trim/fastp.json").read_bytes())
    assert [f["insert_size"]["peak"] for f in prep["files"]] == [80, 86]
    assert [f["poly_g_enabled"] for f in prep["files"]] == [True, False]

    # --trim-prefix GATC (SE treatment only; control reads start with TTTT, not GATC!)
    pfx_raw, pfx_pre = [], []
    for k in range(2):
        rp, tp = work / f"pfx_{k}.fq.gz", work / f"pfx_{k}_pre.fq.gz"
        with gzip.open(rp, "wt") as rf, gzip.open(tp, "wt") as tf:
            for i in range(60):
                pos = 12000 + (k * 60 + i) % 120
                frag = ref[pos:pos + 42] if i % 2 == 0 else rc(ref[pos + 110:pos + 152])
                raw_seq = "GATC" + frag + ad1[:14]
                rf.write(f"@NS1:b{k}_{i}\n{raw_seq}\n+\n{'I' * len(raw_seq)}\n")
                tf.write(f"@NS1:b{k}_{i}\n{frag}\n+\n{'I' * len(frag)}\n")
        pfx_raw.append(str(rp))
        pfx_pre.append(str(tp))
    ctrl_nopfx = work / "ctrl_nopfx.fq.gz"
    with gzip.open(ctrl_nopfx, "wt") as cf:
        for i in range(30):
            pos = 1500 + i * 350
            seq = "TTTT" + ref[pos:pos + 56]
            cf.write(f"@SRR1:cn{i}\n{seq}\n+\n{'I' * len(seq)}\n")

    run("run", "-x", "tiny", "-U", ",".join(pfx_pre), "--control-u", str(ctrl_nopfx),
        "--no-spp", "--extsize", "150", "-g", "24000", "--nolambda",
        "-o", "pfx_pre", "-S", "pfx_pre/out.sam", "--emit-cgf", "pfx_pre/out.cgf")
    run("run", "-x", "tiny", "-U", ",".join(pfx_raw), "--control-u", str(ctrl_nopfx),
        "--trim", "--trim-prefix", "GATC", "--trim-adapter", ad1, "--trim-poly-g", "off",
        "--no-spp", "--extsize", "150", "-g", "24000", "--nolambda",
        "-o", "pfx_trim", "-S", "pfx_trim/out.sam", "--emit-cgf", "pfx_trim/out.cgf")
    assert scientific(work / "pfx_pre/metrics.json") == scientific(work / "pfx_trim/metrics.json")
    for fname in ("peaks.narrowPeak", "per_peak_counts.tsv", "out.sam", "out.cgf"):
        assert (work / "pfx_pre" / fname).read_bytes() == (work / "pfx_trim" / fname).read_bytes(), fname
    t_json = json.loads((work / "pfx_trim/fastp.json").read_bytes())
    c_json = json.loads((work / "pfx_trim/control.fastp.json").read_bytes())
    assert t_json["trim_prefix"] == "GATC" and "trim_prefix" not in c_json

    # Non-matching read in treatment file 2 must fail with exact record number and leave no outputs
    bad_pfx = work / "bad_pfx.fq"
    bad_pfx.write_text(
        "@r1\nGATC" + ref[100:150] + "\n+\n" + "I" * 54 + "\n"
        "@r2\nGATC" + ref[150:200] + "\n+\n" + "I" * 54 + "\n"
        "@r3\nGATT" + ref[200:250] + "\n+\n" + "I" * 54 + "\n"
    )
    run("run", "-x", "tiny", "-U", f"{pfx_raw[0]},{bad_pfx}", "--trim", "--trim-prefix", "GATC",
        "-o", "pfx_fail", expect="FASTQ record 3")
    assert not (work / "pfx_fail/metrics.json").exists() and not (work / "pfx_fail/fastp.json").exists()

    # Batch mode with multi-file SE and PE rows under --trim
    (work / "mf_batch.tsv").write_text(
        f"se_lib\tchip-seq\tnarrow\tse\t{','.join(t_raw)}\t-\t{','.join(c_raw)}\t-\n"
        f"pe_lib\tchip-seq\tnarrow\tpe\t{','.join(pe_t1)}\t{','.join(pe_t2)}\t-\t-\n"
    )
    run("batch", "-x", "tiny", "--manifest", "mf_batch.tsv", "--trim",
        "--trim-adapter", ad1, "--no-spp", "--extsize", "160", "-g", "24000", "--nolambda", "-o", "mf_batch")
    b_se = json.loads((work / "mf_batch/se_lib/fastp.json").read_bytes())
    b_ctrl = json.loads((work / "mf_batch/se_lib/control.fastp.json").read_bytes())
    b_pe = json.loads((work / "mf_batch/pe_lib/fastp.json").read_bytes())
    assert len(b_se["files"]) == 3 and len(b_ctrl["files"]) == 2 and len(b_pe["files"]) == 2
    assert [f["insert_size"]["peak"] for f in b_pe["files"]] == [80, 86]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="nvichip-cli-") as folder:
        check(Path(sys.argv[1]).resolve(), Path(folder))
    print("[PASS] CLI validation, CGF, control remapping and masking")
