"""Draw docs/workflow.svg, the README schematic of `nvichip run`.

The SVG needs only the Python standard library. PDF and PNG proofs go to
build/workflow/ when PyMuPDF and resvg_py are installed. Units are millimetres.
The locus drawn is an illustrative example, not data. Its pileup, peak and
summit are computed from the fragments drawn as kept.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SVG = ROOT / "docs" / "workflow.svg"
PROOFS = ROOT / "build" / "workflow"

WIDTH, HEIGHT = 183, 67
DPI = 300
BLUE, GREY, INK, ACCENT = "#006BA5", "#A7ADB2", "#222222", "#5C6470"
FRAME, PILE, PAGE = "#E6E9ED", "#BCCFDF", "#FFFFFF"
MID, CALLED, SHEET, FLAP = "#819DB2", "#5F8DB4", "#FBFCFD", "#DADFE6"
FONT = "Arial, 'Liberation Sans', Helvetica, sans-serif"
PT = 25.4 / 72

# One illustrative stretch of genome in window units 0..1, as (start, end, row).
KEPT = [(0.02, 0.22, 0), (0.29, 0.52, 1), (0.33, 0.57, 2), (0.37, 0.61, 3),
        (0.42, 0.66, 5), (0.46, 0.70, 6), (0.52, 0.75, 0), (0.80, 0.98, 2)]
DUPLICATE = (0.37, 0.61, 4)  # same ends as the kept fragment above it
LOW_MAPQ = (0.71, 0.93, 5)
READ = 0.075  # read length in window units
PEAK_DEPTH = 3  # drawn peak: pileup at least this deep
BACKGROUND = 2.4  # drawn expected background, in fragments

ROW_TOP, ROW_STEP, BAR = 14.9, 2.75, 1.3
AXIS, DEPTH = 34.6, 3.1  # genome baseline, mm per overlapping fragment


class Canvas:
    def __init__(self):
        self.parts, self.texts, self.objects = [], [], []

    def add(self, markup):
        self.parts.append(markup)

    def rect(self, x, y, w, h, fill="none", stroke="none", width=0.25, radius=0):
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{radius}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def path(self, d, fill="none", stroke="none", width=0.25, cap="butt"):
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
                 f'stroke-linejoin="round" stroke-linecap="{cap}"/>')

    def line(self, points, stroke=INK, width=0.25, dash=None, cap="butt"):
        """A polyline. `dash` is (on, off); segments are drawn one by one for PDF conversion."""
        if dash is None:
            d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in points)
            self.path(d, "none", stroke, width, cap)
            return
        on, off = dash
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            ux, uy, start = (x1 - x0) / length, (y1 - y0) / length, 0.0
            while start < length:
                end = min(start + on, length)
                self.line([(x0 + ux * start, y0 + uy * start), (x0 + ux * end, y0 + uy * end)], stroke, width)
                start += on + off

    def arrow(self, points, stroke=INK, width=0.3, dash=None):
        (x0, y0), (x1, y1) = points[-2], points[-1]
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        bx, by = x1 - 1.5 * ux, y1 - 1.5 * uy
        self.line([*points[:-1], (bx, by)], stroke, width, dash)
        self.path(f"M{x1:.2f},{y1:.2f} L{bx - 0.6 * uy:.2f},{by + 0.6 * ux:.2f} "
                  f"L{bx + 0.6 * uy:.2f},{by - 0.6 * ux:.2f} Z", stroke)

    def text(self, x, y, string, pt=7, weight="normal", anchor="start", fill=INK):
        self.texts.append([string, pt])
        escaped = string.replace("&", "&amp;").replace("<", "&lt;")
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT}" font-size="{pt * PT:.3f}" '
                 f'font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escaped}</text>')

    def size(self, name, w, h):
        self.objects.append([name, round(w, 1), round(h, 1)])

    def group(self, name):
        self.add(f'<g id="{name}">')

    def end(self):
        self.add("</g>")

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}mm" height="{HEIGHT}mm" '
                f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img">\n'
                "<title>nvichip workflow</title>\n"
                "<desc>nvichip uses a Bowtie2 index to align trimmed ChIP-seq reads on an NVIDIA GPU. "
                "The example follows paired reads through filtering, fragment pileup and narrow peak "
                "calling. The default outputs are peaks and QC. The dashed arrow shows optional "
                "SAM or BAM export.</desc>\n"
                f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{PAGE}"/>\n'
                + "\n".join(self.parts) + "\n</svg>\n")


def read(c, x, y, w, forward, colour=BLUE):
    """A sequencing read; the pointed end gives its strand."""
    head, h = min(0.85, w * 0.45), BAR
    tail = x if forward else x + w
    tip = x + w if forward else x
    neck = tip - head if forward else tip + head
    c.path(f"M{tail:.2f},{y:.2f} L{neck:.2f},{y:.2f} L{tip:.2f},{y + h / 2:.2f} "
           f"L{neck:.2f},{y + h:.2f} L{tail:.2f},{y + h:.2f} Z", colour)


def genome(c, x, w, y=AXIS):
    c.line([(x, y), (x + w, y)], INK, 0.3)
    for i in range(1, 10):
        c.line([(x + w * i / 10, y), (x + w * i / 10, y + 0.7)], INK, 0.2)


def read_pairs(c, x, w):
    """Every aligned pair, mates pointing inwards, before filtering."""
    for start, end, row in [*KEPT, DUPLICATE, LOW_MAPQ]:
        y = ROW_TOP + row * ROW_STEP
        c.line([(x + (start + READ) * w, y + BAR / 2), (x + (end - READ) * w, y + BAR / 2)], BLUE, 0.25)
        read(c, x + start * w, y, READ * w, True)
        read(c, x + (end - READ) * w, y, READ * w, False)


def cross(c, x, y, r=0.52):
    c.line([(x - r, y - r), (x + r, y + r)], INK, 0.25, cap="round")
    c.line([(x - r, y + r), (x + r, y - r)], INK, 0.25, cap="round")


def fragments(c, x, w):
    """Kept fragments, with the two excluded ones crossed out."""
    for start, end, row in KEPT:
        c.rect(x + start * w, ROW_TOP + row * ROW_STEP, (end - start) * w, BAR, BLUE, radius=0.35)
    for start, end, row in (DUPLICATE, LOW_MAPQ):
        y = ROW_TOP + row * ROW_STEP
        c.rect(x + start * w, y, (end - start) * w, BAR, GREY, radius=0.35)
        cross(c, x + (start + end) / 2 * w, y + BAR / 2)


def coverage():
    """Steps (start, end, depth) of the kept fragments."""
    edges = sorted({0.0, 1.0, *(value for start, end, _ in KEPT for value in (start, end))})
    return [(a, b, sum(s <= (a + b) / 2 < e for s, e, _ in KEPT)) for a, b in zip(edges, edges[1:])]


def step_area(x, w, steps):
    d = f"M{x + steps[0][0] * w:.2f},{AXIS:.2f}"
    for a, b, depth in steps:
        y = AXIS - depth * DEPTH
        d += f" L{x + a * w:.2f},{y:.2f} L{x + b * w:.2f},{y:.2f}"
    return d + f" L{x + steps[-1][1] * w:.2f},{AXIS:.2f} Z"


def called_peak():
    steps = coverage()
    inside = [i for i, step in enumerate(steps) if step[2] >= PEAK_DEPTH]
    assert inside == list(range(inside[0], inside[-1] + 1)), "example must hold one peak"
    top = max(step[2] for step in steps)
    tops = [step for step in steps if step[2] == top]
    assert all(left[1] == right[0] for left, right in zip(tops, tops[1:])), "one summit plateau"
    return steps[inside[0]:inside[-1] + 1], (tops[0][0] + tops[-1][1]) / 2, top


def pileup(c, x, w):
    c.path(step_area(x, w, coverage()), PILE, BLUE, 0.3)


def dot(c, x, y, fill=ACCENT):
    c.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="0.23" fill="{fill}"/>')


def peak_call(c, x, w):
    """The same pileup, tested against background: peak interval and summit."""
    pileup(c, x, w)
    steps, summit, top = called_peak()
    c.path(step_area(x, w, steps), CALLED, BLUE, 0.3)
    level = AXIS - BACKGROUND * DEPTH
    for i in range(int(w) + 1):  # dots turn white over the called region so they stay visible
        inside = steps[0][0] * w < i < steps[-1][1] * w
        dot(c, x + i, level, PAGE if inside else ACCENT)
    sx, tip = x + summit * w, AXIS - top * DEPTH - 0.5
    c.path(f"M{sx:.2f},{tip:.2f} L{sx - 1:.2f},{tip - 1.8:.2f} L{sx + 1:.2f},{tip - 1.8:.2f} Z", INK)
    c.text(sx + 1.5, tip - 0.4, "summit", 6)
    c.rect(x + steps[0][0] * w, 36.3, (steps[-1][1] - steps[0][0]) * w, 2.0, ACCENT, radius=0.5)
    c.text(x + steps[0][0] * w - 1.0, 38.2, "peak", anchor="end")
    return x + steps[-1][1] * w


def document(c, x, y, w, h, tag=""):
    fold = 2.4
    c.path(f"M{x},{y} L{x + w - fold},{y} L{x + w},{y + fold} L{x + w},{y + h} L{x},{y + h} Z",
           SHEET, MID, 0.25)
    c.path(f"M{x + w - fold},{y} L{x + w - fold},{y + fold} L{x + w},{y + fold} Z", FLAP, MID, 0.25)
    if tag:
        c.text(x + w / 2, y + h - 1.3, tag, 6, anchor="middle")
    c.size(f"document {tag}", w, h)


def fastq_file(c, x, y):
    c.group("fastq")
    document(c, x, y, 13, 14, "FASTQ")
    for dx, dy, forward in [(1.4, 2.0, True), (5.6, 4.0, False), (2.4, 6.0, True), (6.4, 8.0, True)]:
        read(c, x + dx, y + dy, 4.6, forward)
    c.end()


def index_file(c, x, y):
    """A generic index file: genome positions looked up from a table."""
    c.group("bowtie2-index")
    document(c, x, y, 13, 14, ".bt2")
    genome(c, x + 2, 9, y + 4.4)
    for row, width in enumerate((9, 9, 9)):
        c.rect(x + 2, y + 6.0 + row * 1.7, width, 1.1, MID if row == 1 else "#9FB3C0")
    c.end()


def peaks_file(c, x, y):
    c.group("peak-file")
    document(c, x, y, 15, 11.5, ".narrowPeak")
    genome(c, x + 1.8, 11.4, y + 6.4)
    c.rect(x + 4.6, y + 3.8, 5.4, 1.6, ACCENT, radius=0.4)
    c.end()


def qc_file(c, x, y):
    """Two files, one behind the other; the front one holds a table."""
    c.group("qc-files")
    document(c, x + 1.6, y - 1.4, 13.4, 12)
    document(c, x, y, 13.4, 12)
    left, top, right, bottom = x + 1.5, y + 3.4, x + 11.9, y + 10.4
    c.rect(left, top, right - left, 1.75, "#9FB3C0")
    for row in range(5):
        level = top + row * 1.75
        c.line([(left, level), (right, level)], MID, 0.2)
    for column in (left, left + 4.2, right):
        c.line([(column, top), (column, bottom)], MID, 0.2)
    c.end()


def draw():
    c = Canvas()
    stage, step, first = 25.5, 30.0, 31.5
    align, filt, pile, call = (first + i * step for i in range(4))

    c.rect(28, 1.5, 122, 64, FRAME, radius=2)
    c.text(31.5, 6.4, "NVIDIA GPU", weight="bold")
    c.text(52, 6.4, "No intermediate SAM or BAM files")

    for x, name in zip((align, filt, pile, call), ("Align", "Filter", "Pile up", "Call peaks")):
        c.text(x + stage / 2, 12.4, name, weight="bold", anchor="middle")
        c.size(f"stage {name}", stage, AXIS - ROW_TOP)
    c.group("aligned-pairs")
    read_pairs(c, align, stage)
    c.end()
    c.group("filtered-fragments")
    fragments(c, filt, stage)
    c.end()
    c.group("pileup")
    pileup(c, pile, stage)
    c.end()
    c.group("peak-call")
    peak_end = peak_call(c, call, stage)
    c.end()
    for x in (align, filt, pile, call):
        genome(c, x, stage)
    for x in (align, filt, pile):
        c.arrow([(x + stage + 0.6, 24.5), (x + step - 0.6, 24.5)])

    for x, lines in [(align, ["Read pairs"]), (filt, ["× duplicate or", "MAPQ <30"]),
                     (pile, ["Fragment depth"])]:
        for row, string in enumerate(lines):
            c.text(x + stage / 2, 43.6 + 3.2 * row, string, anchor="middle")

    for i in range(5):
        dot(c, call - 3.8 + i, 42.7)
    c.text(call + 1.4, 43.6, "expected background")
    c.text(call + stage / 2, 46.8, "peak: q ≤ 0.01", anchor="middle")

    # Inputs
    fastq_file(c, 6, 5.5)
    c.text(12.5, 23, "Trimmed FASTQ", anchor="middle")
    c.text(12.5, 26, "single or paired", anchor="middle")
    index_file(c, 6, 28.5)
    c.text(12.5, 46, "Bowtie2 index", anchor="middle")
    c.arrow([(19.5, 12.5), (24.5, 12.5), (24.5, 23.5), (align - 0.6, 23.5)])
    c.arrow([(19.5, 35.5), (24.5, 35.5), (24.5, 26), (align - 0.6, 26)])

    # Optional alignment export
    document(c, 6.5, 49.5, 12, 11, "SAM/BAM")
    for dx, dy, forward in [(1.5, 2.0, True), (4.8, 3.8, False)]:
        read(c, 6.5 + dx, 49.5 + dy, 4.2, forward)
    genome(c, 8, 9, 49.5 + 6.4)
    c.text(12.5, 63.8, "Optional export", anchor="middle")
    c.arrow([(align + 1.5, AXIS), (align + 1.5, 55.5), (19.1, 55.5)], INK, 0.3, (1.2, 0.8))

    # Outputs
    c.text(164.5, 27.9, "Peaks", weight="bold", anchor="middle")
    peaks_file(c, 157, 29.4)
    c.arrow([(peak_end + 0.4, 37.3), (156.4, 37.3)])

    # Each counted step curves into one bus that runs to the QC files.
    bus, bend = 53.5, 2.0
    for x, top in [(align + stage - 1.2, AXIS), (filt + stage - 0.8, AXIS), (148.0, 37.3)]:
        c.path(f"M{x:.2f},{top:.2f} L{x:.2f},{bus - bend:.2f} Q{x:.2f},{bus:.2f} {x + bend:.2f},{bus:.2f}",
               "none", ACCENT, 0.3)
    c.add(f'<circle cx="148" cy="37.3" r="0.55" fill="{INK}"/>')
    c.arrow([(align + stage - 1.2 + bend, bus), (156.4, bus)], ACCENT)
    c.text((filt + call + stage) / 2, 57.6, "Alignment, filtering and peak counts", anchor="middle")
    c.text(164.5, 45.9, "QC", weight="bold", anchor="middle")
    qc_file(c, 157, 48.3)
    c.text(164.5, 63, "metrics.json", anchor="middle")
    c.text(164.5, 66, "per_peak_counts.tsv", anchor="middle")
    return c


def export(c):
    markup = c.svg()
    SVG.write_text(markup)
    PROOFS.mkdir(parents=True, exist_ok=True)
    (PROOFS / "workflow.json").write_text(json.dumps(
        {"size_mm": [WIDTH, HEIGHT], "dpi": DPI, "texts_pt": c.texts, "objects_mm": c.objects}, indent=1))
    try:
        import pymupdf
        import resvg_py
    except ImportError:
        print(f"Wrote {SVG}. Install pymupdf and resvg_py for PDF and PNG proofs.")
        return
    png = pymupdf.Pixmap(bytes(resvg_py.svg_to_bytes(svg_string=markup, dpi=DPI)))
    png.set_dpi(DPI, DPI)
    png.save(PROOFS / "workflow.png")
    with pymupdf.open(stream=markup.encode(), filetype="svg") as drawing:
        (PROOFS / "workflow.pdf").write_bytes(drawing.convert_to_pdf())
    print(f"Wrote {SVG} and proofs in {PROOFS}")


if __name__ == "__main__":
    export(draw())
