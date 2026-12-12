"""Regenerate the two README figures from the benchmark tables with Matplotlib."""

import csv
from pathlib import Path
from statistics import median

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

DOCS = Path(__file__).resolve().parents[1] / "docs"
WIDTH_MM = 183
BLUE, RUST = "#006BA5", "#B04A25"
INK, RULE = "#191C20", "#A7ADB2"
GPU = dict(marker="o", color=BLUE, markerfacecolor=BLUE, markeredgewidth=0.7)
REF = dict(marker="s", color=RUST, markerfacecolor="white", markeredgewidth=1.1)


def rows(filename):
    with (DOCS / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(fig, reference):
    labels = ["nvichip", reference]
    handles = [Line2D([], [], **style, markersize=5, linestyle="none") for style in (GPU, REF)]
    fig.legend(handles, labels, loc="upper center", ncols=2, columnspacing=1.8,
               handlelength=1, handletextpad=0.5, borderaxespad=0.65)


def heading(ax, letter, title, inset):
    for label, dx, size, weight in [(letter, 0, 11, "bold"), (title, 14, 9.5, "normal")]:
        ax.annotate(label, (0, 1), xycoords="axes fraction", xytext=(dx - inset, 10),
                    textcoords="offset points", fontsize=size, weight=weight, va="baseline")


def categories(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)


def runtime(ax, mouse):
    times = rows("qc-runs.csv")
    single, paired = [int(r["input_fragments"]) / 1e6 for r in mouse]
    categories(ax, [f"Single-end\n{single:.2f}M reads", f"Paired-end\n{paired:.2f}M pairs"])
    ax.set_xscale("log")
    ax.set_xlim(1, 4000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Wall time (s)")
    for i, row in enumerate(mouse):
        mode, cpu = row["mode"], float(row["cpu_qc_s"])
        values = [float(r["wall_s"]) for r in times if r["mode"] == mode and r["output"] == "qc"]
        if len(values) != 4 or not 0 < min(cpu, *values):
            raise ValueError(f"Expected four strictly positive QC times for {mode}")
        gpu = median(values)
        ax.plot([gpu, cpu], [i, i], color=RULE, lw=0.9)
        ax.plot([min(values), max(values)], [i, i], color=BLUE, marker="|", ms=8, lw=1)
        ax.plot(gpu, i, **GPU, ms=5)
        ax.plot(cpu, i, **REF, ms=5)
        ax.annotate(f"{cpu / gpu:.1f}×", ((gpu * cpu) ** 0.5, i), xytext=(0, 5),
                    textcoords="offset points", ha="center", weight="bold")
        for point, label in [(gpu, f"{gpu:.2f}"), (cpu, f"{cpu:,.1f}")]:
            ax.annotate(label, (point, i), xytext=(0, -13), ha="center",
                        textcoords="offset points", fontsize=8)


def coverage(ax, mouse):
    flies = {r["run_a"]: r for r in rows("replicate-checks.csv")
             if (r["method_a"], r["method_b"]) == ("nvichip", "ToLC") and r["run_a"] == r["run_b"]}
    samples = mouse + [flies[f"SRR207894{i}"] for i in (60, 59, 58, 57)]
    scores = [100 * int(r["intersection_bp"]) / int(r["union_bp"]) for r in samples]
    categories(ax, ["Mouse, single", "Mouse, paired", "Fly, day 10", "Fly, day 50"])
    ax.set_xlim(97.9, 100.08)
    ax.set_xticks([98, 98.5, 99, 99.5, 100], ["98", "98.5", "99", "99.5", "100"])
    ax.set_xlabel("Base-pair Jaccard (%)")
    ax.axvline(100, ls=(0, (2, 2)), color=RULE, lw=0.65)
    ax.scatter(scores, [0, 1, 2, 2, 3, 3], color=INK, s=14, linewidths=0)


def positions(ax):
    fields = ("macs3_start", "macs3_end", "macs3_summit", "nvichip_start", "nvichip_end", "nvichip_summit")
    peaks = [tuple(int(r[k]) for k in fields) for r in rows("mouse-peak-positions.csv")]
    peaks.sort(key=lambda r: r[1] - r[0])
    ax.axhline(0, lw=0.6, ls=(0, (3, 3)), color=RULE)
    for i, (a, b, s, x, y, t) in enumerate(peaks, 1):
        assert a <= s < b and x <= t < y and max(a, x) < min(b, y)
        middle = (a + b) / 2
        for dx, start, end, summit, style in [(-0.19, x, y, t, GPU), (0.19, a, b, s, REF)]:
            ax.vlines(i + dx, start - middle, end - middle, lw=1.35, color=style["color"])
            ax.plot(i + dx, summit - middle, **style, ms=3.5)
    ax.set_xlim(0.3, len(peaks) + 0.7)
    ax.set_ylim(-565, 565)
    ax.set_xticks([1, *range(5, len(peaks) + 1, 5)])
    ax.set_yticks([-500, -250, 0, 250, 500])
    ax.set_ylabel("Offset from MACS3\nmidpoint (bp)")
    ax.set_xlabel("Peaks ordered by MACS3 interval width")


def performance():
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, 121 / 25.4))
    grid = fig.add_gridspec(2, 2, left=0.134, right=0.967, bottom=0.116, top=0.851,
                            height_ratios=[0.8, 1], wspace=0.50, hspace=0.64)
    a, b, c = (fig.add_subplot(cell) for cell in (grid[0, 0], grid[0, 1], grid[1, :]))
    key(fig, "Bowtie2 + MACS3")
    heading(a, "a", "Time to peaks and QC", 60)
    heading(b, "b", "Peak coverage agreement", 60)
    heading(c, "c", "Peak boundaries and summits in the paired-end mouse library", 60)
    mouse = rows("mouse-comparison.csv")
    assert [r["mode"] for r in mouse] == ["single", "paired"]
    runtime(a, mouse)
    coverage(b, mouse)
    positions(c)
    return fig


def alignment():
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_MM / 25.4, 74 / 25.4))
    fig.subplots_adjust(left=0.112, right=0.968, top=0.742, bottom=0.15, wspace=0.36)
    key(fig, "Bowtie2")
    heading(a, "a", "Correctly placed pairs", 49)
    heading(b, "b", "Incorrectly placed pairs", 49)
    data = rows("pair-origins.csv")
    for i, length in enumerate([50, 150]):
        trials = [r for r in data if int(r["read_length"]) == length]
        assert len(trials) == 3
        for row, offset in zip(trials, [-0.235, 0, 0.235]):
            for tool in ("nvichip", "bowtie2"):
                assert sum(int(row[f"{tool}_{k}"]) for k in ("correct", "wrong", "rejected")) == 100000
            for ax, field in [(a, "correct"), (b, "wrong")]:
                x = i + offset
                left, right = x - 0.055, x + 0.055
                y, z = (int(row[f"{tool}_{field}"]) for tool in ("nvichip", "bowtie2"))
                ax.plot([left, right], [y, z], lw=0.85, color=RULE, zorder=1)
                ax.plot(left, y, **GPU, ms=4.5)
                ax.plot(right, z, **REF, ms=4.5)
    for ax in (a, b):
        ax.set_xlim(-0.44, 1.44)
        ax.set_xticks([0, 1], ["2×50 bp", "2×150 bp"])
        ax.set_ylabel("Pairs per 100,000")
    a.set_ylim(83750, 86750)
    ticks = range(84000, 86501, 500)
    a.set_yticks(ticks, [f"{x:,}" for x in ticks])
    b.set_ylim(-4, 83)
    b.set_yticks(range(0, 81, 20))
    return fig


if __name__ == "__main__":
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "nvichip",
    })
    proofs = DOCS.parent / "build" / "figures"
    proofs.mkdir(parents=True, exist_ok=True)
    for plot in (performance, alignment):
        figure = plot()
        svg = DOCS / f"{plot.__name__}.svg"
        figure.savefig(svg, metadata={"Date": None})
        # Matplotlib adds trailing spaces to multiline paths.
        svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
        figure.savefig(proofs / f"{plot.__name__}.pdf", metadata={"CreationDate": None})
        figure.savefig(proofs / f"{plot.__name__}.png", dpi=600)
        plt.close(figure)
