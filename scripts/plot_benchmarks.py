"""Regenerate the desktop and narrow-screen README figures from the benchmark tables."""

import csv
from pathlib import Path
from statistics import median

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

DOCS = Path(__file__).resolve().parents[1] / "docs"
BLUE, RUST = "#006BA5", "#B04A25"
INK, RULE = "#191C20", "#A7ADB2"
GPU = dict(marker="o", color=BLUE, markerfacecolor=BLUE, markeredgewidth=0.7)
REF = dict(marker="s", color=RUST, markerfacecolor="white", markeredgewidth=1.1)

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    "xtick.major.size": 2, "ytick.major.size": 2, "legend.frameon": False,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5,
    "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "nvichip",
}


def rows(filename):
    with (DOCS / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def canvas(width_mm, height_mm):
    """Return a figure and a function placing axes by their edges in mm from the top left."""
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))

    def panel(letter, label_x, left, top, width, height):
        fig.text(label_x / width_mm, 1 - top / height_mm, letter, fontsize=8, weight="bold", va="baseline")
        return fig.add_axes((left / width_mm, 1 - (top + height) / height_mm,
                             width / width_mm, height / height_mm))

    return fig, panel


def key(ax, reference, **place):
    handles = [Line2D([], [], **style, markersize=4.5, linestyle="none") for style in (GPU, REF)]
    ax.legend(handles, ["nvichip", reference], handlelength=1, handletextpad=0.4,
              columnspacing=1.4, borderaxespad=0, borderpad=0, **place)


def categories(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)


def runtime(ax, mouse):
    times = rows("qc-runs.csv")
    single, paired = [int(r["input_fragments"]) / 1e6 for r in mouse]
    categories(ax, [f"Single-end\n{single:.2f}M reads", f"Paired-end\n{paired:.2f}M pairs"])
    ax.set_xscale("log")
    ax.set_xlim(1, 4000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Wall time to peaks and QC (s)")
    for i, row in enumerate(mouse):
        mode, cpu = row["mode"], float(row["cpu_qc_s"])
        values = [float(r["wall_s"]) for r in times if r["mode"] == mode and r["output"] == "qc"]
        if len(values) != 4 or not 0 < min(cpu, *values):
            raise ValueError(f"Expected four strictly positive QC times for {mode}")
        gpu = median(values)
        ax.plot([gpu, cpu], [i, i], color=RULE, lw=0.9)
        ax.plot([min(values), max(values)], [i, i], color=BLUE, marker="|", ms=7, lw=1)
        ax.plot(gpu, i, **GPU, ms=4.5)
        ax.plot(cpu, i, **REF, ms=4.5)
        ax.annotate(f"{cpu / gpu:.1f}×", ((gpu * cpu) ** 0.5, i), xytext=(0, 2.5),
                    textcoords="offset points", ha="center", weight="bold")
        for point, label in [(gpu, f"{gpu:.2f}"), (cpu, f"{cpu:,.1f}")]:
            ax.annotate(label, (point, i), xytext=(0, -11.5), ha="center", textcoords="offset points")


def coverage(ax, mouse):
    flies = {r["run_a"]: r for r in rows("replicate-checks.csv")
             if (r["method_a"], r["method_b"]) == ("nvichip", "ToLC") and r["run_a"] == r["run_b"]}
    samples = mouse + [flies[f"SRR207894{i}"] for i in (60, 59, 58, 57)]
    scores = [100 * int(r["intersection_bp"]) / int(r["union_bp"]) for r in samples]
    categories(ax, ["Mouse, single", "Mouse, paired", "Fly, day 10", "Fly, day 50"])
    ax.set_xlim(97.9, 100.08)
    ax.set_xticks([98, 98.5, 99, 99.5, 100], ["98", "98.5", "99", "99.5", "100"])
    ax.set_xlabel("Base-pair Jaccard of peaks (%)")
    ax.axvline(100, ls=(0, (2, 2)), color=RULE, lw=0.65)
    ax.scatter(scores, [0, 1, 2, 2, 3, 3], color=INK, s=12, linewidths=0)


def positions(ax):
    fields = ("macs3_start", "macs3_end", "macs3_summit", "nvichip_start", "nvichip_end", "nvichip_summit")
    peaks = [tuple(int(r[k]) for k in fields) for r in rows("mouse-peak-positions.csv")]
    peaks.sort(key=lambda r: r[1] - r[0])
    ax.axhline(0, lw=0.6, ls=(0, (3, 3)), color=RULE)
    for i, (a, b, s, x, y, t) in enumerate(peaks, 1):
        assert a <= s < b and x <= t < y and max(a, x) < min(b, y)
        middle = (a + b) / 2
        for dx, start, end, summit, style in [(-0.19, x, y, t, GPU), (0.19, a, b, s, REF)]:
            ax.vlines(i + dx, start - middle, end - middle, lw=1.1, color=style["color"])
            ax.plot(i + dx, summit - middle, **{**style, "markeredgewidth": 0.8}, ms=3)
    ax.set_xlim(0.3, len(peaks) + 0.7)
    ax.set_ylim(-565, 565)
    ax.set_xticks([1, *range(5, len(peaks) + 1, 5)])
    ax.set_yticks([-500, -250, 0, 250, 500])
    ax.set_ylabel("Offset from MACS3 midpoint (bp)", labelpad=1)
    ax.set_xlabel("31 paired-end mouse peaks, ordered by MACS3 width")
    key(ax, "Bowtie2 + MACS3", loc="upper left", bbox_to_anchor=(0.012, 1), ncols=2)


def performance(stacked=False):
    if stacked:
        fig, panel = canvas(82, 95)
        a = panel("a", 0.5, 20, 3.5, 60, 16)
        b = panel("b", 0.5, 20, 30.5, 60, 13)
        c = panel("c", 0.5, 15, 55.5, 65, 31)
    else:
        fig, panel = canvas(183, 50)
        a = panel("a", 0.5, 20, 3.5, 38, 15.5)
        b = panel("b", 0.5, 20, 29.5, 38, 12)
        c = panel("c", 60.5, 73, 3.5, 108.5, 38)
    mouse = rows("mouse-comparison.csv")
    assert [r["mode"] for r in mouse] == ["single", "paired"]
    runtime(a, mouse)
    a.set_ylim(1.75, -0.55)  # room for the values under the lower row
    coverage(b, mouse)
    positions(c)
    return fig


def alignment(stacked=False):
    if stacked:
        fig, panel = canvas(82, 65)
        a = panel("a", 0.5, 20, 3, 60, 24)
        b = panel("b", 0.5, 20, 35, 60, 24)
    else:
        fig, panel = canvas(183, 33)
        a = panel("a", 0.5, 20, 3, 71, 24)
        b = panel("b", 93.5, 110, 3, 71.5, 24)
    key(b, "Bowtie2", loc="upper right")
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
                ax.plot(left, y, **GPU, ms=4)
                ax.plot(right, z, **REF, ms=4)
    for ax in (a, b):
        ax.set_xlim(-0.44, 1.44)
        ax.set_xticks([0, 1], ["2×50 bp", "2×150 bp"])
    a.set_ylabel("Correct pairs\nper 100,000", labelpad=2)
    b.set_ylabel("Incorrect pairs\nper 100,000", labelpad=2)
    a.set_ylim(83750, 86750)
    ticks = range(84000, 86001, 1000)
    a.set_yticks(ticks, [f"{x:,}" for x in ticks])
    b.set_ylim(-4, 83)
    b.set_yticks(range(0, 81, 20))
    return fig


def save_svg(figure, name):
    svg = DOCS / f"{name}.svg"
    figure.savefig(svg, metadata={"Date": None})
    # Matplotlib adds trailing spaces to multiline paths.
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))


if __name__ == "__main__":
    mpl.rcParams.update(STYLE)
    proofs = DOCS.parent / "build" / "figures"
    proofs.mkdir(parents=True, exist_ok=True)
    for plot in (performance, alignment):
        figure = plot()
        save_svg(figure, plot.__name__)
        figure.savefig(proofs / f"{plot.__name__}.pdf", metadata={"CreationDate": None})
        figure.savefig(proofs / f"{plot.__name__}.png", dpi=600)
        figure.savefig(proofs / f"{plot.__name__}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
        plt.close(figure)
        mobile = plot(stacked=True)
        save_svg(mobile, f"{plot.__name__}-mobile")
        plt.close(mobile)
