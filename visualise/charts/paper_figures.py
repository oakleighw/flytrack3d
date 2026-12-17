"""Shared look of the step-5 result figures (main_plot_overall.py, main_plot_generalisation.py), sized
for print: the figure width and the font size come from the figures config.

Each model keeps one colour and one marker shape in every figure, and one sideways shift, so a
model's points sit in the same place in every panel and overlapping points stay visible. The colours
(Paul Tol's indigo, purple, green and sand) were checked with the dataviz palette checks: worst
protan / deutan OKLab dE 10.3 over all pairs (>= 8), normal vision 22.9 (>= 15), and a greyscale
lightness L* of 22 / 42 / 58 / 72, so they also separate in black-and-white print. Sand is pale on
white, so every marker has a dark edge, and the marker shape names the model without its colour.
"""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from .dataset import INK, INK_MUTED, SURFACE
from .evaluation import GRID

MODEL_STYLE = {                      # model: (colour, marker); fixed, in the legend's order
    "YOLO11s": ("#DDAA33", "o"),
    "YOLO12s": ("#009E73", "s"),
    "RT-DETRv2": ("#332288", "^"),
    "DINO": ("#AA3377", "D"),
}
SHIFT = {"YOLO11s": -0.195, "YOLO12s": -0.065, "RT-DETRv2": 0.065, "DINO": 0.195}   # x offset, in stage units
DUPLICATE_SHIFT = 0.03               # extra offset per extra run of the same model (all-runs mode)
DUPLICATE_STYLES = ("-", (0, (4, 1.5)), (0, (1, 1)), (0, (3, 1, 1, 1)))   # line styles of those extra runs
FONTS = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]
LINE_W, MARKER_SIZE, EDGE_W = 1.1, 4.2, 0.6


def setup(font_pt: float) -> None:
    """Print-size defaults: every text at font_pt, fonts embedded as TrueType in the PDF."""
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": font_pt,
        "axes.titlesize": font_pt, "axes.labelsize": font_pt, "xtick.labelsize": font_pt,
        "ytick.labelsize": font_pt, "legend.fontsize": font_pt, "figure.titlesize": font_pt,
        "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def new_figure(n_panels: int, width_in: float, height_in: float, sharey: bool = False):
    fig, axes = plt.subplots(1, n_panels, figsize=(width_in, height_in), sharey=sharey, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02)
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    return fig, list(axes)


def panel_title(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left", pad=3)


def stage_axis(ax, stages: list[str], tick_labels: dict) -> None:
    """x ticks at 0..n-1, labelled with the config's (possibly stacked) short text for each stage."""
    ax.set_xticks(range(len(stages)), [tick_labels.get(s, s) for s in stages])
    ax.set_xlim(-0.3, len(stages) - 0.7)   # room for the outermost shifted marker (SHIFT 0.195)
    ax.tick_params(axis="x", length=0)


def plot_series(ax, points: dict[int, float], model: str, duplicate: int = 0) -> None:
    """One model's line: points {x index: value}. Neighbouring stages are joined by a solid line; a
    stage the model has no run for is bridged by a dashed line with no marker there."""
    colour, marker = MODEL_STYLE[model]
    dx = SHIFT[model] + DUPLICATE_SHIFT * duplicate
    style = DUPLICATE_STYLES[duplicate % len(DUPLICATE_STYLES)]
    xs = sorted(points)
    for a, b in zip(xs, xs[1:]):
        ax.plot([a + dx, b + dx], [points[a], points[b]], color=colour, lw=LINE_W, zorder=2,
                linestyle=style if b == a + 1 else (0, (3, 2)), solid_capstyle="round")
    ax.plot([x + dx for x in xs], [points[x] for x in xs], linestyle="none", marker=marker, ms=MARKER_SIZE,
            mfc=colour if duplicate == 0 else SURFACE, mec=INK, mew=EDGE_W, zorder=3)


def legend_handle(model: str, duplicate: int = 0):
    colour, marker = MODEL_STYLE[model]
    return matplotlib.lines.Line2D([], [], color=colour, lw=LINE_W, marker=marker, ms=MARKER_SIZE,
                                   mfc=colour if duplicate == 0 else SURFACE, mec=INK, mew=EDGE_W,
                                   linestyle=DUPLICATE_STYLES[duplicate % len(DUPLICATE_STYLES)])


LEGEND = dict(handlelength=2.2, columnspacing=1.4, handletextpad=0.5, labelspacing=0.4, borderaxespad=0.1)


def shared_legend(fig, handles: list, labels: list[str]) -> None:
    """One legend above the panels: as many columns as the longest label allows at the figure width.
    When it needs more than one row the figure is made taller by those rows, so the panels keep their size
    (the paper figures fit on one row; the all-runs figures, with a line per run, may not)."""
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, "")
    widths = []
    for label in labels:
        probe.set_text(label)
        widths.append(probe.get_window_extent(renderer).width / fig.dpi)
    probe.remove()
    em = matplotlib.rcParams["legend.fontsize"] / 72
    width, height = fig.get_size_inches()
    column = max(widths) + em * (LEGEND["handlelength"] + LEGEND["handletextpad"] + LEGEND["columnspacing"])
    ncol = max(1, min(len(labels), int((width - 2 * em) // column)))
    rows = math.ceil(len(labels) / ncol)
    if rows > 1:
        fig.set_size_inches(width, height + (rows - 1) * em * (1 + LEGEND["labelspacing"]))
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol, frameon=False, **LEGEND)


def padded_limits(values: list[float], step: float = 0.05, pad: float = 0.1) -> tuple[float, float]:
    """y limits around the values, padded by pad of their range and rounded out to multiples of step."""
    lo, hi = min(values), max(values)
    span = max(hi - lo, step)
    lo = math.floor(round((lo - pad * span) / step, 9)) * step
    hi = math.ceil(round((hi + pad * span) / step, 9)) * step
    return (max(lo, 0.0) if min(values) >= 0 else lo), hi


def layout_problems(fig, min_pt: float) -> list[str]:
    """Text smaller than min_pt, text outside the figure, and text boxes that overlap each other."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    problems = [f"text {t.get_text()!r} is {t.get_fontsize():.1f} pt (< {min_pt})"
                for t in texts if t.get_fontsize() < min_pt - 1e-6]
    boxes = [(t.get_text().replace("\n", " "), t.get_window_extent(renderer)) for t in texts]
    for name, b in boxes:
        if b.x0 < fb.x0 - 0.5 or b.y0 < fb.y0 - 0.5 or b.x1 > fb.x1 + 0.5 or b.y1 > fb.y1 + 0.5:
            problems.append(f"text {name!r} runs off the figure")
    for (n1, b1), (n2, b2) in combinations(boxes, 2):
        if b1.overlaps(b2) and min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > 0.5 \
                and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > 0.5:
            problems.append(f"text {n1!r} overlaps {n2!r}")
    return problems


def save(fig, save_dir: Path, name: str, dpi: int) -> list[Path]:
    save_dir.mkdir(parents=True, exist_ok=True)
    paths = [save_dir / f"{name}.pdf", save_dir / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=dpi)
    plt.close(fig)
    return paths
