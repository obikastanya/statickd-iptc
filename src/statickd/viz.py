"""Shared look of the paper figures: one font, one color per entity, and the forest plot of paired differences."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from statickd.paths import FIGURES_DIR

BLUE, ORANGE, GREEN, INK, GREY, LIGHT = "#0072B2", "#D55E00", "#009E73", "#263238", "#7A868C", "#ECEFF1"
YELLOW, SAND, PLUM = "#E69F00", "#8A6D1D", "#8B3A8B"
ORIGIN_COLORS = {"human_annotation": BLUE, "publisher_category": "#F0BC42", "publisher_section_jsonld": "#45BD93"}


def apply_style() -> None:
    mpl.rcParams.update({
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 300, "pdf.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#90A0A8", "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#DDE3E6", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False, "axes.unicode_minus": True})


def forest(ax, rows, margin: float, xlabel: str, left: str, right: str, breaks=()) -> None:
    """Forest plot of paired differences, first row on top.

    rows: (label, difference, 95% interval, 90% interval, significant). Significant differences are blue when positive and
    orange when negative. Other differences are grey with a hollow marker. The shaded band is the equivalence margin.
    `left` and `right` name the two directions, and `breaks` are row indices above which a separator line is drawn."""
    n = len(rows)
    ax.axvspan(-margin, margin, color=LIGHT, lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    for i, (_, d, ci95, ci90, significant) in enumerate(rows):
        y, color = n - 1 - i, GREY if not significant else BLUE if d > 0 else ORANGE
        ax.plot(ci95, [y, y], color=color, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.plot(ci90, [y, y], color=color, lw=3.4, alpha=0.45, solid_capstyle="butt", zorder=2)
        ax.plot(d, y, "o", ms=5.5, mec=color, mew=1.3, mfc=color if significant else "white", zorder=3)
    for b in breaks:
        ax.axhline(n - b - 0.5, color="#CFD8DC", lw=0.6, zorder=0)
    ax.set(yticks=range(n), ylim=(-0.7, n - 0.3), xlabel=xlabel)
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for x, words, ha, color in ((-0.012, "← " + left, "right", ORANGE), (0.012, right + " →", "left", BLUE)):
        ax.annotate(words, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points", ha=ha,
                    va="bottom", fontsize=7.5, fontweight="bold", color=color)
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=INK, label="significant (Holm $p$ < 0.05)"),
               Line2D([], [], ls="", marker="o", ms=5, mec=GREY, mew=1.3, mfc="white", label="not significant"),
               Line2D([], [], color=INK, lw=1.0, label="95% interval"),
               Line2D([], [], color=INK, lw=3.4, alpha=0.45, label="90% interval"),
               Patch(color=LIGHT, label=f"equivalence margin ±{margin:g}")]
    ax.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.36, -0.14), fontsize=7, handlelength=1.6,
              columnspacing=1.2)


def save(fig, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(path)
    return path
