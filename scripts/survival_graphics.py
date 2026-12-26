"""Vector layout and data checks shared by the survival figures."""

import matplotlib.pyplot as plt
import numpy as np
from make_table2_uni_multi import TABLE_ORDER
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

WIDTH, HEIGHT = (72 * mm / 25.4 for mm in (210, 297))
STYLE = {
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9,
    "text.color": "#18232c",
    "axes.edgecolor": "#35414d",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
}
TCGA, HANCOCK = "#4B77A2", "#408747"
COHORTS = {"TCGA": (TCGA, "o"), "HANCOCK": (HANCOCK, "s")}
MUTED = "#425260"


def ordered(frame, key="cell", order=TABLE_ORDER):
    frame = frame.set_index(key, verify_integrity=True)
    if set(frame.index) != set(order):
        raise ValueError(f"Expected one result for each of {order}")
    return frame.loc[list(order)]


def cohort_model(frame, cohort, mode):
    keep = frame["cohort"].eq(cohort) & frame["mode"].eq(mode) & frame.model.eq("clinical")
    return ordered(frame.loc[keep])


def page(title):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    label(fig, 24, 26.5, title, 16, bold=True, color="black")
    return fig


def label(fig, x, y, text, size=9, *, bold=False, center=False, color="#18232c"):
    """Position a label in points measured from the top left."""
    fig.text(
        x / WIDTH,
        1 - y / HEIGHT,
        text,
        ha="center" if center else "left",
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        color=color,
    )


def heading(fig, x, y, letter, title, *, size=11, gap=17):
    label(fig, x, y, letter, 12, bold=True, color="black")
    label(fig, x + gap, y, title, size, bold=True)


def axes(fig, x, y, width, height):
    return fig.add_axes([x / WIDTH, 1 - (y + height) / HEIGHT, width / WIDTH, height / HEIGHT])


def glyph(fig, x, y, color, marker, size=4.5):
    fig.add_artist(
        Line2D(
            [x / WIDTH],
            [1 - y / HEIGHT],
            marker=marker,
            ms=size,
            mew=0,
            color=color,
            transform=fig.transFigure,
        )
    )


def grid(fig, top, step, cells=TABLE_ORDER, size=9):
    """Aligned, lightly banded rows across numeric columns and interval plots."""
    for i, cell in enumerate(cells):
        y = top + i * step
        if i % 2 == 0:
            fig.add_artist(
                Rectangle(
                    (24 / WIDTH, 1 - (y + step) / HEIGHT),
                    (WIDTH - 48) / WIDTH,
                    step / HEIGHT,
                    color="#f0f4f7",
                    linewidth=0,
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        label(fig, 30, y + step / 2, cell, size)
    label(fig, 30, top - 11, "Cell type", size, bold=True)


def forest(fig, x, y, w, h, rows, ticks, limits, *, linear=False):
    ax = axes(fig, x, y, w, h)
    ax.patch.set_alpha(0)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_ylim(rows - 0.5, -0.5)
    if not linear:
        ax.set_xscale("log")
    ax.set_xlim(limits)
    ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.axvline(0 if linear else 1, lw=0.9, linestyle=(0, (3, 2)), color="#636f7a")
    return ax


def intervals(ax, mid, lo, hi, color, *, marker="o", offset=0, size=4.4, lw=1.15):
    mid, lo, hi = np.asarray([mid, lo, hi], dtype=float)
    left, right = ax.get_xlim()
    if not ((left < lo) & (lo <= mid) & (mid <= hi) & (hi < right)).all():
        raise ValueError("Invalid or clipped interval")
    ax.errorbar(
        mid,
        np.arange(len(mid)) + offset,
        xerr=[mid - lo, hi - mid],
        fmt=marker,
        color=color,
        lw=lw,
        ms=size,
        mew=0.8,
        capsize=1.9,
    )


def paired_hr(fig, top, step, results, *, limits, ticks, cells=TABLE_ORDER, size=9.2):
    """Show the two cohorts in the same order in the plot and numeric columns."""
    grid(fig, top, step, cells, size=size)
    ax = forest(fig, 114, top, 206, step * len(cells), len(cells), ticks, limits)
    for i, (name, (color, marker)) in enumerate(COHORTS.items()):
        df = results[name].loc[list(cells)]
        x = 390 + i * 119
        glyph(fig, x - 39, top - 11, color, marker)
        label(fig, x + 4, top - 11, name, size, center=True, bold=True)
        intervals(ax, df.HR, df.lo, df.hi, color, marker=marker, offset=(i - 0.5) * 0.36)
        for j, row in enumerate(df.itertuples()):
            label(
                fig,
                x,
                top + (j + 0.5) * step,
                f"{row.HR:.2f} ({row.lo:.2f}-{row.hi:.2f})",
                size,
                center=True,
            )
    label(fig, 217, top - 11, "Hazard ratio (95% CI)", size, center=True, bold=True)
    return ax
