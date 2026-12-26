"""Redraw revised Figure 2 from Additional file 4, optionally using recomputed panels b-e."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib_venn import venn2, venn2_circles
from scipy import stats

if __package__:
    from .weight_labels import HE_WEIGHTS, RNA_WEIGHTS, normalize_profiles
else:
    from weight_labels import HE_WEIGHTS, RNA_WEIGHTS, normalize_profiles

BLUE, GREY, PINK = "#356da1", "#707b8c", "#c35f7c"
CELLS = [
    "Malignant",
    "Fibroblast",
    "Endothelial",
    "Macrophage",
    "T cell",
    "B cell",
    "Dendritic",
    "Mast",
]
COLORS = [BLUE, "#cf843c", "#378577", "#b45e68", "#7662a4", "#459cbc", "#997338", "#a35d97"]


def inputs(workbook, results):
    source = pd.ExcelFile(workbook)
    tables = {
        k: source.parse("Fig2" + k + "_" + suffix)
        for k, suffix in zip(
            "abcdefg", ["TCGA", "CPTAC", "protein", "pseudobulk", "overlap", "TCGA", "CPTAC"]
        )
    }
    tables["e"] = tables["e"].rename(
        columns={
            "Cell type": "cell",
            "TCGA well-predicted": "tcga",
            "CPTAC well-predicted": "cptac",
            "Shared": "shared",
            "Two-sided Fisher exact P": "p",
        }
    )
    if results:
        tables["b"] = pd.read_csv(results / "RNA_CIs.csv")
        tables["c"] = tables["d"] = pd.read_csv(results / "Protein_CIs.csv")
        tables["e"] = pd.read_csv(results / "Fig2e_overlap.csv")
    tables["d"] = normalize_profiles(tables["d"])
    if tables["d"].duplicated(["Profile or contrast", "Panel"]).any():
        raise ValueError("Duplicate protein profile and panel after weight label normalization")
    return tables


def bars(ax, x, frame, width, colors, label=None, annotate=True):
    y, lo, hi = frame.to_numpy(float).T
    ax.bar(
        x,
        y,
        width=width,
        color=colors,
        label=label,
        yerr=[y - lo, hi - y],
        error_kw=dict(lw=0.8, capsize=2, capthick=0.8, ecolor="#263443"),
    )
    for at, val, upper in zip(x, y, hi):
        ax.annotate(
            f"{val:.3f}" if annotate else f"{val:.2f}",
            (at, upper),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=6.6,
            rotation=0 if annotate else 55,
        )
    ax.set_ylabel("Median PCC")


def p_label(p):
    m, e = f"{p:.1e}".split("e")
    return f"$\\mathrm{{P}} = {m} \\times 10^{{{int(e)}}}$"


def marker(ax, frame, j, protein):
    name = frame.columns[2 * j].split()[0]
    pred, obs = frame.iloc[:, 2 * j : 2 * j + 2].dropna().to_numpy().T
    x, y = (pred, obs) if protein else (obs, pred)
    n = len(x)
    r, p = stats.pearsonr(x, y)
    idx = np.random.RandomState(0).randint(0, n, (2000, n))
    low, high = np.quantile(stats.pearsonr(x[idx], y[idx], axis=1).statistic, [0.025, 0.975])
    ax.scatter(x, y, s=3.5, color=PINK if protein else BLUE, alpha=0.55, lw=0)
    line = np.polyfit(x, y, 1)
    xx = np.linspace(x.min(), x.max(), 100)
    yy = np.polyval(line, xx)
    sem = np.std(y - np.polyval(line, x), ddof=2) * np.sqrt(
        1 / n + (xx - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)
    )
    margin = stats.t.ppf(0.975, n - 2) * sem
    ax.plot(xx, yy, lw=0.9, color="#cc4a1c")
    ax.fill_between(xx, yy - margin, yy + margin, color="#cc4a1c", alpha=0.22)
    if not protein:
        ax.plot(xx, xx, "--", lw=0.5, color="#707b8c")
    ax.margins(y=0.25)
    ct = ["Malignant", "Fibroblast", "T cell"][j]
    ax.set_title(f"{name} ({ct})")
    ax.text(
        0.03,
        0.96,
        f"r = {r:.3f} ({low:.3f}-{high:.3f})\n" + p_label(p),
        transform=ax.transAxes,
        va="top",
        fontsize=6.4,
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.8),
    )
    ax.set_xlabel("Predicted expression" if protein else "Deconvolved expression")
    if j == 0:
        ax.set_ylabel("Measured protein" if protein else "Predicted expression")


def draw(tables, output):
    fig = plt.figure(figsize=(8.6, 12.3))
    gs = fig.add_gridspec(
        5,
        6,
        left=0.094,
        right=0.976,
        bottom=0.05,
        top=0.945,
        hspace=0.92,
        wspace=1.05,
        height_ratios=[1.16, 0.97, 0.9, 1.13, 1.13],
    )

    def panel(i, j, span, tag):
        ax = fig.add_subplot(gs[i, j : j + span])
        if tag:
            box = ax.get_position()
            fig.text(box.x0 - 0.066, box.y1 + 0.022, tag, fontsize=12, weight="bold")
        return ax

    a, b = panel(0, 0, 3, "a"), panel(0, 3, 3, "b")
    a.set_title("Internal cross-validation (TCGA-HNSC)", pad=15)
    b.set_title("External validation (CPTAC-HNSCC)", pad=15)
    x = np.arange(len(CELLS))
    internal = tables["a"].set_index("cell").loc[CELLS]
    bars(a, x, internal[["median", "ci_lo", "ci_hi"]], 0.66, COLORS, annotate=False)
    for offset, label, panel_name, color in [
        (-0.195, "TCGA-locked", "TCGA-locked", BLUE),
        (0.195, "Whole panel", "All evaluable", GREY),
    ]:
        sel = tables["b"].set_index(["Panel", "Cell type"]).loc[panel_name].loc[CELLS]
        bars(
            b,
            x + offset,
            sel[["Median PCC", "95% CI low", "95% CI high"]],
            0.36,
            color,
            label,
            False,
        )
    for ax, upper in [(a, 0.69), (b, 0.54)]:
        ax.set_xticks(x, CELLS, rotation=48, ha="right", fontsize=7)
        ax.set_ylim(0, upper)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=7)
    for j, letter, title, labels, keys, colors, limit in [
        (
            0,
            "c",
            "Malignant profile vs bulk protein",
            ["All genes", "TCGA-locked"],
            [("Malignant", "All"), ("Malignant", "TCGA-locked")],
            [GREY, BLUE],
            0.45,
        ),
        (
            3,
            "d",
            "Pseudobulk vs bulk protein",
            ["H&E-predicted scores", "RNA-derived fractions"],
            [(HE_WEIGHTS, "All"), (RNA_WEIGHTS, "All")],
            ["#217772", "#aa4c29"],
            0.25,
        ),
    ]:
        ax = panel(1, j, 3, letter)
        frame = tables[letter].set_index(["Profile or contrast", "Panel"]).loc[keys]
        bars(ax, [0, 1], frame[["Estimate", "95% CI low", "95% CI high"]], 0.36, colors)
        ax.set_xticks([0, 1], labels)
        if letter == "d":
            ax.set_xlabel("Source of weights")
        ax.set(xlim=(-0.7, 1.7), ylim=(0, limit), title=title)
    for j, cell in enumerate(["Fibroblast", "Malignant", "Macrophage"]):
        ax = panel(2, 2 * j, 2, "e" if not j else None)
        d = tables["e"].set_index("cell").loc[cell]
        sizes = tuple(int(v) for v in [d.tcga - d.shared, d.cptac - d.shared, d.shared])
        venn2(sizes, set_labels=None, set_colors=[BLUE, PINK], alpha=0.53, ax=ax)
        venn2_circles(sizes, ax=ax, color="#465565", lw=0.5)
        for text in ax.texts:
            text.set_fontsize(7)
        ax.set_title(cell + "   " + p_label(d.p), fontsize=7.4)
        if j == 1:
            ax.legend(
                handles=[
                    Patch(color=c, alpha=0.53, label=n)
                    for c, n in [(BLUE, "TCGA-HNSC"), (PINK, "CPTAC-HNSCC")]
                ],
                ncol=2,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.06),
                frameon=False,
            )
    for i, letter in enumerate("fg", 3):
        for j in range(3):
            marker(panel(i, 2 * j, 2, letter if not j else None), tables[letter], j, letter == "g")
    output.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(output / f"Figure_2.{ext}", dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file4", type=Path, required=True)
    parser.add_argument("--results", type=Path, help="Use recomputed statistics for panels b-e")
    parser.add_argument("--out", type=Path, default=Path("results/figure2"))
    args = parser.parse_args()
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    ):
        draw(inputs(args.file4, args.results), args.out)
