"""Draw Figure 4 and Supplementary Figures 4 and 7 from the figure and survival tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_survival import draw_fixed, fixed_results, thresholds
from sklearn.metrics import auc
from survival_graphics import (
    COHORTS,
    HANCOCK,
    MUTED,
    STYLE,
    TCGA,
    axes,
    cohort_model,
    forest,
    glyph,
    grid,
    heading,
    intervals,
    label,
    ordered,
    page,
    paired_hr,
)

CACHE = Path(__file__).resolve().parents[1] / "figures/paper/cache/hpv_roc.npz"
CELL_COLORS = {
    "Malignant": "#386B9B",
    "Fibroblast": "#CE853B",
    "Endothelial": "#408778",
    "Macrophage": "#B96068",
    "T cell": "#7562A0",
    "B cell": "#57A1BC",
    "Dendritic": "#9A743F",
    "Mast": "#A65D96",
}


def plot_hpv(fig, source):
    heading(fig, 24, 54, "a", "HPV classification", size=10)
    heading(fig, 206, 54, "b", "p16 classification by cell type", size=10)
    heading(fig, 409, 54, "c", "Abundance by p16 status", size=10)
    roc = source.parse("Fig4a_ROC")
    a = axes(fig, 60, 76, 124, 116)
    a.plot([0, 1], [0, 1], color="#929ba4", lw=0.75, ls="--")
    label(fig, 122, 226, "AUC (95% CI)", 8.5, center=True, bold=True)
    # The cached CIs refer to exactly these published ROC coordinates.
    with np.load(CACHE) as cached:
        for i, (key, suffix, title, color) in enumerate(
            [("int", "i", "TCGA (HPV)", TCGA), ("ext", "e", "HANCOCK (p16)", HANCOCK)]
        ):
            fpr, tpr = roc.iloc[:, 2 * i : 2 * i + 2].dropna().to_numpy().T
            for curve, name in [(fpr, "fpr"), (tpr, "tpr")]:
                np.testing.assert_allclose(curve, cached[f"{name}_{suffix}"], atol=1e-12, rtol=0)
            est = auc(fpr, tpr)
            lo, hi = float(cached[f"{key}_lo"]), float(cached[f"{key}_hi"])
            a.plot(fpr, tpr, color=color, lw=1.5, ls=["-", (0, (3, 1))][i])
            y = 239 + 12 * i
            glyph(fig, 43, y, color, ["o", "s"][i], 5)
            label(fig, 50, y, title, 8.3)
            label(fig, 123, y, f"{est:.2f} ({lo:.2f}-{hi:.2f})", 8.3)
    a.set(
        xticks=np.linspace(0, 1, 6),
        yticks=np.linspace(0, 1, 6),
        xlim=(-0.01, 1.01),
        ylim=(-0.01, 1.02),
    )
    a.set_xlabel("1 − specificity", labelpad=2)
    a.set_ylabel("Sensitivity", labelpad=3)

    b = axes(fig, 243, 76, 149, 116)
    result = ordered(source.parse("Fig4b_AUC"), "Cell type").sort_values(
        "External AUC (HANCOCK p16)", ascending=False
    )
    y = result["External AUC (HANCOCK p16)"]
    bounds = [y - result["External CI low"], result["External CI high"] - y]
    x = np.arange(len(y))
    b.bar(
        x,
        y,
        width=0.72,
        yerr=bounds,
        color=[CELL_COLORS[k] for k in result.index],
        error_kw={"lw": 0.9, "capsize": 2, "capthick": 0.9, "ecolor": "#333c44"},
    )
    b.axhline(0.5, color="#aeb6bb", ls="--", lw=0.8)
    b.set(yticks=np.linspace(0, 1, 6), ylim=(0, 1), xlim=(-0.64, 7.64))
    b.set_ylabel("HANCOCK AUC", labelpad=3)
    b.set_xticks(x, result.index, rotation=50, ha="right", rotation_mode="anchor")
    label(fig, 317.5, 250, "Error bars show 95% CIs", 8.5, center=True, color=MUTED)

    c = axes(fig, 456, 76, 112, 116)
    scores = source.parse("Fig4c")
    cells = ["T cell", "Dendritic"]
    sets = [scores[f"{cell} p16{status}"].dropna() for cell in cells for status in ("-", "+")]
    if [len(v) for v in sets] != [181, 131, 181, 131]:
        raise ValueError("Check the HANCOCK p16 groups")
    c.axhline(0, color="#c4cbd0", lw=0.7, ls="--")
    box = c.boxplot(
        sets,
        positions=[0.7, 1.3, 2.5, 3.1],
        widths=0.49,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black"},
        boxprops={"edgecolor": "#3a4148", "lw": 0.7},
        whiskerprops={"lw": 0.8},
        capprops={"lw": 0.8},
    )
    palette = ("#C47588", TCGA)
    for patch, color in zip(box["boxes"], palette * 2, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
    c.set_xticks([1, 2.8], cells)
    c.set(xlim=(0.05, 3.75), ylim=(-0.016, 0.04), yticks=np.arange(-0.01, 0.041, 0.01))
    c.set_ylabel("Abundance score", labelpad=3)
    for i, (group, n) in enumerate([("negative", 181), ("positive", 131)]):
        glyph(fig, 453, 232 + i * 13, palette[i], "s", 7)
        label(fig, 461, 232 + i * 13, f"p16-{group} (n = {n})", 8.5)


def continuous_results(cox, ci):
    values = {name: cohort_model(cox, name, "continuous") for name in COHORTS}
    change = ordered(ci, "Added score")
    if not (values["HANCOCK"].n.to_numpy() == change.Patients.to_numpy()).all():
        raise ValueError("Check complete cases for the HANCOCK analyses")
    np.testing.assert_allclose(
        change["Augmented C"] - change["Clinical C"], change["Change in C"], atol=1e-12, rtol=0
    )
    return values, change


def plot_primary(fig, cox, ci):
    values, change = continuous_results(cox, ci)
    heading(fig, 24, 281, "d", "Continuous abundance scores and overall survival")
    cohorts = []
    for name, df in values.items():
        (n,) = df.n.unique()
        (events,) = df.events.unique()
        cohorts.append(f"{name} ({n} patients, {events} deaths)")
    label(fig, 41, 297, "Clinically adjusted Cox models in " + " and ".join(cohorts), color=MUTED)
    ax = paired_hr(fig, 331, 21.7, values, limits=(0.48, 2.52), ticks=[0.5, 0.75, 1, 1.5, 2, 2.5])
    ax.set_xlabel("Adjusted HR per TCGA SD", labelpad=3)

    heading(
        fig, 24, 556, "e", "Change in survival discrimination with each continuous score in HANCOCK"
    )
    base, lo, hi = (
        change[c].unique().item()
        for c in ["Clinical C", "Clinical 95% CI low", "Clinical 95% CI high"]
    )
    label(
        fig,
        41,
        573,
        f"Clinical model alone     C-index {base:.3f} (95% CI {lo:.3f}-{hi:.3f})",
        color=MUTED,
    )
    top, step = 608, 21
    grid(fig, top, step, size=9.2)
    for x, text in [
        (217, "Change in C-index"),
        (384, "C-index with score (95% CI)"),
        (508, "Change (95% CI)"),
    ]:
        label(fig, x, top - 11, text, 9, center=True, bold=True)
    ax = forest(
        fig,
        114,
        top,
        206,
        step * len(change),
        len(change),
        [-0.02, -0.01, 0, 0.01, 0.02, 0.03],
        (-0.021, 0.035),
        linear=True,
    )
    intervals(
        ax,
        change["Change in C"],
        change["Change 95% CI low"],
        change["Change 95% CI high"],
        HANCOCK,
        marker="s",
    )
    ax.set_xlabel("C-index with score minus clinical C-index", labelpad=4)
    for i, (_, r) in enumerate(change.iterrows()):
        y = top + (i + 0.5) * step
        label(
            fig,
            384,
            y,
            f"{r['Augmented C']:.3f} ({r['Augmented 95% CI low']:.3f}-{r['Augmented 95% CI high']:.3f})",
            8.9,
            center=True,
        )
        delta = f"{r['Change in C']:.4f} ({r['Change 95% CI low']:.4f} to {r['Change 95% CI high']:.4f})"
        label(fig, 508, y, delta.replace("-", "−"), 8.9, center=True)


def draw(source, cox, ci, output, png=False):
    fig = page("Figure 4")
    plot_hpv(fig, source)
    plot_primary(fig, cox, ci)
    fig.savefig(
        output,
        metadata={
            "Title": "Figure 4. HPV classification and continuous abundance scores in overall survival"
        },
    )
    if png:
        fig.savefig(output.with_suffix(".png"), dpi=360)
    plt.close(fig)


def primary_tables(file5=None, results=None):
    """Only the primary estimates are needed to draw the main figure."""
    if results:
        primary = results / "primary"
        return pd.read_csv(primary / "Cox.csv"), pd.read_csv(primary / "C_index_CIs.csv")
    with pd.ExcelFile(file5) as study:
        return study.parse("Cox"), study.parse("C_index_CIs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file4", type=Path, help="Additional file 4")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file5", type=Path, help="Additional file 5")
    group.add_argument("--results", type=Path, help="Parent of primary and sensitivity results")
    parser.add_argument("--figure", choices=["4", "S4", "S7", "all"], default="all")
    parser.add_argument("--png", action="store_true", help="Also save PNG previews at 360 dpi")
    parser.add_argument("--out", type=Path, default=Path("results/figure4"))
    args = parser.parse_args()
    figures = {"4", "S4", "S7"} if args.figure == "all" else {args.figure}
    if figures & {"4", "S4"} and not args.file4:
        parser.error("Figure 4 and Supplementary Figure 4 require --file4")
    if figures & {"4", "S7"} and not (args.file5 or args.results):
        parser.error("Supply --file5 or --results for Figure 4 and Supplementary Figure 7")

    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        if "4" in figures:
            cox, ci = primary_tables(args.file5, args.results)
            with pd.ExcelFile(args.file4) as source:
                draw(source, cox, ci, args.out / "Figure_4.pdf", args.png)
        if "S4" in figures:
            from plot_supplementary4 import exploratory

            with pd.ExcelFile(args.file4) as source:
                exploratory(source, args.out / "Figure_S4.pdf", args.png)
        if "S7" in figures:
            if args.results:
                panels = fixed_results(args.results)
            else:
                with pd.ExcelFile(args.file5) as study:
                    sheets = ["Cox", "Median_scale", "Maxstat_external", "Maxstat_thresholds"]
                    panels = thresholds(*(study.parse(k) for k in sheets))
            draw_fixed(panels, args.out / "Figure_S7.pdf", args.png)


if __name__ == "__main__":
    main()
