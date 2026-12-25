"""Supplementary Figure 4. Continuous scores and RNA-derived fractions."""

import matplotlib.pyplot as plt
from make_table2_uni_multi import TABLE_ORDER
from survival_graphics import (
    COHORTS,
    MUTED,
    forest,
    grid,
    heading,
    intervals,
    label,
    ordered,
    page,
    paired_hr,
)


def unadjusted(source, output, png=False):
    raw = source.parse("SFig4a_unadjusted")
    if not raw["mode"].eq("continuous").all() or not raw.model.eq("unadjusted").all():
        raise ValueError("S4a requires unadjusted continuous-score estimates")
    panels = {k: ordered(raw.loc[raw.cohort.eq(k)]) for k in COHORTS}
    fig = page("Supplementary Figure S4")
    heading(fig, 24, 57, "a", "Overall survival and continuous H&E-derived abundance scores")
    sizes = [
        f"{k} ({v.n.unique().item()} patients, {v.events.unique().item()} deaths)"
        for k, v in panels.items()
    ]
    label(fig, 41, 78, "      ".join(sizes), 10, color=MUTED)
    ax = paired_hr(
        fig, 113, 32, panels, limits=(0.47, 2.12), ticks=[0.5, 0.7, 1, 1.5, 2], size=10.1
    )
    ax.set_xlabel("Unadjusted HR per TCGA SD", fontsize=9.8, labelpad=5)
    heading(fig, 24, 445, "b", "Overall survival and RNA-derived cell fractions in CPTAC-HNSCC")
    label(fig, 41, 466, "105 patients, 39 deaths", 10, color=MUTED)
    data = ordered(source.parse("SFig4b_CPTAC_null"), key="Cell type")
    top, step = 501, 32
    grid(fig, top, step, size=10.1)
    ax = forest(
        fig,
        113,
        top,
        251,
        step * len(TABLE_ORDER),
        len(TABLE_ORDER),
        [0.25, 0.5, 1, 1.5, 2],
        (0.21, 2.12),
    )
    intervals(ax, data["HR (deconvolved theta)"], data["CI low"], data["CI high"], "#657889")
    ax.set_xlabel("Unadjusted HR per CPTAC SD", fontsize=9.8, labelpad=5)
    for x, title in [(235, "Hazard ratio (95% CI)"), (443, "HR (95% CI)"), (546, "P")]:
        label(fig, x, top - 11, title, 10.1, bold=True, center=True)
    for i, (_, row) in enumerate(data.iterrows()):
        y = top + (i + 0.5) * step
        label(
            fig,
            443,
            y,
            f"{row['HR (deconvolved theta)']:.2f} ({row['CI low']:.2f}-{row['CI high']:.2f})",
            10.1,
            center=True,
        )
        label(fig, 546, y, f"{row.P:.3f}", 10.1, center=True)
    fig.savefig(
        output, metadata={"Title": "Supplementary Figure 4. Overall survival and continuous scores"}
    )
    if png:
        fig.savefig(output.with_suffix(".png"), dpi=360)
    plt.close(fig)
