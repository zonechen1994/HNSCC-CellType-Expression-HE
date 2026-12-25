"""Draw the exploratory comparisons from tabulated event counts and estimates."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from make_table2_uni_multi import TABLE_ORDER
from survival_graphics import (
    COHORTS,
    MUTED,
    axes,
    forest,
    glyph,
    heading,
    intervals,
    label,
    ordered,
    page,
    paired_hr,
)

GROUPS = {"High": "#286FA2", "Low": "#C45424"}
FOCUS = ("T cell", "B cell", "Fibroblast")


def km_fit(frame):
    """Recover a product-limit fit from a life table. There is no new grouping step."""
    times = frame["Time (months)"].to_numpy()
    counts = frame[["Events", "Censored"]].to_numpy()
    if (
        not len(frame)
        or not (np.diff(times) > 0).all()
        or not (counts >= 0).all()
        or not np.array_equal(counts, counts.astype(int))
    ):
        raise ValueError("Invalid survival table")
    exits = counts.sum(axis=1).astype(int)
    np.testing.assert_array_equal(exits[::-1].cumsum()[::-1], frame["At risk"])
    observed = np.repeat(np.tile([1, 0], len(times)), counts.astype(int).ravel())
    km = KaplanMeierFitter().fit(np.repeat(times, exits), observed)
    # The supplied survival probabilities are printed to four decimal places.
    np.testing.assert_allclose(km.predict(times), frame["Survival"], atol=0.00005001, rtol=0)
    return km


def risk_counts(km, tick):
    return int((km.durations >= tick).sum()), int(km.event_observed[km.durations <= tick].sum())


def comparison(km_table, row):
    both = {}
    for name in GROUPS:
        fit = km_fit(km_table[km_table.Group.eq(name)])
        if (
            len(fit.durations) != row["n_" + name.lower()]
            or fit.event_observed.sum() != row["death_" + name.lower()]
        ):
            raise ValueError("Group size or number of deaths differs from the Cox source table")
        both[name] = fit
    a, b = both.values()
    p = logrank_test(a.durations, b.durations, a.event_observed, b.event_observed).p_value
    np.testing.assert_allclose(p, row.logrank_P_nominal, rtol=1e-7, atol=1e-12)
    return both, p


def unadjusted(fig, grouped, cptac):
    heading(fig, 24, 53, "a", "Exploratory high vs low scores", size=10)
    ax = forest(fig, 94, 86, 186, 93, 8, [0.3, 0.5, 1, 1.5, 2], (0.28, 2.4))
    ax.set_yticks(range(len(TABLE_ORDER)), TABLE_ORDER)
    ax.tick_params(axis="y", length=0, pad=5)
    for i, (name, (color, marker)) in enumerate(COHORTS.items()):
        block = grouped[name]
        x = 50 + i * 110
        glyph(fig, x, 71, color, marker)
        label(fig, x + 7, 71, f"{name} (n = {block.n.unique().item()})", 8.4)
        intervals(
            ax,
            block.HR,
            block.lo,
            block.hi,
            color,
            marker=marker,
            offset=(i - 0.5) * 0.41,
            size=3.1,
            lw=0.9,
        )
    ax.set_xlabel("Unadjusted HR (95% CI)", fontsize=8.4, labelpad=2)

    heading(fig, 307, 53, "b", "RNA-derived cell fractions in CPTAC", size=10)
    label(fig, 324, 71, "105 patients, 39 deaths", 8.4, color=MUTED)
    b = forest(fig, 369, 86, 102, 93, 3, [0.6, 0.8, 1, 1.5], (0.56, 1.64))
    b.set_yticks(range(3), FOCUS)
    b.tick_params(axis="y", length=0, pad=5)
    data = cptac.set_index("Cell type", verify_integrity=True).loc[list(FOCUS)]
    intervals(b, data["HR (deconvolved theta)"], data["CI low"], data["CI high"], "#657889")
    for i, (_, r) in enumerate(data.iterrows()):
        label(
            fig,
            526,
            86 + (i + 0.5) * 31,
            f"{r['HR (deconvolved theta)']:.2f} ({r['CI low']:.2f}-{r['CI high']:.2f})",
            8.4,
            center=True,
        )
    b.set_xlabel("HR per SD (95% CI)", fontsize=8.4, labelpad=2)


def curves(fig, km, grouped):
    label(fig, 24, 219, "Overall survival by score group", 9.5, bold=True)
    for i, (name, color) in enumerate(GROUPS.items()):
        glyph(fig, 185 + 50 * i, 219, color, "s", 6)
        label(fig, 192 + 50 * i, 219, name, 8.5)
    label(fig, 311, 219, "Time in months      Number at risk (cumulative deaths)", 8.4, color=MUTED)
    for r, cell in enumerate(("Macrophage", *FOCUS)):
        for col, cohort in enumerate(COHORTS):
            result = grouped[cohort].loc[cell]
            panel = km[km.Panel.eq(f"{cell} / {cohort}")]
            fits, p = comparison(panel, result)
            x, y = 24 + col * 280, 238 + r * 116
            letter = "cdefghij"[2 * r + col]
            percentile = round(result.percentile * 100)
            rule = "median" if percentile == 50 else f"{percentile}th percentile"
            title = f"{cell}, {cohort} ({rule})"
            heading(fig, x, y, letter, title, size=8.15, gap=13)
            logrank = "P < 0.001" if p < 0.001 else f"P = {p:.3f}"
            label(
                fig,
                x + 158,
                y,
                f"HR {result.HR:.2f} ({result.lo:.2f}-{result.hi:.2f})     {logrank}",
                8.05,
            )
            ticks = np.arange(0, (201, 151)[col], 50)
            width, stop = 206, (215, 174)[col]
            ax = axes(fig, x + 45, y + 10, width, 59)
            ax.set(xticks=ticks, xlim=(0, stop), yticks=[0, 0.5, 1], ylim=(0, 1.025))
            ax.tick_params(labelsize=7.8)
            ax.set_ylabel("Survival", fontsize=8.2, labelpad=3)
            for i, (name, color) in enumerate(GROUPS.items()):
                fit = fits[name]
                lo, hi = fit.confidence_interval_.to_numpy().T
                if fit.timeline[-1] > stop:
                    raise ValueError("Time axis truncates follow-up")
                ax.fill_between(fit.timeline, lo, hi, step="post", lw=0, alpha=0.15, color=color)
                ax.step(
                    fit.timeline,
                    fit.survival_function_.iloc[:, 0],
                    where="post",
                    color=color,
                    lw=1.1,
                )
                at = y + 88 + 10 * i
                label(fig, x + 4, at, name, 7.9, color=color, bold=True)
                for tick in ticks:
                    n, deaths = risk_counts(fit, tick)
                    label(
                        fig,
                        x + 45 + tick * width / stop,
                        at,
                        f"{n} ({deaths})",
                        7.8,
                        center=True,
                        color=color,
                    )


def exploratory(source, output, png=False):
    unadj = source.parse("SFig4a_unadjusted")
    adjusted = source.parse("SFig4k_adjusted")
    grouped = {k: ordered(unadj.loc[unadj.cohort.eq(k)]) for k in COHORTS}
    clinical = {k: ordered(adjusted.loc[adjusted.cohort.eq(k)], order=FOCUS) for k in COHORTS}
    for name, subset in clinical.items():
        np.testing.assert_allclose(
            subset.score_cutoff, grouped[name].loc[list(FOCUS), "score_cutoff"]
        )
    km = pd.concat([source.parse(k) for k in ("SFig4c-d_KM", "SFig4e-j_KM")])
    fig = page("Supplementary Figure S4")
    unadjusted(fig, grouped, source.parse("SFig4b_CPTAC_null"))
    curves(fig, km, grouped)
    heading(fig, 24, 708, "k", "Clinically adjusted high vs low scores", size=10)
    ax = paired_hr(
        fig,
        742,
        18,
        clinical,
        limits=(0.24, 2.85),
        ticks=[0.25, 0.5, 1, 2, 2.5],
        cells=FOCUS,
        size=8.9,
    )
    ax.set_xlabel("Adjusted HR, high vs low", fontsize=8.5, labelpad=2)
    fig.savefig(
        output, metadata={"Title": "Supplementary Figure 4. Exploratory survival comparisons"}
    )
    if png:
        fig.savefig(output.with_suffix(".png"), dpi=360)
    plt.close(fig)
