"""Supplementary Figure 7. Apply the TCGA score cutoffs unchanged in HANCOCK."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from make_table2_uni_multi import TABLE_ORDER
from prognosis_supplementary import TCGA_CUTOFFS
from survival_graphics import (
    HANCOCK,
    MUTED,
    STYLE,
    axes,
    forest,
    glyph,
    grid,
    heading,
    intervals,
    label,
    ordered,
    page,
)

GROUPS = {"High": "#286FA2", "Low": "#C45424"}
SHEETS = ("Maxstat_external", "Maxstat_thresholds", "S7_KM")


def thresholds(external, cutoffs, km):
    cuts = ordered(cutoffs).cutpoint
    np.testing.assert_allclose(cuts, pd.Series(TCGA_CUTOFFS).loc[cuts.index], rtol=0, atol=1e-15)
    if set(km.cell) != set(TABLE_ORDER) or set(km.Group) != set(GROUPS):
        raise ValueError("Missing or unexpected survival groups")
    panels = []
    for model in ("clinical", "unadjusted"):
        results = ordered(external.loc[external.model.eq(model)]).rename(
            columns={"hr": "HR", "high": "n_high"}
        )
        results["cutoff"] = cuts
        if (
            results[["n", "events", "q", "cutoff"]].isna().any().any()
            or not results.q.between(0, 1).all()
            or not (results.n_high % 1 == 0).all()
            or not ((results.n_high > 0) & (results.n_high < results.n)).all()
        ):
            raise ValueError("Missing or invalid cutoff analysis")
        panels.append(results)
    return (*panels, km)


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
    # Check the product-limit estimates against the supplied life table.
    np.testing.assert_allclose(km.predict(times), frame["Survival"], atol=1e-10, rtol=0)
    return km


def risk_counts(km, tick):
    return int((km.durations >= tick).sum()), int(km.event_observed[km.durations <= tick].sum())


def comparison(km_table, row):
    row = row.copy()
    row["n_low"] = row.n - row.n_high
    row["death_high"] = row.events_high
    row["death_low"] = row.events - row.events_high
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


def curves(fig, km, unadjusted):
    (n,) = unadjusted.n.unique()
    (deaths,) = unadjusted.events.unique()
    label(fig, 24, 286, f"HANCOCK ({n} patients, {deaths} deaths)", 10.0, bold=True)
    for i, (name, color) in enumerate(GROUPS.items()):
        glyph(fig, 229 + 50 * i, 286, color, "s", 6)
        label(fig, 236 + 50 * i, 286, name, 8.7)
    label(fig, 339, 286, "Months      Number at risk (cumulative deaths)", 8.8, color=MUTED)
    for j, cell in enumerate(TABLE_ORDER):
        r, col = divmod(j, 2)
        result = unadjusted.loc[cell]
        panel = km[km.cell.eq(cell)]
        fits, p = comparison(panel, result)
        x, y = 24 + col * 280, 308 + r * 131
        heading(fig, x, y, "bcdefghi"[j], cell, size=9.5, gap=14)
        logrank = "P < 0.001" if p < 0.001 else f"P = {p:.3f}"
        label(fig, x + 156, y, f"Log-rank {logrank}", 8.8)
        ticks = np.arange(0, 151, 50)
        width, stop = 210, 174
        ax = axes(fig, x + 45, y + 10, width, 69)
        ax.set(xticks=ticks, xlim=(0, stop), yticks=[0, 0.5, 1], ylim=(0, 1.025))
        ax.tick_params(labelsize=8.2)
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
            at = y + 99 + 11 * i
            label(fig, x + 4, at, name, 8.2, color=color, bold=True)
            for tick in ticks:
                n, deaths = risk_counts(fit, tick)
                label(
                    fig,
                    x + 45 + tick * width / stop,
                    at,
                    f"{n} ({deaths})",
                    8.2,
                    center=True,
                    color=color,
                )


def draw_fixed(panels, output, png=False):
    fig = page("Supplementary Figure S7")
    data, unadjusted, km = panels
    heading(fig, 24, 51, "a", "Overall survival in HANCOCK by score group using fixed TCGA cutoffs")
    y = 51
    (n,) = data.n.unique()
    (deaths,) = data.events.unique()
    label(
        fig,
        41,
        y + 19,
        f"{n} patients, {deaths} deaths      Adjusted for age, sex, pT and pN      q across eight scores",
        9.0,
        color=MUTED,
    )
    top, step = y + 47, 18.7
    grid(fig, top, step, size=9.0)
    for x, name in [
        (126, "TCGA cutoff"),
        (196, "High / low (n)"),
        (320, "High vs low"),
        (466, "HR (95% CI)"),
        (550, "q"),
    ]:
        label(fig, x, top - 11, name, 9.0, center=True, bold=True)
    ax = forest(
        fig,
        240,
        top,
        161,
        step * len(TABLE_ORDER),
        len(TABLE_ORDER),
        [0.25, 0.5, 1, 2, 3],
        (0.23, 3.15),
    )
    intervals(ax, data.HR, data.lo, data.hi, HANCOCK, marker="s")

    for i, row in enumerate(data.itertuples()):
        for x, value in [
            (126, f"{row.cutoff:.9f}".rstrip("0").rstrip(".")),
            (196, f"{row.n_high:.0f} / {row.n - row.n_high:.0f}"),
            (466, f"{row.HR:.2f} ({row.lo:.2f}-{row.hi:.2f})"),
            (550, f"{row.q:.3f}" if row.q >= 0.001 else "<0.001"),
        ]:
            label(fig, x, top + (i + 0.5) * step, value, 9.0, center=True)
    curves(fig, km, unadjusted)
    fig.savefig(
        output, metadata={"Title": "Supplementary Figure 7. TCGA cutoffs applied in HANCOCK"}
    )
    if png:
        fig.savefig(output.with_suffix(".png"), dpi=360)
    plt.close(fig)


def fixed_results(folder):
    secondary = folder / "sensitivity"
    return thresholds(
        *(pd.read_csv(secondary / f"{sheet}.csv", float_precision="round_trip") for sheet in SHEETS)
    )


def draw(folder):
    draw_fixed(fixed_results(folder), folder / "Figure_S7.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/survival"))
    with plt.rc_context(STYLE):
        draw(parser.parse_args().results)
