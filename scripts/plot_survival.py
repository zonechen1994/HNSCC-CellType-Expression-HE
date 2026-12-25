"""Supplementary Figure 7. Apply two sets of fixed TCGA cutoffs in HANCOCK."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from make_table2_uni_multi import TABLE_ORDER
from survival_graphics import (
    HANCOCK,
    MUTED,
    STYLE,
    cohort_model,
    forest,
    grid,
    heading,
    intervals,
    label,
    ordered,
    page,
)


def thresholds(cox, medians, external, cutoffs):
    median = cohort_model(cox, "HANCOCK", "median").rename(columns={"q_within_8": "q"})
    maximum = ordered(external.loc[external.model.eq("clinical")]).rename(
        columns={"hr": "HR", "high": "n_high"}
    )
    median["cutoff"] = ordered(medians)["median"]
    maximum["cutoff"] = ordered(cutoffs)["cutpoint"]
    for results in (median, maximum):
        if (
            results[["n", "events", "q", "cutoff"]].isna().any().any()
            or not results.q.between(0, 1).all()
            or not (results.n_high % 1 == 0).all()
            or not ((results.n_high > 0) & (results.n_high < results.n)).all()
        ):
            raise ValueError("Missing or invalid cutoff analysis")
    return median, maximum


def draw_fixed(panels, output, png=False):
    fig = page("Supplementary Figure S7")
    options = (("a", "TCGA median", 55), ("b", "Maximally selected log-rank cutoff in TCGA", 444))
    for data, (letter, rule, y) in zip(panels, options, strict=True):
        heading(fig, 24, y, letter, rule)
        (n,) = data.n.unique()
        (deaths,) = data.events.unique()
        label(
            fig,
            41,
            y + 19,
            f"HANCOCK ({n} patients, {deaths} deaths)     Adjusted for age, sex, pT and pN",
            9.5,
            color=MUTED,
        )
        top, step = y + 56, 34
        grid(fig, top, step, size=9.5)
        for x, name in [
            (126, "TCGA cutoff"),
            (196, "High / low (n)"),
            (320, "High vs low"),
            (466, "HR (95% CI)"),
            (550, "q"),
        ]:
            label(fig, x, top - 11, name, 9.5, center=True, bold=True)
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
        ax.set_xlabel("Adjusted hazard ratio", labelpad=4)
        for i, row in enumerate(data.itertuples()):
            for x, value in [
                (126, f"{row.cutoff:.9f}".rstrip("0").rstrip(".")),
                (196, f"{row.n_high:.0f} / {row.n - row.n_high:.0f}"),
                (466, f"{row.HR:.2f} ({row.lo:.2f}-{row.hi:.2f})"),
                (550, f"{row.q:.3f}" if row.q >= 0.001 else "<0.001"),
            ]:
                label(fig, x, top + (i + 0.5) * step, value, 9.5, center=True)
    label(
        fig,
        30,
        817,
        "q values use the Benjamini-Hochberg adjustment across the eight scores within each panel.",
        9,
        color=MUTED,
    )
    fig.savefig(
        output, metadata={"Title": "Supplementary Figure 7. TCGA cutoffs applied in HANCOCK"}
    )
    if png:
        fig.savefig(output.with_suffix(".png"), dpi=360)
    plt.close(fig)


def fixed_results(folder):
    secondary = folder / "sensitivity"
    if not (secondary / "Maxstat_external.csv").is_file():
        raise ValueError("Panel b requires evaluation of the TCGA --maxstat cutoffs")
    tables = [
        pd.read_csv(secondary / f"{name}.csv")
        for name in ("Cox_median", "Median_scale", "Maxstat_external", "Maxstat_thresholds")
    ]
    return thresholds(*tables)


def draw(folder):
    draw_fixed(fixed_results(folder), folder / "Figure_S7.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/survival"))
    with plt.rc_context(STYLE):
        draw(parser.parse_args().results)
