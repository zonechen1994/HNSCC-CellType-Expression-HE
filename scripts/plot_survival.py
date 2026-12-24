"""Reproduce the three overall survival panels of Supplementary Figure 7."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_table2_uni_multi import TABLE_ORDER


def clinical(path, mode, cohort):
    frame = pd.read_csv(path)
    if "cohort" in frame:
        frame = frame.loc[frame.cohort.eq(cohort) & frame["mode"].eq(mode)]
    return frame.loc[frame.model.eq("clinical")].set_index("cell", verify_integrity=True)


def draw(folder):
    primary = folder / "primary"
    secondary = folder / "sensitivity"
    frozen = json.loads((secondary / "tcga_thresholds.json").read_text())
    if "maxstat" not in frozen:
        raise ValueError("Panel b requires the TCGA --maxstat sensitivity analysis")
    tcga = clinical(primary / "Cox.csv", "continuous", "TCGA")
    hancock = clinical(primary / "Cox.csv", "continuous", "HANCOCK")
    median = clinical(secondary / "Cox_median.csv", "median", "HANCOCK")
    maximum = clinical(secondary / "Maxstat_external.csv", "maxstat", "HANCOCK")
    change = pd.read_csv(primary / "C_index.csv", index_col="cell")
    panels = [
        (
            "a   Continuous scores",
            "HR per TCGA SD",
            [(tcga, "HR", "TCGA"), (hancock, "HR", "HANCOCK")],
        ),
        (
            "b   Locked cutoffs in HANCOCK",
            "HR, high vs low",
            [(median, "HR", "TCGA median"), (maximum, "hr", "TCGA maxstat")],
        ),
        ("c   External discrimination", "Change in C-index", [(change, "delta", "Added score")]),
    ]
    y = np.arange(len(TABLE_ORDER))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True)
    for ax, (title, label, series) in zip(axes, panels):
        for i, (data, column, name) in enumerate(series):
            block = data.loc[list(TABLE_ORDER)]
            mid = block[column].to_numpy()
            location = y + (i - (len(series) - 1) / 2) * 0.24
            color = ("#275779", "#aa5139")[i]
            ax.hlines(location, block.lo, block.hi, colors=color, lw=1)
            ax.plot(mid, location, ("o", "s")[i], color=color, label=name, ms=4)
        if ax is not axes[2]:
            ax.set_xscale("log")
            ticks = [0.6, 1, 1.5, 2] if ax is axes[0] else [0.3, 0.5, 1, 2]
            ax.set_xticks(ticks, labels=[str(value) for value in ticks])
            ax.minorticks_off()
        ax.axvline(0 if ax is axes[2] else 1, color=".55", ls=":", lw=1)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel(label)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2, fontsize=8
        )
    axes[0].set_yticks(y, labels=TABLE_ORDER)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.24, wspace=0.28)
    fig.savefig(folder / "Figure_S7.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/survival"))
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9}):
        draw(parser.parse_args().results)
