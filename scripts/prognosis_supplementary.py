"""Secondary binary analyses using numerical thresholds fixed in TCGA."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from lifelines.statistics import logrank_test
from survival_inputs import (
    CELLS,
    OS,
    arguments,
    hancock,
    scores,
    tcga,
    tcga_predictions,
)
from survival_models import associations

LOCK = "tcga_thresholds.json"
# Raw abundance scores. Reproduce each value using --stage develop on TCGA.
TCGA_CUTOFFS = {
    "Malignant": 0.77152979,
    "B cell": 0.02328484,
    "Dendritic": 0.00570350,
    "Endothelial": 0.06918455,
    "Fibroblast": 0.07742922,
    "Macrophage": 0.03205744,
    "Mast": 0.00358224,
    "T cell": 0.00756649,
}


def high_group(data, cutpoints):
    cut = pd.Series(cutpoints, dtype=float)
    if set(cut.index) != set(CELLS) or not np.isfinite(cut).all():
        raise ValueError("Expected one finite TCGA cutpoint for every cell type")
    return scores(data).gt(cut, axis="columns").astype(int)


def tcga_cutpoints(development, rscript):
    """The R process only receives TCGA data, without patient identifiers."""
    with TemporaryDirectory() as folder:
        dest = Path(folder) / "cutpoints.csv"
        subprocess.run(
            [rscript, "--vanilla", str(Path(__file__).with_name("tcga_cutpoint.R")), str(dest)],
            input=development[list(CELLS) + OS].to_csv(index=False),
            text=True,
            check=True,
        )
        result = pd.read_csv(dest, index_col="cell", float_precision="round_trip")
    high = high_group(development, result.cutpoint)
    if not (high.eq(0).sum() == result.n_low.reindex(CELLS)).all():
        raise ValueError("TCGA cutpoint precision changed the membership of a group")
    return result


def develop(root, file7, out, rscript):
    data = tcga(root, tcga_predictions(root, file7))
    cut = tcga_cutpoints(data, rscript)
    if cut.cutpoint.to_dict() != TCGA_CUTOFFS:
        raise ValueError(
            "Re-estimated TCGA cutoffs differ from the published values. Check the inputs."
        )
    out.mkdir(exist_ok=True, parents=True)
    cut.to_csv(out / "Maxstat_thresholds.csv")
    lock = {"source": "TCGA", "version": 2, "maxstat": TCGA_CUTOFFS}
    (out / LOCK).write_text(json.dumps(lock, indent=2, allow_nan=False) + "\n")


def life_tables(data, groups):
    """Summarize the fixed groups without exporting patient identifiers."""
    tables, tests = [], {}
    for cell in CELLS:
        high = groups[cell].eq(1)
        a, b = data.loc[high], data.loc[~high]
        if a.empty or b.empty:
            raise ValueError(f"Empty group for {cell}")
        tests[cell] = logrank_test(a.time_days, b.time_days, a.event, b.event).p_value
        for name, block in (("High", a), ("Low", b)):
            tab = block.groupby("time_days").event.agg(["size", "sum"])
            risk = tab["size"][::-1].cumsum()[::-1]
            tables.append(
                pd.DataFrame(
                    {
                        "cell": cell,
                        "Group": name,
                        "Time (days)": tab.index,
                        "Time (months)": tab.index / (365.25 / 12),
                        "At risk": risk,
                        "Events": tab["sum"],
                        "Censored": tab["size"] - tab["sum"],
                        "Survival": (1 - tab["sum"] / risk).cumprod(),
                    }
                )
            )
    return pd.concat(tables, ignore_index=True), tests


def evaluate(root, out):
    # Evaluation can run with HANCOCK alone. Never estimate thresholds here.
    if (out / LOCK).exists():
        lock = json.loads((out / LOCK).read_text())
        if lock != {"source": "TCGA", "version": 2, "maxstat": TCGA_CUTOFFS}:
            raise ValueError("Expected the published TCGA cutoffs")
    data = hancock(root)
    groups = high_group(data, TCGA_CUTOFFS)
    tables, tests = life_tables(data, groups)
    estimates, _ = associations(data, groups, "HANCOCK", "maxstat")
    estimates = estimates.rename(columns={"n_high": "high", "HR": "hr", "q_within_8": "q"})
    estimates["logrank_P_nominal"] = estimates.cell.map(tests).where(
        estimates.model.eq("unadjusted")
    )
    fields = [
        "cell",
        "model",
        "n",
        "events",
        "high",
        "events_high",
        "hr",
        "lo",
        "hi",
        "p",
        "q",
        "logrank_P_nominal",
    ]
    out.mkdir(exist_ok=True, parents=True)
    tables.to_csv(out / "S7_KM.csv", index=False)
    estimates[fields].to_csv(out / "Maxstat_external.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser, "sensitivity")
    parser.add_argument(
        "--rscript", default="Rscript", help="Rscript for the TCGA derivation only."
    )
    args = parser.parse_args()
    if args.stage in ("develop", "all"):
        develop(args.root, args.file7, args.out, args.rscript)
    if args.stage in ("evaluate", "all"):
        evaluate(args.root, args.out)


if __name__ == "__main__":
    main()
