"""Secondary binary analyses using numerical thresholds fixed in TCGA."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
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


def develop(root, file7, out, maxstat, rscript):
    pred = tcga_predictions(root, file7)
    data = tcga(root, pred)
    scale = pd.DataFrame({"mean": pred.mean(), "sd": pred.std(ddof=0), "median": pred.median()})
    threshold = scale["median"].to_dict()
    summary, _ = associations(data, high_group(data, threshold), "TCGA", "median")
    lock = {"source": "TCGA", "version": 1, "median": threshold, "n_oof": len(pred)}
    out.mkdir(exist_ok=True, parents=True)
    if maxstat:
        cut = tcga_cutpoints(data, rscript)
        lock["maxstat"] = cut.cutpoint.to_dict()
        cut.to_csv(out / "Maxstat_thresholds.csv")
    scale.to_csv(out / "Median_scale.csv", index_label="cell")
    summary.to_csv(out / "TCGA_median.csv", index=False)
    (out / LOCK).write_text(json.dumps(lock, indent=2, allow_nan=False) + "\n")


def evaluate(root, out, require_maxstat=False):
    lock = json.loads((out / LOCK).read_text())
    if lock["source"] != "TCGA" or lock["version"] != 1:
        raise ValueError("Expected a frozen TCGA threshold file")
    if require_maxstat and "maxstat" not in lock:
        raise ValueError("Maxstat requires a TCGA development run with --maxstat")
    data = hancock(root)
    external, _ = associations(data, high_group(data, lock["median"]), "HANCOCK", "median")
    combined = pd.concat([pd.read_csv(out / "TCGA_median.csv"), external], ignore_index=True)
    combined.to_csv(out / "Cox_median.csv", index=False)
    if "maxstat" in lock:
        groups = high_group(data, lock["maxstat"])
        estimates, _ = associations(data, groups, "HANCOCK", "maxstat")
        estimates = estimates.drop(columns=["cohort", "mode"]).rename(
            columns={"n_high": "high", "HR": "hr", "q_within_8": "q"}
        )
        fields = ["cell", "model", "n", "events", "high", "events_high", "hr", "lo", "hi", "p", "q"]
        estimates[fields].to_csv(out / "Maxstat_external.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser, "sensitivity")
    parser.add_argument(
        "--maxstat",
        action="store_true",
        help="Also estimate TCGA-only maximally selected log-rank cutpoints.",
    )
    parser.add_argument("--rscript", default="Rscript", help="Rscript executable for --maxstat.")
    args = parser.parse_args()
    if args.stage in ("develop", "all"):
        develop(args.root, args.file7, args.out, args.maxstat, args.rscript)
    if args.stage in ("evaluate", "all"):
        evaluate(args.root, args.out, args.maxstat)


if __name__ == "__main__":
    main()
