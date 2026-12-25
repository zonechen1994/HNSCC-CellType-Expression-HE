"""Overall survival per TCGA SD of each continuous image-derived abundance score.

Develop fixes the score scale and prediction coefficients using TCGA only.
Evaluate estimates associations locally and evaluates the frozen risk models
in HANCOCK. No thresholds enter the primary analysis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from make_table2_uni_multi import table2
from survival_inputs import (
    CELLS,
    COMMON,
    arguments,
    hancock,
    patient_ids,
    scores,
    tcga,
    tcga_predictions,
)
from survival_models import associations, fit

LOCK = "tcga_continuous.json"
DRAWS = 1000
SEED = 42


def scale_from_oof(pred):
    """Use every out-of-fold score, including patients without a survival record."""
    raw = scores(pred)
    sd = raw.std(ddof=0)
    if not (sd > 0).all():
        raise ValueError("Each TCGA score must have a positive standard deviation")
    return {"mean": raw.mean().to_dict(), "sd": sd.to_dict()}


def standardize(data, scale):
    raw = scores(data)
    mean = pd.Series(scale["mean"]).loc[list(CELLS)]
    sd = pd.Series(scale["sd"]).loc[list(CELLS)]
    if not np.isfinite([mean, sd]).all() or not sd.gt(0).all():
        raise ValueError("Invalid TCGA scale")
    return (raw - mean) / sd


def develop(root, file7, out):
    pred = tcga_predictions(root, file7)
    scale = scale_from_oof(pred)
    data = tcga(root, pred)
    z = standardize(data, scale)
    cox, ph = associations(data, z, "TCGA", "continuous")

    # Prediction uses the same clinical predictors in both cohorts. Table 2
    # estimates a different quantity, using cohort-specific adjustment.
    train = data.dropna(subset=COMMON)
    coefficients = {"clinical": fit(train, COMMON).params_.to_dict()}
    for cell in CELLS:
        frame = train.assign(score=z.loc[train.index, cell])
        coefficients[cell] = fit(frame, COMMON + ["score"]).params_.to_dict()
    lock = {
        "version": 1,
        "source": "TCGA",
        "n_oof": len(pred),
        "n_train": len(train),
        "events_train": int(train.event.sum()),
        "scale": scale,
        "coefficients": coefficients,
    }
    out.mkdir(exist_ok=True, parents=True)
    cox.to_csv(out / "TCGA_Cox.csv", index=False)
    ph.to_csv(out / "TCGA_PH.csv", index=False)
    pd.DataFrame(scale).to_csv(out / "TCGA_scale.csv", index_label="cell")
    (out / LOCK).write_text(json.dumps(lock, indent=2, allow_nan=False) + "\n")


def risk_scores(external, z, coefficients):
    """Apply fixed TCGA linear predictors. Cox centering does not change ranks."""
    risks = {}
    for key in ("clinical", *CELLS):
        fields = COMMON if key == "clinical" else COMMON + ["score"]
        beta = pd.Series(coefficients[key])
        if set(beta.index) != set(fields) or not np.isfinite(beta).all():
            raise ValueError(f"Invalid coefficients for {key}")
        x = external[COMMON].copy()
        if key != "clinical":
            x["score"] = z.loc[x.index, key]
        risks[key] = x[fields].to_numpy() @ beta[fields].to_numpy()
    return risks


def absolute_order(ids, file8):
    # Only the identifiers are needed to reproduce the published resampling order.
    if file8 is None:
        return np.arange(len(ids))
    cases = pd.read_excel(file8, sheet_name="OS_scores", usecols=["case"], dtype=str)
    order = patient_ids(cases["case"], hancock=True)
    if set(ids) != set(order):
        raise ValueError("Additional file 8 does not match the external complete cases")
    return ids.get_indexer(order)


def concordance(data, z, lock, file8, draws=DRAWS):
    """Paired patient bootstrap with fixed predictions, matching Additional file 5."""
    test = data.dropna(subset=COMMON)
    risks = risk_scores(test, z, lock["coefficients"])
    t, e = test.time_days.to_numpy(), test.event.to_numpy()
    order = absolute_order(test.index, file8)
    sample = np.random.default_rng(SEED).integers(len(test), size=(draws, len(test)))
    absolute = order[sample]
    same_order = np.array_equal(order, np.arange(len(test)))

    def estimate(risk):
        survival = -risk
        point = concordance_index(t, survival, e)

        def resample(indices):
            return np.array([concordance_index(t[i], survival[i], e[i]) for i in indices])

        paired = resample(sample)
        values = paired if same_order else resample(absolute)
        return point, paired, np.quantile(values, [0.025, 0.975])

    base, baseline, base_ci = estimate(risks["clinical"])
    contrasts, intervals = [], []
    for cell in CELLS:
        value, boot, ci = estimate(risks[cell])
        lo, hi = np.quantile(boot - baseline, [0.025, 0.975])
        contrasts.append(
            {
                "cell": cell,
                "n_train": lock["n_train"],
                "events_train": lock["events_train"],
                "n_external": len(test),
                "events_external": int(e.sum()),
                "clinical": base,
                "augmented": value,
                "delta": value - base,
                "lo": lo,
                "hi": hi,
            }
        )
        intervals.append([cell, len(test), base, *base_ci, value, *ci, value - base, lo, hi])
    columns = [
        "Added score",
        "Patients",
        "Clinical C-index",
        "Clinical 95% CI low",
        "Clinical 95% CI high",
        "Augmented C-index",
        "Augmented 95% CI low",
        "Augmented 95% CI high",
        "Change in C-index",
        "Change 95% CI low",
        "Change 95% CI high",
    ]
    return pd.DataFrame(contrasts), pd.DataFrame(intervals, columns=columns)


def evaluate(root, out, file8=None):
    lock = json.loads((out / LOCK).read_text())
    if lock["source"] != "TCGA" or lock["version"] != 1:
        raise ValueError("A valid TCGA development file is required")
    data = hancock(root)
    z = standardize(data, lock["scale"])
    external, ph = associations(data, z, "HANCOCK", "continuous")
    combined = pd.concat([pd.read_csv(out / "TCGA_Cox.csv"), external], ignore_index=True)
    diagnostics = pd.concat([pd.read_csv(out / "TCGA_PH.csv"), ph], ignore_index=True)
    table = table2(combined)
    print(table.to_string(), flush=True)
    if file8 is None:
        print(
            "Absolute C intervals use prediction order. Supply --file8 for the published "
            "OS_scores order. Paired differences use prediction order in both cases.",
            flush=True,
        )
    differences, limits = concordance(data, z, lock, file8)
    combined.to_csv(out / "Cox.csv", index=False)
    diagnostics.to_csv(out / "PH.csv", index=False)
    table.to_csv(out / "Table2.csv")
    differences.to_csv(out / "C_index.csv", index=False)
    limits.to_csv(out / "C_index_CIs.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser, "primary")
    parser.add_argument(
        "--file8",
        type=Path,
        help="Additional file 8, OS_scores patient order for absolute C intervals.",
    )
    args = parser.parse_args()
    if args.stage in ("develop", "all"):
        develop(args.root, args.file7, args.out)
    if args.stage in ("evaluate", "all"):
        evaluate(args.root, args.out, args.file8)


if __name__ == "__main__":
    main()
