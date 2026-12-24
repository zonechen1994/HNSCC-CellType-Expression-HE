"""Bounds, calibration and transfer of raw abundance scores (Additional file 7)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from survival_inputs import CELLS, tcga_predictions
from validation_inputs import EXTERNAL, PRIMARY, ROOT, TRAIN, read_matrix
from validation_stats import estimate


def inputs(root, file7):
    if file7 is not None:
        pairs = pd.read_excel(file7, "Patient_pairs")
        for name in ("TCGA_OOF", "CPTAC"):
            block = pairs.loc[pairs.cohort == name]
            data = block.pivot(index="patient", columns="cell", values=["score", "theta"]).loc[
                block.patient.unique()
            ]
            yield name, data.score[list(CELLS)], data.theta[list(CELLS)]
        return
    predictions = tcga_predictions(root)
    labels = predictions.copy()
    from baseline_inputs import partitions

    for i, (_, _, test) in enumerate(partitions(len(labels))):
        path = root / TRAIN / "results/cell_fraction_preds" / f"result_{i}_0/test_labels.txt"
        labels.iloc[test] = np.loadtxt(path)
    yield "TCGA_OOF", predictions, labels
    ext = root / EXTERNAL
    ref = read_matrix(ext / PRIMARY / "theta.csv")[list(CELLS)]
    yield "CPTAC", read_matrix(ext / "pred_abundance.csv").loc[ref.index, list(CELLS)], ref


def calibrated(x, y):
    """One row per patient sample. Regress the RNA estimate on the unmodified score."""
    a, b = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    ss = (a * a).sum(1)
    if (ss == 0).any():
        raise ValueError("Constant score in a calibration resample")
    slope = (a * b).sum(1) / ss
    return {
        "pred_mean": x.mean(1),
        "theta_mean": y.mean(1),
        "bias": (x - y).mean(1),
        "mae": np.abs(x - y).mean(1),
        "rmse": np.sqrt(((x - y) ** 2).mean(1)),
        "slope": slope,
        "intercept": y.mean(1) - slope * x.mean(1),
    }


def ranks(values):
    r = rankdata(values, axis=1)
    r -= r.mean(1, keepdims=True)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def run(root, out, file7):
    rows, sums, bins, intervals, transfer = [], [], [], [], []
    for cohort, raw, reference in inputs(root, file7):
        n = len(raw)
        if (
            not raw.index.equals(reference.index)
            or not raw.index.is_unique
            or not np.isfinite(raw).all().all()
            or (reference < 0).any().any()
            or not np.isfinite(reference).all().all()
            or not np.allclose(reference.sum(1), 1)
        ):
            raise ValueError("Invalid patient alignment or reference fractions")
        idx = np.vstack([np.arange(n), np.random.default_rng(42).integers(n, size=(2000, n))])
        total = raw.sum(1)
        sums.append(
            [
                cohort,
                n,
                raw.lt(0).any(axis=1).sum(),
                raw.gt(1).any(axis=1).sum(),
                total.mean(),
                total.min(),
                total.median(),
                total.max(),
                (total - 1).abs().mean(),
            ]
        )
        intervals.append(
            [
                cohort,
                "All eight",
                "Mean sum of scores",
                n,
                *estimate(total.to_numpy()[idx].mean(1)),
                len(idx) - 1,
            ]
        )
        for cell in raw.columns:
            a, b = raw[cell].to_numpy(), reference[cell].to_numpy()
            x, y = a[idx], b[idx]
            metrics = calibrated(x, y)
            row = {
                "cohort": cohort,
                "cell": cell,
                "n": n,
                "negative": (a < 0).sum(),
                "above_one": (a > 1).sum(),
                "min": a.min(),
                "max": a.max(),
            }
            for key, series in metrics.items():
                point, lo, hi = estimate(series)
                row[key] = point
                intervals.append([cohort, cell, key, n, point, lo, hi, len(idx) - 1])
                if key in ("intercept", "slope"):
                    row[key + "_lo"] = lo
                    row[key + "_hi"] = hi
            rows.append(row)
            groups = pd.qcut(a, 5, labels=False)
            for j in range(5):
                mask = groups == j
                bins.append([cohort, cell, j + 1, mask.sum(), a[mask].mean(), b[mask].mean()])
            if cohort == "CPTAC":
                transfer.append([cell, n, *estimate((ranks(x) * ranks(y)).sum(1)), len(idx) - 1])
    out.mkdir(exist_ok=True, parents=True)
    limits = ["95% CI low", "95% CI high", "Patient resamples"]
    tables = {
        "Bounds_and_calibration": pd.DataFrame(rows),
        "Patient_sums": pd.DataFrame(
            sums,
            columns=[
                "cohort",
                "n",
                "any_negative",
                "any_above_one",
                "mean_sum",
                "min_sum",
                "median_sum",
                "max_sum",
                "mean_abs_sum_error",
            ],
        ),
        "Quintiles": pd.DataFrame(
            bins, columns=["cohort", "cell", "quintile", "n", "score", "theta"]
        ),
        "Calibration_CIs": pd.DataFrame(
            intervals, columns=["Cohort", "Cell type", "Measure", "Patients", "Estimate", *limits]
        ),
        "Transfer_CIs": pd.DataFrame(
            transfer, columns=["Cell type", "Patients", "Spearman rho", *limits]
        ),
    }
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    print(tables["Patient_sums"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("results/baselines"))
    parser.add_argument("--file7", type=Path, help="Use only Patient_pairs from Additional file 7")
    args = parser.parse_args()
    run(args.root, args.out, args.file7)
