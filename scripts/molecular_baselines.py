"""Recompute the paired ridge comparison in Additional file 8 from the saved features.

Fit the regularized comparator on TCGA inner training sets and select its
penalties on TCGA validation sets. Use the same held-out cases as the original.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from baseline_inputs import frozen_head, partitions, pooled, saved_oof
from sklearn.preprocessing import StandardScaler
from validation_inputs import (
    EXTERNAL,
    PRIMARY,
    ROOT,
    TRAIN,
    gene_lists,
    read_matrix,
    rna_reference,
)


def paired_pcc(x, y):
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    d = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    return np.divide((a * b).sum(axis=0), d, where=d > 0, out=np.full(len(d), np.nan))


def fit_ridge(x, y, validation, target):
    """Compute the dual ridge solution using the training-fold kernel eigensystem."""
    scale = StandardScaler().fit(x)
    tx = scale.transform(x)
    eig, u = np.linalg.eigh(tx @ tx.T)

    def project(inp):
        return (scale.transform(inp) @ tx.T) @ u

    mean = y.mean(0)
    rhs = u.T @ (y - mean)
    grid = x.shape[1] * np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    val = project(validation)

    def coef(alpha):
        return rhs / (eig[:, None] + alpha)

    scores = np.array([np.nanmean(paired_pcc(target, val @ coef(alpha) + mean)) for alpha in grid])
    if not np.isfinite(scores).all():
        raise ValueError("Invalid validation correlations")
    j = int(np.argmax(scores))
    weights = coef(grid[j])

    def predict(values):
        return project(values) @ weights + mean

    return predict, grid[j], scores[j]


def patient_draws(groups):
    rng = np.random.default_rng(42)
    counts = np.zeros((1000, len(groups)))
    for k in np.unique(groups):
        ids = np.flatnonzero(groups == k)
        n = len(ids)
        counts[:, ids] = rng.multinomial(n, np.full(n, 1 / n), size=len(counts))
    return counts


def paired_bootstrap(arrays, weights, abundance):
    """Weighted Pearson r equals the r computed on repeated patient rows."""
    n = len(arrays[0])
    # Translating by the median leaves the correlations unchanged. For sparse
    # targets with a point mass at zero, this preserves exact zero variance.
    y, a, b = (x - np.median(x, axis=0) for x in arrays)
    products = (y * y, a * a, b * b, y * a, y * b)
    result = []
    n_common = []
    for w in np.array_split(weights, 20):
        sy, sa, sb = (w @ v for v in (y, a, b))
        yy, aa, bb, ya, yb = (w @ v for v in products)
        vy, va, vb = yy - sy * sy / n, aa - sa * sa / n, bb - sb * sb / n
        use = (vy > 0) & (va > 0) & (vb > 0)
        # Exclude a gene from both medians if constant for either head
        # or the reference in that resample. No other gene can enter.
        for variance, sumsquares in ((vy, yy), (va, aa), (vb, bb)):
            assert not np.any((sumsquares > 0) & (variance < 1e-10 * sumsquares))
        n_common.extend(use.sum(axis=1))
        if abundance:
            assert use.all()

        def r(xy, sx, vx):
            r = np.full(xy.shape, np.nan)
            np.divide(xy - sx * sy / n, np.sqrt(np.maximum(0, vx * vy)), out=r, where=use)
            assert np.nanmax(np.abs(r)) <= 1 + 1e-9
            return r if abundance else np.nanmedian(r, axis=1, keepdims=True)

        r0, r1 = r(ya, sa, va), r(yb, sb, vb)
        result.append(np.stack([r0, r1, r1 - r0], axis=2))
    res = np.concatenate(result)
    if not np.isfinite(res).all() or len(res) != len(weights):
        raise ValueError("Invalid bootstrap results")
    return res, np.asarray(n_common)


def estimates(task, cohort, arrays, counts, cells):
    ab = task == "abundance"
    y, a, b = arrays
    r0, r1 = paired_pcc(a, y), paired_pcc(b, y)
    if not ab:
        r0, r1 = np.atleast_1d(np.median(r0)), np.atleast_1d(np.median(r1))
    boot, n = paired_bootstrap(arrays, counts, ab)
    rows = []
    for j, ct in enumerate(cells if ab else [task]):
        target = "abundance" if ab else "expression"
        row = dict(
            cohort=cohort,
            target=target,
            cell=ct,
            patients=len(y),
            n_targets=1 if ab else y.shape[1],
        )
        for col, key, point in [
            (0, "original", r0[j]),
            (1, "ridge", r1[j]),
            (2, "delta", r1[j] - r0[j]),
        ]:
            lo, hi = np.quantile(boot[:, j, col], [0.025, 0.975])
            row[key] = point
            row[key + "_lo"] = lo
            row[key + "_hi"] = hi
        row.update(
            resamples=len(boot),
            min_targets=1 if ab else int(n.min()),
            max_targets=1 if ab else int(n.max()),
        )
        rows.append(row)
    return rows


def run(root, out, reference=None):
    train, cohort = root / TRAIN, root / EXTERNAL
    genes = gene_lists(train)
    cells = list(genes)
    development = pooled(train)
    x = development.to_numpy(dtype=float)
    directory = reference or cohort / PRIMARY
    theta = read_matrix(directory / "theta.csv")[cells]
    external = pooled(cohort).loc[theta.index]
    order = external.index.argsort()
    splits = list(partitions(len(x)))
    group = np.empty(len(x), int)
    for k, (_, _, test) in enumerate(splits):
        group[test] = k
    draws = {"TCGA_OOF": patient_draws(group), "CPTAC": patient_draws(np.zeros(len(external)))}
    out.mkdir(parents=True, exist_ok=True)
    rows, tuning = [], []
    for task in ["abundance", *cells]:
        ab = task == "abundance"
        folder = "cell_fraction" if ab else task
        cols = cells if ab else genes[task]
        name = "breast_cell_frac_merged.pkl" if ab else f"breast_{task}_log_exp_merged.pkl"
        targets = pd.read_pickle(train / name)[cols]
        if not development.index.equals(targets.index):
            raise ValueError("TCGA features and labels use different patient order")
        y = targets.to_numpy(float)
        orig = saved_oof(train, folder, len(x), y)
        ridge = np.empty_like(y)
        external_ridge = np.zeros((len(external), len(cols)))
        for k, (tr, val, test) in enumerate(splits):
            predict, alpha, score = fit_ridge(x[tr], y[tr], x[val], y[val])
            tuning.append({"task": task, "fold": k, "alpha": alpha, "validation_mean_pcc": score})
            ridge[test] = predict(x[test])
            external_ridge += predict(external.to_numpy()) / len(splits)
        external_orig = frozen_head(train, folder, external)
        labels = theta if ab else rna_reference(directory, task, external.index)
        common = pd.Index(cols).intersection(labels.columns)
        locs = pd.Index(cols).get_indexer(common)
        test_arrays = (
            labels[common].to_numpy()[order],
            external_orig[order][:, locs],
            external_ridge[order][:, locs],
        )
        for cohort_name, arrays in [("TCGA_OOF", (y, orig, ridge)), ("CPTAC", test_arrays)]:
            yt, a, b = arrays
            valid = np.isfinite(paired_pcc(yt, a)) & np.isfinite(paired_pcc(yt, b))
            if ab and not valid.all():
                raise ValueError("Non-evaluable abundance prediction")
            aligned = tuple(np.ascontiguousarray(v[:, valid]) for v in arrays)
            rows.extend(estimates(task, cohort_name, aligned, draws[cohort_name], cells))
        print("Completed", task, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / "Molecular_CIs.csv", index=False)
    result[["cohort", "target", "cell", "n_targets", "ridge", "original"]].to_csv(
        out / "Molecular.csv", index=False
    )
    pd.DataFrame(tuning).to_csv(out / "Ridge_tuning.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("results/baselines"))
    parser.add_argument("--reference", type=Path, help="CPTAC BayesPrism reference directory")
    args = parser.parse_args()
    if np.__version__.startswith("1."):
        # Some archived pickle arrays were saved with NumPy 2.
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    run(args.root, args.out, args.reference)
