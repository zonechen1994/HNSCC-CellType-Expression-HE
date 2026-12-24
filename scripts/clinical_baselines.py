"""Additional file 8. Direct CTransPath versus predicted profiles or abundance scores.

HPV labels in TCGA train the classifiers evaluated against HANCOCK p16.
All survival tuning uses TCGA only. No grouping or cutoff is needed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from baseline_inputs import frozen_head, partitions, pooled, saved_oof
from lifelines.utils import concordance_index
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from survival_inputs import (
    CELLS,
    COMMON,
    hancock,
    indexed,
    tcga,
    tcga_clinical,
    tcga_predictions,
)
from validation_inputs import ROOT, TRAIN


def voter():
    return VotingClassifier(
        [
            ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
            ("rf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=3)),
            ("svm", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
        ],
        voting="soft",
    )


def hpv(root, development, external):
    lab = tcga_clinical(root).hpv.dropna()
    p16 = (
        indexed(root / "run/HANCOCK/hpv.csv", True)
        .hpv_p16.map({"positive": 1, "negative": 0})
        .dropna()
    )
    order = np.concatenate([t for _, _, t in partitions(len(development))])
    patients = development.index[order].intersection(lab.index, sort=False)
    ids = external.index.sort_values().intersection(p16.index, sort=False)
    idx = development.index.get_indexer(patients)
    y = lab.loc[patients].astype(int).values
    direct = (
        voter()
        .fit(development.loc[patients].values, y)
        .predict_proba(external.loc[ids].values)[:, 1]
    )
    scores = []
    for task in CELLS:
        print("HPV", task, flush=True)
        x = saved_oof(root / TRAIN, task, len(development))
        model = voter().fit(x[idx], y)
        test = frozen_head(root / TRAIN, task, external.loc[ids])
        scores.append(model.predict_proba(test)[:, 1])
    return pd.DataFrame(
        {"label": p16.loc[ids], "direct": direct, "molecular": np.mean(scores, axis=0)}, index=ids
    )


def concordance(time, event, risk):
    return concordance_index(time, -risk, event)


# Breslow partial likelihood with L2 regularization; grouped event times handle ties.
def risk(train, test, time, event, lam, pfree=0):
    sc = StandardScaler().fit(train)
    x = sc.transform(train)
    z = sc.transform(test)
    idx = np.argsort(-time, kind="stable")
    x = x[idx]
    tt = time[idx]
    ev = event[idx]
    ends = np.r_[np.flatnonzero(np.diff(tt)), len(tt) - 1]
    ds = np.add.reduceat(ev, np.r_[0, ends[:-1] + 1])
    evt = x[ev.astype(bool)].sum(axis=0)
    penalty = np.full(x.shape[1], lam)
    penalty[:pfree] = 0

    def fun(beta):
        eta = x @ beta
        shift = eta.max()
        e = np.exp(eta - shift)
        den = np.cumsum(e)[ends]
        loss = (ds @ (np.log(den) + shift) - evt @ beta) / ev.sum() + 0.5 * (
            (beta * beta) @ penalty
        )
        v = np.zeros(len(ev))
        v[ends] = ds / den
        ww = np.cumsum(v[::-1])[::-1] * e
        grad = (x.T @ ww - evt) / ev.sum() + penalty * beta
        return loss, grad

    fit = minimize(
        fun,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-11},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return z @ fit.x


def fit_cox(name, xt, xh, free, tm, ev):
    x = xt.to_numpy(dtype=float)
    z = xh.to_numpy(dtype=float)

    grid = [0.01, 0.1, 1.0, 10.0] if name != "clinical" else [0.0]
    scores = []
    for lam in grid:
        vals = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(x, ev):
            pred = risk(x[tr], x[va], tm[tr], ev[tr], lam, free)
            vals.append(concordance(tm[va], ev[va], pred))
        scores.append(np.mean(vals))
    j = int(np.argmax(scores))
    prediction = risk(x, z, tm, ev, grid[j], free)
    return prediction, dict(model=name, penalty=grid[j], development_cv_C=scores[j])


def os_scores(root, development, external):
    dev = tcga(root, tcga_predictions(root)).reindex(development.index)
    ext = hancock(root).reindex(external.index)
    complete = COMMON + ["time_days", "event", *CELLS]
    dev = dev.dropna(subset=complete)
    ext = ext.dropna(subset=complete)
    scores = ext[["time_days", "event"]].copy()
    fitted = []

    def add(name, a, b, nclinical=0):
        scores[name], params = fit_cox(
            name, a, b, nclinical, dev.time_days.values, dev.event.values
        )
        fitted.append(params)

    add("clinical", dev[COMMON], ext[COMMON], len(COMMON))
    for name, xt, xh in [
        ("direct", development, external),
        ("abundance", dev[list(CELLS)], ext[list(CELLS)]),
    ]:
        a, b = xt.loc[dev.index], xh.loc[ext.index]
        add(name, a, b)
        add(
            "clinical_" + name,
            pd.concat([dev[COMMON], a], axis=1),
            pd.concat([ext[COMMON], b], axis=1),
            len(COMMON),
        )
    return scores, pd.DataFrame(fitted)


def summary(table, cols, score, endpoint, contrasts):
    rng = np.random.default_rng(42)
    idx = np.arange(len(table))

    def metric(i):
        return np.array([score(i, table[k].to_numpy()[i]) for k in cols])

    est = metric(idx)
    bs = np.stack([metric(rng.choice(idx, len(table), replace=True)) for _ in range(1000)])

    def row(label, v, b):
        lo, hi = np.quantile(b, [0.025, 0.975])
        return {
            "endpoint": endpoint,
            "comparison": label,
            "n": len(table),
            "estimate": v,
            "lo": lo,
            "hi": hi,
        }

    result = [row(k, est[j], bs[:, j]) for j, k in enumerate(cols)]
    for a, b in contrasts:
        j, k = cols.index(a), cols.index(b)
        result.append(row(a + " minus " + b, est[j] - est[k], bs[:, j] - bs[:, k]))
    return result


def run(root, out):
    development = pooled(root / TRAIN)
    external = pooled(root / "run/HANCOCK")
    if not development.index.equals(pd.Index(pd.read_csv(root / TRAIN / "metadata.csv").case)):
        raise ValueError("Mismatch between TCGA features and fold order")
    out.mkdir(parents=True, exist_ok=True)
    survival, params = os_scores(root, development, external)
    params.to_csv(out / "Cox_tuning.csv", index=False)
    classification = hpv(root, development, external)
    metrics(survival, classification, out / "Clinical_refit.csv")


def frozen(file8, out):
    """Recompute study metrics and paired intervals from the archived predictions only."""
    survival = pd.read_excel(file8, "OS_scores", index_col="case")
    classification = pd.read_excel(file8, "HPV_scores", index_col="case")
    for table in (survival, classification):
        if table.index.hasnans or not table.index.is_unique or not np.isfinite(table).all().all():
            raise ValueError("Patient scores must be complete with unique IDs")
    out.mkdir(parents=True, exist_ok=True)
    metrics(survival, classification, out / "External_clinical.csv")


def metrics(survival, classification, output):
    cols = ["clinical", "direct", "clinical_direct", "abundance", "clinical_abundance"]
    rows = summary(
        survival,
        cols,
        lambda i, r: concordance(survival.time_days.values[i], survival.event.values[i], r),
        "OS_Cindex",
        [
            ("direct", "abundance"),
            ("clinical_direct", "clinical_abundance"),
            ("clinical_direct", "clinical"),
            ("clinical_abundance", "clinical"),
        ],
    )
    rows += summary(
        classification,
        ["direct", "molecular"],
        lambda i, r: roc_auc_score(classification.label.values[i], r),
        "HPV_AUC",
        [("direct", "molecular")],
    )
    results = pd.DataFrame(rows)
    results.to_csv(output, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("results/baselines"))
    parser.add_argument(
        "--file8",
        type=Path,
        help="Recompute intervals from saved OS_scores and HPV_scores instead of fitting models",
    )
    args = parser.parse_args()
    if args.file8:
        frozen(args.file8, args.out)
    else:
        run(args.root, args.out)
