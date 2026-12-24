"""Inputs shared by the original and regularized baseline comparisons."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from validation_inputs import N_FOLDS


def pooled(directory):
    """Return one mean CTransPath vector per patient in slide-file order."""
    import torch

    slides = np.load(directory / "features.pkl", allow_pickle=True)
    ids = pd.Index([s[0] for s in slides])
    if not ids.is_unique:
        raise ValueError("Duplicate slide ID")
    if directory.name == "HANCOCK":
        patients = ids.str.extract(r"^PrimaryTumor_HE_(\d+)$", expand=False).str.zfill(3)
    else:
        table = pd.read_csv(directory / "metadata.csv", dtype=str).set_index("Slide.ID")
        if not table.index.is_unique:
            raise ValueError("Non-unique metadata")
        patients = pd.Index(table.loc[ids, "case"])
    if patients.hasnans:
        raise ValueError("Missing patient IDs")
    vectors = np.stack(
        [torch.as_tensor(np.asarray(v[1]), dtype=torch.float32).mean(0).numpy() for v in slides]
    )
    if vectors.shape != (len(ids), 768) or not np.isfinite(vectors).all():
        raise ValueError("Invalid features")
    return pd.DataFrame(vectors, index=patients).groupby(level=0, sort=False).mean()


def partitions(n):
    """Match outer fold k and inner fold zero in 06_make_splits.py."""
    for k, (dev, test) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=42).split(range(n))):
        fit, val = next(KFold(5, shuffle=True, random_state=43 + k).split(dev))
        yield dev[fit], dev[val], test


def saved_oof(train, task, n, truth=None):
    """Restore held-out estimates to the TCGA metadata order."""
    values = []
    for k, (_, _, test) in enumerate(partitions(n)):
        path = train / "results" / f"{task}_preds/result_{k}_0"
        pred = np.loadtxt(path / "test_preds.txt", ndmin=2)
        if truth is not None:
            np.testing.assert_allclose(
                np.loadtxt(path / "test_labels.txt", ndmin=2), truth[test], atol=1e-5, rtol=1e-5
            )
        if len(pred) != len(test):
            raise ValueError("Fold sizes do not match TCGA metadata")
        values.append((test, pred))
    order = np.concatenate([idx for idx, _ in values]).argsort()
    return np.vstack([v for _, v in values])[order]


def frozen_head(train, task, pooled_features):
    """Apply the five original heads to the same pooled inputs used by the comparator."""
    import torch
    from torch.nn.functional import linear

    x = torch.as_tensor(pooled_features.to_numpy(copy=True), dtype=torch.float32)
    total = None
    with torch.inference_mode():
        for k in range(N_FOLDS):
            file = train / "results" / f"{task}_preds/result_{k}_0/model_trained.pth"
            w = torch.load(file, map_location="cpu", weights_only=True)
            hidden = linear(x, w["layer0.0.weight"], w["layer0.0.bias"])
            pred = linear(hidden, w["layer1.weight"], w["layer1.bias"]).numpy()
            if total is None:
                total = np.zeros(pred.shape, dtype=float)
            total += pred / N_FOLDS
    return total
