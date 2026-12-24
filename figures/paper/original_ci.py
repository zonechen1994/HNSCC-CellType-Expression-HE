"""Original figure helpers for internal fold summaries and HANCOCK HPV AUC only."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.chdir(os.environ.get("HNSC_ROOT", Path(__file__).resolve().parents[2]))

TRAIN_RUN = "run/TCGA_HNSC_oro_v2b"
HANCOCK_RUN = "run/HANCOCK"
HPV_TABLE = "run/TCGA_HNSC/driver_mutations.csv"
CACHE = "figures/paper/cache"
TOPK = 1000
NBOOT = 2000
SEED = 0
CTS = list(pd.read_csv(f"{TRAIN_RUN}/cell_types_file.csv")["cell_types"])


def dump(name, obj):
    with open(f"{CACHE}/{name}.json", "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print("  cached", name)


def t_ci(v):
    """mean +/- t(0.975, n-1) * sd/sqrt(n) over the fold replicates."""
    v = np.asarray(v, float)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return m, sd, m - h, m + h


def genes_of(ct):
    return list(pd.read_csv(f"{TRAIN_RUN}/breast_{ct}_gene_file.csv")["gene"])


def cheap():
    print("[cheap-1] per-fold full-gene + top-1000 median PCC (S2, Fig2a cross-check)")
    out = {}
    for ct in CTS:
        A = np.vstack(
            [
                np.loadtxt(f"{TRAIN_RUN}/results/{ct}_preds/result_{ik}_0/coef_slope.txt")[:, 1]
                for ik in range(5)
            ]
        )
        m = np.nanmean(A, 0)
        ok = np.isfinite(m)
        idx_top = np.argsort(-np.nan_to_num(m, nan=-9))[:TOPK]
        pf_full = [float(np.median(A[k, ok])) for k in range(5)]
        pf_top = [float(np.median(A[k, idx_top])) for k in range(5)]
        fm, fsd, flo, fhi = t_ci(pf_full)
        tm, tsd, tlo, thi = t_ci(pf_top)
        out[ct] = {
            "full_median": float(np.median(m[ok])),
            "full_per_fold": pf_full,
            "full_fold_mean": fm,
            "full_sd": fsd,
            "full_ci_lo": flo,
            "full_ci_hi": fhi,
            "top1000_median": float(np.median(m[idx_top])),
            "top1000_per_fold": pf_top,
            "top1000_fold_mean": tm,
            "top1000_sd": tsd,
            "top1000_ci_lo": tlo,
            "top1000_ci_hi": thi,
        }
        print(
            f"  {ct:12s} full={out[ct]['full_median']:.3f} ({flo:.3f}-{fhi:.3f})  "
            f"top1000={out[ct]['top1000_median']:.3f} ({tlo:.3f}-{thi:.3f})"
        )
    dump("expr_internal_folds_full", out)

    print("[cheap-2] per-fold abundance Spearman (Fig3a)")
    ab = {}
    per_fold = {ct: [] for ct in CTS}
    Ps, Ls = [], []
    for ik in range(5):
        d = f"{TRAIN_RUN}/results/cell_fraction_preds/result_{ik}_0"
        P = np.loadtxt(f"{d}/test_preds.txt")
        L = np.loadtxt(f"{d}/test_labels.txt")
        Ps.append(P)
        Ls.append(L)
        for i, ct in enumerate(CTS):
            per_fold[ct].append(float(stats.spearmanr(P[:, i], L[:, i]).correlation))
    P = np.vstack(Ps)
    L = np.vstack(Ls)
    for i, ct in enumerate(CTS):
        pooled = float(stats.spearmanr(P[:, i], L[:, i]).correlation)
        m, sd, lo, hi = t_ci(per_fold[ct])
        ab[ct] = {
            "pooled": pooled,
            "per_fold": per_fold[ct],
            "fold_mean": m,
            "sd": sd,
            "ci_lo": lo,
            "ci_hi": hi,
            "n_per_fold": int(Ps[0].shape[0]),
        }
        print(f"  {ct:12s} pooled={pooled:.3f}  fold CI {lo:.3f}-{hi:.3f}")
    dump("abundance_internal_folds", ab)


# Prediction helpers for HPV
def _apply_model(run, subdir, outdim, dev):
    import torch

    sys.path.insert(0, os.getcwd() + "/code/SLIDE_EX_code/SLIDE_EX_code/prediction")
    from model_MLP import MLP_regression

    sids, X = _feats(run)
    pr = np.zeros((len(X), outdim))
    for ik in range(5):
        mp = f"{TRAIN_RUN}/results/{subdir}/result_{ik}_0/model_trained.pth"
        m = MLP_regression(768, 768, outdim, 0.2, None)
        m.load_state_dict(torch.load(mp, map_location=dev))
        m.to(dev).eval()
        with torch.no_grad():
            pr += np.vstack([m(x.to(dev)).cpu().numpy() for x in X])
    return pr / 5, sids


_FC = {}


def _feats(run):
    import torch

    if run in _FC:
        return _FC[run]
    cf = np.load(f"{run}/features.pkl", allow_pickle=True)
    _FC[run] = (
        [f[0] for f in cf],
        [torch.tensor(np.asarray(f[1]), dtype=torch.float32) for f in cf],
    )
    return _FC[run]


def _s2c(run, z=None):
    m = pd.read_csv(f"{run}/metadata.csv")
    d = dict(zip(m["Slide.ID"], m["case"].astype(str)))
    return {k: (v.zfill(z) if z else v) for k, v in d.items()}


def hpv():
    """Bootstrap 95% CI of the per cell type external HANCOCK HPV AUC (Fig4b).

    Replays the exact classifier of fig_compute.py block 9 and bootstraps the
    external patients; the point AUC must reproduce cache/hpv_percell_auc.json.
    """
    import torch
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[hpv] device", dev)

    def ens():
        return VotingClassifier(
            [
                ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                ("rf", RandomForestClassifier(n_estimators=300, random_state=0)),
                ("svm", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
            ],
            voting="soft",
        )

    sp = np.load(f"{TRAIN_RUN}/splits/train_valid_test_idx.npz", allow_pickle=True)
    tcga_cases = pd.read_csv(f"{TRAIN_RUN}/metadata.csv")["case"].tolist()
    hpv_t = pd.read_csv(HPV_TABLE, index_col=0)["HPV"]
    hpv_h = (
        pd.read_csv(f"{HANCOCK_RUN}/hpv.csv", dtype={"case": str})
        .set_index("case")["hpv_p16"]
        .map({"positive": 1, "negative": 0})
    )

    def tcga_oof(ct):
        P, order = [], []
        for ik in range(5):
            d = f"{TRAIN_RUN}/results/{ct}_preds/result_{ik}_0"
            if not os.path.exists(f"{d}/test_preds.txt"):
                return None
            P.append(np.loadtxt(f"{d}/test_preds.txt"))
            order.extend(sp["test_idx"][ik].tolist())
        return pd.DataFrame(
            np.vstack(P), index=[tcga_cases[i] for i in order], columns=genes_of(ct)
        )

    out = {}
    for ct in CTS:
        Xt = tcga_oof(ct)
        if Xt is None:
            continue
        ct_t = [c for c in Xt.index if c in hpv_t.index]
        yt = hpv_t.loc[ct_t].values.astype(int)
        if yt.sum() < 8:
            continue
        Xtv = Xt.loc[ct_t].values
        pr, sids = _apply_model(HANCOCK_RUN, f"{ct}_preds", len(genes_of(ct)), dev)
        s2c = _s2c(HANCOCK_RUN, 3)
        Xh = (
            pd.DataFrame(pr, index=[str(s2c.get(s)).zfill(3) for s in sids], columns=genes_of(ct))
            .groupby(level=0)
            .mean()
        )
        ch = [c for c in Xh.index if c in hpv_h.index]
        if len(ch) < 20 or hpv_h.loc[ch].sum() < 5:
            continue
        ye = hpv_h.loc[ch].values.astype(int)
        pe = ens().fit(Xtv, yt).predict_proba(Xh.loc[ch].values)[:, 1]
        auc = float(roc_auc_score(ye, pe))
        rng = np.random.RandomState(SEED)
        n = len(ye)
        bs = []
        for _ in range(NBOOT):
            idx = rng.randint(0, n, n)
            if len(np.unique(ye[idx])) < 2:
                continue
            bs.append(roc_auc_score(ye[idx], pe[idx]))
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        out[ct] = {
            "auc": auc,
            "ci_lo": lo,
            "ci_hi": hi,
            "n": n,
            "n_pos": int(ye.sum()),
            "n_boot": len(bs),
            "seed": SEED,
        }
        print(f"  {ct:12s} ext AUC={auc:.3f}  bootstrap 95% CI {lo:.3f}-{hi:.3f}  (n={n})")
    dump("hpv_percell_ci", out)
