"""TCGA panel selection and frozen H&E predictions for Figure 2."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HNSC_ROOT", Path(__file__).resolve().parents[1]))
TRAIN = Path("run/TCGA_HNSC_oro_v2b")
EXTERNAL = Path("run/CPTAC_HNSC")
PRIMARY = Path("deconv/bayesprism_oropharyngeal")
TOP_K = 1000
N_FOLDS = 5


def add_arguments(parser):
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory containing run/")
    parser.add_argument("--out", type=Path, default=Path("results/figure2"))
    parser.add_argument(
        "--stage",
        choices=["all", "develop", "evaluate"],
        default="all",
        help="Develop writes TCGA_locks.csv using only TCGA. Evaluate requires those locks.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Primary BayesPrism output directory containing theta.csv and Z_*.csv",
    )
    parser.add_argument(
        "--descriptive",
        action="store_true",
        help="Also calculate the original CPTAC-selected panels in a separate output file.",
    )


def gene_lists(train):
    cells = pd.read_csv(train / "cell_types_file.csv").cell_types
    if cells.isna().any() or not cells.is_unique or len(cells) != 8:
        raise ValueError("Expected the eight distinct cell types in training order")
    genes = {}
    for cell in cells:
        col = pd.read_csv(train / f"breast_{cell}_gene_file.csv", keep_default_na=False).gene
        if (col == "").any() or not col.is_unique:
            raise ValueError(f"Empty or duplicate gene in {cell}")
        genes[cell] = pd.Index(col)
    return genes


def rank_genes(names, folds, k=TOP_K):
    """Rank by the unweighted mean of the five held-out PCCs. Break ties by symbol."""
    scores = np.asarray(folds, dtype=float)
    if scores.shape != (N_FOLDS, len(names)) or not pd.Index(names).is_unique:
        raise ValueError("Expected five fold rows and one column per distinct gene")
    complete = np.isfinite(scores).all(axis=0)
    means = scores[:, complete].mean(axis=0)
    table = pd.DataFrame({"gene": np.asarray(names)[complete], "mean_test_PCC": means})
    if k < 1 or len(table) < k:
        raise ValueError("Insufficient genes with five finite TCGA test correlations")
    return (
        table.sort_values(["mean_test_PCC", "gene"], ascending=[False, True])
        .head(k)
        .reset_index(drop=True)
    )


def tcga_panels(train, genes):
    """This function only needs the TCGA training directory."""
    tables = []
    for cell, names in genes.items():
        folder = train / "results" / f"{cell}_preds"
        folds = [
            np.loadtxt(folder / f"result_{i}_0/coef_slope.txt", usecols=1) for i in range(N_FOLDS)
        ]
        table = rank_genes(names, folds)
        table["cell"] = cell
        table["rank"] = np.arange(1, len(table) + 1)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def prepare_panels(train, out, stage):
    """Validate the persisted gene lists against TCGA before opening CPTAC data."""
    genes = gene_lists(train)
    file = out / "TCGA_locks.csv"
    if stage == "evaluate" and not file.is_file():
        raise FileNotFoundError(f"Run --stage develop first to create {file}")
    expected = tcga_panels(train, genes)
    if stage != "evaluate" and not file.exists():
        out.mkdir(parents=True, exist_ok=True)
        expected.to_csv(file, index=False, mode="x")
    saved = pd.read_csv(file, keep_default_na=False, float_precision="round_trip")
    if not saved.equals(expected):
        raise ValueError("Saved panels differ from TCGA ranks. Choose a fresh output directory.")
    print(f"Verified {len(saved)} TCGA ranks in {file}", flush=True)
    panels = {ct: pd.Index(saved.loc[saved.cell == ct, "gene"]) for ct in genes}
    return genes, panels


def load_features(cohort):
    """Read trusted local CTransPath tiles and mean-pool within each slide."""
    import torch

    raw = np.load(cohort / "features.pkl", allow_pickle=True)
    ids = pd.Index([s[0] for s in raw])
    meta = pd.read_csv(cohort / "metadata.csv").set_index("Slide.ID")
    if not ids.is_unique or not meta.index.is_unique:
        raise ValueError("Duplicate slide ID")
    cases = meta.loc[ids, "case"]
    x = torch.stack([torch.as_tensor(np.asarray(s[1]), dtype=torch.float32).mean(0) for s in raw])
    if cases.isna().any() or x.shape != (len(ids), 768) or not torch.isfinite(x).all():
        raise ValueError("Incomplete metadata or invalid slide features")
    return x, cases.to_numpy()


def predict(train, features, task, names):
    """In evaluation mode the trained heads are affine and commute with tile averaging."""
    import torch
    from torch.nn.functional import linear

    x, patients = features
    total = np.zeros((len(x), len(names)), dtype=float)
    for k in range(N_FOLDS):
        folder = train / "results" / f"{task}_preds" / f"result_{k}_0"
        weights = torch.load(folder / "model_trained.pth", map_location="cpu", weights_only=True)
        with torch.inference_mode():
            hidden = linear(x, weights["layer0.0.weight"], weights["layer0.0.bias"])
            total += linear(hidden, weights["layer1.weight"], weights["layer1.bias"]).numpy()
    if not np.isfinite(total).all():
        raise ValueError(f"Non-finite {task} prediction")
    frame = pd.DataFrame(total / N_FOLDS, index=patients, columns=names)
    return frame.groupby(level=0, sort=True).mean()


def read_matrix(file, patients=None):
    frame = pd.read_csv(file, index_col=0)
    if frame.index.hasnans or not frame.index.is_unique:
        raise ValueError(f"Missing or duplicate patient ID in {file}")
    return frame if patients is None else frame.loc[patients]


def log_cpm(values):
    totals = values.sum(axis=1)
    if not np.isfinite(values).all().all() or (values < 0).any().any() or (totals <= 0).any():
        raise ValueError("Invalid RNA matrix or empty library")
    return np.log1p(values.div(totals, axis=0) * 1e6)


def rna_reference(folder, cell, patients):
    file = folder / ("Z_" + cell.replace(" ", "_") + ".csv")
    if not file.is_file():
        raise FileNotFoundError(f"{file} is missing. See docs/figure2.md for BayesPrism inputs.")
    return log_cpm(read_matrix(file, patients))
