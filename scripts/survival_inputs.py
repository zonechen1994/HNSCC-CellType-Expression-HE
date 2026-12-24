"""Patient-level inputs shared by the OS analyses. All paths are local."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

CELLS = (
    "Malignant",
    "B cell",
    "Dendritic",
    "Endothelial",
    "Fibroblast",
    "Macrophage",
    "Mast",
    "T cell",
)
COMMON = ["age", "sex", "pT", "pN"]
ADJUST = {"TCGA": ["age", "sex", "stage"], "HANCOCK": COMMON}
TCGA_DIR = "TCGA_HNSC_oro_v2b"
OS = ["time_days", "event"]


def arguments(parser, output):
    base = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.getenv("HNSC_ROOT", base)),
        help="Project containing run/ and the clinical CSV files.",
    )
    parser.add_argument(
        "--file7",
        type=Path,
        help="Additional file 7, Patient_pairs sheet. "
        "Without it, use the original five test_preds.txt files.",
    )
    parser.add_argument("--out", type=Path, default=Path("results/survival") / output)
    parser.add_argument(
        "--stage",
        choices=("develop", "evaluate", "all"),
        default="all",
        help="Develop on TCGA only, evaluate a saved lock on HANCOCK, or run both.",
    )


def patient_ids(values, hancock=False):
    keys = pd.Index(values, dtype="string", name="case").str.strip()
    if keys.isna().any() or (keys == "").any():
        raise ValueError("Missing patient ID")
    if hancock:
        keys = keys.str.zfill(3)
    if not keys.is_unique:
        raise ValueError("Duplicate patient ID after normalization")
    return keys


def indexed(path, hancock=False):
    frame = pd.read_csv(path, index_col=0)
    frame.index = patient_ids(frame.index, hancock)
    return frame


def scores(frame):
    # Raw unconstrained model outputs, including negative scores.
    d = frame.loc[:, list(CELLS)].astype(float)
    if d.empty or not d.index.is_unique or not np.isfinite(d.to_numpy()).all():
        raise ValueError("Expected a finite eight-score vector for each unique patient")
    return d


def tcga_predictions(root, file7=None):
    """Restore metadata order before linking any TCGA outcomes."""
    directory = root / "run" / TCGA_DIR
    ids = patient_ids(pd.read_csv(directory / "metadata.csv", dtype=str)["case"])
    cells = pd.read_csv(directory / "cell_types_file.csv")["cell_types"].tolist()
    if cells != list(CELLS):
        raise ValueError("Unexpected target order in cell_types_file.csv")
    # Match 06_make_splits.py without requiring a pickled split file.
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    pred = pd.DataFrame(index=ids, columns=cells, dtype=float)
    if file7 is not None:
        pairs = pd.read_excel(
            file7,
            sheet_name="Patient_pairs",
            usecols=["cohort", "patient", "cell", "score", "fold"],
        )
        pairs = pairs.loc[pairs.cohort.eq("TCGA_OOF")]
        if set(pairs["patient"]) != set(ids) or set(pairs["cell"]) != set(cells):
            raise ValueError("TCGA_OOF patients or cell types do not match the metadata")
        pred = pairs.pivot(index="patient", columns="cell", values="score").loc[ids, cells]
        assignment = pairs.pivot(index="patient", columns="cell", values="fold").loc[ids, cells]
        pred.index = ids
    for k, (_, held_out) in enumerate(folds.split(ids)):
        if file7 is not None:
            if not assignment.iloc[held_out].eq(k).to_numpy().all():
                raise ValueError(f"Patient fold mismatch in TCGA fold {k}")
        else:
            path = directory / "results/cell_fraction_preds" / f"result_{k}_0" / "test_preds.txt"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path}. Supply --file7 or unpack the fold outputs."
                )
            values = np.loadtxt(path, ndmin=2)
            if values.shape != (len(held_out), len(cells)):
                raise ValueError(f"Incorrect prediction dimensions for TCGA fold {k}")
            pred.iloc[held_out] = values
    return scores(pred)


def tcga_clinical(root):
    d = indexed(root / "run/TCGA_HNSC/clinical.csv")
    return pd.DataFrame(
        {
            "age": d["AGE"],
            "sex": d["SEX"].map({"Male": 1, "Female": 0}),
            "stage": d["AJCC_PATHOLOGIC_TUMOR_STAGE"].map(
                {
                    "STAGE I": 1,
                    "STAGE II": 2,
                    "STAGE III": 3,
                    "STAGE IV": 4,
                    "STAGE IVA": 4,
                    "STAGE IVB": 4,
                    "STAGE IVC": 4,
                }
            ),
            "pT": d["PATH_T_STAGE"].str.extract(r"^T([0-4])[ABC]?$", expand=False),
            "pN": d["PATH_N_STAGE"].str.extract(r"^N([0-3])[ABC]?$", expand=False),
            "hpv": d["SUBTYPE"].map({"HNSC_HPV+": 1, "HNSC_HPV-": 0}),
        }
    )


def link(pred, survival, clinical):
    frame = scores(pred).join(survival[OS], how="inner", validate="one_to_one")
    frame = frame.join(clinical, validate="one_to_one").apply(pd.to_numeric, errors="raise")
    if (
        frame.empty
        or not np.isfinite(frame.time_days).all()
        or not frame.time_days.gt(0).all()
        or not frame.event.isin([0, 1]).all()
    ):
        raise ValueError("Expected matched patients with positive follow-up and a binary event")
    return frame


def tcga(root, pred):
    return link(pred, indexed(root / "run" / TCGA_DIR / "survival.csv"), tcga_clinical(root))


def hancock(root):
    directory = root / "run/HANCOCK"
    clinical = indexed(directory / "clinical.csv", True).rename(columns={"hpv_p16": "hpv"})
    return link(
        indexed(directory / "pred_abundance.csv", True),
        indexed(directory / "survival.csv", True),
        clinical[COMMON + ["hpv"]],
    )
