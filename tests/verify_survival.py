"""Compare aggregate survival outputs and optionally refit the CPTAC models."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prognosis_supplementary import TCGA_CUTOFFS
from survival_inputs import CELLS, indexed, scores
from survival_models import fit


def compare(expected, observed, keys, label):
    reference = expected.set_index(keys, verify_integrity=True).sort_index()
    result = observed.set_index(keys, verify_integrity=True).sort_index()
    if not reference.index.equals(result.index) or set(result.columns) != set(reference.columns):
        raise AssertionError(f"{label}: missing or unexpected rows or columns")
    for column in reference:
        np.testing.assert_allclose(
            result[column].astype(float),
            reference[column].astype(float),
            atol=1e-9,
            rtol=1e-7,
            equal_nan=True,
            err_msg=f"{label}, column {column}",
        )
    print(f"{label}: {len(reference)} rows matched")


def verify_s4(root, file4, results):
    primary = pd.read_csv(results / "primary/Cox.csv")
    raw = primary.loc[primary.model.eq("unadjusted")].drop(columns=["ph_score", "ph_any_bonf"])
    compare(
        pd.read_excel(file4, sheet_name="SFig4a_unadjusted"),
        raw,
        ["cohort", "cell", "mode", "model"],
        "Supplementary Figure 4a",
    )
    cohort = root / "run/CPTAC_HNSC"
    fractions = scores(indexed(cohort / "deconv/bayesprism_oropharyngeal/theta.csv"))
    data = fractions.join(indexed(cohort / "survival.csv"), how="inner", validate="one_to_one")
    if len(data) != 105 or data.event.sum() != 39:
        raise ValueError("CPTAC cohort differs from Supplementary Figure 4b")
    rows = []
    for cell in CELLS:
        raw = data[cell]
        # Match the original numerical guard for standardization.
        z = (raw - raw.mean()) / (raw.std(ddof=0) + 1e-9)
        s = fit(data.assign(z=z), ["z"]).summary.loc["z"]
        rows.append([cell, s["exp(coef)"], s["exp(coef) lower 95%"], s["exp(coef) upper 95%"], s.p])
    predicted = pd.DataFrame(
        rows, columns=["Cell type", "HR (deconvolved theta)", "CI low", "CI high", "P"]
    )
    compare(
        pd.read_excel(file4, sheet_name="SFig4b_CPTAC_null"),
        predicted,
        ["Cell type"],
        "Supplementary Figure 4b",
    )


def verify(root, file5):
    primary, sensitivity = root / "primary", root / "sensitivity"

    frozen = json.loads((sensitivity / "tcga_thresholds.json").read_text())
    if frozen != {"source": "TCGA", "version": 2, "maxstat": TCGA_CUTOFFS}:
        raise ValueError("Expected the fixed TCGA cutoffs")

    def sheet(name):
        return pd.read_excel(file5, sheet_name=name)

    def csv(folder, name):
        return pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")

    groups = ["cohort", "cell", "mode", "model"]
    models = csv(primary, "Cox")
    compare(sheet("Cox"), models, groups, "Cox")
    for folder, name, keys in [
        (primary, "PH", ["cohort", "cell", "term"]),
        (primary, "C_index", ["cell"]),
        (primary, "C_index_CIs", ["Added score"]),
        (primary, "TCGA_scale", ["cell"]),
        (sensitivity, "Maxstat_thresholds", ["cell"]),
        (sensitivity, "Maxstat_external", ["cell", "model"]),
        (sensitivity, "S7_KM", ["cell", "Group", "Time (days)"]),
    ]:
        compare(sheet(name), csv(folder, name), keys, name)
    if (sensitivity / "S1_smoking.csv").exists():
        compare(
            sheet("S1_smoking"),
            csv(sensitivity, "S1_smoking"),
            ["cohort", "cell", "adjustment"],
            "S1_smoking",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file5", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/survival"))
    parser.add_argument("--file4", type=Path, help="Also verify Supplementary Figure 4.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root for the CPTAC check.",
    )
    args = parser.parse_args()
    verify(args.results, args.file5)
    if args.file4:
        verify_s4(args.root, args.file4, args.results)
