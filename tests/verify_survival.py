"""Compare aggregate results with Additional file 5. No patient data are read."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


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


def verify(root, file5):
    primary, sensitivity = root / "primary", root / "sensitivity"

    frozen = json.loads((sensitivity / "tcga_thresholds.json").read_text())
    if "maxstat" not in frozen:
        raise ValueError("A complete verification requires the TCGA --maxstat sensitivity analysis")

    def sheet(name):
        return pd.read_excel(file5, sheet_name=name)

    def csv(folder, name):
        return pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")

    groups = ["cohort", "cell", "mode", "model"]
    models = pd.concat([csv(primary, "Cox"), csv(sensitivity, "Cox_median")], ignore_index=True)
    compare(sheet("Cox"), models, groups, "Cox")
    for folder, name, keys in [
        (primary, "PH", ["cohort", "cell", "term"]),
        (primary, "C_index", ["cell"]),
        (primary, "C_index_CIs", ["Added score"]),
        (sensitivity, "Median_scale", ["cell"]),
        (sensitivity, "Maxstat_thresholds", ["cell"]),
        (sensitivity, "Maxstat_external", ["cell", "model"]),
    ]:
        compare(sheet(name), csv(folder, name), keys, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file5", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/survival"))
    args = parser.parse_args()
    verify(args.results, args.file5)
