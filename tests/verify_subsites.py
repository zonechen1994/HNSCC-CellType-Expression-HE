"""Check the TCGA panel, site estimates and pooled comparator against Additional file 6."""

import argparse
from pathlib import Path

import pandas as pd
from verify_figure2 import compare


def verify(results, file6):
    locks = pd.read_csv(
        results / "TCGA_locks.csv", keep_default_na=False, float_precision="round_trip"
    )
    observed = pd.read_csv(results / "CPTAC_subsites.csv", float_precision="round_trip")
    with pd.ExcelFile(file6) as book:
        if "CPTAC_subsites" not in book.sheet_names:
            raise ValueError("Use the edition of Additional file 6 containing CPTAC_subsites")
        saved_locks = book.parse("TCGA_locks", keep_default_na=False)
        expected = book.parse("CPTAC_subsites")
        pooled = book.parse("Reference_CIs")
    keys = ["CPTAC site", "RNA reference", "Cell type"]
    if list(observed.columns) != list(expected.columns) or observed.isna().any().any():
        raise ValueError("Unexpected columns or missing values in CPTAC_subsites.csv")
    compare(locks, saved_locks, ["cell", "rank"], "TCGA_locks", 1e-12)
    compare(observed, expected, keys, "CPTAC_subsites")

    # Cross-check against the earlier matched-reference analysis independently.
    all_sites = observed.loc[observed["CPTAC site"] == "All sites"].rename(
        columns={
            "RNA reference": "reference",
            "Cell type": "cell",
            "Patients": "patients",
            "Genes": "common_locked_genes",
            "Median PCC": "median_pcc",
            "PCC 95% CI low": "ci95_lower",
            "PCC 95% CI high": "ci95_upper",
            "Patient resamples": "n_resamples",
        }
    )
    all_sites["reference"] = all_sites["reference"].map(
        {"Oropharyngeal": "primary", "Multisite": "atlas", "Puram": "puram"}
    )
    fields = [
        "cell",
        "reference",
        "patients",
        "common_locked_genes",
        "median_pcc",
        "ci95_lower",
        "ci95_upper",
        "n_resamples",
    ]
    compare(all_sites, pooled[fields], ["cell", "reference"], "Reference_CIs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/figure2"))
    parser.add_argument("--file6", type=Path, required=True)
    args = parser.parse_args()
    verify(args.results, args.file6)
