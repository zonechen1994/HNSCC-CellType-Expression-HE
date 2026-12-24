"""Check the aggregate outputs against Additional files 7 and 8."""

import argparse
from pathlib import Path

import pandas as pd
from verify_figure2 import compare

CALIBRATION = {
    "Bounds_and_calibration": ["cohort", "cell"],
    "Patient_sums": ["cohort"],
    "Quintiles": ["cohort", "cell", "quintile"],
    "Calibration_CIs": ["Cohort", "Cell type", "Measure"],
    "Transfer_CIs": ["Cell type"],
}
BASELINES = {
    "Cox_tuning": ["model"],
    "External_clinical": ["endpoint", "comparison"],
    "Ridge_tuning": ["task", "fold"],
    "Molecular": ["cohort", "target", "cell"],
    "Molecular_CIs": ["cohort", "target", "cell"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/baselines"))
    parser.add_argument("--file7", type=Path)
    parser.add_argument("--file8", type=Path)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Check tuning, molecular and refitted OS results as well as the archived scores",
    )
    args = parser.parse_args()
    if not (args.file7 or args.file8):
        parser.error("Specify --file7 or --file8 or both")
    for file, tables in [(args.file7, CALIBRATION), (args.file8, BASELINES)]:
        if file is None:
            continue
        if file == args.file8 and not args.refit:
            tables = {"External_clinical": BASELINES["External_clinical"]}
        workbook = pd.ExcelFile(file)
        for name, keys in tables.items():
            actual = pd.read_csv(args.results / (name + ".csv"), float_precision="round_trip")
            compare(actual, workbook.parse(name), keys, name)
        if file == args.file8 and args.refit:
            a = pd.read_csv(args.results / "Clinical_refit.csv")
            b = workbook.parse("External_clinical")
            compare(
                a[a.endpoint == "OS_Cindex"],
                b[b.endpoint == "OS_Cindex"],
                BASELINES["External_clinical"],
                "Refitted survival",
            )
            # Keep differences from refitting the high-dimensional classifiers visible.
            print("Refitted HPV AUC and contrasts vs archived predictions")
            print(
                a[a.endpoint == "HPV_AUC"]
                .merge(b, on=["endpoint", "comparison", "n"], suffixes=("_refit", "_archived"))
                .to_string(index=False)
            )


if __name__ == "__main__":
    main()
