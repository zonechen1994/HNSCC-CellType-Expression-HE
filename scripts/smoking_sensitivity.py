"""Supplementary Table 1. Continuous-score models with smoking history."""

import argparse
import json
from pathlib import Path

import pandas as pd
from prognosis_pred_abundance import scale_from_oof, standardize
from scipy.stats import false_discovery_control
from survival_inputs import ADJUST, CELLS, hancock, patient_ids, tcga, tcga_predictions
from survival_models import fit


def histories(tcga_csv, hancock_json):
    tc = pd.read_csv(tcga_csv)
    tc.index = patient_ids(tc.case)
    smoke = tc.smoke.astype("string")
    ever = smoke.str.match(r"^Current (Reformed )?Smoker\b", na=False)
    tcga_ever = pd.Series(index=tc.index, dtype=float)
    tcga_ever.loc[ever] = 1
    tcga_ever.loc[smoke.eq("Lifelong Non-Smoker")] = 0
    ha = pd.DataFrame(json.loads(hancock_json.read_text()))
    ha.index = patient_ids(ha.patient_id, hancock=True)
    hancock_ever = ha.smoking_status.map({"non-smoker": 0, "former": 1, "smoker": 1})
    return {"TCGA": tcga_ever, "HANCOCK": hancock_ever}


def estimates(data, history, cohort, scale):
    data = data.assign(smoking=history)
    z = standardize(data, scale)
    rows = []
    for label, extra in [
        ("clinical", []),
        ("clinical+smoking", ["smoking"]),
        ("clinical+smoking+viral", ["smoking", "hpv"]),
    ]:
        xs = ADJUST[cohort] + extra
        complete = data.dropna(subset=xs)
        for cell in CELLS:
            d = complete.assign(score=z[cell])
            s = fit(d, xs + ["score"]).summary.loc["score"]
            rows.append(
                {
                    "cohort": cohort,
                    "cell": cell,
                    "adjustment": label,
                    "n": len(d),
                    "deaths": int(d.event.sum()),
                    "HR": s["exp(coef)"],
                    "lo": s["exp(coef) lower 95%"],
                    "hi": s["exp(coef) upper 95%"],
                    "P": s["p"],
                }
            )
    result = pd.DataFrame(rows)
    result["q_8"] = result.groupby("adjustment").P.transform(
        lambda p: false_discovery_control(p, method="bh")
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--file7", type=Path, help="Optional Additional file 7 for TCGA scores")
    parser.add_argument("--tcga-smoking", type=Path, required=True)
    parser.add_argument("--hancock-clinical", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/survival/sensitivity"))
    args = parser.parse_args()
    pred = tcga_predictions(args.root, args.file7)
    scale = scale_from_oof(pred)
    smoke = histories(args.tcga_smoking, args.hancock_clinical)
    results = [
        estimates(tcga(args.root, pred), smoke["TCGA"], "TCGA", scale),
        estimates(hancock(args.root), smoke["HANCOCK"], "HANCOCK", scale),
    ]
    args.out.mkdir(exist_ok=True, parents=True)
    pd.concat(results, ignore_index=True).to_csv(args.out / "S1_smoking.csv", index=False)


if __name__ == "__main__":
    main()
