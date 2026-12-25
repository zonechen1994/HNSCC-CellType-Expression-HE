"""Synthetic checks of the main and supplementary survival panels."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_table2_uni_multi import TABLE_ORDER
from plot_figure4 import continuous_results, primary_tables
from plot_supplementary4 import km_fit, risk_counts
from plot_survival import thresholds
from survival_graphics import ordered


def estimates():
    rows = []
    for cell in reversed(TABLE_ORDER):
        for cohort in ("TCGA", "HANCOCK"):
            for mode in ("continuous", "median"):
                for model in ("clinical", "unadjusted"):
                    # Deliberately different from the estimates in the main panel.
                    hr = 0.8 if mode == "continuous" and model == "clinical" else 1.5
                    rows.append((cell, cohort, mode, model, 12, 5, 4, hr, 0.25))
    return pd.DataFrame(
        rows,
        columns=["cell", "cohort", "mode", "model", "n", "events", "n_high", "HR", "q_within_8"],
    )


def discrimination():
    return pd.DataFrame(
        {
            "Added score": list(TABLE_ORDER),
            "Patients": 12,
            "Clinical C": 0.6,
            "Augmented C": 0.61,
            "Change in C": 0.01,
        }
    )


class SurvivalFigureTests(unittest.TestCase):
    def test_main_requires_only_primary_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "primary"
            path.mkdir()
            estimates().to_csv(path / "Cox.csv", index=False)
            discrimination().to_csv(path / "C_index_CIs.csv", index=False)
            both, change = continuous_results(*primary_tables(results=path.parent))
            self.assertEqual(set(both), {"TCGA", "HANCOCK"})
            for df in both.values():
                self.assertEqual(tuple(df.index), TABLE_ORDER)
                self.assertTrue(df.HR.eq(0.8).all())
            self.assertEqual(tuple(change.index), TABLE_ORDER)

    def test_missing_and_duplicate_rows(self):
        frame = discrimination()
        with self.assertRaises(ValueError):
            ordered(frame.iloc[:-1], "Added score")
        with self.assertRaises(ValueError):
            ordered(pd.concat([frame, frame.iloc[:1]]), "Added score")

    def test_discrimination_requires_same_n_and_correct_difference(self):
        frame = discrimination()
        frame.loc[0, "Patients"] = 11
        with self.assertRaisesRegex(ValueError, "complete cases"):
            continuous_results(estimates(), frame)
        frame = discrimination()
        frame.loc[0, "Change in C"] *= -1
        with self.assertRaises(AssertionError):
            continuous_results(estimates(), frame)

    def test_fixed_threshold_panels(self):
        cox = estimates()
        medians = pd.DataFrame({"cell": list(TABLE_ORDER), "median": 0.1})
        cuts = medians.rename(columns={"median": "cutpoint"}).assign(cutpoint=0.16)
        external = cox.loc[(cox["mode"] == "median") & (cox.cohort == "HANCOCK")].rename(
            columns={"n_high": "high", "q_within_8": "q", "HR": "hr"}
        )
        a, b = thresholds(cox, medians, external, cuts)
        self.assertTrue((a.HR.eq(1.5) & a.cohort.eq("HANCOCK") & a.cutoff.eq(0.1)).all())
        self.assertTrue((b.model.eq("clinical") & b.cutoff.eq(0.16)).all())
        with self.assertRaises(ValueError):
            thresholds(cox, medians, external.assign(high=2.5), cuts)

    def test_product_limit_ties_and_risk_counts(self):
        tab = pd.DataFrame(
            {
                "Time (months)": [1, 2, 3],
                "At risk": [5, 3, 2],
                "Events": [1, 1, 0],
                "Censored": [1, 0, 2],
                "Survival": [0.8, 0.5333, 0.5333],
            }
        )
        km = km_fit(tab)
        np.testing.assert_allclose(km.predict([1, 2, 3]), [4 / 5, 8 / 15, 8 / 15])
        self.assertEqual(risk_counts(km, 0), (5, 0))
        self.assertEqual(risk_counts(km, 1), (5, 1))
        self.assertEqual(risk_counts(km, 2), (3, 2))
        self.assertEqual(risk_counts(km, 4), (0, 2))
        with self.assertRaises(AssertionError):
            km_fit(tab.assign(**{"At risk": [5, 4, 2]}))


if __name__ == "__main__":
    unittest.main()
