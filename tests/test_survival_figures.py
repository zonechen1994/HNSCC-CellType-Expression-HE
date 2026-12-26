"""Synthetic checks of the main and supplementary survival panels."""

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_table2_uni_multi import TABLE_ORDER
from plot_figure4 import continuous_results, primary_tables
from plot_survival import km_fit, risk_counts, thresholds
from prognosis_supplementary import TCGA_CUTOFFS
from survival_graphics import STYLE, forest, ordered


def estimates():
    rows = []
    for cell in reversed(TABLE_ORDER):
        for cohort in ("TCGA", "HANCOCK"):
            for mode in ("continuous", "maxstat"):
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
            "Clinical C-index": 0.6,
            "Augmented C-index": 0.61,
            "Change in C-index": 0.01,
        }
    )


class SurvivalFigureTests(unittest.TestCase):
    def test_negative_tick_labels_use_ascii_hyphens(self):
        with plt.rc_context(STYLE):
            fig = plt.figure()
            try:
                ticks = [-0.02, -0.01, 0, 0.01]
                ax = forest(fig, 50, 50, 180, 60, 2, ticks, (-0.025, 0.015), linear=True)
                expected = [f"{x:g}" for x in ticks]
                self.assertEqual([t.get_text() for t in ax.get_xticklabels()], expected)
                self.assertEqual(ax.xaxis.get_major_formatter().fix_minus("-0.01"), "-0.01")
            finally:
                plt.close(fig)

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
        frame.loc[0, "Change in C-index"] *= -1
        with self.assertRaises(AssertionError):
            continuous_results(estimates(), frame)

    def test_fixed_threshold_panels(self):
        cox = estimates()
        cuts = pd.DataFrame(TCGA_CUTOFFS.items(), columns=["cell", "cutpoint"])
        km = pd.DataFrame({"cell": list(TABLE_ORDER) * 2, "Group": ["High"] * 8 + ["Low"] * 8})
        external = cox.loc[(cox["mode"] == "maxstat") & (cox.cohort == "HANCOCK")].rename(
            columns={"n_high": "high", "q_within_8": "q", "HR": "hr"}
        )
        a, b, _ = thresholds(external, cuts, km)
        self.assertTrue(a.model.eq("clinical").all())
        self.assertTrue(b.model.eq("unadjusted").all())
        self.assertEqual(a.cutoff.to_dict(), TCGA_CUTOFFS)
        self.assertEqual(b.cutoff.to_dict(), TCGA_CUTOFFS)
        with self.assertRaises(ValueError):
            thresholds(external.assign(high=2.5), cuts, km)
        with self.assertRaises(AssertionError):
            thresholds(external, cuts.assign(cutpoint=0.1), km)

    def test_product_limit_ties_and_risk_counts(self):
        tab = pd.DataFrame(
            {
                "Time (months)": [1, 2, 3],
                "At risk": [5, 3, 2],
                "Events": [1, 1, 0],
                "Censored": [1, 0, 2],
                "Survival": [0.8, 8 / 15, 8 / 15],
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
