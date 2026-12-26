"""Synthetic checks for primary-site comparisons. No patient records or models required."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cptac_subsites as sites


class SiteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "sites.csv"

    def test_small_groups_contribute_to_pooled_result_only(self):
        labels = (
            ["Larynx, NOS"] * 10
            + ["Tongue, NOS"] * 9
            + ["Floor of mouth, NOS"] * 11
            + ["Base of tongue, NOS"]
            + ["Tonsil, NOS"] * 4
            + ["Oropharynx, NOS"] * 5
        )
        ids = pd.Index([f"case_{i}" for i in range(len(labels))])
        data = pd.DataFrame({"case": ids, "site_organ": labels})
        data.iloc[::-1].to_csv(self.path, index=False)
        groups = sites.site_groups(self.path, ids)
        self.assertEqual(set(groups), {"Larynx", "Floor of mouth", "Oropharynx", "All sites"})
        self.assertTrue(groups["Larynx"].equals(ids[:10]))
        self.assertTrue(groups["Oropharynx"].equals(ids[-10:]))
        self.assertTrue(groups["All sites"].equals(ids))

    def test_ambiguous_or_missing_patient_fails(self):
        for cases, labels in [
            (["A", "A"], ["X", "X"]),
            (["A", "B"], ["X", " "]),
            (["A", "C"], ["X", "X"]),
        ]:
            with self.subTest(cases=cases):
                pd.DataFrame({"case": cases, "site_organ": labels}).to_csv(self.path, index=False)
                with self.assertRaises(ValueError):
                    sites.site_groups(self.path, pd.Index(["A", "B"]))

    def test_gene_locks_checked_before_evaluation(self):
        with (
            patch.object(sys, "argv", ["cptac_subsites.py"]),
            patch.object(
                sites, "prepare_panels", side_effect=ValueError("Saved panels differ")
            ) as prepare,
            patch.object(sites, "evaluate") as external,
        ):
            with self.assertRaisesRegex(ValueError, "panels differ"):
                sites.main()
            self.assertEqual(prepare.call_args.args[-1], "evaluate")
            external.assert_not_called()


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.Series([-2.0, -0.1, 0.25, 0.25, 1.1])
        self.y = pd.Series([0.8, 0.5, 0.2, 0.1, 0.8])
        self.counts = np.array([[1] * 5, [1, 2, 0, 2, 0], [0, 1, 1, 0, 3]])

    def test_negative_scores_and_ties_are_reranked_in_each_draw(self):
        got = sites.spearman_draws(self.x, self.y, self.counts)
        expected = []
        for counts in self.counts:
            idx = np.repeat(np.arange(len(self.x)), counts)
            expected.append(spearmanr(self.x.iloc[idx], self.y.iloc[idx]).statistic)
        np.testing.assert_allclose(got, expected, atol=1e-12)
        self.assertNotAlmostEqual(got[0], spearmanr(self.x.clip(lower=0), self.y).statistic)

    def test_invalid_pairing_or_undefined_correlation_fails(self):
        for values in (self.y.iloc[::-1], self.y * 0, self.y * 2, self.y * np.nan):
            with self.assertRaises(ValueError):
                sites.spearman_draws(self.x, values, self.counts)

    def test_reference_specific_constant_removes_gene_from_every_median(self):
        pred = pd.DataFrame({"a": [0, 1, 2, 3, 4], "b": [4, 3, 2, 1, 0]})
        targets = {ref: pred.copy() for ref in ["primary", "multisite", "puram"]}
        targets["primary"]["b"] *= -1
        # Gene b becomes constant in the second draw only for the multisite reference.
        targets["multisite"]["b"] = [1, 1, 3, 1, 4]
        fractions = {ref: self.y for ref in targets}
        rows = sites.summarize("site", "cell", pred, targets, self.x, fractions, self.counts)
        primary = dict(zip(sites.COLUMNS, rows[0]))
        self.assertEqual(primary["Genes"], 2)
        # The two bootstrap medians for primary are 1 and 0.
        np.testing.assert_allclose(
            [primary["Median PCC"], primary["PCC 95% CI low"], primary["PCC 95% CI high"]],
            [0, 0.025, 0.975],
            atol=1e-12,
        )
        targets["puram"]["b"] = 0
        rows = sites.summarize("site", "cell", pred, targets, self.x, fractions, self.counts)
        self.assertTrue(all(row[4] == 1 for row in rows))
        np.testing.assert_allclose([row[5] for row in rows], 1)
        targets["puram"]["a"] = 0
        with self.assertRaisesRegex(ValueError, "No shared evaluable genes"):
            sites.summarize("site", "cell", pred, targets, self.x, fractions, self.counts)


if __name__ == "__main__":
    unittest.main()
