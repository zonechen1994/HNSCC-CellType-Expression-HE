"""Independent checks for the calibration, ridge and clinical comparators."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from abundance_calibration import calibrated
from baseline_inputs import partitions
from clinical_baselines import fit_cox, risk
from molecular_baselines import fit_ridge, paired_pcc, patient_draws


class Comparators(unittest.TestCase):
    def test_raw_score_calibration_direction_and_scale(self):
        x = np.array([[-0.2, 0.4, 1.2]])
        y = 0.2 + 0.5 * x
        values = calibrated(x, y)
        self.assertAlmostEqual(values["slope"][0], 0.5)
        self.assertAlmostEqual(values["intercept"][0], 0.2)
        self.assertAlmostEqual(values["bias"][0], (x - y).mean())
        self.assertAlmostEqual(values["mae"][0], abs(x - y).mean())

    def test_folds_and_resampling(self):
        group = np.full(442, -1)
        for k, (train, valid, test) in enumerate(partitions(len(group))):
            np.testing.assert_array_equal(np.sort(np.r_[train, valid, test]), np.arange(442))
            self.assertTrue((group[test] == -1).all())
            group[test] = k
        self.assertTrue((group >= 0).all())
        counts = patient_draws(group)
        for k in range(5):
            self.assertTrue((counts[:, group == k].sum(1) == (group == k).sum()).all())

    def test_ridge_solver_matches_sklearn(self):
        rng = np.random.default_rng(120)
        x = rng.normal(size=(35, 8))
        y = x @ rng.normal(size=(8, 4)) + rng.normal(size=(35, 4))
        x[25:] += 2
        predict, alpha, pcc = fit_ridge(x[:20], y[:20], x[20:25], y[20:25])
        sc = StandardScaler().fit(x[:20])
        scores = []
        for penalty in x.shape[1] * np.array([0.01, 0.1, 1, 10, 100]):
            model = Ridge(alpha=penalty).fit(sc.transform(x[:20]), y[:20])
            scores.append(paired_pcc(y[20:25], model.predict(sc.transform(x[20:25]))).mean())
            if alpha == penalty:
                np.testing.assert_allclose(
                    predict(x[25:]), model.predict(sc.transform(x[25:])), atol=1e-10
                )
        self.assertAlmostEqual(pcc, max(scores))

    def test_external_features_cannot_change_survival_tuning(self):
        rng = np.random.default_rng(123)
        x = pd.DataFrame(rng.normal(size=(90, 4)))
        time = rng.integers(1, 30, 90)
        event = np.arange(90) % 2
        test = x.iloc[:7].copy()
        a, chosen = fit_cox("direct", x, test, 0, time, event)
        b, other = fit_cox("direct", x, pd.concat([test, 100 * test]), 0, time, event)
        self.assertEqual(chosen, other)
        np.testing.assert_allclose(a, b[: len(a)])
        # With all coefficients exempt, changing the penalty cannot change the model.
        x = x.values
        np.testing.assert_allclose(
            risk(x, x, time, event, 1.0, 4), risk(x, x, time, event, 0.0, 4)
        )


if __name__ == "__main__":
    unittest.main()
