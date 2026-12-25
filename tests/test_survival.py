"""Synthetic checks of the survival pipeline. No study data or R installation needed."""

import json
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import prognosis_pred_abundance as primary
import prognosis_supplementary as secondary
import smoking_sensitivity as smoking
from make_table2_uni_multi import table2
from survival_inputs import CELLS, COMMON, patient_ids, scores
from survival_models import associations


def cohort(seed=12, n=220):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, 8)), columns=CELLS)
    d["age"] = rng.integers(35, 83, n)
    d["sex"] = rng.binomial(1, 0.55, n)
    d["stage"] = rng.integers(1, 5, n)
    d["pT"] = rng.integers(1, 5, n)
    d["pN"] = rng.integers(0, 4, n)
    d["hpv"] = rng.binomial(1, 0.38, n).astype(float)
    d.loc[::4, "hpv"] = np.nan
    d["time_days"] = rng.exponential(1000, n) + 1
    d["event"] = rng.binomial(1, 0.62, n)
    return d


class SurvivalTests(unittest.TestCase):
    def test_scale_uses_all_development_patients(self):
        raw = cohort().loc[:, list(CELLS)]
        raw.loc[0] = -10
        scale = primary.scale_from_oof(raw)
        external = cohort(21).loc[:, list(CELLS)] + 4
        actual = primary.standardize(external, scale)
        expected = (external - raw.mean()) / raw.std(ddof=0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertGreater(actual.mean().min(), 1)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            patient_ids(["1", "001"], hancock=True)
        bad = cohort()
        bad.loc[1, "T cell"] = np.nan
        with self.assertRaises(ValueError):
            scores(bad)
        flat = cohort()
        flat["B cell"] = 0
        with self.assertRaises(ValueError):
            primary.scale_from_oof(flat)

    def test_absolute_thresholds_and_ties(self):
        frame = cohort().iloc[:3].copy()
        frame.loc[:, list(CELLS)] = np.array([1.0, 1.25, 1.5])[:, None] * np.ones((3, 8))
        cuts = dict.fromkeys(CELLS, 1.25)
        groups = secondary.high_group(frame, cuts)
        self.assertEqual(groups.sum(axis=0).tolist(), [1] * 8)
        changed = pd.concat([frame, cohort(5, n=90).set_axis(range(3, 93))])
        pd.testing.assert_frame_equal(secondary.high_group(changed, cuts).iloc[:3], groups)

    def test_outcome_independent_prediction(self):
        dev, ext = cohort(), cohort(7)
        scale = primary.scale_from_oof(dev)
        coefficients = {"clinical": dict.fromkeys(COMMON, 0.1)}
        coefficients.update({cell: {**coefficients["clinical"], "score": 0.35} for cell in CELLS})

        def predict(d):
            return primary.risk_scores(d, primary.standardize(d, scale), coefficients)

        original = predict(ext)
        ext["time_days"] = ext["time_days"].iloc[::-1].to_numpy()
        ext["event"] = 1 - ext.event
        for name, value in predict(ext).items():
            np.testing.assert_array_equal(value, original[name])

    def test_inference_families_and_missingness(self):
        d = cohort()
        d.loc[0:5, "age"] = np.nan
        z = primary.standardize(d, primary.scale_from_oof(d))
        estimates, ph = associations(d, z, "HANCOCK", "continuous")
        self.assertEqual(len(ph), 8 * (len(COMMON) + 1))
        self.assertEqual(len(estimates), 32)
        for spec, block in estimates.groupby("model"):
            self.assertEqual(set(block.cell), set(CELLS))
            np.testing.assert_allclose(block.q_within_8, false_discovery_control(block.p))
            if "hpv" in spec:
                matched = d.dropna(subset=COMMON + ["hpv"])
                self.assertTrue(block.n.eq(len(matched)).all())
                self.assertTrue(block.events.eq(matched.event.sum()).all())
        with self.assertRaises(ValueError):
            table2(estimates)

    def test_unavailable_cutpoints_are_never_estimated_externally(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            lock = {"version": 2, "source": "TCGA", "maxstat": dict.fromkeys(CELLS, 0.0)}
            (folder / secondary.LOCK).write_text(json.dumps(lock))
            with (
                patch.object(secondary, "hancock", side_effect=AssertionError("external read")),
                self.assertRaisesRegex(ValueError, "published TCGA"),
            ):
                secondary.evaluate(folder, folder)

    def test_cutoff_membership_does_not_use_external_outcomes(self):
        d = cohort()
        for c, cut in secondary.TCGA_CUTOFFS.items():
            d.loc[:1, c] = [cut, np.nextafter(cut, np.inf)]
        groups = secondary.high_group(d, secondary.TCGA_CUTOFFS)
        self.assertTrue(groups.iloc[0].eq(0).all() and groups.iloc[1].eq(1).all())
        pd.testing.assert_frame_equal(
            groups, secondary.high_group(d.assign(time_days=1, event=0), secondary.TCGA_CUTOFFS)
        )
        with self.assertRaises(ValueError):
            secondary.high_group(d, dict(list(secondary.TCGA_CUTOFFS.items())[1:]))

    def test_external_groups_use_published_values_without_tcga_or_r(self):
        d = cohort()
        d.loc[:9, "age"] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with (
                patch.object(secondary, "hancock", return_value=d),
                patch.object(secondary, "tcga_cutpoints", side_effect=AssertionError("refit")),
                patch.object(secondary, "tcga", side_effect=AssertionError("read TCGA")),
            ):
                secondary.evaluate(folder, folder)
            ext = pd.read_csv(folder / "Maxstat_external.csv")
            km = pd.read_csv(folder / "S7_KM.csv")
            self.assertEqual(len(ext), 16)
            self.assertTrue(ext.loc[ext.model == "clinical", "logrank_P_nominal"].isna().all())
            for cell, cut in secondary.TCGA_CUTOFFS.items():
                rows = ext.loc[ext.cell == cell].set_index("model")
                for spec, sub in [("clinical", d.dropna(subset=COMMON)), ("unadjusted", d)]:
                    self.assertEqual(rows.loc[spec, "high"], (sub[cell] > cut).sum())
                    self.assertEqual(rows.loc[spec, "n"], len(sub))
                self.assertEqual(km.loc[km.cell == cell, "Events"].sum(), d.event.sum())
                self.assertTrue(0 <= rows.loc["unadjusted", "logrank_P_nominal"] <= 1)

    def test_smoking_history_and_complete_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            tc, ha = Path(folder) / "tc.csv", Path(folder) / "ha.json"
            pd.DataFrame(
                {
                    "case": ["a", "b", "c", "d", "e"],
                    "smoke": [
                        "Lifelong Non-Smoker",
                        "Current Smoker",
                        "Current Reformed Smoker for > 15 yrs",
                        "Not Reported",
                        "Unknown",
                    ],
                }
            ).to_csv(tc, index=False)
            ha.write_text(
                json.dumps(
                    [
                        {"patient_id": i, "smoking_status": s}
                        for i, s in enumerate(["former", "smoker", "non-smoker", None])
                    ]
                )
            )
            hx = smoking.histories(tc, ha)
            np.testing.assert_equal(hx["TCGA"].to_numpy(), [0, 1, 1, np.nan, np.nan])
            np.testing.assert_equal(hx["HANCOCK"].to_numpy(), [1, 1, 0, np.nan])
            self.assertEqual(hx["HANCOCK"].index[1], "001")
        d = cohort()
        history = pd.Series(np.random.default_rng(42).integers(0, 2, len(d)), dtype=float)
        history.iloc[:10] = np.nan
        result = smoking.estimates(d, history, "HANCOCK", primary.scale_from_oof(d))
        self.assertEqual(len(result), 24)
        for label, block in result.groupby("adjustment"):
            np.testing.assert_allclose(block.q_8, false_discovery_control(block.P))
            mask = pd.Series(True, index=d.index)
            if "smoking" in label:
                mask &= history.notna()
            if "viral" in label:
                mask &= d.hpv.notna()
            self.assertTrue(block.n.eq(mask.sum()).all())

    def test_stage_isolation(self):
        # Simulate a cohort where some out-of-fold patients have no survival record.
        dev, ext = cohort(), cohort(77)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with (
                patch.object(primary, "tcga_predictions", return_value=scores(dev)),
                patch.object(primary, "tcga", return_value=dev.iloc[10:]),
                patch.object(primary, "hancock", side_effect=AssertionError("external read")),
            ):
                primary.develop(out, None, out)
            lock = (out / primary.LOCK).read_bytes()
            config = json.loads(lock)
            self.assertEqual(config["n_oof"], len(dev))
            self.assertEqual(config["n_train"], len(dev) - 10)
            self.assertAlmostEqual(config["scale"]["mean"]["Mast"], dev.Mast.mean())
            with (
                patch.object(primary, "hancock", return_value=ext),
                patch.object(primary, "tcga", side_effect=AssertionError("TCGA refit")),
                patch.object(primary, "fit", side_effect=AssertionError("risk refit")),
                patch.object(primary, "concordance", partial(primary.concordance, draws=5)),
                patch("builtins.print"),
            ):
                primary.evaluate(out, out)
            self.assertEqual((out / primary.LOCK).read_bytes(), lock)
            self.assertEqual(pd.read_csv(out / "Table2.csv").shape, (8, 7))
            self.assertEqual(set(pd.read_csv(out / "Cox.csv")["mode"]), {"continuous"})
            self.assertFalse((out / secondary.LOCK).exists())


if __name__ == "__main__":
    unittest.main()
