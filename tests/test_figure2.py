"""Synthetic tests for Figure 2. No study files or deep learning libraries required."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.mathtext import MathTextParser
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures/paper"))
from gene_overlap_analysis import overlap
from plot_figure2 import p_label
from protein_ext_compute import image_weights, pseudobulk
from validation_inputs import prepare_panels, rank_genes
from validation_stats import correlations, panel_median, patient_weights
from weight_labels import HE_WEIGHTS, RNA_WEIGHTS, normalize_profiles


class LabelTests(unittest.TestCase):
    def test_upright_p_with_superscript_exponent(self):
        glyphs = MathTextParser("path").parse(p_label(1.3e-55)).glyphs
        face, size, code, *_, baseline = glyphs[0]
        self.assertEqual(chr(code), "P")
        self.assertNotRegex(face.style_name.lower(), "italic|oblique")
        self.assertEqual("".join(chr(g[2]) for g in glyphs[-2:]), "55")
        self.assertTrue(all(g[1] < size and g[-1] > baseline for g in glyphs[-2:]))


class PanelTests(unittest.TestCase):
    def test_rank_on_five_complete_held_out_folds_then_symbol(self):
        folds = np.tile([0.8, 0.8, 0.9, 0.99, 0.99], (5, 1))
        folds[0, 3:] = [-0.99, np.nan]
        selected = rank_genes(["B", "A", "C", "D", "E"], folds, 2)
        self.assertEqual(selected.gene.tolist(), ["C", "A"])
        with self.assertRaises(ValueError):
            rank_genes(["A", "A"], folds[:, :2], 1)

    def test_only_tcga_needed_and_edited_panel_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp) / "TCGA"
            out = Path(tmp) / "out"
            t.mkdir()
            cells = [f"cell{i}" for i in range(8)]
            pd.DataFrame({"cell_types": cells}).to_csv(t / "cell_types_file.csv", index=False)
            for ct in cells:
                (t / f"breast_{ct}_gene_file.csv").write_text(
                    "gene\n" + "".join(f"G{j:04}\n" for j in range(1001))
                )
                for k in range(5):
                    d = t / "results" / (ct + "_preds") / f"result_{k}_0"
                    d.mkdir(parents=True)
                    (d / "coef_slope.txt").write_text("0.1 0.5\n" * 1000 + "1 0.01\n")
            with self.assertRaises(FileNotFoundError):
                prepare_panels(t, out, "evaluate")
            _, panels = prepare_panels(t, out, "develop")
            self.assertNotIn("G1000", panels[cells[0]])
            file = out / "TCGA_locks.csv"
            before = file.read_bytes()
            prepare_panels(t, out, "evaluate")
            self.assertEqual(file.read_bytes(), before)
            file.write_bytes(before.replace(b"G0001", b"G1000", 1))
            with self.assertRaisesRegex(ValueError, "differ"):
                prepare_panels(t, out, "evaluate")

    def test_missing_locked_genes_are_never_backfilled(self):
        r = np.array([[0.1, np.nan, 0.99], [0.2, 0.9, 1.0]])
        n, point = panel_median(r, ["A", "B", "C"], ["A", "B", "absent"])
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(point, [0.1, 0.2])
        np.testing.assert_array_equal(panel_median(r[:, :2], ["A", "B"], ["A"])[1], point)
        with self.assertRaises(ValueError):
            panel_median(r, ["A", "B", "C"], ["absent"])

    def test_fisher_is_two_sided_on_common_genes(self):
        a = pd.Series([0.9, 0.7, 0.5, 0.4, 0.1, 0.1, 1], index=list("abcdefx"))
        b = pd.Series([0.8, 0.9, 0.3, 0.4, 0.8, 0.1, 1], index=list("abcdefy"))
        result = overlap(a, b)
        self.assertEqual((result["universe"], result["shared"]), (6, 2))
        table = [[2, 1], [1, 2]]
        self.assertEqual(result["p"], fisher_exact(table, alternative="two-sided").pvalue)
        self.assertNotEqual(result["p"], fisher_exact(table, alternative="greater").pvalue)


class ValidationTests(unittest.TestCase):
    def test_bootstrap_equals_resampling_pairs_with_missing_proteins(self):
        a = pd.DataFrame([[2.0, 2.0], [3.0, 0.0], [1.0, 1.0], [5.0, 2.0], [8.0, 3.0]])
        b = pd.DataFrame([[0.0, 2.0], [1.0, 1.0], [np.nan, 1.0], [3.0, 4.0], [9.0, 2.0]])
        counts = patient_weights(len(a), 20)
        r = correlations(a, b, counts)
        for i, row in enumerate(counts.astype(int)):
            ix = np.repeat(np.arange(len(a)), row)
            for j in range(a.shape[1]):
                x, y = a.iloc[ix, j].values, b.iloc[ix, j].values
                good = np.isfinite(y)
                val = np.nan
                if np.ptp(y[good]) and np.ptp(x[good]):
                    val = np.corrcoef(x[good], y[good])[0, 1]
                np.testing.assert_allclose(r[i, j], val, atol=1e-12)
        with self.assertRaises(ValueError):
            correlations(a, b.iloc[::-1], counts)

    def test_legacy_weight_labels_preserve_values_and_contrast_direction(self):
        key = "Profile or contrast"
        old = pd.DataFrame(
            {
                key: [
                    "Image only",
                    "RNA assisted",
                    "Image only minus RNA assisted",
                    "Image only minus fixed weights",
                    "Image only minus composition only",
                    "Fixed TCGA weights",
                    "Composition only",
                    "Malignant",
                ],
                "Estimate": [0.21, 0.32, -0.11, 0.06, 0.12, 0.15, 0.09, 0.18],
            }
        )
        expected = old.copy()
        expected[key] = [
            "H&E-derived weights",
            "RNA-derived weights",
            "H&E-derived weights minus RNA-derived weights",
            "H&E-derived weights minus fixed weights",
            "H&E-derived weights minus composition only",
            "Fixed TCGA weights",
            "Composition only",
            "Malignant",
        ]
        original = old.copy()
        pd.testing.assert_frame_equal(normalize_profiles(old), expected, check_exact=True)
        pd.testing.assert_frame_equal(normalize_profiles(expected), expected, check_exact=True)
        pd.testing.assert_frame_equal(old, original, check_exact=True)
        self.assertEqual(
            normalize_profiles(old.rename(columns={key: "gene"})).gene[0], "Image only"
        )

    def test_normalize_for_mixing_only(self):
        x = pd.DataFrame([[-0.2, 0.3], [2.0, 1.0]])
        original = x.copy()
        np.testing.assert_allclose(image_weights(x), [[0, 1], [2 / 3, 1 / 3]])
        pd.testing.assert_frame_equal(x, original)
        with self.assertRaises(ValueError):
            image_weights(-abs(x))

    def test_image_profiles_are_invariant_to_rna_weights(self):
        image = pd.DataFrame([[1.0, 0.0], [0.5, 0.5]], columns=["a", "b"])
        fixed = image.mean()
        profiles = {
            "a": np.log1p(pd.DataFrame({"g": [2.0, 4.0], "h": [1.0, 1.0]})),
            "b": np.log1p(pd.DataFrame({"g": [6.0, 8.0]})),
        }
        args = profiles, ["g", "h"], image, fixed
        single = pseudobulk(*args)
        paired = pseudobulk(*args, assisted=1 - image)
        self.assertNotIn(RNA_WEIGHTS, single)
        for name, frame in single.items():
            pd.testing.assert_frame_equal(frame, paired[name])
        np.testing.assert_allclose(np.expm1(single[HE_WEIGHTS]), [[2, 1], [6, 0.5]])
        np.testing.assert_allclose(np.expm1(single["Composition only"].g), [3, 5])
        np.testing.assert_allclose(np.expm1(single["Fixed TCGA weights"].g), [3, 5])
        np.testing.assert_allclose(np.expm1(paired[RNA_WEIGHTS].g), [6, 6])


if __name__ == "__main__":
    unittest.main()
