"""Figure 2c,d. Compare frozen H&E predictions with CPTAC bulk TMT measurements.

Use --image-only to run without any CPTAC RNA inputs. By default we also
weight the same H&E-predicted expression profiles by cell type fractions
estimated from CPTAC bulk RNA. Use --descriptive for the original CPTAC-selected
subgroups. See docs/figure2.md.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from validation_inputs import (
    EXTERNAL,
    N_FOLDS,
    PRIMARY,
    TRAIN,
    add_arguments,
    load_features,
    predict,
    prepare_panels,
    read_matrix,
)
from validation_stats import correlations, estimate, panel_median, patient_weights
from weight_labels import (
    HE_MINUS_COMPOSITION,
    HE_MINUS_FIXED,
    HE_MINUS_RNA,
    HE_WEIGHTS,
    RNA_WEIGHTS,
)

COLUMNS = [
    "Profile or contrast",
    "Panel",
    "Statistic",
    "Patients",
    "Genes",
    "Estimate",
    "95% CI low",
    "95% CI high",
    "Patient resamples",
    "Selection",
]


def read_proteins(path):
    if path:
        table = pd.read_csv(path, sep="\t", index_col=0)
    else:
        import cptac

        table = cptac.Hnscc(no_internet=True).get_proteomics("umich").copy()
        table.columns = table.columns.get_level_values(0)
    table = table.loc[~table.index.astype(str).str.endswith(".N"), ~table.columns.duplicated()]
    if not table.index.is_unique or table.index.hasnans:
        raise ValueError("Expected one proteome per patient")
    return table


def image_weights(scores):
    """Normalize only for mixing profiles. The raw scores are left unchanged."""
    nonnegative = scores.clip(lower=0)
    totals = nonnegative.sum(axis=1)
    if not np.isfinite(scores).all().all() or (totals <= 0).any():
        raise ValueError("Invalid scores or no positive weight for a patient")
    return nonnegative.div(totals, axis=0)


def tcga_mean(train, cells):
    # The five non-overlapping test label files together cover the training cohort.
    base = train / "results/cell_fraction_preds"
    y = np.vstack([np.loadtxt(base / f"result_{k}_0/test_labels.txt") for k in range(N_FOLDS)])
    if y.shape != (442, len(cells)) or np.any(y < 0) or not np.allclose(y.sum(1), 1):
        raise ValueError("Expected the 442 TCGA reference fraction vectors in training order")
    return pd.Series(y.mean(0), index=cells)


def pseudobulk(profiles, columns, image, fixed, assisted=None):
    """Mix log1p CPM profiles on the linear scale. Missing lineage targets contribute zero.

    The optional assisted argument contains cell type fractions from bulk RNA.
    """
    tasks = [HE_WEIGHTS, "Fixed TCGA weights", "Composition only"]
    if assisted is not None:
        if not (assisted.index.equals(image.index) and assisted.columns.equals(image.columns)):
            raise ValueError("Misaligned RNA and H&E weights")
        if (assisted < 0).any().any() or not np.allclose(assisted.sum(1), 1):
            raise ValueError("Invalid RNA fractions")
        tasks.append(RNA_WEIGHTS)
    mix = {k: pd.DataFrame(0.0, index=image.index, columns=columns) for k in tasks}
    for cell in image:
        pred = profiles[cell]
        if not image.index.equals(pred.index):
            raise ValueError("Misaligned patient predictions")
        shared = pred.columns.intersection(columns)
        linear = np.expm1(pred[shared])
        mix[HE_WEIGHTS].loc[:, shared] += linear.mul(image[cell], axis=0)
        mix["Fixed TCGA weights"].loc[:, shared] += linear * fixed[cell]
        # Composition-only control fixes each profile at the CPTAC mean for that cell type.
        mix["Composition only"].loc[:, shared] += np.outer(image[cell], linear.mean(axis=0))
        if assisted is not None:
            mix[RNA_WEIGHTS].loc[:, shared] += linear.mul(assisted[cell], axis=0)
    return {name: np.log1p(frame) for name, frame in mix.items()}


def evaluate(args, genes, panels):
    train, cohort = args.root / TRAIN, args.root / EXTERNAL
    directory = args.reference or cohort / PRIMARY
    features = load_features(cohort)
    cells = list(genes)
    scores = predict(train, features, "cell_fraction", cells)
    measured = read_proteins(args.proteomics)
    patients = scores.index.intersection(measured.index).sort_values()
    if len(patients) < 30:
        raise ValueError("Fewer than 30 patients with H&E and protein")
    measured = measured.loc[patients]
    protein = measured.loc[:, (measured.count() >= 30) & (measured.std() > 1e-9)]
    image = image_weights(scores.loc[patients])
    fixed = tcga_mean(train, cells)
    rna_fractions = None
    if not args.image_only:
        rna_fractions = read_matrix(directory / "theta.csv", patients)[cells]
    profiles = {
        cell: predict(train, features, cell, cols).loc[patients] for cell, cols in genes.items()
    }
    shared = sorted(set(protein.columns).intersection(set().union(*genes.values())))
    mixes = pseudobulk(profiles, shared, image, fixed, rna_fractions)
    weights = patient_weights(len(patients))
    out = args.out / "image_only" if args.image_only else args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, summaries, results = [], {}, {}
    per_gene = pd.DataFrame({"gene": shared, "n": protein[shared].count().values})
    names = {
        HE_WEIGHTS: "image_weight",
        "Fixed TCGA weights": "fixed_tcga",
        "Composition only": "composition_only",
        RNA_WEIGHTS: "RNA_theta",
    }

    def add(name, panel, n, values, kind="Median PCC", selection="Fixed"):
        rows.append(
            [name, panel, kind, len(patients), n, *estimate(values), len(values) - 1, selection]
        )
        print(f"{name}, {panel}: {n} genes, {values[0]:.6f}", flush=True)

    for name, x in {"Malignant": profiles["Malignant"], **mixes}.items():
        g = x.columns.intersection(protein.columns)
        r = correlations(x[g], protein[g], weights)
        if not np.isfinite(r[0]).all():
            raise ValueError(f"Constant prediction in {name}, check the common evaluation set")
        n, values = panel_median(r, g)
        add(name, "All", n, values)
        summaries[name] = values
        if name == "Malignant":
            n, values = panel_median(r, g, panels[name])
            add(name, "TCGA-locked", n, values)
            pd.DataFrame({"Name": g, "protein_pcc": r[0], "locked": g.isin(panels[name])}).to_csv(
                out / "Malignant_protein_per_gene.csv", index=False
            )
        else:
            if not g.equals(pd.Index(shared)):
                raise ValueError("Pseudobulk contrasts require the same genes")
            per_gene[names[name]] = r[0]
        if args.descriptive and name in ("Malignant", RNA_WEIGHTS):
            results[name] = (g, r)

    for other, contrast in [
        (RNA_WEIGHTS, HE_MINUS_RNA),
        ("Fixed TCGA weights", HE_MINUS_FIXED),
        ("Composition only", HE_MINUS_COMPOSITION),
    ]:
        if other in summaries:
            add(
                contrast,
                "All",
                len(shared),
                summaries[HE_WEIGHTS] - summaries[other],
                "Paired difference",
            )
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out / "Protein_CIs.csv", index=False)
    per_gene.to_csv(out / "Protein_weight_controls.csv", index=False)

    if args.descriptive:
        from conditional_panels import descriptive_protein

        strata = descriptive_protein(
            profiles["Malignant"], protein, cohort / "deconv/cptac_bulk_counts.tsv.gz", directory
        )
        rows = []
        for name, (g, r) in results.items():
            for label, selected in strata.items():
                n, values = panel_median(r, g, selected)
                add(name, label, n, values, selection="CPTAC-selected, conditional")
        pd.DataFrame(rows, columns=COLUMNS).to_csv(out / "Protein_conditional.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument(
        "--image-only",
        action="store_true",
        help="Run without any CPTAC RNA, write under OUT/image_only/",
    )
    parser.add_argument(
        "--proteomics",
        type=Path,
        help="Optional patient by gene TSV exported from UMich TMT, first column IDs",
    )
    args = parser.parse_args()
    if args.image_only and args.descriptive:
        parser.error("CPTAC-selected strata require RNA. Omit --descriptive for --image-only.")
    genes, panels = prepare_panels(args.root / TRAIN, args.out, args.stage)
    if args.stage != "develop":
        evaluate(args, genes, panels)


if __name__ == "__main__":
    main()
