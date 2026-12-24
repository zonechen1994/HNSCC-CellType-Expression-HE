"""Figure 2b,e. Evaluate fixed TCGA gene panels and all genes in CPTAC.

With --stage develop only TCGA is read. --stage evaluate requires the saved lists.
The optional --descriptive analysis writes a separate conditional result for S9a.
See docs/figure2.md for inputs and the original figure helpers.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from gene_overlap_analysis import pooled_pcc, write_overlaps
from validation_inputs import (
    EXTERNAL,
    PRIMARY,
    TRAIN,
    add_arguments,
    load_features,
    predict,
    prepare_panels,
    read_matrix,
    rna_reference,
)
from validation_stats import correlations, estimate, panel_median, patient_weights

COLUMNS = [
    "Cell type",
    "Panel",
    "Patients",
    "Genes",
    "Median PCC",
    "95% CI low",
    "95% CI high",
    "Patient resamples",
]


def compare_references(cell, panel, pred, primary, puram_dir, atlas_dir, weights):
    """Compare deconvolution references on matching patients and TCGA-locked genes."""
    targets = {
        "primary": primary,
        "atlas": rna_reference(atlas_dir, cell, pred.index),
        "puram": rna_reference(puram_dir, cell, pred.index),
    }
    common = panel.intersection(pred.columns)
    for target in targets.values():
        common = common.intersection(target.columns)
    draws = {
        key: correlations(pred[common], target[common], weights) for key, target in targets.items()
    }
    # A constant gene drops out of all three medians in that draw, with no replacement.
    valid = np.logical_and.reduce([np.isfinite(x) for x in draws.values()])
    valid &= valid[0].copy()
    sizes = valid.sum(axis=1)
    if not sizes.all():
        raise ValueError(f"No common evaluable genes for {cell}")
    matched = pd.DataFrame({"gene": common[valid[0]], "cell": cell})
    medians, rows = {}, []
    for name, sample in draws.items():
        matched[name] = sample[0, valid[0]]
        m = np.nanmedian(np.where(valid, sample, np.nan), axis=1)
        medians[name] = m
        delta = [np.nan] * 3
        if name != "primary":
            delta = estimate(m - medians["primary"])
        rows.append(
            [
                cell,
                len(pred),
                sizes[0],
                name,
                *estimate(m),
                *delta,
                len(m) - 1,
                sizes[1:].min(),
                sizes[1:].max(),
            ]
        )
    return matched, rows


def evaluate(args, genes, panels):
    train, cohort = args.root / TRAIN, args.root / EXTERNAL
    directory = args.reference or cohort / PRIMARY
    patients = read_matrix(directory / "theta.csv").sort_index().index
    weights = patient_weights(len(patients))
    features = load_features(cohort)
    rows, per_gene, summaries, descriptions = [], [], [], []
    matched, reference_cis = [], []
    if args.descriptive:
        from conditional_panels import descriptive_rna

        rng = np.random.RandomState(0)
    for cell, columns in genes.items():
        predicted = predict(train, features, cell, columns).loc[patients]
        observed = rna_reference(directory, cell, patients)
        common = columns.intersection(observed.columns)
        x, y = predicted[common], observed[common]
        r = correlations(x, y, weights)
        n, locked = panel_median(r, common, panels[cell])
        size, full = panel_median(r, common)
        for label, count, values in [("TCGA-locked", n, locked), ("All evaluable", size, full)]:
            rows.append([cell, label, len(patients), count, *estimate(values), len(values) - 1])
        summaries.append([cell, len(patients), n, *estimate(locked), size, full[0]])
        print(
            f"{cell}: TCGA-locked {n} genes, median {locked[0]:.6f}. "
            f"All {size} genes, median {full[0]:.6f}.",
            flush=True,
        )
        pooled = pooled_pcc(train, cell, columns)
        per_gene.append(
            pd.DataFrame(
                {
                    "cell": cell,
                    "gene": common,
                    "tcga_pooled": pooled.loc[common].values,
                    "cptac": r[0],
                    "locked": common.isin(panels[cell]),
                }
            )
        )
        if args.references:
            frame, refs = compare_references(
                cell, panels[cell], predicted, observed, *args.references, weights
            )
            matched.append(frame)
            reference_cis.extend(refs)
        if args.descriptive:
            descriptions.append(descriptive_rna(cell, x, y, r[0], rng))
    out = args.out
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out / "RNA_CIs.csv", index=False)
    pd.DataFrame(
        summaries,
        columns=["cell", "n_patients", "locked_n", "locked", "lo", "hi", "full_n", "full"],
    ).to_csv(out / "External_RNA.csv", index=False)
    all_genes = pd.concat(per_gene, ignore_index=True)
    all_genes.to_csv(out / "RNA_per_gene.csv", index=False)
    write_overlaps(all_genes, out)
    if matched:
        pd.concat(matched).to_csv(out / "Matched_RNA_genes.csv", index=False)
        pd.DataFrame(
            reference_cis,
            columns=[
                "cell",
                "patients",
                "common_locked_genes",
                "reference",
                "median_pcc",
                "ci95_lower",
                "ci95_upper",
                "delta_vs_primary",
                "delta_ci95_lower",
                "delta_ci95_upper",
                "n_resamples",
                "min_genes",
                "max_genes",
            ],
        ).to_csv(out / "Reference_CIs.csv", index=False)
    if descriptions:
        pd.DataFrame(descriptions, columns=COLUMNS).to_csv(
            out / "RNA_conditional.csv", index=False
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=["cptac", "cheap", "hpv"], default="cptac")
    add_arguments(parser)
    parser.add_argument(
        "--references",
        nargs=2,
        type=Path,
        metavar=("PURAM_DIR", "ATLAS_DIR"),
        help="Also compare the three single-cell references on common genes.",
    )
    args = parser.parse_args()
    if args.task != "cptac":
        import os

        os.environ["HNSC_ROOT"] = str(args.root.resolve())
        import original_ci

        return {"cheap": original_ci.cheap, "hpv": original_ci.hpv}[args.task]()
    genes, panels = prepare_panels(args.root / TRAIN, args.out, args.stage)
    if args.stage != "develop":
        evaluate(args, genes, panels)


if __name__ == "__main__":
    main()
