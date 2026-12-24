"""Figure 2e. Recompute two-sided Fisher tests from the Figure 2 RNA outputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from validation_inputs import N_FOLDS
from validation_stats import correlations


def pooled_pcc(train, cell, genes):
    """The overlap analysis pools out-of-fold predictions, unlike TCGA panel ranking."""
    folder = train / "results" / f"{cell}_preds"

    def read(name):
        return pd.DataFrame(
            np.vstack(
                [np.loadtxt(folder / f"result_{k}_0/{name}.txt", ndmin=2) for k in range(N_FOLDS)]
            ),
            columns=genes,
        )

    x, y = read("test_preds"), read("test_labels")
    return pd.Series(correlations(x, y, np.ones((1, len(x))))[0], index=genes)


def overlap(internal, external):
    """Use every commonly measured gene for both margins of the same 2x2 table."""
    common = internal.index.intersection(external.index)
    if not len(common) or not internal.index.is_unique or not external.index.is_unique:
        raise ValueError("Expected nonempty, distinct common genes")
    a, b = internal.loc[common] > 0.4, external.loc[common] > 0.4
    k = int((a & b).sum())
    first, second = int(a.sum()) - k, int(b.sum()) - k
    total = k + first + second
    table = [[k, first], [second, len(common) - total]]
    p = fisher_exact(table, alternative="two-sided").pvalue
    return dict(
        tcga=k + first,
        cptac=k + second,
        universe=len(common),
        shared=k,
        tcga_only=first,
        cptac_only=second,
        p=p,
        jaccard=k / total if total else np.nan,
    )


def write_overlaps(per_gene, out):
    rows = []
    for cell, frame in per_gene.groupby("cell", sort=False):
        frame = frame.set_index("gene")
        rows.append({"cell": cell, **overlap(frame.tcga_pooled, frame.cptac)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "Fig2e_overlap.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figure2"))
    args = parser.parse_args()
    path = args.out / "RNA_per_gene.csv"
    if not path.exists():
        parser.error("Run figures/paper/fig_ci_compute.py first to generate RNA_per_gene.csv")
    write_overlaps(pd.read_csv(path, float_precision="round_trip"), args.out)
