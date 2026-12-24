"""Build the revised Table 2 from the continuous clinical Cox results."""

import argparse
from pathlib import Path

import pandas as pd
from survival_inputs import CELLS

TABLE_ORDER = (
    "T cell",
    "B cell",
    "Fibroblast",
    "Dendritic",
    "Endothelial",
    "Macrophage",
    "Malignant",
    "Mast",
)


def table2(results):
    keep = results.loc[results.model.eq("clinical") & results["mode"].eq("continuous")]
    if len(keep) != 2 * len(CELLS) or set(keep.cohort) != {"TCGA", "HANCOCK"}:
        raise ValueError("Table 2 needs continuous clinical estimates for both cohorts")
    table = pd.DataFrame(index=pd.Index(TABLE_ORDER, name="Cell type"))
    for cohort in ("TCGA", "HANCOCK"):
        block = keep.loc[keep.cohort.eq(cohort)].set_index("cell", verify_integrity=True)
        if set(block.index) != set(CELLS):
            raise ValueError(f"Incomplete set of results for {cohort}")
        table[f"{cohort} HR (95% CI)"] = block.apply(
            lambda r: f"{r.HR:.2f} ({r.lo:.2f}-{r.hi:.2f})", axis=1
        )
        table[f"{cohort} P"] = block.p.map("{:.4f}".format)
        table[f"{cohort} q"] = block.q_within_8.map("{:.4f}".format)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/survival/primary"))
    folder = parser.parse_args().out
    table2(pd.read_csv(folder / "Cox.csv")).to_csv(folder / "Table2.csv")
