"""Compare newly computed Figure 2 results with Additional files 4 and 6."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from weight_labels import HE_MINUS_RNA, HE_WEIGHTS, RNA_WEIGHTS, normalize_profiles


def compare(observed, expected, keys, label, tol=1e-6):
    a, b = [t.set_index(keys).sort_index() for t in (observed, expected)]
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError(f"{label}: duplicate key")
    pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False, atol=tol, rtol=0)
    print(f"{label}: {len(b)} rows match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file6", type=Path, required=True)
    parser.add_argument("--file4", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results/figure2"))
    parser.add_argument("--descriptive", action="store_true")
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--check-image-only", action="store_true")
    args = parser.parse_args()

    def raw(name, folder=args.results):
        frame = pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")
        return normalize_profiles(frame)

    workbook = pd.ExcelFile(args.file6)

    def read(name):
        return normalize_profiles(workbook.parse(name))

    tables = {
        "TCGA_locks": ["cell", "rank"],
        "Malignant_protein_per_gene": ["Name"],
        "Protein_weight_controls": ["gene"],
        "External_RNA": ["cell"],
    }
    if args.references:
        tables.update(
            {"Matched_RNA_genes": ["cell", "gene"], "Reference_CIs": ["cell", "reference"]}
        )
    for name, keys in tables.items():
        frame, target = raw(name), read(name)
        if name == "External_RNA":
            target = target.drop(columns="external_selected")
        compare(frame, target, keys, name, 1e-12 if name == "TCGA_locks" else 1e-6)

    for kind, key in [("RNA", "Cell type"), ("Protein", "Profile or contrast")]:
        name = kind + "_CIs"
        frame, target = raw(name), read(name)
        conditional = target["Panel" if kind == "RNA" else "Selection"].str.startswith("CPTAC")
        compare(frame, target[~conditional], [key, "Panel"], name)
        if args.descriptive:
            compare(
                raw(kind + "_conditional"),
                target[conditional],
                [key, "Panel"],
                name + " (selected in CPTAC)",
            )

    # The supplied overlap tables use three significant digits for P and three decimals for J.
    overlap = raw("Fig2e_overlap")
    overlap.p = overlap.p.map(lambda x: float(f"{x:.2e}"))
    overlap.jaccard = overlap.jaccard.round(3)
    compare(overlap, read("Fig2e_overlap"), ["cell"], "Fig2e_overlap", 0)
    if args.file4:
        book4 = pd.ExcelFile(args.file4)
        compare(raw("RNA_CIs"), book4.parse("Fig2b_CPTAC"), ["Cell type", "Panel"], "Figure 2b")
        protein = raw("Protein_CIs")
        for panel, names in [
            ("Fig2c_protein", ["Malignant"]),
            ("Fig2d_pseudobulk", [HE_WEIGHTS, RNA_WEIGHTS, HE_MINUS_RNA]),
        ]:
            k = "Profile or contrast"
            compare(
                protein[protein[k].isin(names)],
                normalize_profiles(book4.parse(panel)),
                [k, "Panel"],
                panel,
            )
        converted = overlap.rename(
            columns=dict(
                zip(
                    overlap.columns,
                    [
                        "Cell type",
                        "TCGA well-predicted",
                        "CPTAC well-predicted",
                        "Universe",
                        "Shared",
                        "tcga_only",
                        "cptac_only",
                        "Two-sided Fisher exact P",
                        "Jaccard",
                    ],
                )
            )
        )
        compare(converted, book4.parse("Fig2e_overlap"), ["Cell type"], "Figure 2e", 0)

    if args.check_image_only:
        for name in ("Protein_CIs", "Protein_weight_controls", "Malignant_protein_per_gene"):
            a = raw(name)
            b = raw(name, args.results / "image_only")
            if name == "Protein_CIs":
                a = a.loc[~a["Profile or contrast"].isin([RNA_WEIGHTS, HE_MINUS_RNA])].reset_index(
                    drop=True
                )
            pd.testing.assert_frame_equal(a[b.columns], b, check_exact=True)
            print(f"{name}: identical with CPTAC RNA removed")


if __name__ == "__main__":
    main()
