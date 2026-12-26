"""Explore CPTAC agreement by primary site using the Figure 2 TCGA gene lists."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from validation_inputs import (
    EXTERNAL,
    PRIMARY,
    ROOT,
    TRAIN,
    load_features,
    predict,
    prepare_panels,
    read_matrix,
    rna_reference,
)
from validation_stats import correlations, estimate, panel_median, patient_weights

MIN_SITE_SIZE = 10
RESAMPLES = 1000
COLUMNS = [
    "CPTAC site",
    "Patients",
    "RNA reference",
    "Cell type",
    "Genes",
    "Median PCC",
    "PCC 95% CI low",
    "PCC 95% CI high",
    "Score ρ",
    "ρ 95% CI low",
    "ρ 95% CI high",
    "Patient resamples",
]


def site_groups(path, patients):
    """Keep small sites in the pooled cohort and group base of tongue with oropharynx."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Supply --sites with case and site_organ columns. See docs/figure2.md. Missing {path}"
        )
    table = pd.read_csv(path, usecols=["case", "site_organ"], dtype=str)
    ids = table["case"].str.strip()
    if ids.isna().any() or (ids == "").any() or not ids.is_unique:
        raise ValueError("Missing or duplicate case in the primary site table")
    sites = table.set_index(ids)["site_organ"].reindex(patients).str.strip()
    if sites.isna().any() or (sites == "").any():
        raise ValueError("Missing primary site for a matched CPTAC patient")
    sites = sites.replace(
        {
            "Oropharynx, NOS": "Oropharynx",
            "Tonsil, NOS": "Oropharynx",
            "Base of tongue, NOS": "Oropharynx",
        }
    )
    groups = {}
    for site, group in sites.groupby(sites):
        if len(group) < MIN_SITE_SIZE:
            continue
        label = site.removesuffix(", NOS")
        if label in groups or label == "All sites":
            raise ValueError("Ambiguous site label in the primary site table")
        groups[label] = group.index
    groups["All sites"] = patients
    return groups


def spearman_draws(scores, fractions, counts):
    """Rerank raw scores and fractions within each paired patient sample, including ties."""
    if not scores.index.equals(fractions.index) or not scores.index.is_unique:
        raise ValueError("Align unique patient IDs before calculating Spearman correlations")
    x, y = scores.to_numpy(float), fractions.to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite abundance score or RNA fraction")
    if ((y < 0) | (y > 1)).any():
        raise ValueError("RNA fractions must be between 0 and 1")
    ids = np.arange(len(x))
    samples = np.stack([np.repeat(ids, row) for row in counts.astype(int)])
    a = rankdata(x[samples], axis=1, method="average")
    b = rankdata(y[samples], axis=1, method="average")
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    if (denom == 0).any():
        raise ValueError("Undefined Spearman correlation in a patient sample")
    return (a * b).sum(axis=1) / denom


def summarize(site, cell, pred, targets, scores, fractions, counts):
    """Use identical patients, genes and resamples for each evaluation reference."""
    if not pred.index.equals(scores.index) or targets.keys() != fractions.keys():
        raise ValueError("Expression and abundance must use the same patients and references")
    pcc = {ref: correlations(pred, target, counts) for ref, target in targets.items()}
    valid = np.logical_and.reduce([np.isfinite(r) for r in pcc.values()])
    if not (valid & valid[0]).any(axis=1).all():
        raise ValueError(f"No shared evaluable genes in a sample for {cell} in {site}")
    rows = []
    for ref, r in pcc.items():
        # Keep only members evaluable in both this group and the corresponding draw.
        n, medians = panel_median(np.where(valid, r, np.nan), pred.columns)
        rho = spearman_draws(scores, fractions[ref], counts)
        rows.append(
            [site, len(pred), ref, cell, n, *estimate(medians), *estimate(rho), len(counts) - 1]
        )
    return rows


def evaluate(cohort, train, genes, panels, folders, sites):
    if len({p.resolve() for p in folders.values()}) != len(folders):
        raise ValueError("Supply distinct directories for the three RNA references")
    theta = {ref: read_matrix(folder / "theta.csv") for ref, folder in folders.items()}
    patients = theta["Oropharyngeal"].index.sort_values()
    groups = site_groups(sites, patients)
    draws = {site: patient_weights(len(group), RESAMPLES) for site, group in groups.items()}
    scores = read_matrix(cohort / "pred_abundance.csv", patients)
    features = load_features(cohort)
    rows = []
    for cell, columns in genes.items():
        pred = predict(train, features, cell, columns).loc[patients]
        targets = {ref: rna_reference(path, cell, patients) for ref, path in folders.items()}
        shared = panels[cell].intersection(pred.columns, sort=False)
        for target in targets.values():
            shared = shared.intersection(target.columns, sort=False)
        if shared.empty:
            raise ValueError(f"No shared TCGA panel genes for {cell}")
        for site, ids in groups.items():
            rows.extend(
                summarize(
                    site,
                    cell,
                    pred.loc[ids, shared],
                    {ref: frame.loc[ids, shared] for ref, frame in targets.items()},
                    scores.loc[ids, cell],
                    {ref: frame.loc[ids, cell] for ref, frame in theta.items()},
                    draws[site],
                )
            )
        print(f"Completed {cell}", flush=True)
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory containing run/")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/figure2"),
        help="Directory containing TCGA_locks.csv and receiving CPTAC_subsites.csv",
    )
    parser.add_argument("--sites", type=Path, help="CSV containing case and site_organ")
    parser.add_argument("--reference", type=Path, help="Primary oropharyngeal BayesPrism directory")
    parser.add_argument(
        "--references",
        nargs=2,
        type=Path,
        metavar=("PURAM_DIR", "ATLAS_DIR"),
        help="Puram and multisite BayesPrism directories, in Figure 2 order",
    )
    args = parser.parse_args()
    train, cohort = args.root / TRAIN, args.root / EXTERNAL
    genes, panels = prepare_panels(train, args.out, "evaluate")
    puram, atlas = args.references or (
        cohort / "deconv/bayesprism",
        cohort / "deconv/bayesprism_dkfz_matched",
    )
    folders = {
        "Oropharyngeal": args.reference or cohort / PRIMARY,
        "Multisite": atlas,
        "Puram": puram,
    }
    sites = args.sites or cohort / "gdc_site_smoking.csv"
    result = evaluate(cohort, train, genes, panels, folders, sites)
    output = args.out / "CPTAC_subsites.csv"
    result.to_csv(output, index=False)
    print(f"Wrote {len(result)} aggregate rows to {output}")


if __name__ == "__main__":
    main()
