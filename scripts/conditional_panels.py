"""Original CPTAC-selected panels for descriptive comparisons only (S2 and S9).

Called only with --descriptive. The intervals condition on selection in CPTAC
and cannot remove selection bias. These results never enter TCGA panel ranking.
"""

import numpy as np
import pandas as pd
from validation_inputs import TOP_K, log_cpm, rna_reference
from validation_stats import correlations, estimate


def descriptive_rna(cell, pred, truth, point, rng):
    chosen = pd.Series(point, index=pred.columns).dropna().nlargest(TOP_K).index
    n = len(pred)
    # Reproduce the original shared RandomState stream, in training cell order.
    idx = rng.randint(0, n, (2000, n))
    counts = np.array([np.bincount(row, minlength=n) for row in idx], dtype=float)
    r = correlations(pred[chosen], truth[chosen], counts)
    medians = np.r_[
        pd.Series(point, index=pred.columns).loc[chosen].median(), np.nanmedian(r, axis=1)
    ]
    return [cell, "CPTAC-selected, conditional", n, len(chosen), *estimate(medians), len(idx)]


def descriptive_protein(pred, protein, bulk_file, reference):
    """Reconstruct both CPTAC filters only after primary protein estimates are complete."""
    counts = pd.read_csv(bulk_file, sep="\t", index_col=0).T.loc[protein.index]
    observed = log_cpm(counts)
    deconvolved = rna_reference(reference, "Malignant", protein.index)
    ceiling = observed.corrwith(protein)
    agreement = pred.corrwith(deconvolved)
    hi = ceiling.index[ceiling > 0.4]
    well = agreement.index[agreement > 0.4]
    return {"High ceiling": hi, "Well-predicted": well, "Both": hi.intersection(well)}
