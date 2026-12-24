"""Patient-level uncertainty for median gene-wise Pearson correlations."""

import numpy as np
import pandas as pd


def patient_weights(n, resamples=1000):
    """Row zero is the original sample. Subsequent rows count paired patient draws."""
    if n < 2 or resamples < 1:
        raise ValueError("Need at least two patients and one resample")
    rng = np.random.default_rng(42)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
    return np.vstack((np.ones(n), counts))


def estimate(draws):
    """Point estimate and pointwise 95% percentile interval."""
    if len(draws) < 2 or not np.isfinite(draws).all():
        raise ValueError("Undefined median or difference in a patient draw")
    return [draws[0], *np.quantile(draws[1:], [0.025, 0.975])]


def correlations(pred, observed, counts):
    """One Pearson r per draw and gene. Missing protein measurements are pairwise masked."""
    if not pred.index.equals(observed.index) or not pred.columns.equals(observed.columns):
        raise ValueError("Align patients and genes before computing correlations")
    if not pred.index.is_unique or not pred.columns.is_unique:
        raise ValueError("Duplicate patient or gene")
    a, b = pred.to_numpy(float), observed.to_numpy(float)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite predictions")
    if counts.shape[1] != len(a) or (counts < 0).any():
        raise ValueError("Invalid patient counts")
    observed_mask = np.isfinite(b)
    if not observed_mask.any(axis=0).all():
        raise ValueError("No measurements for at least one gene")

    # Center once for stability. Subtract the weighted mean again within every draw.
    def centered(values):
        offset = np.nanmedian(np.where(observed_mask, values, np.nan), axis=0)
        return np.where(observed_mask, values - offset, 0.0)

    u, v = centered(a), centered(b)
    mask = observed_mask.astype(float)
    uu, uv, vv = u * u, u * v, v * v
    result = np.full((len(counts), len(pred.columns)), np.nan)
    for i in range(0, len(counts), 50):
        w = counts[i : i + 50]
        n, x, y = w @ mask, w @ u, w @ v
        xx, yy = w @ uu, w @ vv
        with np.errstate(invalid="ignore", divide="ignore"):
            vx, vy = xx - x * x / n, yy - y * y / n
            valid = (n >= 2) & (vx > 1e-13 * xx) & (vy > 1e-13 * yy)
            np.divide(
                w @ uv - x * y / n, np.sqrt(vx * vy), where=valid, out=result[i : i + len(w)]
            )
    return result


def panel_median(r, genes, panel=None):
    """Restrict to evaluable members of a fixed panel. Never fill gaps by re-ranking."""
    keep = np.isfinite(r[0])
    if panel is not None:
        keep &= pd.Index(genes).isin(panel)
    if not keep.any():
        raise ValueError("No evaluable genes in the requested panel")
    return int(keep.sum()), np.nanmedian(r[:, keep], axis=1)
