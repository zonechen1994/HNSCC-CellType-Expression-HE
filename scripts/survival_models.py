"""Cox association estimates, separate from the transported prediction models."""

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import false_discovery_control
from survival_inputs import ADJUST, CELLS, OS


def fit(data, covariates):
    return CoxPHFitter().fit(data[OS + covariates], "time_days", "event")


def associations(data, exposure, cohort, mode):
    """Estimate associations within a cohort. Exposure definitions are fixed upstream."""
    if mode not in ("continuous", "median", "maxstat"):
        raise ValueError("Unknown exposure definition")
    if not data.index.equals(exposure.index) or not np.isfinite(exposure.to_numpy()).all():
        raise ValueError("Exposures must align with the analysis rows")
    cov = ADJUST[cohort]
    models = {"unadjusted": [], "clinical": cov}
    if mode != "maxstat":
        models.update(hpv_subset_clinical=cov, clinical_hpv=cov + ["hpv"])
    rows, diagnostics = [], []
    for cell in CELLS:
        frame = data.assign(score=exposure[cell])
        for name, xs in models.items():
            # Same complete cases with and without HPV (TCGA) or p16 (HANCOCK).
            required = xs + (["hpv"] if name == "hpv_subset_clinical" else [])
            cols = xs + ["score"]
            d = frame.dropna(subset=required)[OS + cols]
            model = fit(d, cols)
            s = model.summary.loc["score"]
            row = {
                "cohort": cohort,
                "cell": cell,
                "mode": mode,
                "model": name,
                "n": len(d),
                "events": int(d.event.sum()),
                "HR": s["exp(coef)"],
                "lo": s["exp(coef) lower 95%"],
                "hi": s["exp(coef) upper 95%"],
                "p": s["p"],
            }
            if mode == "continuous" and name == "clinical":
                ph = proportional_hazard_test(model, d, time_transform="rank").summary["p"]
                row.update(ph_score=ph["score"], ph_any_bonf=min(1.0, len(cols) * ph.min()))
                diagnostics.extend(
                    {"cohort": cohort, "cell": cell, "term": x, "ph_p": p} for x, p in ph.items()
                )
            if mode != "continuous":
                row.update(
                    n_high=int(d.score.sum()), events_high=int(d.loc[d.score.eq(1), "event"].sum())
                )
            rows.append(row)
    result = pd.DataFrame(rows)
    if (
        not result.groupby("model").size().eq(len(CELLS)).all()
        or not np.isfinite(result[["HR", "lo", "hi", "p"]]).all().all()
    ):
        raise ValueError("Every model specification requires eight finite estimates")
    # One BH family per cohort, exposure definition and model specification.
    result["q_within_8"] = result.groupby("model").p.transform(
        lambda p: false_discovery_control(p, method="bh")
    )
    return result, pd.DataFrame(diagnostics)
