"""ET-presence reporting (EVAL-1 Q6, EV-10; DD-12): a descriptive analysis outside every Holm family.

On the clean condition, for one arm's scored model (seed 0), it reports a 2 x 2 table: reference ET present or absent,
against predicted ET present or absent. A prediction counts as present if any ET voxel survives the connected-component
filter, which is when the per-case table's predicted ET volume is above 0. The report gives sensitivity and specificity with
Wilson 95% CIs. The AUROC of the predicted ET volume is reported only if at least 10 references have no ET; it is computed
as the AUROC for "reference ET absent", scored by the negated predicted ET volume, which is the same number.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.eval import detection

Z95 = 1.959963984540054
MIN_ABSENT_FOR_AUROC = 10


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float] | tuple[None, None]:
    """Wilson score interval for k successes in n trials; (None, None) when n = 0."""
    if n == 0:
        return None, None
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)  # exact at the boundaries, where rounding would leave 1e-16
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def et_presence(per_case: pd.DataFrame, *, model_id: str, seed: int = 0, condition: str = "clean") -> dict:
    """The 2 x 2 counts, sensitivity and specificity with Wilson CIs, and the AUROC when it may be reported."""
    sub = per_case[(per_case["model_id"] == model_id) & (per_case["seed"] == seed) & (per_case["condition_id"] == condition)
                   & (per_case["region"] == "ET")]
    if sub.empty:
        raise ValueError(f"no ET rows for {model_id} seed {seed} on {condition}")
    if sub["case_id"].duplicated().any():
        raise ValueError("more than one ET row per case: one table per model and seed")
    ref = pd.to_numeric(sub["vol_ref_ml"], errors="raise").to_numpy(float) > 0
    pred = pd.to_numeric(sub["vol_pred_ml"], errors="raise").to_numpy(float) > 0
    tp, fn = int(np.sum(ref & pred)), int(np.sum(ref & ~pred))
    fp, tn = int(np.sum(~ref & pred)), int(np.sum(~ref & ~pred))
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    out = {"model_id": model_id, "seed": seed, "condition_id": condition, "n": len(sub), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
           "sensitivity": sens, "sensitivity_ci": wilson_ci(tp, tp + fn), "specificity": spec, "specificity_ci": wilson_ci(tn, tn + fp),
           "analysis": "descriptive, outside every Holm family (EV-10)"}
    auroc = detection.auroc_with_rule(~ref, -pd.to_numeric(sub["vol_pred_ml"]).to_numpy(float), min_positives=MIN_ABSENT_FOR_AUROC)
    out.update(auroc_predicted_et_volume=auroc["auroc"], auroc_status=auroc["status"], n_reference_et_absent=int(np.sum(~ref)))
    return out
