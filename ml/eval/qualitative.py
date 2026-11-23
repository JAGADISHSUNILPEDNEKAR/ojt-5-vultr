"""`qualitative_example_rule` (B6-A, with DD-20's operational reading): which cases a qualitative figure shows (DD-29).

For one model, seed and condition, the cases are ordered by their case-level mean Dice over WT, TC and ET, ties broken by
the SHA-256 of the case ID (ascending). Worst is the first, best the last, and median the lower median, at index
(n - 1) // 2. The selection reads the per-case table only and is made before any image is viewed. It returns case IDs,
which stay where per-case tables stay (private session storage), never in a repository or governance.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

REGIONS = ("WT", "TC", "ET")


def select_examples(per_case: pd.DataFrame, *, model_id: str, seed: int, condition_id: str) -> dict:
    """{"worst": id, "median": id, "best": id, "n": n} for one model, seed and condition."""
    sub = per_case[(per_case["model_id"] == model_id) & (pd.to_numeric(per_case["seed"]) == seed) & (per_case["condition_id"] == condition_id)]
    if sub.empty:
        raise ValueError(f"no rows for {model_id} seed {seed} on {condition_id}")
    if sub.duplicated(["case_id", "region"]).any():
        raise ValueError("more than one row per case and region: one table per model and seed")
    wide = sub.pivot(index="case_id", columns="region", values="dice")
    if set(wide.columns) != set(REGIONS) or wide[list(REGIONS)].isna().any().any():
        raise ValueError("every case needs a WT, a TC and an ET Dice; undefined values are not allowed")
    quality = wide[list(REGIONS)].astype(float).mean(axis=1)
    if not np.all(np.isfinite(quality.to_numpy())):
        raise ValueError("a case-level mean Dice is not finite")
    order = sorted(quality.index, key=lambda cid: (float(quality[cid]), hashlib.sha256(str(cid).encode()).hexdigest()))
    return {"worst": order[0], "median": order[(len(order) - 1) // 2], "best": order[-1], "n": len(order),
            "rule": "qualitative_example_rule: max, lower median and min of the case-level mean Dice over WT, TC and ET; ties by SHA-256 of the case ID"}
