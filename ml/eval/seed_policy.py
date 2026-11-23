"""SH-1 (`seed_handling`, OA-50): which seeds each contrast averages over (DD-23).

- **Valid seed:** a seed is valid for an arm only if that arm has a COMPLETED, non-invalidated confirmatory checkpoint for it
  (REG-5a, REG-5b): the checkpoint that `ml.eval.allowlist.confirmatory_checkpoint` accepts. A completed retry with the same
  seed and configuration restores validity; the failed attempt is never analysed. The caller records one verdict per planned
  arm and seed (`training_seeds`, REG-2). A missing or extra verdict is a refusal, never a default.
- **Within one arm** (H1: M0 degraded − clean): all of that arm's valid seeds.
- **Between two arms:** only the valid seeds both share, for every statistic of that contrast (seed 0 for M3 − M1).
- **No valid shared seed:** the contrast is not estimable (`NotEstimable`). Nothing is substituted, no seed is chosen by
  observed performance, there is no fallback, and no unmatched-seed comparison is offered in its place.
- **Sensitivity:** a version over all of each arm's valid seeds exists only as a labelled sensitivity analysis, and only when
  the confirmatory contrast is estimable.
- **Seed SD** is reported per arm (`seed_spread`).

Seeds are chosen from validity alone: `contrast_seeds` never sees an outcome.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from ml.eval import results
from ml.train.config import PLANNED_SEEDS

CONFIRMATORY = "confirmatory (SH-1: shared valid seeds)"
SENSITIVITY = "sensitivity (SH-1: all valid seeds of each arm; never a substitute for the confirmatory result)"


class NotEstimable(ValueError):
    """SH-1: the contrast's arms share no valid seed, so it is not estimable and nothing is reported in its place."""


def valid_seeds(verdicts: Mapping[str, Mapping[int, bool]]) -> dict[str, tuple[int, ...]]:
    """{arm: valid seeds}, from one True/False verdict per planned seed of each arm named."""
    out = {}
    for arm, seeds in verdicts.items():
        if arm not in PLANNED_SEEDS:
            raise ValueError(f"{arm!r} is not a planned arm")
        if set(seeds) != set(PLANNED_SEEDS[arm]) or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) for s in seeds):
            raise ValueError(f"{arm} needs a verdict for exactly its planned seeds {PLANNED_SEEDS[arm]}")
        if any(not isinstance(v, bool) for v in seeds.values()):
            raise ValueError(f"{arm}: each verdict is True or False")
        out[arm] = tuple(sorted(int(s) for s, ok in seeds.items() if ok))
    return out


def contrast_seeds(valid: Mapping[str, tuple[int, ...]], arm: str, ref: str | None = None) -> tuple[int, ...]:
    """The seeds a contrast uses: all of the arm's valid seeds within one arm; the shared valid seeds between two arms."""
    if ref is None or ref == arm:
        if not valid[arm]:
            raise NotEstimable(f"{arm} has no valid seed")
        return tuple(valid[arm])
    shared = tuple(sorted(set(valid[arm]) & set(valid[ref])))
    if not shared:
        raise NotEstimable(f"{arm} and {ref} share no valid seed: the contrast is not estimable, and no unmatched-seed "
                           "comparison is reported in its place (SH-1)")
    return shared


def _arm_rows(per_case: pd.DataFrame, valid, arm: str) -> pd.DataFrame:
    rows = per_case[per_case["model_id"] == arm]
    if rows.empty:
        raise ValueError(f"no rows for {arm}")
    invalid = sorted(set(pd.to_numeric(rows["seed"]).astype(int)) - set(valid[arm]))
    if invalid:
        raise ValueError(f"{arm} has rows for seeds that are not valid {invalid}; an invalid seed's outputs are never analysed")
    return rows


def contrast_rows(per_case: pd.DataFrame, valid, arm: str, ref: str | None = None, value: str = "dice") -> dict:
    """The seed-averaged rows a contrast's statistics take, with the seeds used and the label."""
    seeds = contrast_seeds(valid, arm, ref)
    arms = [arm] if ref in (None, arm) else [arm, ref]
    frames = [results.seed_average(_arm_rows(per_case, valid, a), value, seeds=seeds) for a in arms]
    return {"rows": pd.concat(frames, ignore_index=True), "seeds": seeds, "label": CONFIRMATORY}


def sensitivity_rows(per_case: pd.DataFrame, valid, arm: str, ref: str, value: str = "dice") -> dict:
    """The labelled all-valid-seeds version of a two-arm contrast; refused when the confirmatory contrast is not estimable."""
    if ref == arm:
        raise ValueError("a within-arm contrast already uses all of the arm's valid seeds")
    contrast_seeds(valid, arm, ref)  # NotEstimable here means no sensitivity version either
    frames = [results.seed_average(_arm_rows(per_case, valid, a), value, seeds=valid[a]) for a in (arm, ref)]
    return {"rows": pd.concat(frames, ignore_index=True), "seeds": {arm: tuple(valid[arm]), ref: tuple(valid[ref])}, "label": SENSITIVITY}


def seed_spread(per_case: pd.DataFrame, valid, arm: str, value: str = "dice") -> pd.DataFrame:
    """Per condition and region: each valid seed's mean over cases, their mean and their SD across seeds (NaN for one seed)."""
    rows = _arm_rows(per_case, valid, arm)
    rows = rows[pd.to_numeric(rows["seed"]).astype(int).isin(valid[arm])]
    per_seed = rows.groupby(["condition_id", "region", "seed"], sort=True)[value].mean().unstack("seed")
    missing = sorted(set(valid[arm]) - {int(s) for s in per_seed.columns})
    if missing:
        raise ValueError(f"{arm} has no rows for valid seeds {missing}")
    out = per_seed.rename(columns=lambda s: f"seed_{int(s)}_mean")
    out["mean_over_seeds"] = per_seed.mean(axis=1)
    out["sd_over_seeds"] = per_seed.std(axis=1, ddof=1) if per_seed.shape[1] > 1 else np.nan
    return out.reset_index().assign(model_id=arm, n_seeds=per_seed.shape[1])
