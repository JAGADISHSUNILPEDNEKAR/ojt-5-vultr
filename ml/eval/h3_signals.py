"""H3's case-level detector scores (DD-12 Set A), computed from predictions already made, for results.DETECTOR_COLUMNS.

Per case-condition of the scored model (M0 seed 0, the identity pass for its metrics):
- entropy: the mean voxel entropy, in nats, of the identity pass's softmax inside its predicted WT (band 0). When the
  predicted WT is empty, it is the mean inside the brain mask: the voxels where any input channel is non-zero in the
  observed input.
- tta_disagreement: 1 - the mean pairwise Dice over the 28 pairs of the 8 TTA passes, per region (a pair that is empty in
  both members counts as Dice 1), then the maximum over ET and TC. The maximum matches S1's failure risk, which the worse
  of ET and TC sets.
- ensemble_disagreement: the same over the identity predictions of M0 seeds 0, 1 and 2 (3 pairs). It is a signal only;
  no ensemble segmentation is formed.
- tta_volume_variance (secondary): the coefficient of variation of the predicted TC volume across the 8 passes, with the
  population SD; 0 when every pass is empty.

Failed inference (REG-12 P1): "for H3 its detector score is the least confident value". That is log 4 for entropy, 1 for
either disagreement, and sqrt(7) for the TC-volume CV, the largest CV that 8 non-negative volumes can have; each such score
is flagged. A failed identity pass makes every signal least confident. A failed TTA pass affects only the TTA signals, and
a failed seed only the ensemble signal.

The per-region components come from `ml.eval.detector_signals`, with every choice passed explicitly.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.eval import detector_signals as ds
from ml.eval import metrics, results

H3_REGIONS = ("ET", "TC")
REGION_COMBINATION = "max"
BOTH_EMPTY_PAIR_DICE = 1.0
N_TTA_PASSES = 8  # the register's tta_passes; Q4's rule may fix 4 (H3 specification, Set A)
PASS_COUNTS = (8, 4)
ENSEMBLE_SIZE = 3
DETECTORS = ("entropy", "tta_disagreement", "ensemble_disagreement", "tta_volume_variance")
LEAST_CONFIDENT = {"entropy": ds.MAX_ENTROPY_NATS, "tta_disagreement": 1.0, "ensemble_disagreement": 1.0,
                   "tta_volume_variance": math.sqrt(N_TTA_PASSES - 1)}
STATUS_OK = "ok"
STATUS_BRAIN_FALLBACK = "brain_mask_fallback"
STATUS_FAILED = "inference_failed_least_confident"
STATUSES = (STATUS_OK, STATUS_BRAIN_FALLBACK, STATUS_FAILED)
SCORE_COLUMNS = [*results.DETECTOR_COLUMNS, "status"]


def brain_mask(observed_volumes) -> np.ndarray:
    """Voxels where any input channel of the observed (possibly degraded) input is non-zero."""
    vols = observed_volumes.values() if isinstance(observed_volumes, dict) else observed_volumes
    return np.any(np.stack([np.asarray(v) for v in vols]) != 0, axis=0)


def entropy_score(case: dict, identity_probs: np.ndarray, identity_labels: np.ndarray, brain: np.ndarray) -> tuple[float, str]:
    rows = ds.entropy_rows(case, probabilities={"s": identity_probs}, expected_members=["s"], aggregation=None,
                           region_labels=identity_labels, region_labels_from="s", band_voxels=0, band_connectivity=None,
                           empty_region="undefined")
    wt = next(r for r in rows if r["region"] == "WT")
    if wt["status"] == ds.STATUS_OK:
        return float(wt["value"]), STATUS_OK
    if not np.asarray(brain, dtype=bool).any():
        raise ds.SignalUndefined("the predicted WT and the brain mask are both empty")
    return float(ds.voxel_entropy(ds.validate_probabilities(identity_probs))[np.asarray(brain, dtype=bool)].mean()), STATUS_BRAIN_FALLBACK


def disagreement_score(case: dict, signal: str, predictions: dict) -> float:
    rows = ds.disagreement_rows(case, signal=signal, predictions=predictions, expected_members=sorted(predictions),
                                both_empty_pair=BOTH_EMPTY_PAIR_DICE)
    return ds.combine_regions({r["region"]: r["value"] for r in rows}, regions=H3_REGIONS, method=REGION_COMBINATION)


def least_confident(n_passes: int = N_TTA_PASSES) -> dict:
    """The least confident value of each detector; the TC-volume CV's is sqrt(n - 1) for n passes."""
    if n_passes not in PASS_COUNTS:
        raise ValueError(f"n_passes must be one of the registered counts {PASS_COUNTS}")
    return {**LEAST_CONFIDENT, "tta_volume_variance": math.sqrt(n_passes - 1)}


def tc_volume_cv(predictions: dict) -> float:
    if len(predictions) not in PASS_COUNTS:
        raise ValueError(f"the TC-volume CV needs one of the registered pass sets {PASS_COUNTS}")
    volumes = np.array([np.count_nonzero(metrics.region_mask(np.asarray(p), "TC")) for p in predictions.values()], dtype=np.float64)
    mean = volumes.mean()
    return 0.0 if mean == 0 else float(volumes.std(ddof=0) / mean)


def case_scores(case: dict, *, identity_probs, identity_labels, brain, tta_labels, seed_labels,
                identity_failed: bool, tta_failed: bool, seeds_failed: bool, n_passes: int = N_TTA_PASSES) -> dict:
    """{detector: (score, status)} for one case-condition of the scored model; n_passes is the registered pass set's size."""
    worst = least_confident(n_passes)
    if identity_failed:
        return {d: (worst[d], STATUS_FAILED) for d in DETECTORS}
    out = {"entropy": entropy_score(case, identity_probs, identity_labels, brain)}
    if tta_failed:
        out["tta_disagreement"] = (worst["tta_disagreement"], STATUS_FAILED)
        out["tta_volume_variance"] = (worst["tta_volume_variance"], STATUS_FAILED)
    else:
        if len(tta_labels) != n_passes:
            raise ValueError(f"tta_disagreement needs the {n_passes} registered passes")
        out["tta_disagreement"] = (disagreement_score(case, "tta_disagreement", tta_labels), STATUS_OK)
        out["tta_volume_variance"] = (tc_volume_cv(tta_labels), STATUS_OK)
    if seeds_failed:
        out["ensemble_disagreement"] = (worst["ensemble_disagreement"], STATUS_FAILED)
    else:
        if len(seed_labels) != ENSEMBLE_SIZE:
            raise ValueError(f"ensemble_disagreement needs the identity predictions of exactly {ENSEMBLE_SIZE} seeds (ensemble_size)")
        out["ensemble_disagreement"] = (disagreement_score(case, "ensemble_disagreement", seed_labels), STATUS_OK)
    return out


def score_rows(case: dict, scores: dict, *, model_id: str, seed: int, source_file: str, source_sha256: str) -> list[dict]:
    return [{"case_id": case["case_id"], "cohort": case["cohort"], "model_id": model_id, "seed": seed,
             "condition_id": case["condition_id"], "detector": d, "score": float(s), "source_file": source_file,
             "source_sha256": source_sha256, "status": st} for d, (s, st) in scores.items()]


def validate_scores(df: pd.DataFrame, n_passes: int = N_TTA_PASSES) -> list[str]:
    """Errors in a detector-score table; empty when it is sound. Nothing is dropped."""
    errors = [f"missing column {c}" for c in SCORE_COLUMNS if c not in df.columns]
    if errors:
        return errors
    if df.duplicated(["case_id", "cohort", "model_id", "seed", "condition_id", "detector"]).any():
        errors.append("duplicate (case, model, seed, condition, detector) rows")
    if not df["detector"].isin(DETECTORS).all():
        errors.append("unknown detector")
    if not df["status"].isin(STATUSES).all():
        errors.append("unknown status")
    score = pd.to_numeric(df["score"], errors="coerce")
    if not np.isfinite(score).all():
        errors.append("non-finite score")
    for d, high in least_confident(n_passes).items():
        rows = df["detector"].eq(d)
        if ((score[rows] < 0) | (score[rows] > high + 1e-9)).any():
            errors.append(f"{d} score outside [0, {high:g}]")
        failed = rows & df["status"].eq(STATUS_FAILED)
        if (score[failed] != high).any():
            errors.append(f"{d}: a failed case-condition not at the least confident value")
    if (df["status"].eq(STATUS_BRAIN_FALLBACK) & ~df["detector"].eq("entropy")).any():
        errors.append("brain-mask fallback outside entropy")
    return errors
