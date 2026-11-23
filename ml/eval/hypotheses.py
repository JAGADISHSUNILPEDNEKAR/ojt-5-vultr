"""Tier-1 hypothesis tests H1–H3 (prereg_v1.md §1, §5 K; decisions S1, S2, S5, S9).

Inputs are seed-averaged per-case rows of a single cohort (`results.seed_average`),
so every patient enters once. Every case must be complete (all conditions and
arms the test needs); incomplete patients are an error, never dropped. Each
bootstrap resamples *patients*: one draw keeps all of a patient's conditions
and arms together (patient-clustered), using the register's percentile method,
10,000 resamples and seed 0 unless told otherwise.

H3's decision needs a bootstrap-test p-value (Holm over its 2 contrasts), and so
do H2's per-region "partially supported" claims (Holm over 3). The method is your
D6 (`pvalue_percentile_inversion`, `stats.bootstrap_test_pvalue`) on the same
replicates as the CI. It is computed only when `pvalue_blocker` finds nothing:
the three p-value keys APPROVED, B equal to `bootstrap_resamples`, n at or above
its guard (H2 100, H3 95) and equal to the calibrated n = 250 (D11). Otherwise
those parts carry the blocker's reason instead of a number, and H3's decision is
`None` (not decidable). No fallback replaces a blocked p-value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.eval import detection, protocol, stats
from ml.eval.metrics import REGIONS
from ml.eval.protocol import CLEAN, GRADED_FAMILIES, PRIMARY_CONDITIONS

BOOTSTRAP_P_BLOCKER = "BLOCKED: the p-value convention for a bootstrap test is not in the protocol register"
PVALUE_KEYS = ("pvalue_percentile_inversion", "pvalue_sidedness", "inference_min_patients")
MIN_PATIENTS = {"H2": 100, "H3": 95}  # inference_min_patients (D11) 2: implementation guards, not authorisations


def pvalue_blocker(hypothesis: str, n: int, n_resamples: int) -> str | None:
    """Why a bootstrap-test p-value may not be computed here, or None. D11: the floors are guards; a claim needs n = 250."""
    for key in PVALUE_KEYS:
        if key not in protocol.PARAMS_BY_KEY or protocol.review_status(key) != "APPROVED":
            return f"BLOCKED: {key} is not approved"
    if protocol.review_status("bootstrap_resamples") != "APPROVED" or n_resamples != protocol.param("bootstrap_resamples"):
        return "BLOCKED: B is not the approved bootstrap_resamples"
    if n < MIN_PATIENTS[hypothesis]:
        return f"BLOCKED: n = {n} is below {hypothesis}'s implementation guard of {MIN_PATIENTS[hypothesis]} (inference_min_patients)"
    if n != stats.CALIBRATED_N:
        return f"BLOCKED: the realised n = {n} is not the calibrated n = {stats.CALIBRATED_N}; the gate must first be rerun at this n (inference_min_patients)"
    if stats.CALIBRATED_N not in stats.FROZEN_INDEX_MATRICES:
        return f"BLOCKED: the index matrix for n = {stats.CALIBRATED_N} is not frozen (T-1; RV-C D14)"
    return None

# H1 (S2): single-sequence primary conditions; swaps and contrast-absent are tier 2.
H1_CONTRASTS = {
    "ET": (("t1ce",), ("t1", "t2", "flair")),
    "TC": (("t1ce",), ("t1", "t2", "flair")),
    "WT": (("flair", "t2"), ("t1", "t1ce")),
}
H1_DECIDING_REGIONS = ("ET", "TC")
DETECTION_CONDITIONS = (CLEAN, *PRIMARY_CONDITIONS)  # `detection_condition_subset`: clean + the 23 primary


def single_sequence_conditions(sequence: str) -> list[str]:
    """Absent plus level 3 of each graded family, for one sequence."""
    return [f"absent__{sequence}"] + [f"{family}__{sequence}__l3" for family in GRADED_FAMILIES]


def _cube(per_case: pd.DataFrame, *, model_ids, region: str, conditions, value: str = "dice") -> tuple[list, np.ndarray]:
    """patients x conditions x models array; refuses incomplete or duplicated patients."""
    if "cohort" in per_case.columns and per_case["cohort"].nunique() > 1:
        raise ValueError("test one cohort at a time")
    sub = per_case[(per_case["region"] == region) & per_case["model_id"].isin(model_ids) & per_case["condition_id"].isin(conditions)]
    if sub.duplicated(["case_id", "model_id", "condition_id"]).any():
        raise ValueError("more than one row per (case, model, condition): seed-average first")
    wide = sub.pivot_table(index="case_id", columns=["model_id", "condition_id"], values=value, aggfunc="first")
    wanted = pd.MultiIndex.from_product([list(model_ids), list(conditions)])
    wide = wide.reindex(columns=wanted)
    incomplete = int(wide.isna().any(axis=1).sum())
    if incomplete or wide.empty:
        raise ValueError(f"{incomplete} patient(s) lack a required (model, condition) value for {region}; nothing is dropped silently")
    cube = wide.to_numpy(float).reshape(len(wide), len(model_ids), len(conditions)).transpose(0, 2, 1)
    return list(wide.index), cube


def patient_cluster_bootstrap(cube: np.ndarray, statistic, *, n_resamples: int = stats.DEFAULT_N_RESAMPLES,
                              seed: int = stats.DEFAULT_BOOTSTRAP_SEED, confidence: float = stats.DEFAULT_CONFIDENCE) -> dict:
    """Percentile CI of `statistic(cube)`, resampling patients (axis 0) with all their entries."""
    n = cube.shape[0]
    index = stats.bootstrap_index_matrix(n, n_resamples, seed)  # the same draws, in the same order, as one row per replicate
    digest = stats.index_matrix_sha256(index)
    if n in stats.FROZEN_INDEX_MATRICES and digest != stats.FROZEN_INDEX_MATRICES[n]:
        raise stats.IndexMatrixMismatch(f"the index matrix at the frozen n = {n} is not the frozen one; nothing is computed (RV-C D14)")
    boots = np.array([statistic(cube[row]) for row in index])
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boots, [alpha, 1.0 - alpha])
    return {"estimate": float(statistic(cube)), "ci_low": float(low), "ci_high": float(high), "n_patients": n,
            "n_resamples": n_resamples, "seed": seed, "method": "percentile, patient-clustered",
            "replicates": boots, "index_sha256": digest, "numpy_version": stats.numpy_version()}


def _bootstrap_p(boot: dict, hypothesis: str) -> dict:
    """D6's p-value on the CI's own replicates (the estimate minus nothing: the test is of 0), or the blocker's reason."""
    reason = pvalue_blocker(hypothesis, boot["n_patients"], boot["n_resamples"])
    if reason:
        return {"p_value": None, "p_status": reason, "tie_mass": None}
    p = stats.bootstrap_test_pvalue(boot["replicates"])
    return {"p_value": p["p_value"], "p_status": p["status"], "tie_mass": p["tie_mass"]}


# -- H1 -------------------------------------------------------------------------------

def h1_region(per_case, region: str, *, model_id: str = "M0", n_resamples: int = stats.DEFAULT_N_RESAMPLES,
              seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    """d = mean Dice drop under the target sequences' conditions minus that under the others'."""
    target, other = H1_CONTRASTS[region]
    target_conds = [c for s in target for c in single_sequence_conditions(s)]
    other_conds = [c for s in other for c in single_sequence_conditions(s)]
    _, cube = _cube(per_case, model_ids=[model_id], region=region, conditions=[CLEAN, *target_conds, *other_conds])
    dice = cube[:, :, 0]
    drop = dice[:, :1] - dice[:, 1:]  # clean - degraded, per condition
    k = len(target_conds)
    cmp = stats.paired_comparison(drop[:, :k].mean(axis=1), drop[:, k:].mean(axis=1), n_resamples=n_resamples, seed=seed)
    return {"region": region, "model_id": model_id, "n": cmp["n"], "target_sequences": target, "other_sequences": other,
            "mean_d": cmp["mean_difference"], "hodges_lehmann_d": cmp["hodges_lehmann"],
            "hl_ci_low": cmp["hl_ci_low"], "hl_ci_high": cmp["hl_ci_high"],
            "p_wilcoxon": cmp["pvalue"], "p_status": cmp["status"], "n_zero": cmp["n_zero"]}


def h1(per_case, *, model_id: str = "M0", n_resamples: int = stats.DEFAULT_N_RESAMPLES,
       seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    """H1 (S2, S5): Holm over the 3 region tests; supported if ET and TC both have HL(d) > 0 and p_Holm < 0.05."""
    rows = [h1_region(per_case, r, model_id=model_id, n_resamples=n_resamples, seed=seed) for r in REGIONS]
    # an undefined test (every d = 0) enters the family as p = 1: no evidence, family size unchanged
    adjusted = stats.holm_adjust([1.0 if np.isnan(r["p_wilcoxon"]) else r["p_wilcoxon"] for r in rows])
    for r, p in zip(rows, adjusted):
        r["p_holm"] = float(p)
    deciding = [r for r in rows if r["region"] in H1_DECIDING_REGIONS]
    supported = all(r["hodges_lehmann_d"] > 0 and r["p_holm"] < 0.05 for r in deciding)
    return {"hypothesis": "H1", "supported": bool(supported), "rows": rows, "rule": protocol.param("h1_decision_rule")}


# -- H2 -------------------------------------------------------------------------------

def _worst_decile_gain(cube: np.ndarray) -> float:
    """Mean over conditions of worst-decile(new) - worst-decile(ref); cube = patients x conditions x (ref, new)."""
    n = cube.shape[0]
    k = max(1, int(np.ceil(n / 10)))
    worst = np.sort(cube, axis=0)[:k].mean(axis=0)  # conditions x arms
    return float((worst[:, 1] - worst[:, 0]).mean())


def h2_region(per_case, region: str, *, model_new: str = "M3", model_ref: str = "M0",
              n_resamples: int = stats.DEFAULT_N_RESAMPLES, seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    _, clean = _cube(per_case, model_ids=[model_ref, model_new], region=region, conditions=[CLEAN])
    ni = stats.non_inferiority(100.0 * (clean[:, 0, 1] - clean[:, 0, 0]), protocol.param("non_inferiority_margin_points"),
                               n_resamples=n_resamples, seed=seed)
    _, cube = _cube(per_case, model_ids=[model_ref, model_new], region=region, conditions=list(PRIMARY_CONDITIONS))
    wd = patient_cluster_bootstrap(cube, _worst_decile_gain, n_resamples=n_resamples, seed=seed)
    p = _bootstrap_p(wd, "H2")
    return {"region": region, "model_new": model_new, "model_ref": model_ref, "n": ni["n"],
            "ni_mean_difference_points": ni["mean_difference_points"], "ni_ci_low": ni["ci_low"], "ni_ci_high": ni["ci_high"],
            "ni_conclusion": ni["conclusion"], "worst_decile_gain": wd["estimate"], "wd_ci_low": wd["ci_low"],
            "wd_ci_high": wd["ci_high"], "wd_gain_above_zero": wd["ci_low"] > 0, "p_worst_decile": p["p_value"],
            "p_status": p["p_status"], "tie_mass": p["tie_mass"], "index_sha256": wd["index_sha256"]}


def h2(per_case, *, model_new: str = "M3", model_ref: str = "M0", n_resamples: int = stats.DEFAULT_N_RESAMPLES,
       seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    """H2 (S5, S9): supported only if all 3 regions are non-inferior AND all 3 worst-decile-gain CIs lie above 0."""
    rows = [h2_region(per_case, r, model_new=model_new, model_ref=model_ref, n_resamples=n_resamples, seed=seed) for r in REGIONS]
    supported = all(r["ni_conclusion"] == "non-inferior" and r["wd_gain_above_zero"] for r in rows)
    blocked = [r["p_status"] for r in rows if r["p_worst_decile"] is None]
    if blocked:
        partial = blocked[0]
    else:  # Holm over the 3 regions; a claim also needs the estimate in H2's direction (gain > 0) and its CI above 0
        adjusted = stats.holm_adjust([r["p_worst_decile"] for r in rows])
        partial = {r["region"]: bool(r["ni_conclusion"] == "non-inferior" and r["wd_gain_above_zero"] and r["worst_decile_gain"] > 0
                                     and a < 0.05) for r, a in zip(rows, adjusted)}
        for r, a in zip(rows, adjusted):
            r["p_holm"] = float(a)
    return {"hypothesis": "H2", "supported": bool(supported), "rows": rows,
            "per_region_partial_claims": partial, "rule": protocol.param("h2_decision_rule")}


# -- H3 -------------------------------------------------------------------------------

def _aurc_difference(cube: np.ndarray) -> float:
    """cube = patients x conditions x (risk, baseline score, detector score); positive = detector better."""
    risk = cube[:, :, 0].ravel()
    return detection.aurc(risk, -cube[:, :, 1].ravel()) - detection.aurc(risk, -cube[:, :, 2].ravel())


def h3_contrast(per_case, detector_scores, *, detector: str, baseline: str = "entropy", model_id: str = "M0",
                n_resamples: int = stats.DEFAULT_N_RESAMPLES, seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    """AURC(baseline) - AURC(detector), pooled over the detection subset, with a patient-clustered CI.

    Risk = 1 - min(ET Dice, TC Dice) (S1); a detector score is higher when failure is more likely.
    """
    conds = list(DETECTION_CONDITIONS)
    ids_et, et = _cube(per_case, model_ids=[model_id], region="ET", conditions=conds)
    ids_tc, tc = _cube(per_case, model_ids=[model_id], region="TC", conditions=conds)
    if ids_et != ids_tc:
        raise ValueError("ET and TC rows cover different patients")
    risk = 1.0 - np.minimum(et[:, :, 0], tc[:, :, 0])
    scores = detector_scores[(detector_scores["model_id"] == model_id) & detector_scores["detector"].isin([baseline, detector])]
    frame = scores.assign(region="ET").rename(columns={"score": "value"})
    planes = []
    for name in (baseline, detector):
        ids, s = _cube(frame[frame["detector"] == name], model_ids=[model_id], region="ET", conditions=conds, value="value")
        if ids != ids_et:
            raise ValueError(f"{name} scores cover different patients from the Dice rows")
        planes.append(s[:, :, 0])
    cube = np.stack([risk, *planes], axis=2)
    boot = patient_cluster_bootstrap(cube, _aurc_difference, n_resamples=n_resamples, seed=seed)
    p = _bootstrap_p(boot, "H3")
    risk_flat = risk.ravel()
    return {"detector": detector, "baseline": baseline, "model_id": model_id, "n_patients": boot["n_patients"],
            "n_conditions": len(conds), "aurc_baseline": detection.aurc(risk_flat, -planes[0].ravel()),
            "aurc_detector": detection.aurc(risk_flat, -planes[1].ravel()), "aurc_difference": boot["estimate"],
            "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "ci_excludes_zero": boot["ci_low"] > 0 or boot["ci_high"] < 0,
            "p_value": p["p_value"], "p_status": p["p_status"], "tie_mass": p["tie_mass"], "index_sha256": boot["index_sha256"]}


def h3(per_case, detector_scores, *, model_id: str = "M0", n_resamples: int = stats.DEFAULT_N_RESAMPLES,
       seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    """H3 (S5): supported if a detector has lower AURC than entropy (difference > 0), its CI excludes 0 and its Holm-adjusted
    (over the 2 contrasts) p is below 0.05; None (not decidable) while a p-value is blocked. External validity is separate."""
    rows = [h3_contrast(per_case, detector_scores, detector=d, model_id=model_id, n_resamples=n_resamples, seed=seed)
            for d in ("tta_disagreement", "ensemble_disagreement")]
    blocked = [r["p_status"] for r in rows if r["p_value"] is None]
    if blocked:
        return {"hypothesis": "H3", "supported": None, "blocked_by": blocked[0], "rows": rows, "rule": protocol.param("h3_decision_rule")}
    adjusted = stats.holm_adjust([r["p_value"] for r in rows])
    for r, a in zip(rows, adjusted):
        r["p_holm"] = float(a)
    supported = any(r["aurc_difference"] > 0 and r["ci_low"] > 0 and r["p_holm"] < 0.05 for r in rows)
    return {"hypothesis": "H3", "supported": bool(supported), "blocked_by": None, "rows": rows, "rule": protocol.param("h3_decision_rule")}
