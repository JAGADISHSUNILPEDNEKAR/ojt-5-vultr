"""Region-wise calibration (EVAL-1 Q5; DD-12 Set A): descriptive, outside every Holm family.

For WT, TC and ET, a region's voxel probability comes from the 4-class softmax over internal classes
(background, necrotic core, edema, enhancing):
- WT = 1 - p(background);
- TC = p(necrotic) + p(enhancing);
- ET = p(enhancing).

Per patient, inside the brain mask, voxels fall into 15 equal-width bins of that probability. Each bin keeps three numbers:
its count, the sum of probabilities and the sum of reference membership. The patient's ECE is
sum over bins of |sum_p - sum_y| / N. Bin statistics are summaries, computed in-session; no softmax map is kept (Q5 replaces
prereg section 13's softmax retention). The study-level value is the mean of the per-patient ECEs, with a patient-bootstrap 95%
interval (the register's percentile bootstrap).

Scope (Q5): the clean condition, all hold-out patients, M0 seed 0 and M3 seed 0. The runners compute the bin statistics
in-session (`evaluate(..., calibration_csv=...)` and the scored group's runs) and write them as a verified table of
patients x regions x bins; `read_study_ece` reads it back and computes the study-level values.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ml.eval import caselists, stats, table_integrity
from ml.eval.h3_signals import brain_mask  # one brain-mask definition, entropy_signal's

N_BINS = 15
REGIONS = ("WT", "TC", "ET")
CONDITION = "clean"
ARMS = (("M0", 0), ("M3", 0))  # Q5's scope
REGION_PROBABILITY = {"WT": "1 - p(background)", "TC": "p(necrotic) + p(enhancing)", "ET": "p(enhancing)"}
BIN_COLUMNS = ("case_id", "cohort", "model_id", "seed", "condition_id", "region", "bin", "count", "sum_p", "sum_y")
ANALYSIS = "region-wise calibration, descriptive, outside every Holm family (EVAL-1 Q5)"


def region_probabilities(probs: np.ndarray) -> dict:
    """WT, TC and ET probabilities from a (4, D, H, W) softmax over internal classes."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 4 or p.shape[0] != 4:
        raise ValueError("probabilities must be (4, D, H, W) over the internal classes")
    if not np.all(np.isfinite(p)) or p.min() < -1e-6 or p.max() > 1 + 1e-6 or np.abs(p.sum(axis=0) - 1).max() > 1e-4:
        raise ValueError("not a softmax: values outside [0, 1] or not summing to 1")
    return {"WT": np.clip(1.0 - p[0], 0, 1), "TC": np.clip(p[1] + p[3], 0, 1), "ET": np.clip(p[3], 0, 1)}


def region_labels(raw_labels: np.ndarray) -> dict:
    """WT, TC and ET membership from raw BraTS labels {0, 1, 2, 4}."""
    lab = np.asarray(raw_labels)
    if not set(np.unique(lab).tolist()) <= {0, 1, 2, 4}:
        raise ValueError("labels must be raw BraTS {0, 1, 2, 4}")
    return {"WT": np.isin(lab, (1, 2, 4)), "TC": np.isin(lab, (1, 4)), "ET": lab == 4}


def bin_statistics(prob: np.ndarray, member: np.ndarray, mask: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Per bin: count, sum of probabilities, sum of membership, inside `mask`. A probability of exactly 1 is in the last bin."""
    prob, member, mask = np.asarray(prob, float), np.asarray(member, bool), np.asarray(mask, bool)
    if not prob.shape == member.shape == mask.shape:
        raise ValueError("probability, membership and mask must share one shape")
    p, y = prob[mask], member[mask].astype(np.float64)
    idx = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    return {"count": np.bincount(idx, minlength=n_bins).astype(np.int64),
            "sum_p": np.bincount(idx, weights=p, minlength=n_bins),
            "sum_y": np.bincount(idx, weights=y, minlength=n_bins)}


def ece_from_bins(bins: dict) -> float:
    n = int(np.sum(bins["count"]))
    if n == 0:
        raise ValueError("no voxel inside the mask")
    return float(np.sum(np.abs(np.asarray(bins["sum_p"]) - np.asarray(bins["sum_y"]))) / n)


def case_bins(probs: np.ndarray, raw_labels: np.ndarray, brain: np.ndarray) -> dict:
    """{region: bin statistics} for one patient: the in-session summary that is kept instead of the softmax."""
    rp, rl = region_probabilities(probs), region_labels(raw_labels)
    return {r: bin_statistics(rp[r], rl[r], brain) for r in REGIONS}


def study_ece(per_patient: list[dict], *, n_resamples: int = stats.DEFAULT_N_RESAMPLES, seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    """Per region: the mean of the per-patient ECEs with a patient-bootstrap percentile 95% interval."""
    if not per_patient:
        raise ValueError("no patients")
    out = {}
    for r in REGIONS:
        values = np.array([ece_from_bins(p[r]) for p in per_patient])
        ci = stats.bootstrap_ci(values, statistic="mean", n_resamples=n_resamples, seed=seed)
        out[r] = {"mean_ece": float(values.mean()), "ci_low": float(ci.low), "ci_high": float(ci.high), "method": ci.method,
                  "n_resamples": ci.n_resamples, "seed": ci.seed, "n_patients": len(values), "n_bins": N_BINS,
                  "analysis": "descriptive, outside every Holm family (Q5)"}
    return out


def check_scope(spec) -> None:
    """Refuse a calibration request outside Q5's scope, before any case is read."""
    if (spec.model_id, spec.seed) not in ARMS:
        raise ValueError(f"calibration is registered for {ARMS} only (EVAL-1 Q5)")
    if CONDITION not in spec.conditions:
        raise ValueError("calibration is computed on the clean condition, which this run does not include")


def bin_rows(case: dict, model_id: str, seed: int, bins: dict) -> list[dict]:
    """One row per region and bin of one patient's bin statistics."""
    return [{"case_id": case["case_id"], "cohort": case["cohort"], "model_id": model_id, "seed": int(seed), "condition_id": CONDITION,
             "region": r, "bin": i, "count": int(bins[r]["count"][i]), "sum_p": float(bins[r]["sum_p"][i]),
             "sum_y": float(bins[r]["sum_y"][i])} for r in REGIONS for i in range(N_BINS)]


def validate_bins(df: pd.DataFrame, n_cases: int | None = None) -> list[str]:
    """Problems with a calibration table, or []."""
    if tuple(df.columns) != BIN_COLUMNS:
        return ["the columns are not the calibration schema"]
    if df.empty:
        return ["no rows"]
    errors = []
    if (df["condition_id"] != CONDITION).any():
        errors.append("a row is not the clean condition")
    arms = df[["model_id", "seed"]].drop_duplicates()
    if len(arms) != 1 or (arms.iloc[0]["model_id"], int(arms.iloc[0]["seed"])) not in ARMS:
        errors.append(f"a table holds one model and seed from {ARMS}")
    if not set(df["region"]) <= set(REGIONS):
        errors.append("an unknown region")
    numbers = df[["count", "sum_p", "sum_y"]].to_numpy(dtype=float)
    if not np.all(np.isfinite(numbers)):
        errors.append("a non-finite count or sum")
        return errors
    count, sum_p, sum_y = numbers.T
    tol = 1e-9 + 1e-6 * count
    if np.any(count < 0) or np.any(count != np.round(count)):
        errors.append("a count is negative or not whole")
    if np.any(sum_p < -tol) or np.any(sum_p > count + tol) or np.any(sum_y < -tol) or np.any(sum_y > count + tol):
        errors.append("a sum lies outside [0, count]")
    bins = df.groupby(["case_id", "region"])["bin"].apply(lambda s: sorted(s.tolist()) == list(range(N_BINS)))
    if not bins.all():
        errors.append(f"each patient and region needs exactly the {N_BINS} bins")
    if not (df.groupby("case_id")["region"].nunique() == len(REGIONS)).all():
        errors.append("each patient needs all three regions")
    totals = df.groupby(["case_id", "region"])["count"].sum().unstack()
    if (totals.nunique(axis=1) != 1).any():
        errors.append("a patient's regions do not share one brain mask (their counts differ)")
    if (totals.min(axis=1) <= 0).any():
        errors.append("a patient has no voxel inside the brain mask")
    if n_cases is not None and df["case_id"].nunique() != n_cases:
        errors.append(f"{df['case_id'].nunique()} patients, expected {n_cases}")
    return errors


def require_valid(rows: list[dict], n_cases: int) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(BIN_COLUMNS))
    errors = validate_bins(df, n_cases)
    if errors:
        raise ValueError("calibration validation failed; nothing written: " + "; ".join(errors))
    return df


def write_bins(rows: list[dict], path, *, spec, source, checkpoint: str, evidence: str, determinism) -> pd.DataFrame:
    """Validate the bin rows and write them with their manifest as one verified pair, or raise and write nothing."""
    df = require_valid(rows, len(source.case_ids))
    data = table_integrity.table_bytes(df)
    manifest = {"analysis": ANALYSIS, "spec": {**asdict(spec), "conditions": list(spec.conditions)}, "condition": CONDITION,
                "regions": list(REGIONS), "n_bins": N_BINS, "region_probability": REGION_PROBABILITY,
                "mask": "brain mask: voxels where any input channel is non-zero (entropy_signal's definition)",
                "checkpoint_sha256": checkpoint, "evidence_class": evidence, "n_cases": len(source.case_ids),
                "case_list_sha256": caselists.case_list_sha256(source.case_ids), "determinism": determinism,
                "output_sha256": hashlib.sha256(data).hexdigest()}
    table_integrity.write_table_with_manifest(Path(path), data, manifest)
    return df


def per_patient(df: pd.DataFrame) -> list[dict]:
    """study_ece's input from a calibration table: per patient (sorted by ID), {region: bin statistics}."""
    out = []
    for _, patient in df.sort_values(["case_id", "region", "bin"]).groupby("case_id", sort=True):
        out.append({r: {"count": g["count"].to_numpy(dtype=np.int64), "sum_p": g["sum_p"].to_numpy(dtype=float),
                        "sum_y": g["sum_y"].to_numpy(dtype=float)} for r, g in patient.groupby("region")})
    return out


def read_study_ece(path, **bootstrap) -> dict:
    """Read a verified calibration table (never a STOPPED one), validate it, and compute the study-level ECE per region."""
    df, manifest, _ = table_integrity.read_verified_table(path)
    errors = validate_bins(df, manifest.get("n_cases"))
    if errors or manifest.get("analysis") != ANALYSIS:
        raise ValueError(f"{Path(path).name} is not a valid calibration table: " + "; ".join(errors or ["not a Q5 table"]))
    return study_ece(per_patient(df), **bootstrap)
