"""The evaluation path: guarded case reads, degradation, inference, metrics, validated tables with provenance.

Per authorised case and condition: degrade the raw sequences (`ml.augment.degrade`,
inside the brain mask, before normalisation), preprocess, predict (identity pass,
`ml.eval.inference`), then score whole-region metrics (`metrics.score_case`, S12)
and lesion-wise metrics (`lesionwise`, S8 and S8a, merged as optional columns).
Every row carries its provenance. The table must pass `results.validate_per_case`
before anything is written; the CSV gets a sidecar manifest with hashes, never
case IDs.

- **Failed inference** follows `failed_case_policy` exactly as registered (REG-12, P1):
  one retry with identical inputs; if it fails again, every region of the case-condition
  gets the worst value of each metric (`worst_value_rows`) and is flagged
  (`inference_failed`), never dropped. A test ties
  `FAILED_CASE_POLICY_IMPLEMENTED` to the register's value. Interrupts propagate.
- **Determinism:** inference runs with deterministic cuDNN and no autotuning
  (`inference.deterministic_inference`); the flags, the GPU model and the peak
  GPU memory (`compute_logging`, REG-5c) are recorded in the manifest, beside the
  per-case inference time. TTA and ensemble cost are not logged here: inference
  is the identity pass of one checkpoint.

- **Development evaluations** (validation, training or synthetic cases) run now
  and are labelled `development`.
- **Confirmatory evaluation** is refused while any decision it depends on is not
  approved, or the protocol is not frozen, or the model was not loaded through the
  checkpoint allowlist (`ml.eval.allowlist`) with its weights unchanged since. Its
  checkpoint SHA-256 is the allowlist's. Only a confirmatory source may carry
  the freeze approval reference the guard needs for hold-out cases.
- **Training-subset cases** (CODE-4 (e)): with the subset's `SUBSET_MANIFEST.json`,
  once its table is verified to be the training subset's (`ml.eval.subset`), every
  read case in it is checked file by file. A drawn training or validation cohort
  needs it for a confirmatory evaluation, and for any evaluation once the training
  subset's reference exists. Hold-out files are not in the subset; their content
  reference is a later act.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml.augment import degrade
from ml.eval import METRIC_IMPL_VERSION, allowlist, calibration_ece, caselists, failure_policy, lesionwise, metrics, protocol, results, subset, table_integrity
from ml.eval.inference import CC_MIN_VOXELS, GAUSSIAN_SIGMA_SCALE, deterministic_inference, predict_case
from ml.train import recipe
from ml.train.data import CONFIRMATORY_MODE, GuardedCaseSource, preprocess
from ml.train.runtime import environment_lock

# what every scored row depends on
EVALUATION_DEPENDENCIES = (
    "regions", "label_conventions", "dice_empty_rule", "hd95_ref_empty_pred_nonempty_mm", "hd95_both_empty_mm",
    "hd95_pred_empty_ref_nonempty_mm", "hd95_nonempty_pairs", "hd95_distance_definition", "lesion_wise_definition",
    "lesion_wise_hd95_distance", "not_reported", "unit_of_analysis", "failed_case_policy", "systemic_failure_stop_rule", "compute_logging",
    "test_access_control", "locked_test_list",
)
_FAMILY_DEPENDENCIES = {
    "absent": ("absent_definition",),
    "absent_subset": ("absent_definition", "dg10_sequence_subsets"),
    "contrast_absent": (),
    "swap": (),
    "noise": ("noise_model", "noise_sigma_x_brain_sd", "degradation_seed"),
    "blur": ("blur_slice_downsample_factor", "blur_axis", "blur_method"),
    "bias": ("bias_field_peak_swing", "bias_field_swing_definition", "bias_field_order", "degradation_seed"),
    "ghost": ("ghosting_intensity", "ghosting_period", "ghosting_axis", "ghosting_restore_halfwidth"),
}


# `failed_case_policy` (B6), exactly as the register records it; tests/test_eval_batch1.py ties the two together
FAILED_CASE_POLICY_IMPLEMENTED = "inference error on a case → one retry with identical inputs; if it fails again, every region of that case is assigned the worst value of each metric (Dice 0.0; HD95 374 mm; lesion-wise metrics at the BraTS 2023 penalty for each reference lesion, or Dice 0 and HD95 374 mm where the reference is empty), the case is flagged inference_failed, and it is never dropped; for H3 its detector score is the least confident value; failure counts are reported per arm and condition; \"inference error on a case\" means a C4 error under systemic_failure_stop_rule; every other error stops the run and is never scored"
SYSTEMIC_FAILURE_STOP_RULE_IMPLEMENTED = "Errors. Every error in an evaluation run is classified, checked in the order C5, C3, C2, C4, C1, C6; the first class that fits applies.\n\nC5 (external): an interrupt or exit signal, or the session ending by timeout, kill or quota.\n\nC3 (implementation): TypeError, AttributeError, NameError, ImportError, NotImplementedError, AssertionError or SyntaxError, at any stage.\n\nC2 (systemic runtime): at any stage, an accelerator or runtime fault other than out-of-memory (CUDA error, CUBLAS_STATUS, CUDNN_STATUS, device-side assert, illegal memory access, NCCL error, as pinned in code), or a host MemoryError.\n\nC4 (case inference): GPU out-of-memory raised by inference on one case-condition, and nothing else.\n\nC1 (data path): any other error while reading or verifying a case, degrading, preprocessing, or validating or writing the output.\n\nC6 (unclassified): any other error, at any stage.\n\nRetry. A C4 error is retried once with identical inputs after the GPU memory cache is freed. A recovered case-condition is scored as produced and recorded as retried. A second out-of-memory is treated as C2. No other class is retried within the run, and no error of any class is scored.\n\nStops. The run stops at once on C1, C2, C3, C5 or C6 (T1). After each case-condition, the triggers are checked in the order T4, T3, T2, T5:\n- T4: the first case-condition ends as a scored C4 failure;\n- T3: 3 consecutive case-conditions end as scored C4 failures, a success resetting the count;\n- T2: scored C4 failures exceed 1% of the planned case-conditions;\n- T5: recovered out-of-memory retries exceed 1% of the planned case-conditions.\nThe triggers count events, never outcomes. This rule scores no C4 failure, so T2, T3 and T4 cannot fire; they apply only if C4 is widened by a register amendment.\n\nIncomplete runs. A stopped run is FAILED. Its stop record and partial rows are written sealed, as a verified pair whose manifest says STOPPED:\n- the stop record holds class, trigger, stage, case index and condition, exception type, the masked message and its SHA-256, counts, and the determinism and compute fields;\n- they go in incomplete/, never in per_case/ or detectors/;\n- they are never analysed, and the results reader refuses any STOPPED manifest;\n- on a confirmatory run they stay unread, and are opened only under a recorded owner decision limited to diagnosing the failure;\n- nothing is deleted.\n\nRepeats. A stopped run is repeated at most once under retry_policy:\n- it starts from its first case;\n- it uses the same checkpoint, seed, conditions, case list and settings, a new run_id that cites it, and a new output path;\n- it is never resumed, and never merged with the stopped run;\n- a repeat on different code needs an owner act naming the code snapshot hash, and is reported as a deviation;\n- if the repeat stops, there is no further repeat until the owner decides.\n\nHolds. After a C3 or C6 stop, every run completed in the same session with the same code snapshot is held, unanalysed. It is released by an owner act after a recorded review showing the defective code could not have run in it; otherwise it is invalidated by an owner act and repeated once on the corrected code."
WORST = {"dice": 0.0, "hd95_mm": metrics.HD95_EMPTY_PENALTY_MM, "sensitivity": 0.0, "precision": 0.0,
         "lesion_dice": 0.0, "lesion_hd95_mm": metrics.HD95_EMPTY_PENALTY_MM}
WORST_TAGS = {"dice_tag": metrics.TAG_INFERENCE_FAILED, "hd95_tag": metrics.TAG_INFERENCE_FAILED, "sensitivity_tag": metrics.TAG_INFERENCE_FAILED,
              "precision_tag": metrics.TAG_INFERENCE_FAILED, "lesion_tag": lesionwise.TAG_INFERENCE_FAILED}


def worst_value_rows(scored: list[dict]) -> list[dict]:
    """failed_case_policy (REG-12, P1): every region at the worst value of each metric, whatever the reference holds.

    The rows of the empty prediction supply the volumes and the reference lesion counts; every metric and its tag is then
    replaced, so an empty reference scores Dice 0 and HD95 374 rather than the both-empty 1.0 and 0 that would reward failure.
    Lesion counts: every scored reference lesion missed, no detection and no false positive.
    """
    out = []
    for r in scored:
        r = {**r, **{k: v for k, v in WORST.items() if k in r}, **{k: v for k, v in WORST_TAGS.items() if k in r}}
        if "lesion_n_ref" in r:
            r.update(lesion_n_detected=0, lesion_n_missed=r["lesion_n_ref"], lesion_n_fp=0)
        out.append(r)
    return out
MAX_INFERENCE_ATTEMPTS = 2


class ConfirmatoryEvaluationBlocked(RuntimeError):
    """A confirmatory evaluation was requested while protocol decisions it needs are open."""


class EvaluationError(RuntimeError):
    """The evaluated table failed validation; nothing was written."""


class EvaluationStopped(EvaluationError):
    """The run stopped under systemic_failure_stop_rule: nothing was written as a result; the partial rows and the stop record
    (`self.record`) are sealed under incomplete/ as a STOPPED pair, never analysed."""

    def __init__(self, record: dict):
        self.record = record
        super().__init__(f"evaluation stopped: class {record['class']}, trigger {record['trigger']}, stage {record['stage']}, "
                         f"case index {record['case_index']}: {record['exception_type']}: {record['message_masked']}")


class _T5(Exception):
    """Recovered out-of-memory retries exceeded 1% of the planned case-conditions (SFR-1 T5)."""


@dataclass(frozen=True)
class EvaluationSpec:
    cohort: str  # e.g. "validation", "synthetic"; never decides access (the guard does)
    model_id: str
    seed: int
    purpose: str  # "development" | "confirmatory"
    conditions: tuple
    checkpoint_sha256: str
    label_convention: str = "brats2021"

    def __post_init__(self):
        if self.purpose not in ("development", "confirmatory"):
            raise ValueError("purpose must be 'development' or 'confirmatory'")
        unknown = [c for c in self.conditions if c not in protocol.VALID_CONDITION_IDS]
        if unknown or not self.conditions:
            raise ValueError(f"unknown or empty conditions: {unknown}")
        if self.model_id not in protocol.MODEL_ARMS_BY_ID:
            raise ValueError(f"unknown model_id {self.model_id!r}")


def dependencies(conditions) -> tuple[str, ...]:
    keys = list(EVALUATION_DEPENDENCIES)
    families = {protocol.CONDITIONS_BY_ID[c].family for c in conditions if c != protocol.CLEAN}
    if families:
        keys.append("degradation_order")
    for family in sorted(families):
        keys += [k for k in _FAMILY_DEPENDENCIES[family] if k not in keys]
    return tuple(keys)


def confirmatory_blockers(spec: EvaluationSpec) -> list[str]:
    out = [f"{k} is {protocol.review_status(k)}" for k in dependencies(spec.conditions) if protocol.review_status(k) != "APPROVED"]
    if not protocol.protocol_is_frozen():
        out.append("the protocol is not frozen")
    return out


def _drawn_hashes() -> set:
    from ml.train.trainer import CASE_LISTS_MANIFEST

    lists = json.loads(CASE_LISTS_MANIFEST.read_text())["lists"]
    return {lists["training"]["sha256"], lists["validation"]["sha256"]}


def _subset_table(source: GuardedCaseSource, spec: EvaluationSpec, subset_manifest) -> dict | None:
    """SUBSET_MANIFEST.json's verified table, which training-subset reads are checked against (CODE-4 (e))."""
    if subset_manifest is not None:
        return subset.read_subset_table(subset_manifest, subset.require_reference())
    if caselists.case_list_sha256(source.case_ids) in _drawn_hashes() and (
            spec.purpose == "confirmatory" or subset.load_reference() is not None):
        raise subset.SubsetRefused("a drawn training or validation cohort is read from the training subset: pass its SUBSET_MANIFEST.json")
    return None


def _input_sha256(file_hashes: dict) -> str:
    return hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()


def _predict_with_policy(pre: dict, model, *, device, patch_size, overlap, return_probs: bool = False):
    """systemic_failure_stop_rule: one retry, on identical inputs, for a C4 out-of-memory error only. Every other error, and a
    second out-of-memory (C2), propagates to the run's stop handling. Returns (prediction, attempts, failed, error_type).
    `failed` is always False: no error is scored in this pipeline (D-A2-a). P1's worst values (`worst_value_rows`) are the
    rule for a scored failure if C4 scoring is ever registered.
    """
    pred, attempts = failure_policy.run_with_retry(
        lambda: predict_case(pre, model, device=device, patch_size=patch_size, overlap=overlap, return_probs=return_probs))
    return pred, attempts, False, ""


def preflight(source: GuardedCaseSource, model, spec: EvaluationSpec, *, patch_size, overlap) -> tuple[str, str]:
    """The checks every evaluation makes before any case is read: (checkpoint SHA-256, evidence class) or a refusal."""
    if spec.purpose == "confirmatory":
        blockers = confirmatory_blockers(spec)
        if source.mode != CONFIRMATORY_MODE:
            blockers.append("a confirmatory evaluation needs a confirmatory_evaluation source")
        if tuple(patch_size) != tuple(recipe.PATCH.selected_size) or overlap != recipe.PATCH.sliding_window_overlap:
            blockers.append("inference settings differ from the recipe")
        try:
            checkpoint = allowlist.verified_checkpoint(model)  # the hash comes from the allowlist, not the caller
        except allowlist.CheckpointRefused as exc:
            checkpoint = None
            blockers.append(str(exc))
        if checkpoint is not None and checkpoint != spec.checkpoint_sha256:
            blockers.append("the spec's checkpoint_sha256 is not the allowlisted checkpoint the model was loaded from")
        if blockers:
            raise ConfirmatoryEvaluationBlocked("confirmatory evaluation refused: " + "; ".join(blockers))
    elif source.mode == CONFIRMATORY_MODE:
        raise ValueError("a confirmatory_evaluation source is for confirmatory evaluations only")
    else:
        checkpoint = spec.checkpoint_sha256  # development: as declared
    evidence = protocol.EVIDENCE_CONFIRMATORY if spec.purpose == "confirmatory" else protocol.EVIDENCE_DEVELOPMENT
    return checkpoint, evidence


def apply_evaluation_condition(volumes, condition_id: str, case_id: str):
    """degrade.apply_condition for the 55-condition grid; the DG-10 subsets (family absent_subset) are applied here instead,
    so the training code's degradation module stays byte-unchanged (EVAL-1 E1). Each named sequence is zero-filled, as the
    absent definition does for one; nothing is random. The record has degrade.apply_condition's fields."""
    if condition_id != protocol.CLEAN and protocol.CONDITIONS_BY_ID[condition_id].family == "absent_subset":
        cond = protocol.CONDITIONS_BY_ID[condition_id]
        out = {seq: np.array(vol, dtype=np.float32, copy=True) for seq, vol in volumes.items()}
        for seq in cond.sequence.split("+"):
            out[seq] = np.zeros_like(out[seq])
        return out, {"case_id": case_id, "condition_id": condition_id, "seed": None, "n_foreground_nudged": 0, "parameter": cond.parameter}
    return degrade.apply_condition(volumes, condition_id, case_id)


def check_subset_case(subset_table, case_id: str, raw: dict) -> None:
    if subset_table is not None and case_id in subset_table:
        differ = sum(1 for seq, digest in raw["sha256"].items() if subset_table[case_id].get(seq) != digest)
        if differ:
            raise EvaluationError(f"{differ} file(s) of a training-subset case differ from SUBSET_MANIFEST.json; nothing written")


def case_condition_rows(spec: EvaluationSpec, *, case_id: str, condition: str, pred, reference, spacing, checkpoint: str,
                        evidence: str, source_sha: str, record: dict, seconds: float, attempts: int, failed: bool,
                        error_type: str) -> list[dict]:
    """The per-case rows of one case-condition, scored from the identity prediction, at the worst values if it failed (P1)."""
    scored = lesionwise.merge_case_rows(metrics.score_case(pred, reference, spacing),
                                        lesionwise.score_case_lesionwise(pred, reference, spacing))
    if failed:
        scored = worst_value_rows(scored)
    return [{"case_id": case_id, "cohort": spec.cohort, "model_id": spec.model_id, "seed": spec.seed,
             "condition_id": condition, **r, "hd95_convention": results.HD95_ML_EVAL,
             "evidence_class": evidence, "checkpoint_sha256": checkpoint,
             "source_file": f"$DATA_ROOT/{case_id}", "source_sha256": source_sha,
             "degradation_seed": record["seed"] if record["seed"] is not None else math.nan,
             "inference_seconds": seconds, "inference_failed": bool(failed),
             "inference_attempts": int(attempts), "inference_error_type": error_type} for r in scored]


def seal_incomplete(rows: list[dict], out_csv, *, spec: EvaluationSpec, source: GuardedCaseSource, record: dict,
                    determinism) -> dict:
    """Write a stopped run's partial rows and stop record under incomplete/ as one verified pair marked STOPPED."""
    out_csv = Path(out_csv)
    path = out_csv.parent / "incomplete" / f"{out_csv.stem}.stopped.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    data = table_integrity.table_bytes(table)
    manifest = {"status": failure_policy.STATUS_STOPPED, "stop": record, "spec": {**asdict(spec), "conditions": list(spec.conditions)},
                "n_rows": len(table), "n_cases": len(source.case_ids), "case_list_sha256": caselists.case_list_sha256(source.case_ids),
                "determinism": determinism, "output_sha256": hashlib.sha256(data).hexdigest()}
    table_integrity.write_table_with_manifest(path, data, manifest)
    return {"path": path.name}


def finalize(rows: list[dict], out_csv, *, source: GuardedCaseSource, spec: EvaluationSpec, checkpoint: str, evidence: str,
             patch_size, overlap, determinism: dict, n_retried: int, n_failed: int, device, gpu_model, peak_gpu_bytes,
             total_seconds: float, inference_pass: str = "identity") -> pd.DataFrame:
    """Validate the rows and write the CSV with its manifest as one verified pair, or raise and write nothing."""
    table = pd.DataFrame(rows)
    issues = results.validate_per_case(table)
    errors = issues[(issues["severity"] == "error") & (issues["n"] > 0)]
    if not errors.empty:
        raise EvaluationError("validation failed; nothing written: " + "; ".join(errors["check"]))

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    data = table_integrity.table_bytes(table)
    manifest = {
        "spec": {**asdict(spec), "conditions": list(spec.conditions)},
        "evidence_class": evidence,
        "checkpoint": {"sha256": checkpoint, "source": "allowlist" if spec.purpose == "confirmatory" else "declared"},
        "n_cases": len(source.case_ids), "case_list_sha256": caselists.case_list_sha256(source.case_ids),
        "access_decision": {k: source.access.get(k) for k in ("decision", "purpose", "n_requested", "n_overlap_locked",
                                                               "request_sha256", "locked_list_sha256", "approval_ref")},
        "conditions": {c: {"parameter": None if c == protocol.CLEAN else protocol.CONDITIONS_BY_ID[c].parameter}
                       for c in spec.conditions},
        "dependencies": {k: protocol.review_status(k) for k in dependencies(spec.conditions)},
        "protocol": {"version": protocol.PROTOCOL_VERSION, "register_sha256": protocol.register_sha256()},
        "inference": {"patch_size": list(patch_size), "overlap": overlap, "gaussian_sigma_scale": GAUSSIAN_SIGMA_SCALE,
                      "cc_min_voxels": CC_MIN_VOXELS, "precision": "fp32", "pass": inference_pass},
        "metrics": {"metric_impl": METRIC_IMPL_VERSION, "hd95_convention": results.HD95_ML_EVAL,
                    "lesion_hd95_convention": lesionwise.LESION_HD95_CONVENTION, "lesion_impl": lesionwise.LESION_IMPL_VERSION},
        "failed_case_policy": {"implemented": FAILED_CASE_POLICY_IMPLEMENTED, "register_status": protocol.review_status("failed_case_policy"),
                               "max_attempts": MAX_INFERENCE_ATTEMPTS, "n_case_conditions": len(source.case_ids) * len(spec.conditions),
                               "n_retried": int(n_retried), "n_failed": int(n_failed),
                               "systemic_failure_stop_rule": {"register_status": protocol.review_status("systemic_failure_stop_rule"),
                                                              "classes": list(failure_policy.CLASS_ORDER), "retried": "C4 once"}},
        "determinism": determinism,
        "compute": {"device": str(device), "gpu_model": gpu_model, "peak_gpu_memory_bytes": peak_gpu_bytes,
                    "inference_seconds_total": float(total_seconds)},
        "output_sha256": hashlib.sha256(data).hexdigest(),
        "environment": environment_lock(),
    }
    table_integrity.write_table_with_manifest(out_csv, data, manifest)  # a verified pair, or nothing
    return table


def evaluate(source: GuardedCaseSource, model, spec: EvaluationSpec, *, out_csv, device: str = "cpu",
             patch_size=recipe.PATCH.selected_size, overlap: float = recipe.PATCH.sliding_window_overlap,
             subset_manifest=None, calibration_csv=None) -> pd.DataFrame:
    """Score every authorised case under every condition; write a validated CSV and its manifest.

    `subset_manifest` is the training subset's SUBSET_MANIFEST.json, for reads of its cases (CODE-4 (e)).
    `calibration_csv` (EVAL-1 Q5; M0 seed 0 and M3 seed 0 only): on the clean condition, the identity pass also returns its
    softmax, which is reduced in-session to per-patient bin statistics and dropped; they are written to this path as a
    verified pair. The labels, and so the per-case table, are the same either way.
    """
    checkpoint, evidence = preflight(source, model, spec, patch_size=patch_size, overlap=overlap)
    table_integrity.refuse_existing(out_csv)  # an existing output is never replaced; refused before any case is read
    if calibration_csv is not None:
        calibration_ece.check_scope(spec)
        table_integrity.refuse_existing(calibration_csv)
    subset_table = _subset_table(source, spec, subset_manifest)  # before any case is read

    rows, calibration = [], []
    n_retried = n_failed = 0
    on_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    total_seconds = 0.0
    planned = len(source.case_ids) * len(spec.conditions)
    stage, case_index, condition, determinism = "read", None, None, None
    try:
        with deterministic_inference() as determinism:
            for case_index, case_id in enumerate(source.case_ids):
                condition = None
                stage = "read"
                raw = source.load(case_id)  # authorised by the guard when the source was built
                stage = "verify"
                check_subset_case(subset_table, case_id, raw)
                reference = metrics.to_raw_brats(raw["seg_raw"], spec.label_convention)
                source_sha = _input_sha256(raw["sha256"])
                for condition in spec.conditions:
                    stage = "degrade"
                    volumes, record = apply_evaluation_condition(raw["volumes"], condition, case_id)
                    stage = "preprocess"
                    pre = preprocess(volumes, None)
                    stage = "inference"
                    started = time.perf_counter()
                    want_probs = calibration_csv is not None and condition == calibration_ece.CONDITION
                    pred, attempts, failed, error_type = _predict_with_policy(pre, model, device=device, patch_size=patch_size,
                                                                              overlap=overlap, return_probs=want_probs)
                    if want_probs:
                        pred, probs = pred
                    seconds = time.perf_counter() - started
                    total_seconds += seconds
                    n_retried += attempts > 1
                    n_failed += failed
                    stage = "validate"
                    rows += case_condition_rows(spec, case_id=case_id, condition=condition, pred=pred, reference=reference,
                                                spacing=raw["spacing"], checkpoint=checkpoint, evidence=evidence, source_sha=source_sha,
                                                record=record, seconds=seconds, attempts=attempts, failed=failed, error_type=error_type)
                    if want_probs:
                        calibration += calibration_ece.bin_rows(
                            {"case_id": case_id, "cohort": spec.cohort}, spec.model_id, spec.seed,
                            calibration_ece.case_bins(probs, reference, calibration_ece.brain_mask(volumes)))
                        del probs  # Q5: summaries only; no softmax outlives its case
                    if failure_policy.t5_fired(n_retried, planned):
                        raise _T5(f"{n_retried} recovered out-of-memory retries in {planned} planned case-conditions")
        peak_gpu_bytes = int(torch.cuda.max_memory_allocated(device)) if on_cuda else None
        gpu_model = torch.cuda.get_device_name(device) if on_cuda else None
        stage, case_index, condition = "validate", None, None
        if calibration_csv is not None:  # validated before anything is written
            calibration_ece.require_valid(calibration, len(source.case_ids))
        table = finalize(rows, out_csv, source=source, spec=spec, checkpoint=checkpoint, evidence=evidence, patch_size=patch_size,
                         overlap=overlap, determinism=determinism, n_retried=n_retried, n_failed=n_failed, device=device,
                         gpu_model=gpu_model, peak_gpu_bytes=peak_gpu_bytes, total_seconds=total_seconds)
        if calibration_csv is not None:
            calibration_ece.write_bins(calibration, calibration_csv, spec=spec, source=source, checkpoint=checkpoint,
                                       evidence=evidence, determinism=determinism)
        return table
    except BaseException as exc:  # systemic_failure_stop_rule: classify, seal, stop
        counts = {"planned": planned, "rows": len(rows), "retried": int(n_retried)}
        if isinstance(exc, _T5):
            stop = failure_policy.stop_record(exc, stage=stage, trigger="T5", case_index=case_index, condition_id=condition,
                                              counts=counts, cls="C4")
        else:
            stop = failure_policy.stop_record(exc, stage=stage, trigger="T1", case_index=case_index, condition_id=condition,
                                              counts=counts)
        try:
            stop["sealed"] = seal_incomplete(rows, out_csv, spec=spec, source=source, record=stop, determinism=determinism)
            if calibration_csv is not None:  # the partial bin statistics are sealed with the same stop record
                stop["sealed_calibration"] = seal_incomplete(calibration, calibration_csv, spec=spec, source=source, record=stop,
                                                             determinism=determinism)
        except Exception as seal_exc:  # noqa: BLE001 - the stop is reported even if sealing fails
            stop["seal_error"] = type(seal_exc).__name__
        if not isinstance(exc, Exception):
            raise  # C5: interrupts and exits keep propagating, after the record is sealed
        raise EvaluationStopped(stop) from exc
