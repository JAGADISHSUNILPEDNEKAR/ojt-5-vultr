"""The evaluation path: guarded case reads, degradation, inference, metrics, validated tables with provenance.

Per authorised case and condition: degrade the raw sequences (`ml.augment.degrade`,
inside the brain mask, before normalisation), preprocess, predict (identity pass,
`ml.eval.inference`), then score whole-region metrics (`metrics.score_case`, S12)
and lesion-wise metrics (`lesionwise`, S8 and S8a, merged as optional columns).
Every row carries its provenance. The table must pass `results.validate_per_case`
before anything is written; the CSV gets a sidecar manifest with hashes, never
case IDs.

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

import pandas as pd

from ml.augment import degrade
from ml.eval import METRIC_IMPL_VERSION, allowlist, caselists, lesionwise, metrics, protocol, results, subset
from ml.eval.inference import CC_MIN_VOXELS, GAUSSIAN_SIGMA_SCALE, predict_case
from ml.train import recipe
from ml.train.data import CONFIRMATORY_MODE, GuardedCaseSource, preprocess
from ml.train.runtime import environment_lock

# what every scored row depends on
EVALUATION_DEPENDENCIES = (
    "regions", "label_conventions", "dice_empty_rule", "hd95_ref_empty_pred_nonempty_mm", "hd95_both_empty_mm",
    "hd95_pred_empty_ref_nonempty_mm", "hd95_nonempty_pairs", "hd95_distance_definition", "lesion_wise_definition",
    "lesion_wise_hd95_distance", "not_reported", "unit_of_analysis", "failed_case_policy", "compute_logging",
    "test_access_control", "locked_test_list",
)
_FAMILY_DEPENDENCIES = {
    "absent": ("absent_definition",),
    "contrast_absent": (),
    "swap": (),
    "noise": ("noise_model", "noise_sigma_x_brain_sd", "degradation_seed"),
    "blur": ("blur_slice_downsample_factor", "blur_axis", "blur_method"),
    "bias": ("bias_field_peak_swing", "bias_field_swing_definition", "bias_field_order", "degradation_seed"),
    "ghost": ("ghosting_intensity", "ghosting_period", "ghosting_axis", "ghosting_restore_halfwidth"),
}


class ConfirmatoryEvaluationBlocked(RuntimeError):
    """A confirmatory evaluation was requested while protocol decisions it needs are open."""


class EvaluationError(RuntimeError):
    """The evaluated table failed validation; nothing was written."""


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


def evaluate(source: GuardedCaseSource, model, spec: EvaluationSpec, *, out_csv, device: str = "cpu",
             patch_size=recipe.PATCH.selected_size, overlap: float = recipe.PATCH.sliding_window_overlap,
             subset_manifest=None) -> pd.DataFrame:
    """Score every authorised case under every condition; write a validated CSV and its manifest.

    `subset_manifest` is the training subset's SUBSET_MANIFEST.json, for reads of its cases (CODE-4 (e)).
    """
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
    subset_table = _subset_table(source, spec, subset_manifest)  # before any case is read

    rows = []
    for case_id in source.case_ids:
        raw = source.load(case_id)  # authorised by the guard when the source was built
        if subset_table is not None and case_id in subset_table:
            differ = sum(1 for seq, digest in raw["sha256"].items() if subset_table[case_id].get(seq) != digest)
            if differ:
                raise EvaluationError(f"{differ} file(s) of a training-subset case differ from SUBSET_MANIFEST.json; nothing written")
        reference = metrics.to_raw_brats(raw["seg_raw"], spec.label_convention)
        source_sha = _input_sha256(raw["sha256"])
        for condition in spec.conditions:
            volumes, record = degrade.apply_condition(raw["volumes"], condition, case_id)
            pre = preprocess(volumes, None)
            started = time.perf_counter()
            pred = predict_case(pre, model, device=device, patch_size=patch_size, overlap=overlap)
            seconds = time.perf_counter() - started
            scored = lesionwise.merge_case_rows(metrics.score_case(pred, reference, raw["spacing"]),
                                                lesionwise.score_case_lesionwise(pred, reference, raw["spacing"]))
            for r in scored:
                rows.append({"case_id": case_id, "cohort": spec.cohort, "model_id": spec.model_id, "seed": spec.seed,
                             "condition_id": condition, **r, "hd95_convention": results.HD95_ML_EVAL,
                             "evidence_class": evidence, "checkpoint_sha256": checkpoint,
                             "source_file": f"$DATA_ROOT/{case_id}", "source_sha256": source_sha,
                             "degradation_seed": record["seed"] if record["seed"] is not None else math.nan,
                             "inference_seconds": seconds})
    table = pd.DataFrame(rows)
    issues = results.validate_per_case(table)
    errors = issues[(issues["severity"] == "error") & (issues["n"] > 0)]
    if not errors.empty:
        raise EvaluationError("validation failed; nothing written: " + "; ".join(errors["check"]))

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_name(out_csv.name + ".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(out_csv)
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
                      "cc_min_voxels": CC_MIN_VOXELS, "precision": "fp32", "pass": "identity"},
        "metrics": {"metric_impl": METRIC_IMPL_VERSION, "hd95_convention": results.HD95_ML_EVAL,
                    "lesion_hd95_convention": lesionwise.LESION_HD95_CONVENTION, "lesion_impl": lesionwise.LESION_IMPL_VERSION},
        "output_sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
        "environment": environment_lock(),
    }
    manifest_path = out_csv.with_name(out_csv.name + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    return table
