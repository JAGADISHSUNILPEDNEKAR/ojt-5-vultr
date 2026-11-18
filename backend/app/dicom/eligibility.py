"""Fail-closed preprocessing-provenance contract for DICOM inference eligibility (Item 20G, F-1).

A DICOM study may reach the segmentation model only if its provenance document
proves, stage by stage, what ran, with which software version and parameters,
on which inputs, producing which outputs, in which geometry. This module checks
that proof. It never fills a gap: a missing, null, empty or "unknown" version
is a reason to refuse, not a default.

``clinical-dicom-v1`` produces no document that passes. SRI24 registration and
skull stripping are ``unavailable`` stages. The contract defines what a future
implementation of those stages must record before any study becomes eligible.
``problems`` returns machine-readable reasons; an empty list is the only
eligible outcome.
"""

from __future__ import annotations

import re
from datetime import datetime

# Kept in step with app.dicom.pipeline.STAGE_ORDER (asserted by tests).
MANDATORY_STAGES: tuple[str, ...] = (
    "instance_validation",
    "series_integrity",
    "modality_identification",
    "volume_assembly",
    "orientation_lps",
    "resample_1mm",
    "common_grid",
    "sri24_registration",
    "skull_stripping",
    "contract_validation",
    "input_similarity",
)
MODALITY_SLOTS: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")

# clinical-dicom-v2 (Item 20): the registered path. Resampling to 1 mm happens once,
# inside SRI24 registration, onto the atlas grid; the v1 per-series resample and
# common-grid stages do not exist in v2 (they would interpolate twice).
MANDATORY_STAGES_V2: tuple[str, ...] = (
    "instance_validation",
    "series_integrity",
    "modality_identification",
    "volume_assembly",
    "orientation_lps",
    "sri24_registration",
    "skull_stripping",
    "contract_validation",
    "input_similarity",
)
STAGES_BY_PROFILE: dict[str, tuple[str, ...]] = {
    "clinical-dicom-v1": MANDATORY_STAGES,
    "clinical-dicom-v2": MANDATORY_STAGES_V2,
}

# The only document status a contract-passing document may carry. No profile
# produces it today; any other status (refused, awaiting_review, failed, ...) is
# ineligible by construction.
ELIGIBLE_DOCUMENT_STATUS = "preprocessed"

# Stages whose output is a 1 mm LPS grid, and stages whose output is in SRI24.
GEOMETRY_STAGES = ("orientation_lps", "resample_1mm", "common_grid", "sri24_registration", "skull_stripping")
ONE_MM_STAGES = ("resample_1mm", "common_grid", "sri24_registration", "skull_stripping")
SRI24_STAGES = ("sri24_registration", "skull_stripping")
SRI24_SHAPE = (240, 240, 155)

_SHA256 = re.compile(r"[0-9a-f]{64}")
# A concrete release identifier: starts with a digit, then digits, letters, '.', '+', '-', '_'.
_VERSION = re.compile(r"\d[0-9A-Za-z.+_-]{0,63}")
_TOOL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
_NOT_A_VERSION = {"unknown", "none", "null", "n/a", "na", "latest", "dev", "tbd", "?", ""}
_FAILURE_STATUSES = {"failed", "refused", "unavailable", "error"}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    # bool is an int subclass; True must not count as a 1 mm spacing (Item 20H, D-2).
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_sha(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _valid_version(value) -> bool:
    return (
        isinstance(value, str)
        and value.strip().lower() not in _NOT_A_VERSION
        and _VERSION.fullmatch(value) is not None
    )


def _stage_problems(stage: dict) -> list[str]:
    name = stage.get("name")
    out: list[str] = []
    if stage.get("status") != "passed":
        out.append(f"stage_not_passed:{name}")
        return out  # nothing else about a non-passed stage can make it eligible
    if stage.get("reason_code"):
        out.append(f"passed_stage_carries_reason_code:{name}")

    software = stage.get("software")
    if not isinstance(software, dict) or not software:
        out.append(f"software_missing:{name}")
    else:
        for tool, version in software.items():
            if not isinstance(tool, str) or _TOOL.fullmatch(tool) is None:
                out.append(f"software_tool_name_invalid:{name}")
            if not _valid_version(version):
                out.append(f"software_version_missing_or_invalid:{name}")

    parameters = stage.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        out.append(f"parameters_missing:{name}")
    elif any(value is None for value in parameters.values()):
        out.append(f"parameter_value_null:{name}")

    provenance = stage.get("provenance")
    if not isinstance(provenance, dict):
        out.append(f"io_provenance_missing:{name}")
    else:
        for side in ("inputs_sha256", "outputs_sha256"):
            values = provenance.get(side)
            if not isinstance(values, list) or not values or not all(_is_sha(v) for v in values):
                out.append(f"io_provenance_invalid:{name}:{side}")

    if name in GEOMETRY_STAGES:
        out.extend(_geometry_problems(name, stage.get("geometry")))
    if name == "sri24_registration":
        if not _is_sha(stage.get("transform_sha256")):
            out.append("transform_checksum_missing:sri24_registration")
        params = parameters if isinstance(parameters, dict) else {}
        if not _is_sha(params.get("atlas_sha256")):
            out.append("atlas_checksum_missing:sri24_registration")
        if params.get("transform_direction") not in {"fixed_to_moving", "moving_to_fixed"}:
            out.append("transform_direction_missing:sri24_registration")
        if params.get("matrix_frame") not in {"RAS", "LPS"}:
            out.append("matrix_frame_missing:sri24_registration")
    if name == "skull_stripping" and not _is_sha(stage.get("mask_sha256")):
        out.append("mask_checksum_missing:skull_stripping")
    return out


def _geometry_problems(name: str, geometry) -> list[str]:
    if not isinstance(geometry, dict):
        return [f"geometry_missing:{name}"]
    out = []
    if geometry.get("orientation") != "LPS":
        out.append(f"geometry_orientation_not_lps:{name}")
    shape = geometry.get("shape")
    if not (isinstance(shape, (list, tuple)) and len(shape) == 3 and all(_is_int(n) and n > 0 for n in shape)):
        out.append(f"geometry_shape_invalid:{name}")
    spacing = geometry.get("spacing_mm")
    if not (isinstance(spacing, (list, tuple)) and len(spacing) == 3
            and all(_is_number(s) and s > 0 for s in spacing)):
        out.append(f"geometry_spacing_invalid:{name}")
    elif name in ONE_MM_STAGES and any(abs(float(s) - 1.0) > 1e-3 for s in spacing):
        out.append(f"geometry_spacing_not_1mm:{name}")
    if name in SRI24_STAGES:
        if geometry.get("reference_space") != "SRI24":
            out.append(f"geometry_reference_space_not_sri24:{name}")
        if not isinstance(shape, (list, tuple)) or tuple(shape) != SRI24_SHAPE:
            out.append(f"geometry_shape_not_sri24:{name}")
    return out


def problems(document: dict) -> list[str]:
    """Every reason this document cannot make a study inference-eligible. Empty means eligible.

    Never raises: stored provenance may be corrupted, and a malformed document is
    a refusal reason (``provenance_malformed``), not an error (Item 20H, D-1).
    """
    try:
        return _problems(document)
    except (TypeError, ValueError, AttributeError, KeyError):
        return ["provenance_malformed"]


def _problems(document: dict) -> list[str]:
    if not isinstance(document, dict):
        return ["document_invalid"]
    out: list[str] = []

    if document.get("status") != ELIGIBLE_DOCUMENT_STATUS:
        out.append("document_status_not_preprocessed")
    if document.get("reason_code"):
        out.append("document_carries_reason_code")
    if not document.get("profile") or document.get("profile_version") in (None, ""):
        out.append("profile_missing")
    required = STAGES_BY_PROFILE.get(document.get("profile"))
    if required is None:
        out.append("profile_unknown")
        required = MANDATORY_STAGES
    if tuple(document.get("pipeline_order") or ()) != required:
        out.append("pipeline_order_mismatch")
    try:
        datetime.fromisoformat(str(document.get("finished_at")).replace("Z", "+00:00"))
    except ValueError:
        out.append("execution_timestamp_missing")

    stages = document.get("stages")
    if not isinstance(stages, list) or not all(isinstance(s, dict) for s in stages):
        return out + ["stages_invalid"]
    names = [s.get("name") for s in stages]
    for name in required:
        count = names.count(name)
        if count == 0:
            out.append(f"stage_missing:{name}")
        elif count > 1:
            # A repeated stage (for example a retry appended to an earlier failure)
            # is contradictory; a later pass never overrides an earlier failure.
            out.append(f"stage_repeated:{name}")
    if [n for n in names if n in required] != [n for n in required if n in names]:
        out.append("stage_order_mismatch")
    if any(n not in required for n in names):
        out.append("unknown_stage")
    for stage in stages:
        if stage.get("status") in _FAILURE_STATUSES and not stage.get("reason_code"):
            out.append(f"failed_stage_without_reason:{stage.get('name')}")
        out.extend(_stage_problems(stage))

    out.extend(_source_series_problems(document))

    from app.dicom.similarity import similarity_allows_inference

    similarity = document.get("similarity")
    if not isinstance(similarity, dict) or not similarity_allows_inference(similarity):
        out.append("input_similarity_not_usable")
    return list(dict.fromkeys(out))  # each reason once, in first-seen order


def _source_series_problems(document: dict) -> list[str]:
    assignment = document.get("modality_assignment") or {}
    slots = assignment.get("slots") if isinstance(assignment, dict) else None
    if not isinstance(slots, dict) or set(slots) != set(MODALITY_SLOTS):
        return ["source_series_slots_incomplete"]
    uids = list(slots.values())
    if not all(isinstance(u, str) and u for u in uids) or len(set(uids)) != len(uids):
        return ["source_series_slots_invalid"]
    instances = document.get("instances") or []
    known = {row.get("series_instance_uid") for row in instances if isinstance(row, dict)}
    out = []
    if not set(uids) <= known:
        out.append("source_series_not_in_instances")
    if not instances or not all(isinstance(r, dict) and _is_sha(r.get("sha256")) for r in instances):
        out.append("source_instance_checksums_missing")
    return out


def eligible(document: dict) -> bool:
    return not problems(document)
