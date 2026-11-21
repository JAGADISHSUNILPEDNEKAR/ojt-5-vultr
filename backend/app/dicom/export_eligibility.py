"""Whether a case can produce a conformant structure object at all.

``target.md`` item 21 is explicit that a structure set which cannot reference the
source SOP Instance UIDs and frame of reference is not a lesser export -- it is a
wrong one, because "a TPS will reject [it] or, worse, silently misregister" it.
So this module is a gate, not a best effort: it either returns everything the
writers need, or it returns a refusal with a reason code.

The reasons a case can fail are all recoverable facts about the record, never
guesses:

* the case did not arrive as DICOM, so no source UIDs exist;
* the ingest predates the geometry provenance this export needs;
* no run reached the atlas, so there is no transform to invert;
* the chosen series was not assigned a modality, or is not in the record;
* there is no segmentation yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from app.dicom.native_space import NativeSpaceError, SeriesGrid, compose_atlas_to_native

# Refusal codes. Named like the ingest's own codes in app/dicom/contract.py.
NOT_A_DICOM_CASE = "not_a_dicom_case"
NO_SOURCE_GEOMETRY_RECORDED = "no_source_geometry_recorded"
NO_ATLAS_TRANSFORM_RECORDED = "no_atlas_transform_recorded"
SERIES_NOT_FOUND = "series_not_found"
SERIES_NOT_ASSIGNED = "series_not_assigned"
NO_FRAME_OF_REFERENCE = "no_frame_of_reference_recorded"
NO_SEGMENTATION = "no_segmentation_available"
EMPTY_SEGMENTATION = "segmentation_has_no_labelled_voxel"
GEOMETRY_UNUSABLE = "recorded_geometry_unusable"

#: Set when the provenance schema is too old to carry export geometry.
MIN_PROVENANCE_SCHEMA = 2

DETAIL = {
    NOT_A_DICOM_CASE: (
        "This case was uploaded as NIfTI. A conformant DICOM-SEG or RTSTRUCT must "
        "reference the source series' SOP Instance UIDs and frame of reference, and "
        "those exist only for a study that arrived as DICOM. Exporting without them "
        "would produce an object a treatment planning system rejects or, worse, "
        "places at the wrong coordinates."
    ),
    NO_SOURCE_GEOMETRY_RECORDED: (
        "This study was ingested before the export geometry was recorded, so the "
        "source series' grid and frame of reference are not in its provenance. "
        "Re-run preprocessing to record them."
    ),
    NO_ATLAS_TRANSFORM_RECORDED: (
        "No preprocessing run recorded the SRI24 transform for this study, so the "
        "segmentation cannot be mapped from atlas space back onto the source series."
    ),
    SERIES_NOT_FOUND: "The requested series is not part of this study's record.",
    SERIES_NOT_ASSIGNED: (
        "The requested series was not assigned a modality, so the pipeline never "
        "registered it and there is no transform to invert."
    ),
    NO_FRAME_OF_REFERENCE: (
        "The source series carries no Frame of Reference UID. A structure set "
        "without one cannot be placed in the patient's coordinate system."
    ),
    NO_SEGMENTATION: "This case has no segmentation to export.",
    EMPTY_SEGMENTATION: (
        "The segmentation has no labelled voxel on the requested series, so there is "
        "nothing to contour."
    ),
    GEOMETRY_UNUSABLE: (
        "The recorded source geometry is incomplete or inconsistent, so the export "
        "cannot reconstruct the series grid."
    ),
}


@dataclass(frozen=True)
class Refusal:
    code: str
    detail: str

    @property
    def is_refusal(self) -> bool:
        return True


@dataclass(frozen=True)
class ExportTarget:
    """Everything a writer needs, once the gate has passed."""

    grid: SeriesGrid
    atlas_to_native: np.ndarray
    modality: str
    profile: str
    profile_version: int
    run_id: str
    study_instance_uid: str | None
    software_versions: tuple[str, ...]

    @property
    def is_refusal(self) -> bool:
        return False


def _load(raw: object) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (str, bytes)):
        try:
            value = json.loads(raw)
        except (ValueError, TypeError):
            return {}
        return value if isinstance(value, dict) else {}
    return {}


def atlas_transforms(record: dict) -> dict:
    """The atlas-to-native matrices, read from where the pipeline already put them.

    ``clinical-dicom-v2`` records them in the ``sri24_registration`` stage as
    ``parameters.matrices``, together with the frame and direction declarations
    that ``preprocess_engine`` validated. They are read from there rather than
    copied to a second place, so the export cannot disagree with the run.

    The stage must also declare the convention this export relies on: RAS, and
    fixed-to-moving. A run that declared anything else is treated as having no
    usable transform rather than being reinterpreted.
    """
    stages = record.get("stages")
    if not isinstance(stages, list):
        return {}
    for stage in stages:
        if not isinstance(stage, dict) or stage.get("name") != "sri24_registration":
            continue
        if stage.get("status") != "passed":
            continue
        parameters = stage.get("parameters")
        if not isinstance(parameters, dict):
            continue
        if parameters.get("matrix_frame") != "RAS":
            continue
        if parameters.get("transform_direction") != "fixed_to_moving":
            continue
        matrices = parameters.get("matrices")
        if isinstance(matrices, dict) and matrices:
            return matrices
    return {}


def _series_entry(provenance: dict, modality: str, series_uid: str | None):
    """The recorded export geometry for one series, chosen by UID or modality."""
    entries = provenance.get("export_geometry")
    if not isinstance(entries, list) or not entries:
        return None, NO_SOURCE_GEOMETRY_RECORDED
    if series_uid:
        for item in entries:
            if isinstance(item, dict) and item.get("series_instance_uid") == series_uid:
                if not item.get("assigned_modality"):
                    return None, SERIES_NOT_ASSIGNED
                return item, None
        return None, SERIES_NOT_FOUND
    wanted = (modality or "t1ce").strip().lower()
    for item in entries:
        if isinstance(item, dict) and str(item.get("assigned_modality") or "").lower() == wanted:
            return item, None
    return None, SERIES_NOT_FOUND


def plan_export(
    *,
    provenance: object,
    run_id: str,
    modality: str = "t1ce",
    series_instance_uid: str | None = None,
) -> ExportTarget | Refusal:
    """Decide whether this run can produce a conformant object, and how."""
    record = _load(provenance)
    if not record:
        return Refusal(NOT_A_DICOM_CASE, DETAIL[NOT_A_DICOM_CASE])
    try:
        schema = int(record.get("schema_version") or 0)
    except (TypeError, ValueError):
        schema = 0
    if schema < MIN_PROVENANCE_SCHEMA:
        return Refusal(NO_SOURCE_GEOMETRY_RECORDED, DETAIL[NO_SOURCE_GEOMETRY_RECORDED])

    entry, problem = _series_entry(record, modality, series_instance_uid)
    if problem:
        return Refusal(problem, DETAIL[problem])
    assert entry is not None

    if not entry.get("frame_of_reference_uid"):
        return Refusal(NO_FRAME_OF_REFERENCE, DETAIL[NO_FRAME_OF_REFERENCE])

    matrices = atlas_transforms(record)
    if not matrices:
        return Refusal(NO_ATLAS_TRANSFORM_RECORDED, DETAIL[NO_ATLAS_TRANSFORM_RECORDED])

    assigned = str(entry.get("assigned_modality") or modality).lower()
    try:
        atlas_to_native = compose_atlas_to_native(matrices, assigned)
        grid = SeriesGrid(
            shape=tuple(int(n) for n in entry["shape"]),
            image_orientation=tuple(float(v) for v in entry["image_orientation"]),
            origin_lps=tuple(float(v) for v in entry["origin_lps"]),
            pixel_spacing=tuple(float(v) for v in entry["pixel_spacing"]),
            slice_spacing=float(entry["slice_spacing"]),
            sop_instance_uids=tuple(str(v) for v in entry["sop_instance_uids"]),
            positions_mm=tuple(float(v) for v in entry.get("positions_mm", ())),
            series_instance_uid=entry.get("series_instance_uid"),
            frame_of_reference_uid=entry.get("frame_of_reference_uid"),
            sop_class_uid=entry.get("sop_class_uid"),
        )
    except NativeSpaceError as error:
        code = (
            NO_ATLAS_TRANSFORM_RECORDED
            if "transform" in str(error)
            else GEOMETRY_UNUSABLE
        )
        return Refusal(code, f"{DETAIL[code]} ({error})")
    except (KeyError, TypeError, ValueError) as error:
        return Refusal(GEOMETRY_UNUSABLE, f"{DETAIL[GEOMETRY_UNUSABLE]} ({error})")

    versions = record.get("software_versions")
    if isinstance(versions, dict):
        software = tuple(f"{k}={v}" for k, v in sorted(versions.items()))
    elif isinstance(versions, list):
        software = tuple(str(v) for v in versions)
    else:
        software = ()

    return ExportTarget(
        grid=grid,
        atlas_to_native=atlas_to_native,
        modality=assigned,
        profile=str(record.get("profile") or ""),
        profile_version=int(record.get("profile_version") or 0),
        run_id=run_id,
        study_instance_uid=record.get("study_instance_uid"),
        software_versions=software,
    )
