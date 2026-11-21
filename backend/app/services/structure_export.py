"""Item 21 -- DICOM-SEG and RTSTRUCT export, or a refusal with the reason.

Two rules from ``target.md`` item 21 shape this service:

1. It "strictly cannot precede item 20". A case that arrived as NIfTI has no
   source SOP Instance UIDs, so it cannot produce a conformant object. This
   service refuses such a case rather than emitting a plausible-looking one.
2. "A corrected mask (item 10) exports as a **distinct, separately named**
   structure set from the model's own." The two differ by Series Instance UID,
   series description, structure-set name, segment algorithm type and ROI
   generation algorithm -- so a planning system shows them as two different
   things, and a reader cannot mistake an edited contour for the model's.

Structures exported are the composite regions WT, TC and ET rather than the raw
BraTS labels. That is what the viewer measures, what the report states and what
RANO assesses; exporting raw labels would hand a planning system a different
decomposition from the one the rest of the application talks about. Overlapping
structures are normal in both object types (an enhancing core sits inside the
whole tumour), so the nesting is kept rather than flattened.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.core.constants import (
    COMPOSITE_REGIONS,
    canonical_brats_mask,
)
from app.dicom.export_eligibility import (
    EMPTY_SEGMENTATION,
    NO_SEGMENTATION,
    NOT_A_DICOM_CASE,
    DETAIL,
    ExportTarget,
    Refusal,
    plan_export,
)
from app.dicom.export_objects import (
    RESEARCH_NAME,
    ExportIdentity,
    Segment,
    build_segmentation,
    build_structure_set,
    disclaimer,
)
from app.dicom.native_space import NativeSpaceError, resample_mask_to_series

#: Export order fixes the segment and ROI numbers, so two exports of the same
#: case number the same structure the same way.
REGION_ORDER: tuple[str, ...] = ("WT", "TC", "ET")

#: Radiation-oncology structure types. ET and TC are gross disease; WT includes
#: oedema, which is a clinical target volume concept, not gross tumour.
INTERPRETED_TYPE = {"WT": "CTV", "TC": "GTV", "ET": "GTV"}

SEG = "seg"
RTSTRUCT = "rtstruct"

ORIGIN_MODEL = "model"
ORIGIN_READER = "reader"


@dataclass(frozen=True)
class ExportResult:
    filename: str
    content: bytes
    sop_instance_uid: str
    series_instance_uid: str
    object_type: str
    origin: str
    modality: str
    series_instance_uid_source: str | None
    frame_of_reference_uid: str | None
    structures: tuple[str, ...]
    disclaimer: str
    run_id: str


def _segments(labels: np.ndarray) -> tuple[np.ndarray, list[Segment], str]:
    """A compact region map, the segments that select from it, and the convention.

    The map stores the *most specific* region per voxel -- 1 where only whole
    tumour applies, 2 for tumour core, 3 for enhancing tumour -- and each segment
    carries the set of values that make up its region, so the nesting is exact:

        WT -> (1, 2, 3)      TC -> (2, 3)      ET -> (3,)

    A voxel is written once and read by every region it belongs to. Selecting a
    single value per segment would export whole tumour as the rind around its own
    core, which is why ``Segment`` takes a set.
    """
    canonical, convention = canonical_brats_mask(np.asarray(labels))
    region_map = np.zeros(canonical.shape, dtype=np.int16)
    present: dict[str, bool] = {}
    for index, key in enumerate(REGION_ORDER, start=1):
        mask = np.isin(canonical, list(COMPOSITE_REGIONS[key]))
        present[key] = bool(mask.any())
        region_map[mask] = index

    segments: list[Segment] = []
    for index, key in enumerate(REGION_ORDER, start=1):
        if not present[key]:
            continue
        segments.append(
            Segment(
                number=index,
                label=key,
                values=tuple(range(index, len(REGION_ORDER) + 1)),
                algorithm_type="AUTOMATIC",
                interpreted_type=INTERPRETED_TYPE.get(key, "GTV"),
            )
        )
    return region_map, segments, convention or "unknown"


def build_exports(
    *,
    mask_path: Path,
    provenance: object,
    run_id: str,
    object_type: str,
    origin: str,
    model_version: str,
    checkpoint_id: str,
    case_id: str,
    modality: str = "t1ce",
    series_instance_uid: str | None = None,
    interpreter: str = "",
    patient_id: str = "",
    timestamp: datetime | None = None,
) -> ExportResult | Refusal:
    """Produce one structure object for a case, or refuse with a reason."""
    import nibabel as nib

    if object_type not in (SEG, RTSTRUCT):
        raise ValueError("object_type must be 'seg' or 'rtstruct'")
    if not mask_path or not Path(mask_path).is_file():
        return Refusal(NO_SEGMENTATION, DETAIL[NO_SEGMENTATION])

    plan = plan_export(
        provenance=provenance,
        run_id=run_id,
        modality=modality,
        series_instance_uid=series_instance_uid,
    )
    if isinstance(plan, Refusal):
        return plan
    assert isinstance(plan, ExportTarget)

    image = nib.load(str(mask_path))
    labels = np.asanyarray(image.dataobj)
    try:
        native = resample_mask_to_series(
            labels, image.affine, plan.grid, plan.atlas_to_native
        )
    except NativeSpaceError as error:
        return Refusal(NOT_A_DICOM_CASE, f"{DETAIL[NOT_A_DICOM_CASE]} ({error})")

    region_map, segments, convention = _segments(native)
    if not segments:
        return Refusal(EMPTY_SEGMENTATION, DETAIL[EMPTY_SEGMENTATION])

    reader = origin == ORIGIN_READER
    for index, segment in enumerate(segments):
        segments[index] = Segment(
            number=segment.number,
            label=segment.label,
            values=segment.values,
            algorithm_type="SEMIAUTOMATIC" if reader else "AUTOMATIC",
            interpreted_type=segment.interpreted_type,
            colour=segment.colour,
        )

    stamp = timestamp or datetime.now(timezone.utc)
    kind = "Segmentation" if object_type == SEG else "Structure set"
    who = "reader-corrected" if reader else "model"
    identity = ExportIdentity(
        model_version=model_version or "unknown",
        checkpoint_id=checkpoint_id or "unknown",
        series_description=f"{RESEARCH_NAME} - {kind} ({who})"[:64],
        set_name=f"{who} {kind.lower()} - research use only"[:64],
        origin=origin,
        interpreter=interpreter if reader else "",
        software_versions=plan.software_versions or (checkpoint_id or "unknown",),
        extra_description=(
            f"Composite regions {'/'.join(s.label for s in segments)} from the "
            f"{convention} label convention, mapped from SRI24 atlas space onto "
            f"series {plan.grid.series_instance_uid} by the inverse of the recorded "
            f"rigid registration. Preprocessing profile {plan.profile} "
            f"version {plan.profile_version}, run {plan.run_id}."
        ),
        patient_id=patient_id or case_id,
        study_instance_uid=plan.study_instance_uid or "",
        series_number=9101 if object_type == SEG else 9201,
        timestamp=stamp,
    )

    builder = build_segmentation if object_type == SEG else build_structure_set
    try:
        dataset = builder(region_map, plan.grid, segments, identity)
    except ValueError as error:
        return Refusal(EMPTY_SEGMENTATION, f"{DETAIL[EMPTY_SEGMENTATION]} ({error})")

    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    suffix = "SEG" if object_type == SEG else "RTSTRUCT"
    return ExportResult(
        filename=f"{case_id}_{suffix}_{who.replace('-', '_')}.dcm",
        content=buffer.getvalue(),
        sop_instance_uid=dataset.SOPInstanceUID,
        series_instance_uid=dataset.SeriesInstanceUID,
        object_type=object_type,
        origin=origin,
        modality=plan.modality,
        series_instance_uid_source=plan.grid.series_instance_uid,
        frame_of_reference_uid=plan.grid.frame_of_reference_uid,
        structures=tuple(segment.label for segment in segments),
        disclaimer=disclaimer(model_version, checkpoint_id),
        run_id=plan.run_id,
    )


def refusal_payload(refusal: Refusal) -> dict:
    return {"status": "refused", "reason_code": refusal.code, "detail": refusal.detail}


def export_payload(result: ExportResult) -> dict:
    return {
        "status": "exported",
        "object_type": result.object_type,
        "origin": result.origin,
        "filename": result.filename,
        "sop_instance_uid": result.sop_instance_uid,
        "series_instance_uid": result.series_instance_uid,
        "source_series_instance_uid": result.series_instance_uid_source,
        "frame_of_reference_uid": result.frame_of_reference_uid,
        "modality": result.modality,
        "structures": list(result.structures),
        "preprocessing_run_id": result.run_id,
        "bytes": len(result.content),
        "disclaimer": result.disclaimer,
    }
