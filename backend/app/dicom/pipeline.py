"""Turn parsed MR instances into a provenance record.

The record is the result of this module. It is not a segmentation. Model
inputs are not written, and nothing here sets a case to READY. SRI24
registration and skull stripping are explicit unavailable stages: the
training notebook did not run them, and their parameters are not in this
repository.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from app.dicom.contract import (
    AMBIGUOUS_MODALITY,
    CORRUPT_DICOM,
    DEID_PROFILE_ID,
    DEID_PROFILE_VERSION,
    DUPLICATE_INSTANCE,
    INCOMPATIBLE_FRAME_OF_REFERENCE,
    INCOMPATIBLE_REFERENCE_GEOMETRY,
    MISSING_PREPROCESSING_DEPENDENCY,
    MISSING_TRAINING_CONTRACT_PARAMETER,
    MIXED_STUDY,
    MODALITY_ORDER,
    PROFILE_ID,
    PROFILE_VERSION,
    PROVENANCE_SCHEMA_VERSION,
    SKULL_STRIP_UNAVAILABLE_REASON,
    SRI24_UNAVAILABLE_REASON,
    preprocessing_disclaimer,
)
from app.dicom.geometry import dicom_affine, grids_match, resample_isotropic
from app.dicom.modality import (
    ReaderOverride,
    SeriesEvidence,
    assign_slots,
    decide_series,
)
from app.dicom.objects import Instance
from app.dicom.series import BuiltVolume, SeriesRefusal, assemble_series, is_localizer
from app.dicom.similarity import similarity_not_run

STAGE_ORDER: tuple[str, ...] = (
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


def preprocess(
    instances: list[Instance],
    *,
    overrides: list[ReaderOverride] | None = None,
    transport: str = "upload",
    deidentification: dict | None = None,
) -> dict:
    """Run the profile. The return value is a provenance document."""
    stages: list[dict] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    versions = _software_versions()

    def finish(
        *,
        status: str,
        reason_code: str | None,
        detail: str,
        reader: bool,
        retry: bool,
        series_views: list[dict] | None = None,
        assignment_state: str = "not_run",
        slots: dict[str, str] | None = None,
    ) -> dict:
        _fill_unrun(stages)
        order = {name: index for index, name in enumerate(STAGE_ORDER)}
        similarity = similarity_not_run(
            "Input similarity was not run. It runs only after the preprocessing "
            "contract has passed, on the four resampled model inputs. It was not "
            "run on the DICOM pixels."
        )
        stages.append(
            _stage(
                "input_similarity",
                "not_run",
                reason_code=None,
                detail=similarity["detail"],
                parameters={"when": "after_contract_validation"},
            )
        )
        stages.sort(key=lambda stage: order.get(stage["name"], 99))
        document = _document(
            status=status,
            reason_code=reason_code,
            detail=detail,
            reader=reader,
            retry=retry,
            stages=stages,
            instances=instances,
            series_views=series_views or [],
            assignment_state=assignment_state,
            slots=slots or {},
            similarity=similarity,
            versions=versions,
            transport=transport,
            deidentification=deidentification,
            finished_at=now,
            overrides=overrides,
        )
        from app.dicom.eligibility import problems as eligibility_problems

        # Machine-readable reasons the document is not inference-eligible
        # (Item 20G). Recorded for audit; an empty list is the only eligible state.
        document["eligibility_problems"] = eligibility_problems(document)
        document["inference_eligible"] = not document["eligibility_problems"]
        document["disclaimer"] = preprocessing_disclaimer(_summary(document))
        return document

    if not instances:
        stages.append(_stage("instance_validation", "failed", reason_code=CORRUPT_DICOM, detail="No DICOM instances were provided."))
        return finish(
            status="refused",
            reason_code=CORRUPT_DICOM,
            detail="No DICOM instances were provided. The study was not submitted for inference.",
            reader=False,
            retry=False,
        )

    problems = [item.parse_error for item in instances if item.parse_error]
    if problems:
        code = problems[0] or CORRUPT_DICOM
        stages.append(
            _stage(
                "instance_validation",
                "failed",
                reason_code=code,
                detail="One or more DICOM objects are outside the supported single-frame MR profile.",
                parameters={"unsupported_instance_count": len(problems)},
            )
        )
        return finish(
            status="refused",
            reason_code=code,
            detail="A DICOM object could not be accepted. The study was not submitted for inference.",
            reader=False,
            retry=False,
        )
    stages.append(
        _stage(
            "instance_validation",
            "passed",
            parameters={
                "sop_class": "1.2.840.10008.5.1.4.1.1.4",
                "instance_count": len(instances),
            },
            software=versions,
        )
    )

    study_uids = {item.study_instance_uid for item in instances}
    if None in study_uids or len(study_uids) != 1:
        stages.append(_stage("series_integrity", "failed", reason_code=MIXED_STUDY, detail="Instances do not belong to one study."))
        return finish(
            status="refused",
            reason_code=MIXED_STUDY,
            detail="The upload does not contain exactly one study. Series were not mixed. Inference was not started.",
            reader=False,
            retry=False,
        )
    sop_uids = [item.sop_instance_uid for item in instances]
    if any(uid is None for uid in sop_uids) or len(sop_uids) != len(set(sop_uids)):
        stages.append(_stage("series_integrity", "failed", reason_code=DUPLICATE_INSTANCE, detail="A SOP Instance UID was missing or repeated."))
        return finish(
            status="refused",
            reason_code=DUPLICATE_INSTANCE,
            detail="Duplicate or missing SOP Instance UIDs. No slice was dropped. Inference was not started.",
            reader=False,
            retry=False,
        )

    grouped: dict[str, list[Instance]] = defaultdict(list)
    for item in instances:
        if item.series_instance_uid is None:
            stages.append(_stage("series_integrity", "failed", reason_code=CORRUPT_DICOM, detail="A slice has no Series Instance UID."))
            return finish(
                status="refused",
                reason_code=CORRUPT_DICOM,
                detail="A slice has no series identity. Inference was not started.",
                reader=False,
                retry=False,
            )
        grouped[item.series_instance_uid].append(item)

    diagnostic = [item for item in instances if not is_localizer(item)]
    frames = {item.frame_of_reference_uid for item in diagnostic}
    if diagnostic and (len(frames) != 1 or None in frames):
        stages.append(
            _stage(
                "series_integrity",
                "failed",
                reason_code=INCOMPATIBLE_FRAME_OF_REFERENCE,
                detail="Diagnostic series do not share one Frame of Reference UID.",
            )
        )
        return finish(
            status="refused",
            reason_code=INCOMPATIBLE_FRAME_OF_REFERENCE,
            detail="Series do not share a frame of reference. They were not registered to each other. Inference was not started.",
            reader=False,
            retry=False,
        )

    built: dict[str, BuiltVolume] = {}
    series_views: list[dict] = []
    decisions = []
    for series_uid, slices in grouped.items():
        localizer = all(is_localizer(item) for item in slices)
        evidence = _evidence(series_uid, slices[0], excluded=localizer)
        decision = decide_series(evidence)
        decisions.append(decision)
        if localizer:
            series_views.append(_series_view(slices[0], decision, slice_count=len(slices)))
            continue
        assembled = assemble_series(slices)
        if isinstance(assembled, SeriesRefusal):
            stages.append(
                _stage(
                    "series_integrity",
                    "failed",
                    reason_code=assembled.code,
                    detail=assembled.detail,
                )
            )
            series_views.append(_series_view(slices[0], decision, slice_count=len(slices)))
            return finish(
                status="refused",
                reason_code=assembled.code,
                detail=f"{assembled.detail} Inference was not started.",
                reader=False,
                retry=False,
                series_views=series_views,
            )
        built[series_uid] = assembled
        series_views.append(_series_view(slices[0], decision, slice_count=len(slices)))
    stages.append(
        _stage(
            "series_integrity",
            "passed",
            parameters={"series_count": len(grouped), "volumes_assembled": len(built)},
        )
    )

    assignment = assign_slots(decisions, overrides)
    for view, decision in zip(series_views, decisions):
        view["decision"] = decision.state
        view["suggested_modality"] = decision.modality
        view["evidence"] = list(decision.evidence)
        view["conflicts"] = list(decision.conflicts)
    if assignment.state == "needs_reader":
        stages.append(
            _stage(
                "modality_identification",
                "candidate",
                reason_code=AMBIGUOUS_MODALITY,
                detail="Modality metadata is incomplete or disagrees. A reader has to choose the four series.",
                parameters={"partial_slots": assignment.slots},
            )
        )
        return finish(
            status="awaiting_review",
            reason_code=AMBIGUOUS_MODALITY,
            detail="Series could not be assigned to T1, T1ce, T2, and FLAIR from metadata alone. Nothing was inferred.",
            reader=True,
            retry=False,
            series_views=series_views,
            assignment_state=assignment.state,
            slots=assignment.slots,
        )
    if assignment.state == "refused":
        stages.append(
            _stage(
                "modality_identification",
                "failed",
                reason_code=assignment.refusal_code,
                detail="The four model slots were not filled.",
            )
        )
        return finish(
            status="refused",
            reason_code=assignment.refusal_code,
            detail="The study does not have four assigned modalities. Inference was not started.",
            reader=assignment.reader_intervention_possible,
            retry=False,
            series_views=series_views,
            assignment_state=assignment.state,
            slots=assignment.slots,
        )
    stages.append(
        _stage(
            "modality_identification",
            "passed",
            parameters={"state": assignment.state, "slots": assignment.slots},
        )
    )
    for view in series_views:
        for slot, uid in assignment.slots.items():
            if view["series_instance_uid"] == uid:
                view["assigned_modality"] = slot

    selected: dict[str, BuiltVolume] = {}
    for slot in MODALITY_ORDER:
        volume = built.get(assignment.slots[slot])
        if volume is None:
            stages.append(
                _stage(
                    "volume_assembly",
                    "failed",
                    reason_code=assignment.refusal_code or AMBIGUOUS_MODALITY,
                    detail="An assigned series has no assembled volume.",
                )
            )
            return finish(
                status="refused",
                reason_code=AMBIGUOUS_MODALITY,
                detail="An assigned series could not be assembled. Inference was not started.",
                reader=True,
                retry=False,
                series_views=series_views,
                assignment_state=assignment.state,
                slots=assignment.slots,
            )
        selected[slot] = volume
    stages.append(_stage("volume_assembly", "passed", parameters={"modalities": list(MODALITY_ORDER)}))

    resampled = []
    orientation_parameters = []
    for slot in MODALITY_ORDER:
        volume = selected[slot]
        try:
            affine = dicom_affine(
                volume.image_orientation,
                volume.origin,
                volume.pixel_spacing,
                volume.slice_spacing,
            )
        except ValueError:
            stages.append(_stage("orientation_lps", "failed", reason_code=INCOMPATIBLE_REFERENCE_GEOMETRY, detail="The series affine could not be built."))
            return finish(
                status="refused",
                reason_code=INCOMPATIBLE_REFERENCE_GEOMETRY,
                detail="A series does not have a usable orientation. Inference was not started.",
                reader=False,
                retry=False,
                series_views=series_views,
                assignment_state=assignment.state,
                slots=assignment.slots,
            )
        converted, code = resample_isotropic(volume.data, affine)
        if converted is None:
            failed_stage = "resample_1mm" if code and "spacing" in code else "orientation_lps"
            stages.append(_stage(failed_stage, "failed", reason_code=code, detail="Geometry conversion did not meet the 1 mm LPS contract."))
            return finish(
                status="refused",
                reason_code=code,
                detail="The series could not be placed on a 1 mm LPS grid. Inference was not started.",
                reader=False,
                retry=False,
                series_views=series_views,
                assignment_state=assignment.state,
                slots=assignment.slots,
            )
        resampled.append(converted)
        orientation_parameters.append(
            {
                "modality": slot,
                "source_spacing_mm": list(converted.source_spacing),
                "output_spacing_mm": list(converted.spacing),
                "orientation": list(converted.orientation),
                "shape": list(converted.data.shape),
                "interpolation": converted.interpolation,
                "checksum_sha256": converted.checksum_sha256,
            }
        )
    stages.append(
        _stage(
            "orientation_lps",
            "passed",
            parameters={"method": "nibabel.orientations.apply_orientation", "target": ["L", "P", "S"]},
            software={"nibabel": versions["nibabel"]},
        )
    )
    stages.append(
        _stage(
            "resample_1mm",
            "passed",
            parameters={
                "target_spacing_mm": 1.0,
                "tolerance_mm": 1e-3,
                "interpolation": "scipy.ndimage.affine_transform order=1",
                "note": "Linear interpolation is a clinical-ingest decision. It is not a recovered BraTS organizer parameter.",
                "volumes": orientation_parameters,
            },
            software={"scipy": versions["scipy"], "numpy": versions["numpy"]},
        )
    )
    if not grids_match(resampled):
        stages.append(
            _stage(
                "common_grid",
                "failed",
                reason_code=INCOMPATIBLE_REFERENCE_GEOMETRY,
                detail=(
                    "The four resampled volumes do not share one grid. A common atlas "
                    "grid would require SRI24 registration, which was not run."
                ),
            )
        )
        _refuse_unavailable(stages, versions)
        return finish(
            status="refused",
            reason_code=INCOMPATIBLE_REFERENCE_GEOMETRY,
            detail="The four modalities are not on one grid. They were not registered to SRI24. Inference was not started.",
            reader=False,
            retry=False,
            series_views=series_views,
            assignment_state=assignment.state,
            slots=assignment.slots,
        )
    stages.append(
        _stage(
            "common_grid",
            "passed",
            parameters={
                "shape": list(resampled[0].data.shape),
                "note": "A shared grid after independent resampling is not SRI24 registration.",
            },
        )
    )
    _refuse_unavailable(stages, versions)
    # Drop the arrays. Checksums are already on the resample stage. These
    # arrays are not model inputs and are not written to the case input directory.
    del resampled
    return finish(
        status="refused",
        reason_code=MISSING_TRAINING_CONTRACT_PARAMETER,
        detail=(
            "SRI24 registration and skull stripping cannot be reproduced from this "
            "repository. The study was refused before inference."
        ),
        reader=False,
        retry=False,
        series_views=series_views,
        assignment_state=assignment.state,
        slots=assignment.slots,
    )


def inference_eligible(document: dict) -> bool:
    """True only when the provenance document satisfies the full contract.

    Every mandatory stage must have passed exactly once, in order, with a tool
    name and concrete software version, parameters, input and output checksums,
    and geometry where relevant; SRI24 and skull stripping must name transform,
    atlas and mask checksums; every model slot must trace to a source series;
    and the similarity check must have run on the prepared inputs. See
    ``app.dicom.eligibility`` (Item 20G, F-1). ``clinical-dicom-v1`` produces
    no document that passes.
    """
    from app.dicom.eligibility import eligible

    return eligible(document)


def _refuse_unavailable(stages: list[dict], versions: dict[str, str | None]) -> None:
    stages.append(
        _stage(
            "sri24_registration",
            "unavailable",
            reason_code=MISSING_TRAINING_CONTRACT_PARAMETER,
            detail=SRI24_UNAVAILABLE_REASON,
            parameters={
                "fixed_image": "SRI24",
                "method": None,
                "transform_type": None,
                "metric": None,
                "interpolation": None,
            },
            software={"sri24_registration": versions.get("sri24_registration")},
            transform_sha256=None,
        )
    )
    stages.append(
        _stage(
            "skull_stripping",
            "unavailable",
            reason_code=MISSING_PREPROCESSING_DEPENDENCY,
            detail=SKULL_STRIP_UNAVAILABLE_REASON,
            parameters={"method": None, "input_modality": None},
            software={"skull_stripping": versions.get("skull_stripping")},
            mask_sha256=None,
        )
    )
    stages.append(
        _stage(
            "contract_validation",
            "failed",
            reason_code=MISSING_TRAINING_CONTRACT_PARAMETER,
            detail="The four-modality training contract is not met while SRI24 registration and skull stripping are unavailable.",
        )
    )


def _fill_unrun(stages: list[dict]) -> None:
    present = {stage["name"] for stage in stages}
    for name in STAGE_ORDER:
        if name == "input_similarity":
            continue
        if name not in present:
            stages.append(
                _stage(name, "not_run", detail="This stage did not run because an earlier stage did not pass.")
            )


def _stage(
    name: str,
    status: str,
    *,
    reason_code: str | None = None,
    detail: str | None = None,
    parameters: dict | None = None,
    software: dict | None = None,
    transform_sha256: str | None = None,
    mask_sha256: str | None = None,
) -> dict:
    return {
        "name": name,
        "status": status,
        "reason_code": reason_code,
        "detail": detail,
        "parameters": parameters or {},
        "software": software,
        "transform_sha256": transform_sha256,
        "mask_sha256": mask_sha256,
    }


def _document(
    *,
    status: str,
    reason_code: str | None,
    detail: str,
    reader: bool,
    retry: bool,
    stages: list[dict],
    instances: list[Instance],
    series_views: list[dict],
    assignment_state: str,
    slots: dict[str, str],
    similarity: dict,
    versions: dict[str, str | None],
    transport: str,
    deidentification: dict | None,
    finished_at: str,
    overrides: list[ReaderOverride] | None,
) -> dict:
    study_uid = next((item.study_instance_uid for item in instances if item.study_instance_uid), None)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "profile": PROFILE_ID,
        "profile_version": PROFILE_VERSION,
        "status": status,
        "reason_code": reason_code,
        "detail": detail,
        "reader_intervention_possible": reader,
        "retry_possible": retry,
        "inference_eligible": False,
        "finished_at": finished_at,
        "transport": transport,
        "study_instance_uid": study_uid,
        "pipeline_order": list(STAGE_ORDER),
        "pipeline_order_note": (
            "Orientation and 1 mm resampling run before the SRI24 and skull-stripping "
            "gates. Those two gates are unavailable. Foreground z-score is not applied "
            "here; the inference preprocessor does that, and this path does not call it."
        ),
        "software_versions": versions,
        "stages": stages,
        "instances": [
            {
                "sop_instance_uid": item.sop_instance_uid,
                "series_instance_uid": item.series_instance_uid,
                "sha256": item.source_sha256,
            }
            for item in instances
        ],
        "series": series_views,
        "modality_assignment": {
            "state": assignment_state,
            "slots": slots,
            "overrides": [
                {
                    "series_instance_uid": item.series_instance_uid,
                    "modality": item.modality,
                    "actor": item.actor,
                    "recorded_at": item.recorded_at,
                    "reason": item.reason,
                }
                for item in (overrides or [])
            ],
        },
        "similarity": similarity,
        "deidentification": deidentification
        or {
            "profile": DEID_PROFILE_ID,
            "version": DEID_PROFILE_VERSION,
            "status": "not_recorded",
        },
        "intensity_normalization": {
            "applied_in_this_pipeline": False,
            "training_time": "foreground z-score inside app.inference.brats.preprocessing, at inference, not during DICOM ingest",
        },
    }


def _summary(document: dict) -> str:
    parts = [
        f"profile {document['profile']} version {document['profile_version']}",
        "provenance is incomplete" if document["status"] != "completed" else "provenance complete",
    ]
    for stage in document["stages"]:
        software = stage.get("software") or {}
        software_text = ", ".join(f"{name} {version}" for name, version in software.items() if version)
        piece = f"{stage['name']}={stage['status']}"
        if software_text:
            piece = f"{piece} ({software_text})"
        parts.append(piece)
    parts.append(
        "SRI24 registration was not run because the atlas, transform, metric, and software version are not in this repository"
    )
    parts.append(
        "skull stripping was not run because the training-time method and tool version are not in this repository"
    )
    parts.append("missing steps are not a successful conversion")
    return "; ".join(parts)


def _software_versions() -> dict[str, str | None]:
    import pydicom
    import scipy

    return {
        "pydicom": pydicom.__version__,
        "nibabel": __import__("nibabel").__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sri24_registration": None,
        "skull_stripping": None,
    }


def _evidence(series_uid: str, instance: Instance, *, excluded: bool) -> SeriesEvidence:
    return SeriesEvidence(
        series_instance_uid=series_uid,
        series_description=instance.series_description,
        protocol_name=instance.protocol_name,
        sequence_name=instance.sequence_name,
        scanning_sequence=instance.scanning_sequence,
        sequence_variant=instance.sequence_variant,
        echo_time=instance.echo_time,
        repetition_time=instance.repetition_time,
        inversion_time=instance.inversion_time,
        contrast_agent=instance.contrast_agent,
        image_type=instance.image_type,
        excluded=excluded,
        excluded_reason="localizer" if excluded else None,
    )


def _series_view(instance: Instance, decision, *, slice_count: int) -> dict:
    return {
        "series_instance_uid": instance.series_instance_uid,
        "series_number": instance.series_number,
        "series_description": instance.series_description,
        "protocol_name": instance.protocol_name,
        "echo_time": instance.echo_time,
        "repetition_time": instance.repetition_time,
        "inversion_time": instance.inversion_time,
        "scanning_sequence": instance.scanning_sequence,
        "contrast_agent": instance.contrast_agent,
        "image_type": list(instance.image_type),
        "slice_count": slice_count,
        "decision": decision.state,
        "suggested_modality": decision.modality,
        "assigned_modality": None,
        "evidence": list(decision.evidence),
        "conflicts": list(decision.conflicts),
        "excluded_reason": decision.excluded_reason,
    }
