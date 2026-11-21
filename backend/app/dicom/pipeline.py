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

from pathlib import Path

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
    PROFILE_V2_ID,
    PROFILE_V2_VERSION,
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

# clinical-dicom-v2 (Item 20): kept equal to app.dicom.eligibility.MANDATORY_STAGES_V2 (asserted by tests).
STAGE_ORDER_V2: tuple[str, ...] = (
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


def preprocess(
    instances: list[Instance],
    *,
    overrides: list[ReaderOverride] | None = None,
    transport: str = "upload",
    deidentification: dict | None = None,
    engine=None,
    work_dir: Path | None = None,
) -> dict:
    """Run the profile. The return value is a provenance document.

    Without ``engine`` this is ``clinical-dicom-v1``: unchanged, and every study
    is refused at the SRI24 / skull-strip gates. With a verified
    ``app.dicom.preprocess_engine.PreprocessingEngine`` and a per-attempt
    ``work_dir`` it is ``clinical-dicom-v2``, the registered path (Item 20).
    """
    stages: list[dict] = []
    # Item 21 needs the source grid of every assigned series to place a structure
    # object in the patient's coordinate system. It is collected here, like
    # ``stages``, and read by ``finish`` when the document is built.
    export_geometry: list[dict] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    versions = _software_versions()
    v2 = engine is not None
    if v2 and work_dir is None:
        raise ValueError("clinical-dicom-v2 needs a per-attempt work directory")
    order_names = STAGE_ORDER_V2 if v2 else STAGE_ORDER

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
        similarity: dict | None = None,
    ) -> dict:
        _fill_unrun(stages, order_names)
        order = {name: index for index, name in enumerate(order_names)}
        if similarity is None:
            similarity = similarity_not_run(
                "Input similarity was not run. It runs only after the preprocessing "
                "contract has passed, on the four resampled model inputs. It was not "
                "run on the DICOM pixels."
            )
        if not any(stage["name"] == "input_similarity" for stage in stages):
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
            v2=v2,
        )
        document["export_geometry"] = list(export_geometry)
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
    export_geometry.extend(
        _export_geometry(built, assignment.slots, instances)
    )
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
    if v2:
        return _registered_path(
            stages=stages, finish=finish, selected=selected, instances=instances, series_views=series_views,
            assignment=assignment, versions=versions, engine=engine, work_dir=Path(work_dir),
        )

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


def _fill_unrun(stages: list[dict], order_names: tuple[str, ...] = STAGE_ORDER) -> None:
    present = {stage["name"] for stage in stages}
    for name in order_names:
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
    provenance: dict | None = None,
    geometry: dict | None = None,
) -> dict:
    record = {
        "name": name,
        "status": status,
        "reason_code": reason_code,
        "detail": detail,
        "parameters": parameters or {},
        "software": software,
        "transform_sha256": transform_sha256,
        "mask_sha256": mask_sha256,
    }
    # clinical-dicom-v2 records (Item 20). Added only when given, so v1 documents keep their shape.
    if provenance is not None:
        record["provenance"] = provenance
    if geometry is not None:
        record["geometry"] = geometry
    return record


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
    v2: bool = False,
) -> dict:
    study_uid = next((item.study_instance_uid for item in instances if item.study_instance_uid), None)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "profile": PROFILE_V2_ID if v2 else PROFILE_ID,
        "profile_version": PROFILE_V2_VERSION if v2 else PROFILE_VERSION,
        "status": status,
        "reason_code": reason_code,
        "detail": detail,
        "reader_intervention_possible": reader,
        "retry_possible": retry,
        "inference_eligible": False,
        "finished_at": finished_at,
        "transport": transport,
        "study_instance_uid": study_uid,
        "pipeline_order": list(STAGE_ORDER_V2 if v2 else STAGE_ORDER),
        "pipeline_order_note": (
            (
                "Native images are reoriented to LPS, rigidly registered (T1ce to SRI24, "
                "other modalities to T1ce) and resampled once onto the 1 mm SRI24 grid; one "
                "HD-BET brain mask is applied to all four. Foreground z-score is not applied "
                "here; the inference preprocessor does that."
            )
            if v2
            else (
                "Orientation and 1 mm resampling run before the SRI24 and skull-stripping "
                "gates. Those two gates are unavailable. Foreground z-score is not applied "
                "here; the inference preprocessor does that, and this path does not call it."
            )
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
    if document.get("profile") == PROFILE_V2_ID:
        return _summary_v2(document)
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



def _summary_v2(document: dict) -> str:
    """The §7.14 fill for clinical-dicom-v2: it states what actually ran, never more."""
    by_name = {stage["name"]: stage for stage in document["stages"]}
    complete = all(by_name.get(name, {}).get("status") == "passed" for name in STAGE_ORDER_V2)
    parts = [
        f"profile {document['profile']} version {document['profile_version']}",
        "every recorded stage passed" if complete else "provenance is incomplete",
    ]
    for name in STAGE_ORDER_V2:
        stage = by_name.get(name)
        if stage is None:
            continue
        software = stage.get("software") or {}
        software_text = ", ".join(f"{key} {value}" for key, value in software.items() if value)
        parts.append(f"{name}={stage['status']}" + (f" ({software_text})" if software_text else ""))
    if by_name.get("sri24_registration", {}).get("status") == "passed":
        parts.append("SRI24 registration was rigid, to the pinned CaPTk atlas, with one linear resample per modality")
    else:
        parts.append("SRI24 registration did not complete")
    if by_name.get("skull_stripping", {}).get("status") == "passed":
        parts.append("one HD-BET brain mask from the registered T1ce was applied to all four modalities")
    else:
        parts.append("skull stripping did not complete")
    if not complete:
        parts.append("missing steps are not a successful conversion")
    parts.append("the registration and brain-mask safety bounds are proposed engineering defaults set on non-patient template data")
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


def _export_geometry(
    built: dict,
    slots: dict[str, str],
    instances: list[Instance],
) -> list[dict]:
    """The source grid of each assigned series, for a later structure export.

    Recorded for the series the pipeline actually used, keyed by the modality
    slot it filled, because the registration chain is expressed per modality.
    ``sop_instance_uids`` is in the same order as the assembled volume's third
    axis -- that pairing is what lets a segmentation frame name the slice it
    came from, so the two are written together and never re-derived.

    ``frame_of_reference_uid`` was previously read for one compatibility check
    and then dropped. A structure set without it cannot be placed in the
    patient's coordinate system, so it is kept here.
    """
    frames: dict[str, str | None] = {}
    classes: dict[str, str | None] = {}
    for item in instances:
        uid = item.series_instance_uid
        if not uid:
            continue
        frames.setdefault(uid, item.frame_of_reference_uid)
        classes.setdefault(uid, item.sop_class_uid)

    rows: list[dict] = []
    for modality, series_uid in sorted(slots.items()):
        volume = built.get(series_uid)
        if volume is None:
            continue
        rows.append(
            {
                "assigned_modality": modality,
                "series_instance_uid": series_uid,
                "frame_of_reference_uid": frames.get(series_uid),
                "sop_class_uid": classes.get(series_uid),
                "shape": [int(n) for n in volume.data.shape],
                "image_orientation": [float(v) for v in volume.image_orientation],
                "origin_lps": [float(v) for v in volume.origin],
                "pixel_spacing": [float(v) for v in volume.pixel_spacing],
                "slice_spacing": float(volume.slice_spacing),
                "sop_instance_uids": list(volume.sop_instance_uids),
                "positions_mm": [float(v) for v in volume.positions_mm],
            }
        )
    return rows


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


# -- clinical-dicom-v2: the registered path (Item 20) ---------------------------------------------

def _sha_json(payload) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _enrich_ingest_stages(stages: list[dict], instances: list[Instance], selected: dict, slots: dict,
                          versions: dict) -> None:
    """Give the four shared ingest stages the v2 provenance contract: software, parameters, I/O checksums."""
    from app.dicom.geometry import _checksum

    instance_shas = sorted(item.source_sha256 for item in instances)
    by_series: dict[str, list[str]] = defaultdict(list)
    for item in instances:
        if item.series_instance_uid:
            by_series[item.series_instance_uid].append(item.source_sha256)
    series_digest = {uid: _sha_json(sorted(shas)) for uid, shas in by_series.items()}
    assembled = [_checksum(selected[slot].data) for slot in MODALITY_ORDER]
    selected_series = [series_digest[slots[slot]] for slot in MODALITY_ORDER]
    filled = {
        "instance_validation": (
            {"pydicom": versions["pydicom"]},
            {"sop_class": "MR Image Storage (classic, single frame)", "transfer_syntax": "uncompressed only",
             "instances": len(instances)},
            {"inputs_sha256": instance_shas, "outputs_sha256": [_sha_json(instance_shas)]},
        ),
        "series_integrity": (
            {"pydicom": versions["pydicom"], "numpy": versions["numpy"]},
            {"rules": "one study, one frame of reference per series, unique SOP instances, complete slice stacks",
             "series": len(series_digest)},
            {"inputs_sha256": instance_shas, "outputs_sha256": sorted(series_digest.values())},
        ),
        "modality_identification": (
            {"clinical-dicom": "2"},
            {"rule": "DICOM header metadata only (description, timing, contrast); no pixel classification",
             "slots": {slot: slots[slot] for slot in MODALITY_ORDER}},
            {"inputs_sha256": sorted(series_digest.values()), "outputs_sha256": [_sha_json(slots)]},
        ),
        "volume_assembly": (
            {"numpy": versions["numpy"]},
            {"modalities": list(MODALITY_ORDER), "slice_order": "ImagePositionPatient projected on the slice normal"},
            {"inputs_sha256": selected_series, "outputs_sha256": assembled},
        ),
    }
    for stage in stages:
        if stage["name"] in filled and stage["status"] == "passed":
            software, parameters, provenance = filled[stage["name"]]
            stage["software"], stage["parameters"], stage["provenance"] = software, parameters, provenance


def _registered_path(*, stages, finish, selected, instances, series_views, assignment, versions, engine,
                     work_dir: Path) -> dict:
    """LPS (native) -> SRI24 rigid registration (one resample) -> HD-BET mask -> contract -> similarity."""
    import nibabel as nib

    from app.dicom.contract import (
        INPUT_SIMILARITY_FAILED,
        INVALID_DIMENSIONS,
        INVALID_ORIENTATION,
        NON_FINITE_PIXELS,
    )
    from app.dicom.geometry import _checksum, to_lps
    from app.dicom.preprocess_engine import ATLAS_SHAPE, PINNED_ATLAS_SHA256, QA_BOUNDS, sha256_file
    from app.dicom.similarity import PreparedInputs, run_similarity

    common = {"series_views": series_views, "assignment_state": assignment.state, "slots": assignment.slots}

    def refuse(stage_name: str, code: str, stage_detail: str, doc_detail: str, **fields) -> dict:
        stages.append(_stage(stage_name, "failed", reason_code=code, detail=stage_detail, **fields))
        return finish(status="refused", reason_code=code, detail=doc_detail, reader=False, retry=False, **common)

    _enrich_ingest_stages(stages, instances, selected, assignment.slots, versions)
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise RuntimeError("the clinical-dicom-v2 work directory must be empty")
    atlas_img = nib.load(str(engine.toolchain.atlas))
    atlas_affine = atlas_img.affine

    # orientation_lps: reorient only. The native grid is kept; it is resampled once, at registration.
    native_dir = work_dir / "native"
    native_dir.mkdir()
    native: dict[str, Path] = {}
    per_modality: dict[str, dict] = {}
    for slot in MODALITY_ORDER:
        volume = selected[slot]
        try:
            affine = dicom_affine(volume.image_orientation, volume.origin, volume.pixel_spacing, volume.slice_spacing)
        except ValueError:
            return refuse("orientation_lps", INCOMPATIBLE_REFERENCE_GEOMETRY, "The series affine could not be built.",
                          "A series does not have a usable orientation. Inference was not started.")
        data, lps_affine = to_lps(volume.data, affine)
        if not np.all(np.isfinite(data)):
            return refuse("orientation_lps", NON_FINITE_PIXELS, f"The {slot} series holds non-finite pixel values.",
                          "A series holds non-finite pixel values. Inference was not started.")
        if float(data.min()) < -32768 or float(data.max()) > 32767:
            return refuse("orientation_lps", NON_FINITE_PIXELS,
                          f"The {slot} series has values outside the int16 range of the SRI24 reference grid.",
                          "A series cannot be represented on the int16 reference grid without changing its intensities. "
                          "Inference was not started.")
        path = native_dir / f"{slot}.nii.gz"
        nib.save(nib.Nifti1Image(data, lps_affine), str(path))
        native[slot] = path
        spacing = [round(float(np.linalg.norm(lps_affine[:3, i])), 6) for i in range(3)]
        per_modality[slot] = {"shape": [int(n) for n in data.shape], "spacing_mm": spacing,
                              "sha256": sha256_file(path)}
    stages.append(_stage(
        "orientation_lps", "passed",
        parameters={"method": "nibabel.orientations.apply_orientation", "target": "LPS",
                    "resampling": "none; resampled once at SRI24 registration", "per_modality": per_modality},
        software={"nibabel": versions["nibabel"], "numpy": versions["numpy"]},
        provenance={"inputs_sha256": [_checksum(selected[s].data) for s in MODALITY_ORDER],
                    "outputs_sha256": [per_modality[s]["sha256"] for s in MODALITY_ORDER]},
        geometry={"orientation": "LPS", "shape": per_modality["t1ce"]["shape"],
                  "spacing_mm": per_modality["t1ce"]["spacing_mm"], "reference": "t1ce native grid"},
    ))

    # sri24_registration
    registered = engine.register(native, work_dir)
    reg = registered.result or {}
    reg_parameters = {
        "fixed_image": "SRI24, CaPTk atlastImage.nii.gz", "atlas_sha256": PINNED_ATLAS_SHA256,
        "method": "Greedy rigid 6-DOF, NMI, -n 100x50x10",
        "initialisation": "T1ce->atlas: moments of inertia; modality->T1ce: image centres",
        "chain": "atlas <- T1ce <- modality, one composed LINEAR resample of the non-N4 image",
        "n4": "N4 copies drive registration only",
        "transform_direction": reg.get("transform_direction") or "fixed_to_moving",
        "matrix_frame": reg.get("matrix_frame") or "RAS",
        "qa_bounds": {k: QA_BOUNDS[k] for k in ("rotation_orthonormality_tolerance", "nmi_t1ce_vs_atlas_min",
                                                 "nmi_modality_vs_t1ce_min")},
        "qa_bounds_status": "PROPOSED engineering safety defaults, not approved validation criteria",
        **_qa_override(engine),
        "qa": registered.checks,
    }
    if not registered.ok:
        return refuse("sri24_registration", registered.reason_code, registered.detail,
                      "SRI24 registration did not produce an acceptable result. Inference was not started.",
                      parameters=reg_parameters, software=reg.get("versions"))
    outputs = {slot: Path(reg["outputs"][slot]["path"]) for slot in MODALITY_ORDER}
    for slot, path in outputs.items():
        img = nib.load(str(path))
        if tuple(img.shape) != ATLAS_SHAPE or not np.allclose(img.affine, atlas_affine, atol=1e-4):
            return refuse("sri24_registration", INVALID_ORIENTATION, f"The registered {slot} is not on the SRI24 grid.",
                          "A registered volume is not on the SRI24 grid. Inference was not started.",
                          parameters=reg_parameters, software=reg.get("versions"))
    matrix_shas = [reg["matrices"][slot]["sha256"] for slot in MODALITY_ORDER]
    reg_parameters["matrices"] = {slot: reg["matrices"][slot]["matrix"] for slot in MODALITY_ORDER}
    reg_parameters["runner_seconds"] = reg.get("seconds")
    sri24_geometry = {"orientation": "LPS", "shape": list(ATLAS_SHAPE), "spacing_mm": [1.0, 1.0, 1.0],
                      "reference_space": "SRI24"}
    stages.append(_stage(
        "sri24_registration", "passed", parameters=reg_parameters, software=reg["versions"],
        transform_sha256=_sha_json(matrix_shas),
        provenance={"inputs_sha256": [per_modality[s]["sha256"] for s in MODALITY_ORDER] + [PINNED_ATLAS_SHA256],
                    "outputs_sha256": [reg["outputs"][s]["sha256"] for s in MODALITY_ORDER] + matrix_shas},
        geometry=sri24_geometry,
    ))

    # skull_stripping: one HD-BET mask on the registered T1ce, applied to all four
    stripped = engine.skull_strip(outputs["t1ce"], work_dir)
    ss = stripped.result or {}
    ss_parameters = {"method": "HD-BET 2.0.1 (nnU-Net), test-time augmentation off",
                     "input_modality": "t1ce, SRI24 space", "applied_to": "t1, t1ce, t2, flair (one mask)",
                     "device": ss.get("device") or engine.toolchain.device,
                     "weights_sha256": ss.get("weights_sha256") or {}}
    if not stripped.ok:
        return refuse("skull_stripping", stripped.reason_code, stripped.detail,
                      "Skull stripping did not succeed. Inference was not started.",
                      parameters=ss_parameters, software=ss.get("versions"))
    mask = np.asanyarray(nib.load(ss["mask"]["path"]).dataobj) > 0
    registered_arrays = {slot: np.asanyarray(nib.load(str(outputs[slot])).dataobj) for slot in MODALITY_ORDER}
    check = engine.check_mask(mask.astype(np.uint8), registered_arrays["t1ce"])
    ss_parameters["qa"] = check.checks
    ss_parameters["qa_bounds"] = {k: QA_BOUNDS[k] for k in ("brain_volume_ml_min", "brain_volume_ml_max",
                                                             "mask_largest_component_fraction_min",
                                                             "mask_inside_head_fraction_min")}
    ss_parameters["qa_bounds_status"] = "PROPOSED engineering safety defaults, not approved validation criteria"
    if not check.ok:
        return refuse("skull_stripping", check.reason_code, check.detail,
                      "The brain mask failed its plausibility checks. Inference was not started.",
                      parameters=ss_parameters, software=ss.get("versions"))
    model_dir = work_dir / "model_inputs"
    model_dir.mkdir()
    model_paths: dict[str, Path] = {}
    final: dict[str, np.ndarray] = {}
    for slot in MODALITY_ORDER:
        data = np.where(mask, registered_arrays[slot], 0).astype(np.int16)
        path = model_dir / f"{slot}.nii.gz"
        nib.save(nib.Nifti1Image(data, atlas_affine), str(path))
        model_paths[slot], final[slot] = path, data
    model_shas = [sha256_file(model_paths[s]) for s in MODALITY_ORDER]
    stages.append(_stage(
        "skull_stripping", "passed", parameters=ss_parameters, software=ss["versions"],
        mask_sha256=ss["mask"]["sha256"],
        provenance={"inputs_sha256": [reg["outputs"]["t1ce"]["sha256"]],
                    "outputs_sha256": [ss["mask"]["sha256"]] + model_shas},
        geometry=sri24_geometry,
    ))

    # contract_validation: the exact model-input contract
    for slot in MODALITY_ORDER:
        reloaded = nib.load(str(model_paths[slot]))
        data = np.asanyarray(reloaded.dataobj)
        if tuple(data.shape) != ATLAS_SHAPE:
            return refuse("contract_validation", INVALID_DIMENSIONS, f"The {slot} model input has the wrong shape.",
                          "A model input does not have the training shape. Inference was not started.")
        if not np.allclose(reloaded.affine, atlas_affine, atol=1e-4) or nib.aff2axcodes(reloaded.affine) != ("L", "P", "S"):
            return refuse("contract_validation", INVALID_ORIENTATION, f"The {slot} model input is not on the SRI24 LPS grid.",
                          "A model input is not on the training grid. Inference was not started.")
        if not np.all(np.isfinite(data)) or not np.any(data[mask] != 0) or np.any(data[~mask] != 0):
            return refuse("contract_validation", NON_FINITE_PIXELS, f"The {slot} model input violates the mask contract.",
                          "A model input is empty inside the brain or non-zero outside it. Inference was not started.")
    stages.append(_stage(
        "contract_validation", "passed",
        parameters={"shape": list(ATLAS_SHAPE), "spacing_mm": 1.0, "orientation": "LPS",
                    "reference_space": "SRI24 (pinned CaPTk atlas)", "dtype": "int16",
                    "channel_order": list(MODALITY_ORDER),
                    "intensity": "not normalised; zero outside the brain mask (the inference path z-scores the foreground)"},
        software={"clinical-dicom": "2", "nibabel": versions["nibabel"], "numpy": versions["numpy"]},
        provenance={"inputs_sha256": model_shas, "outputs_sha256": model_shas},
    ))

    # input_similarity on the prepared model inputs (advisory; not_available refuses)
    prepared = PreparedInputs(volumes={s: final[s].astype(np.float32) for s in MODALITY_ORDER},
                              checksums={s: _checksum(final[s]) for s in MODALITY_ORDER})
    similarity = run_similarity(prepared)
    sim_fields = {"parameters": {"statistic": "bulk_fraction", "status": similarity.get("status") or "unknown",
                                 "source": "preprocessed_model_inputs"},
                  "software": {"clinical-dicom": "2", "numpy": versions["numpy"]},
                  "provenance": {"inputs_sha256": [prepared.checksums[s] for s in MODALITY_ORDER],
                                 "outputs_sha256": [_sha_json(similarity)]}}
    if similarity.get("reason_code"):
        stages.append(_stage("input_similarity", "failed", reason_code=INPUT_SIMILARITY_FAILED,
                             detail="The input-similarity check could not be formed on the prepared inputs.", **sim_fields))
        return finish(status="refused", reason_code=INPUT_SIMILARITY_FAILED,
                      detail="The input-similarity check could not run on the prepared inputs. Inference was not started.",
                      reader=False, retry=False, similarity=similarity, **common)
    stages.append(_stage("input_similarity", "passed", detail=similarity.get("detail"), **sim_fields))
    document = finish(status="preprocessed", reason_code=None,
                      detail="The study was brought to the training input contract. See the input-similarity result.",
                      reader=False, retry=False, similarity=similarity, **common)
    document["model_inputs"] = {slot: {"path": str(model_paths[slot]), "sha256": sha256_file(model_paths[slot])}
                                for slot in MODALITY_ORDER}
    return document


def _qa_override(engine) -> dict:
    """ED-16: the operator's T1ce-to-atlas NMI floor override, recorded only when one is in force."""
    from app.dicom.preprocess_engine import QA_BOUNDS

    toolchain = getattr(engine, "toolchain", None)
    override = getattr(toolchain, "nmi_t1ce_min_override", None)
    if not isinstance(override, (int, float)) or isinstance(override, bool):
        return {}
    return {"qa_override": {
        "nmi_t1ce_vs_atlas_min": float(override),
        "default": QA_BOUNDS["nmi_t1ce_vs_atlas_min"],
        "setting": "DICOM_QA_NMI_T1CE_MIN",
        "status": "operator override, not approved; registration must be checked visually (ED-16)",
    }}
