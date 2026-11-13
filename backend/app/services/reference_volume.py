"""Optional reference-volume storage.

One derived map per study: ADC, rCBV, or a single 3D MRS map. The user names
the type. The file is stored beside the case, outside ``input/``, and is not
a modality row. Upload, replacement, and deletion do not start inference and
do not change a stored segmentation, measurement, or prediction.

Geometry is a header comparison against the four study MRI volumes. A mismatch
is recorded and the viewer withholds the volume. This module does not
resample, register, or interpolate.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.constants import (
    AFFINE_ATOL,
    AFFINE_RTOL,
    REQUIRED_MODALITIES,
    SPACING_ATOL,
    SPACING_RTOL,
    CaseStatus,
    ErrorCode,
)
from app.core.errors import AppError
from app.db.models import CaseFileRecord, CaseRecord, ReferenceVolumeRecord
from app.schemas.reference_volume import ReferenceVolumeInfo, ReferenceVolumeView
from app.services.activity import ActivityService
from app.services.case_service import CaseService, _stream_to_disk, nifti_extension
from app.validation.nifti import VolumeInfo, inspect_nifti, orientation_from_affine

logger = logging.getLogger(__name__)

# target.md §7.11, verbatim. Do not paraphrase.
REFERENCE_SEQUENCE_DISCLAIMER = (
    "This is a reference sequence, shown for viewing only. It is not part of the "
    "four-modality input contract: no model received it, no measurement is derived "
    "from it, and the input-similarity check does not cover it. Parametric maps such "
    "as ADC and rCBV depend on acquisition and post-processing parameters that this "
    "application does not read and cannot verify. Interpret it in your own reading "
    "environment."
)

REFERENCE_TYPES: tuple[str, ...] = ("adc", "rcbv", "mrs_map")

REFERENCE_TYPE_LABELS: dict[str, str] = {
    "adc": "ADC",
    "rcbv": "rCBV",
    "mrs_map": "MRS map",
}

_WITHHELD = (
    " It is withheld rather than resampled. This application does not register, "
    "resample, or interpolate reference volumes."
)


def parse_reference_type(value: str) -> str:
    """The type the user selected. Filename and voxel values are not consulted."""
    token = value.strip().lower()
    if token not in REFERENCE_TYPES:
        raise AppError(
            ErrorCode.INVALID_REFERENCE_TYPE,
            "Reference type must be one of adc, rcbv, or mrs_map, chosen explicitly. "
            "The type is not inferred from the file name or from voxel values. "
            "T1, T1ce, T2, and FLAIR are not reference types.",
            status_code=422,
        )
    return token


def reference_geometry(
    reference: VolumeInfo,
    primaries: dict[str, VolumeInfo],
) -> tuple[bool, str]:
    """Whether a reference volume shares the study MRI voxel grid.

    The comparison is shape, spacing, affine, and orientation, with the same
    tolerances as study validation. Matching dimensions alone are not treated
    as registration. This function does not modify either volume.
    """
    missing = [name for name in REQUIRED_MODALITIES if name not in primaries]
    if missing:
        named = ", ".join(name.upper() for name in missing)
        return False, (
            f"The study is missing primary MRI geometry for {named}. "
            "The reference volume is not displayed in a corresponding position."
            + _WITHHELD
        )

    issues: list[str] = []
    for name in REQUIRED_MODALITIES:
        primary = primaries[name]
        label = name.upper()
        if tuple(reference.shape) != tuple(primary.shape):
            issues.append(
                f"{label} shape {tuple(primary.shape)} differs from the reference "
                f"shape {tuple(reference.shape)}"
            )
            continue
        if not np.allclose(
            np.asarray(reference.spacing, dtype=np.float64),
            np.asarray(primary.spacing, dtype=np.float64),
            rtol=SPACING_RTOL,
            atol=SPACING_ATOL,
        ):
            issues.append(f"{label} voxel spacing differs from the reference")
            continue
        if not np.allclose(
            np.asarray(reference.affine, dtype=np.float64),
            np.asarray(primary.affine, dtype=np.float64),
            rtol=AFFINE_RTOL,
            atol=AFFINE_ATOL,
        ):
            issues.append(
                f"{label} affine differs from the reference. "
                "Matching dimensions are not anatomical registration"
            )
            continue
        if tuple(reference.orientation) != tuple(primary.orientation):
            issues.append(
                f"{label} orientation {tuple(reference.orientation)} differs from "
                f"the study orientation {tuple(primary.orientation)}"
            )

    if issues:
        return False, (
            "The reference volume is not on the same voxel grid as the study MRI: "
            + "; ".join(issues)
            + "."
            + _WITHHELD
        )

    return True, (
        "The stored shape, spacing, affine, and orientation match the study MRI. "
        "This is a header comparison. It is not a registration, and it does not "
        "verify acquisition parameters or scanner calibration."
    )


def _safe_original_name(filename: str | None) -> str:
    raw = filename or "upload.nii.gz"
    name = raw.replace("\\", "/").split("/")[-1].strip()
    name = "".join(ch for ch in name if ch.isprintable() and ch not in "\r\n")
    if not name or name in {".", ".."}:
        name = "upload.nii.gz"
    return name[:255]


def _info_from_row(row: CaseFileRecord) -> VolumeInfo | None:
    if not (row.shape_json and row.affine_json and row.spacing_json):
        return None
    affine = json.loads(row.affine_json)
    shape = tuple(int(value) for value in json.loads(row.shape_json))
    spacing = tuple(float(value) for value in json.loads(row.spacing_json))
    return VolumeInfo(
        shape=shape,
        affine=affine,
        spacing=spacing,
        orientation=orientation_from_affine(affine),
        content_sha256=row.content_sha256,
    )


class ReferenceVolumeService:
    def __init__(self, session: Session, settings: Settings, *, owner_id: str | None) -> None:
        self.session = session
        self.settings = settings
        self.owner_id = owner_id
        self.cases = CaseService(session, settings, owner_id=owner_id)
        self.storage = self.cases.storage
        self.activity = ActivityService(session, owner_id=owner_id)

    def get_view(self, case_id: str) -> ReferenceVolumeView:
        case = self.cases.get_case(case_id)
        row = case.reference_volume
        if row is None:
            return ReferenceVolumeView(
                present=False,
                disclaimer=REFERENCE_SEQUENCE_DISCLAIMER,
                volume=None,
            )
        return self._view(row)

    def file_path(self, case_id: str) -> tuple[Path, ReferenceVolumeRecord]:
        case = self.cases.get_case(case_id)
        row = case.reference_volume
        if row is None:
            raise AppError(
                ErrorCode.REFERENCE_VOLUME_NOT_FOUND,
                "This study has no reference volume.",
                status_code=404,
                case_id=case_id,
            )
        return self.storage.resolve_reference(case_id, row.stored_relpath), row

    async def store(
        self,
        case_id: str,
        upload: UploadFile,
        reference_type: str,
    ) -> ReferenceVolumeView:
        kind = parse_reference_type(reference_type)
        case = self.cases.get_case(case_id)
        if CaseStatus(case.status) != CaseStatus.READY:
            raise AppError(
                ErrorCode.INVALID_CASE_STATE,
                "A reference volume can be attached only after the study is READY. "
                "It is not part of the four-modality upload and does not start inference.",
                status_code=409,
                case_id=case_id,
            )

        original = _safe_original_name(upload.filename)
        try:
            extension = nifti_extension(original)
        except AppError as exc:
            exc.case_id = case_id
            if exc.error == ErrorCode.INVALID_EXTENSION:
                raise AppError(
                    ErrorCode.INVALID_EXTENSION,
                    "Only NIfTI files with extension .nii or .nii.gz are accepted. "
                    "DICOM and DICOM series are not accepted. A derived ADC, rCBV, or "
                    "MRS map must already be one 3D NIfTI.",
                    status_code=422,
                    case_id=case_id,
                ) from None
            raise

        existing = case.reference_volume
        remaining = self.cases.max_case_bytes - case.total_bytes
        if existing is not None:
            remaining += existing.size_bytes
        if remaining <= 0:
            raise AppError(
                ErrorCode.CASE_TOO_LARGE,
                f"Case exceeds the configured limit of {self.settings.max_upload_size_mb} MB.",
                status_code=413,
                case_id=case_id,
            )

        destination = self.storage.reference_destination(case_id, extension)
        # Keep the NIfTI extension at the end. A suffix after `.gz` makes the
        # parser treat a gzip file as an uncompressed header.
        temporary = destination.with_name(f"volume.partial{extension}")
        self.storage._assert_inside(temporary)
        try:
            size_bytes = await _stream_to_disk(upload, temporary, remaining, case_id)
            info = self._inspect(temporary, case_id)
            compatible, detail = reference_geometry(info, self._primaries(case))
            digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
            now = datetime.now(timezone.utc)
            replaced = existing is not None
            previous_path = existing.stored_relpath if existing is not None else None
            previous_bytes = existing.size_bytes if existing is not None else 0

            if existing is None:
                row = ReferenceVolumeRecord(
                    reference_id=str(uuid4()),
                    case_id=case_id,
                    user_id=self.owner_id,
                    reference_type=kind,
                    original_filename=original,
                    stored_relpath=self.storage.relative_to_root(destination),
                    size_bytes=size_bytes,
                    content_sha256=digest,
                    shape_json=json.dumps(list(info.shape)),
                    affine_json=json.dumps(info.affine),
                    spacing_json=json.dumps(list(info.spacing)),
                    geometry_compatible=compatible,
                    geometry_detail=detail,
                    created_at=now,
                    updated_at=now,
                )
                self.session.add(row)
                case.reference_volume = row
            else:
                row = existing
                row.reference_type = kind
                row.original_filename = original
                row.stored_relpath = self.storage.relative_to_root(destination)
                row.size_bytes = size_bytes
                row.content_sha256 = digest
                row.shape_json = json.dumps(list(info.shape))
                row.affine_json = json.dumps(info.affine)
                row.spacing_json = json.dumps(list(info.spacing))
                row.geometry_compatible = compatible
                row.geometry_detail = detail
                row.updated_at = now

            os.replace(temporary, destination)
            self._unlink_other_extensions(case_id, extension)
            if previous_path and previous_path != row.stored_relpath:
                self._unlink_recorded(case_id, previous_path)

            case.total_bytes = case.total_bytes - previous_bytes + size_bytes
            case.updated_at = now
            self.session.flush()
            self.cases._write_metadata(case)
            self.activity.record(
                "reference_volume.replaced" if replaced else "reference_volume.uploaded",
                entity_type="case",
                entity_id=case_id,
                changed_fields=["reference_type"],
                detail=kind,
            )
            logger.info(
                "reference_volume_stored",
                extra={
                    "case_id": case_id,
                    "status": kind,
                    "validation_result": "compatible" if compatible else "withheld",
                },
            )
            return self._view(row)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def delete(self, case_id: str) -> None:
        case = self.cases.get_case(case_id)
        row = case.reference_volume
        if row is None:
            raise AppError(
                ErrorCode.REFERENCE_VOLUME_NOT_FOUND,
                "This study has no reference volume.",
                status_code=404,
                case_id=case_id,
            )
        recorded = row.stored_relpath
        size_bytes = row.size_bytes
        self.session.delete(row)
        case.reference_volume = None
        case.total_bytes = max(0, case.total_bytes - size_bytes)
        case.updated_at = datetime.now(timezone.utc)
        self.session.flush()
        self._unlink_recorded(case_id, recorded)
        self._unlink_partials(case_id)
        self.cases._write_metadata(case)
        self.activity.record(
            "reference_volume.deleted",
            entity_type="case",
            entity_id=case_id,
            changed_fields=["reference_type"],
        )
        logger.info("reference_volume_deleted", extra={"case_id": case_id})

    def _inspect(self, path: Path, case_id: str) -> VolumeInfo:
        try:
            return inspect_nifti(path, is_segmentation=False, case_id=case_id)
        except AppError as exc:
            if exc.error == ErrorCode.INVALID_DIMENSION:
                raise AppError(
                    ErrorCode.INVALID_DIMENSION,
                    "This file is not a single 3D volume. Full 4D DSC/DCE time series, "
                    "pharmacokinetic modelling, and MRS spectra are not accepted. "
                    "A derived map can be uploaded only as one 3D NIfTI (.nii or .nii.gz), "
                    "with the reference type selected explicitly. Nothing was resampled.",
                    status_code=422,
                    case_id=case_id,
                ) from None
            raise

    def _primaries(self, case: CaseRecord) -> dict[str, VolumeInfo]:
        found: dict[str, VolumeInfo] = {}
        for row in case.files:
            if row.modality not in REQUIRED_MODALITIES:
                continue
            info = _info_from_row(row)
            if info is None:
                path = Path(self.settings.upload_dir).resolve() / row.stored_relpath
                info = inspect_nifti(path, is_segmentation=False, case_id=case.case_id)
            found[row.modality] = info
        return found

    def _unlink_other_extensions(self, case_id: str, extension: str) -> None:
        for other in (".nii", ".nii.gz"):
            if other == extension:
                continue
            stale = self.storage.reference_destination(case_id, other)
            stale.unlink(missing_ok=True)

    def _unlink_recorded(self, case_id: str, recorded_path: str) -> None:
        try:
            path = self.storage.resolve_reference(case_id, recorded_path)
        except AppError:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("reference_volume_unlink_failed", extra={"case_id": case_id})

    def _unlink_partials(self, case_id: str) -> None:
        for extension in (".nii", ".nii.gz"):
            partial = self.storage.reference_destination(case_id, extension).with_name(
                f"volume.partial{extension}"
            )
            partial.unlink(missing_ok=True)

    def _view(self, row: ReferenceVolumeRecord) -> ReferenceVolumeView:
        created = row.created_at or datetime.now(timezone.utc)
        updated = row.updated_at or created
        info = ReferenceVolumeInfo(
            reference_id=row.reference_id,
            reference_type=row.reference_type,  # type: ignore[arg-type]
            reference_label=REFERENCE_TYPE_LABELS[row.reference_type],
            original_filename=row.original_filename,
            size_bytes=row.size_bytes,
            content_sha256=row.content_sha256,
            shape=json.loads(row.shape_json),
            spacing=json.loads(row.spacing_json),
            geometry_compatible=row.geometry_compatible,
            geometry_detail=row.geometry_detail,
            created_at=created,
            updated_at=updated,
        )
        return ReferenceVolumeView(
            present=True,
            disclaimer=REFERENCE_SEQUENCE_DISCLAIMER,
            volume=info,
        )
