from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage

from app.core.constants import (
    AFFINE_ATOL,
    AFFINE_RTOL,
    BRATS2023_LABEL_NOTE,
    BRATS2023_SEG_LABELS,
    BRATS_SEG_LABELS,
    LABEL_CONVENTION_2023,
    SPACING_ATOL,
    SPACING_RTOL,
    ErrorCode,
    detect_label_convention,
)
from app.core.errors import AppError


@dataclass
class VolumeInfo:
    shape: tuple[int, ...]
    affine: list[list[float]]
    spacing: tuple[float, float, float]
    orientation: tuple[str, str, str]
    warnings: list[str] = field(default_factory=list)
    unique_labels: list[int] | None = None
    label_convention: str | None = None
    """Which BraTS numbering a segmentation arrived in — `brats2021` (ET 4)
    or `brats2023` (ET 3, as BraTS-Africa ships). None for a non-segmentation."""
    content_sha256: str | None = None
    """SHA-256 of the squeezed voxel array; detects the same volume uploaded
    under two modality slots. It says nothing about MRI contrast."""


def orientation_from_affine(affine: list[list[float]] | np.ndarray) -> tuple[str, str, str]:
    """Compute the 3-letter axcodes orientation tuple (e.g. ('R', 'A', 'S')) directly from an affine matrix."""
    codes = nib.aff2axcodes(np.asarray(affine, dtype=np.float64))
    return (str(codes[0]), str(codes[1]), str(codes[2]))


def inspect_nifti(path: Path, *, is_segmentation: bool, case_id: str | None = None) -> VolumeInfo:
    """Parse and hard-validate a NIfTI volume. Does not resample."""
    try:
        image = nib.load(str(path), mmap=False)
    except Exception:
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "The file could not be parsed as NIfTI.",
            status_code=422,
            case_id=case_id,
        ) from None

    if not isinstance(image, SpatialImage):
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "The file is not a spatial NIfTI image.",
            status_code=422,
            case_id=case_id,
        )

    try:
        data = np.asanyarray(image.dataobj)
    except Exception:
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "The NIfTI header was readable but voxel data could not be loaded.",
            status_code=422,
            case_id=case_id,
        ) from None

    data = np.squeeze(data)
    if data.ndim != 3:
        raise AppError(
            ErrorCode.INVALID_DIMENSION,
            f"Expected a 3D volume after squeezing singleton axes, received shape {tuple(int(x) for x in data.shape)}.",
            status_code=422,
            case_id=case_id,
        )

    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "NIfTI affine must be a finite 4×4 matrix.",
            status_code=422,
            case_id=case_id,
        )

    zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
    if len(zooms) != 3 or any(z <= 0 or not np.isfinite(z) for z in zooms):
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "Voxel spacing must be finite and positive on all three axes.",
            status_code=422,
            case_id=case_id,
        )

    if not np.isfinite(data).all():
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "Volume contains non-finite voxel values.",
            status_code=422,
            case_id=case_id,
        )

    if abs(float(np.linalg.det(affine[:3, :3]))) < 1e-12:
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "NIfTI affine is singular; voxel-to-world orientation is undefined.",
            status_code=422,
            case_id=case_id,
        )

    warnings: list[str] = []
    if np.all(data == 0):
        if not is_segmentation:
            # A blank MRI volume carries no signal: the model would receive an
            # all-background channel and the viewer would show nothing real.
            raise AppError(
                ErrorCode.EMPTY_VOLUME,
                "MRI volume is entirely zero and contains no image data.",
                status_code=422,
                case_id=case_id,
            )
        warnings.append("Segmentation is entirely background (no tumor labels).")

    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if qcode and scode and not np.allclose(qform, sform, rtol=1e-3, atol=1e-3):
        warnings.append("qform and sform differ; the loader affine was used. No resampling was applied.")

    unique_labels: list[int] | None = None
    label_convention: str | None = None
    if is_segmentation:
        unique_labels = sorted({int(v) for v in np.unique(data)})
        label_convention = detect_label_convention(unique_labels)
        if label_convention is None:
            raise AppError(
                ErrorCode.INVALID_SEGMENTATION_LABEL,
                _label_rejection(unique_labels),
                status_code=422,
                case_id=case_id,
            )
        if label_convention == LABEL_CONVENTION_2023:
            warnings.append(BRATS2023_LABEL_NOTE)

    orientation = orientation_from_affine(affine)
    return VolumeInfo(
        shape=tuple(int(x) for x in data.shape),
        affine=affine.tolist(),
        spacing=zooms,
        orientation=(orientation[0], orientation[1], orientation[2]),
        warnings=warnings,
        unique_labels=unique_labels,
        label_convention=label_convention,
        content_sha256=hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest(),
    )


def _label_rejection(labels: list[int]) -> str:
    """Why a segmentation's label set belongs to no BraTS convention.

    Two different faults, and a reader can only act on the right one: a mask
    numbered in both conventions at once, or a label from neither.
    """
    present = set(labels)
    # A label from outside both sets is reported first: it has to go whichever
    # convention the mask is meant to be in.
    unexpected = sorted(present - BRATS_SEG_LABELS - BRATS2023_SEG_LABELS)
    if unexpected:
        return (
            f"Segmentation contains labels {unexpected} that belong to no BraTS label "
            "set. Accepted: {0, 1, 2, 4} (BraTS 2021) or {0, 1, 2, 3} (BraTS 2023, "
            "including BraTS-Africa), where 3 is enhancing tumour."
        )
    return (
        f"Segmentation contains both label 3 and label 4 ({labels}). BraTS 2021 "
        "numbers enhancing tumour 4 and BraTS 2023 (including BraTS-Africa) "
        "numbers it 3, so a mask holding both is ambiguous and is not remapped. "
        "Re-export it in one convention."
    )


def duplicate_content_warnings(volumes: dict[str, VolumeInfo]) -> list[str]:
    """Warn when two modality slots hold byte-identical voxel data.

    This is an integrity check, not modality detection: it catches the same
    file uploaded twice, but cannot tell whether a volume really is T1, T1ce,
    T2 or FLAIR. Modality identity is taken from the upload slot.
    """
    seen: dict[str, str] = {}
    warnings: list[str] = []
    for name, info in volumes.items():
        if name == "seg" or not info.content_sha256:
            continue
        previous = seen.get(info.content_sha256)
        if previous is not None:
            warnings.append(
                f"{name.upper()} and {previous.upper()} contain identical voxel data; "
                "the same volume may have been uploaded under two modality slots."
            )
        else:
            seen[info.content_sha256] = name
    return warnings


def assert_spatially_compatible(
    volumes: dict[str, VolumeInfo],
    case_id: str | None = None,
) -> list[str]:
    """Compare shape, affine, and spacing. Returns notes for the validation report."""
    if not volumes:
        return []

    reference_name, reference = next(iter(volumes.items()))
    notes: list[str] = [f"Reference volume: {reference_name.upper()}."]

    for name, volume in volumes.items():
        if volume.shape != reference.shape:
            raise AppError(
                ErrorCode.SHAPE_MISMATCH,
                (
                    f"Modality {name.upper()} shape {volume.shape} does not match "
                    f"{reference_name.upper()} shape {reference.shape}."
                ),
                status_code=422,
                case_id=case_id,
            )
        if not np.allclose(
            np.asarray(volume.spacing),
            np.asarray(reference.spacing),
            rtol=SPACING_RTOL,
            atol=SPACING_ATOL,
        ):
            raise AppError(
                ErrorCode.SPACING_MISMATCH,
                (
                    f"Modality {name.upper()} spacing {volume.spacing} does not match "
                    f"{reference_name.upper()} spacing {reference.spacing}."
                ),
                status_code=422,
                case_id=case_id,
            )
        if not np.allclose(
            np.asarray(volume.affine),
            np.asarray(reference.affine),
            rtol=AFFINE_RTOL,
            atol=AFFINE_ATOL,
        ):
            raise AppError(
                ErrorCode.AFFINE_MISMATCH,
                (
                    f"Modality {name.upper()} affine does not match {reference_name.upper()}. "
                    "Volumes must already be co-registered. This service does not resample on upload."
                ),
                status_code=422,
                case_id=case_id,
            )
        if volume.orientation != reference.orientation:
            raise AppError(
                ErrorCode.AFFINE_MISMATCH,
                (
                    f"Modality {name.upper()} orientation {volume.orientation} does not match "
                    f"{reference_name.upper()} orientation {reference.orientation}."
                ),
                status_code=422,
                case_id=case_id,
            )

    notes.append("Shape, voxel spacing, affine, and orientation are consistent across uploaded volumes.")
    return notes
