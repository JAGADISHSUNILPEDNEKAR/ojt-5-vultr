"""LPS orientation and 1 mm resampling.

DICOM patient coordinates are LPS: +X left, +Y posterior, +Z superior.
A nibabel affine maps voxel indices into RAS+ millimetres. Direction
cosines are converted with ``(-x, -y, z)`` before they are written into
that affine. Reorientation uses ``nibabel.orientations``. Changing the
orientation label without moving the voxels is not a reorientation.

Resampling uses linear interpolation (``scipy.ndimage.affine_transform``,
order 1). That choice is a clinical-ingest decision. It is not a parameter
recovered from the BraTS organizer pipeline, which is not in this repository.
Categorical masks are not resampled here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes, apply_orientation, axcodes2ornt, inv_ornt_aff, ornt_transform
from scipy import ndimage

from app.dicom.contract import (
    INVALID_FINAL_SPACING,
    INVALID_ORIENTATION,
    SPACING_TOLERANCE_MM,
    TARGET_ORIENTATION,
    TARGET_SPACING_MM,
)


@dataclass
class ResampledVolume:
    data: np.ndarray
    affine: np.ndarray
    spacing: tuple[float, float, float]
    orientation: tuple[str, str, str]
    interpolation: str
    source_spacing: tuple[float, float, float]
    checksum_sha256: str


def dicom_affine(
    image_orientation: tuple[float, ...],
    origin_lps: tuple[float, float, float],
    pixel_spacing: tuple[float, float],
    slice_spacing: float,
) -> np.ndarray:
    """Voxel-to-RAS affine for a stack whose axis 0 is the DICOM column index."""
    column_direction = np.asarray(image_orientation[0:3], dtype=np.float64)
    row_direction = np.asarray(image_orientation[3:6], dtype=np.float64)
    normal = np.cross(column_direction, row_direction)
    length = float(np.linalg.norm(normal))
    if length < 1e-6:
        raise ValueError("image orientation does not define a slice normal")
    normal = normal / length
    affine = np.eye(4, dtype=np.float64)
    # PixelSpacing is (row spacing, column spacing).
    affine[:3, 0] = _lps_to_ras(column_direction) * float(pixel_spacing[1])
    affine[:3, 1] = _lps_to_ras(row_direction) * float(pixel_spacing[0])
    affine[:3, 2] = _lps_to_ras(normal) * float(slice_spacing)
    affine[:3, 3] = _lps_to_ras(np.asarray(origin_lps, dtype=np.float64))
    return affine


def to_lps(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorient so ``aff2axcodes`` is L, P, S. World coordinates are preserved."""
    start = axcodes2ornt(aff2axcodes(affine))
    target = axcodes2ornt(TARGET_ORIENTATION)
    transform = ornt_transform(start, target)
    reoriented = np.asanyarray(apply_orientation(data, transform))
    updated = affine @ inv_ornt_aff(transform, data.shape)
    return np.ascontiguousarray(reoriented, dtype=np.float32), np.asarray(updated, dtype=np.float64)


def resample_isotropic(
    data: np.ndarray,
    affine: np.ndarray,
    *,
    target_spacing: float = TARGET_SPACING_MM,
) -> tuple[ResampledVolume | None, str | None]:
    """Resample onto a 1 mm LPS grid. Returns ``(volume, None)`` or ``(None, code)``."""
    current, current_affine = to_lps(np.asanyarray(data), np.asarray(affine, dtype=np.float64))
    orientation = tuple(str(code) for code in aff2axcodes(current_affine))
    if orientation != TARGET_ORIENTATION:
        return None, INVALID_ORIENTATION
    source_spacing = _column_lengths(current_affine)
    if source_spacing is None:
        return None, INVALID_FINAL_SPACING
    already = all(abs(value - target_spacing) <= SPACING_TOLERANCE_MM for value in source_spacing)
    if already:
        checksum = _checksum(current)
        return (
            ResampledVolume(
                data=current,
                affine=current_affine,
                spacing=source_spacing,
                orientation=TARGET_ORIENTATION,
                interpolation="not_applied_already_within_tolerance",
                source_spacing=source_spacing,
                checksum_sha256=checksum,
            ),
            None,
        )
    shape = np.asarray(current.shape, dtype=np.float64)
    extent = (shape - 1.0) * np.asarray(source_spacing)
    new_shape = np.maximum(1, np.round(extent / target_spacing).astype(int) + 1)
    new_affine = current_affine.copy()
    for axis, length in enumerate(source_spacing):
        new_affine[:3, axis] = current_affine[:3, axis] / length * target_spacing
    out_to_in = np.linalg.inv(current_affine) @ new_affine
    resampled = ndimage.affine_transform(
        current.astype(np.float32),
        out_to_in[:3, :3],
        offset=out_to_in[:3, 3],
        output_shape=tuple(int(value) for value in new_shape),
        order=1,
        cval=0.0,
    )
    resampled = np.ascontiguousarray(resampled, dtype=np.float32)
    output_spacing = _column_lengths(new_affine)
    output_orientation = tuple(str(code) for code in aff2axcodes(new_affine))
    if output_spacing is None or any(
        abs(value - target_spacing) > SPACING_TOLERANCE_MM for value in output_spacing
    ):
        return None, INVALID_FINAL_SPACING
    if output_orientation != TARGET_ORIENTATION:
        return None, INVALID_ORIENTATION
    if not np.isfinite(resampled).all():
        return None, INVALID_FINAL_SPACING
    return (
        ResampledVolume(
            data=resampled,
            affine=new_affine,
            spacing=output_spacing,
            orientation=TARGET_ORIENTATION,  # type: ignore[arg-type]
            interpolation="scipy.ndimage.affine_transform order=1 cval=0",
            source_spacing=source_spacing,
            checksum_sha256=_checksum(resampled),
        ),
        None,
    )


def grids_match(volumes: list[ResampledVolume]) -> bool:
    """True when every volume shares shape, spacing, and affine within 0.05 mm."""
    if not volumes:
        return False
    reference = volumes[0]
    for other in volumes[1:]:
        if other.data.shape != reference.data.shape:
            return False
        if not np.allclose(other.affine, reference.affine, rtol=0.0, atol=5e-2):
            return False
    return True


def _lps_to_ras(vector: np.ndarray) -> np.ndarray:
    return np.array([-vector[0], -vector[1], vector[2]], dtype=np.float64)


def _column_lengths(affine: np.ndarray) -> tuple[float, float, float] | None:
    lengths = tuple(float(np.linalg.norm(affine[:3, axis])) for axis in range(3))
    if any(length <= 0 or not np.isfinite(length) for length in lengths):
        return None
    return lengths  # type: ignore[return-type]


def _checksum(data: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(data, dtype=np.float32)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()
