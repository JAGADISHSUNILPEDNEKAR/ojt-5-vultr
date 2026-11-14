"""Assemble one MR series into a volume.

Slices are ordered by Image Position (Patient) projected onto the slice
normal. Instance Number is not an anatomical order. A gap, a duplicate
position, or a change of orientation refuses the series. Nothing is dropped
and then ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.dicom.contract import (
    DUPLICATE_INSTANCE,
    INCOMPLETE_SERIES,
    INCONSISTENT_SLICE_GEOMETRY,
    NON_FINITE_PIXELS,
)
from app.dicom.objects import Instance


@dataclass
class BuiltVolume:
    data: np.ndarray
    pixel_spacing: tuple[float, float]
    slice_spacing: float
    image_orientation: tuple[float, float, float, float, float, float]
    origin: tuple[float, float, float]
    sop_instance_uids: tuple[str, ...]
    positions_mm: tuple[float, ...]


@dataclass
class SeriesRefusal:
    code: str
    stage: str
    detail: str


def is_localizer(instance: Instance) -> bool:
    tokens = " ".join(instance.image_type).upper()
    text = " ".join(
        part
        for part in (
            instance.series_description or "",
            instance.protocol_name or "",
        )
    ).upper()
    if "LOCALIZER" in tokens or "SCOUT" in tokens:
        return True
    for word in ("LOCALIZER", "SCOUT", "SURVEY"):
        if f" {word} " in f" {text} ":
            return True
    return False


def assemble_series(instances: list[Instance]) -> BuiltVolume | SeriesRefusal:
    """Stack ``instances`` from a single series. The caller has grouped them."""
    if len(instances) < 2:
        return SeriesRefusal(
            INCOMPLETE_SERIES,
            "series_integrity",
            "A series needs at least two slices to form a volume.",
        )
    first = instances[0]
    orientation = first.image_orientation
    if orientation is None or first.pixel_spacing is None or first.image_position is None:
        return SeriesRefusal(
            INCONSISTENT_SLICE_GEOMETRY,
            "series_integrity",
            "A slice is missing pixel spacing, image position, or image orientation.",
        )
    if first.rows is None or first.columns is None:
        return SeriesRefusal(
            INCONSISTENT_SLICE_GEOMETRY,
            "series_integrity",
            "A slice is missing rows or columns.",
        )
    normal = _normal(orientation)
    if normal is None:
        return SeriesRefusal(
            INCONSISTENT_SLICE_GEOMETRY,
            "series_integrity",
            "Image orientation does not define a slice normal.",
        )

    decorated: list[tuple[float, Instance]] = []
    seen_uids: set[str] = set()
    for instance in instances:
        if instance.pixels is None:
            return SeriesRefusal(
                instance.parse_error or NON_FINITE_PIXELS,
                "series_integrity",
                "A slice has no decoded pixels.",
            )
        if not np.isfinite(instance.pixels).all():
            return SeriesRefusal(
                NON_FINITE_PIXELS,
                "series_integrity",
                "A slice contains non-finite pixel values.",
            )
        if instance.sop_instance_uid is None:
            return SeriesRefusal(
                INCONSISTENT_SLICE_GEOMETRY,
                "series_integrity",
                "A slice has no SOP Instance UID.",
            )
        if instance.sop_instance_uid in seen_uids:
            return SeriesRefusal(
                DUPLICATE_INSTANCE,
                "series_integrity",
                "The same SOP Instance UID was repeated in one series.",
            )
        seen_uids.add(instance.sop_instance_uid)
        if instance.image_orientation is None or not _close_orientation(
            orientation, instance.image_orientation
        ):
            return SeriesRefusal(
                INCONSISTENT_SLICE_GEOMETRY,
                "series_integrity",
                "Slices in one series do not share an image orientation.",
            )
        if instance.pixel_spacing is None or not _close_spacing(
            first.pixel_spacing, instance.pixel_spacing
        ):
            return SeriesRefusal(
                INCONSISTENT_SLICE_GEOMETRY,
                "series_integrity",
                "Slices in one series do not share pixel spacing.",
            )
        if instance.rows != first.rows or instance.columns != first.columns:
            return SeriesRefusal(
                INCONSISTENT_SLICE_GEOMETRY,
                "series_integrity",
                "Slices in one series do not share rows and columns.",
            )
        if instance.image_position is None:
            return SeriesRefusal(
                INCONSISTENT_SLICE_GEOMETRY,
                "series_integrity",
                "A slice has no image position.",
            )
        position = float(np.dot(np.array(instance.image_position), normal))
        decorated.append((position, instance))

    decorated.sort(key=lambda item: item[0])
    positions = [item[0] for item in decorated]
    for earlier, later in zip(positions, positions[1:]):
        if abs(later - earlier) <= 1e-3:
            return SeriesRefusal(
                DUPLICATE_INSTANCE,
                "series_integrity",
                "Two slices occupy the same position along the slice normal.",
            )
    deltas = [later - earlier for earlier, later in zip(positions, positions[1:])]
    median = float(np.median(np.array(deltas, dtype=np.float64)))
    if median <= 0:
        return SeriesRefusal(
            INCONSISTENT_SLICE_GEOMETRY,
            "series_integrity",
            "Slice spacing along the normal is not positive.",
        )
    if any(delta > median * 1.5 + 1e-3 for delta in deltas):
        return SeriesRefusal(
            INCOMPLETE_SERIES,
            "series_integrity",
            "The gap between slice positions is larger than the series spacing.",
        )
    if any(delta < median * 0.5 for delta in deltas):
        return SeriesRefusal(
            INCONSISTENT_SLICE_GEOMETRY,
            "series_integrity",
            "Slice spacing is not consistent through the series.",
        )
    thickness = first.slice_thickness
    if thickness is not None and abs(thickness - median) > max(0.5 * median, 0.5):
        return SeriesRefusal(
            INCONSISTENT_SLICE_GEOMETRY,
            "series_integrity",
            "Slice thickness does not agree with the distance between slice positions.",
        )

    # Axis 0 follows increasing column index, matching the DICOM row direction.
    planes = [np.ascontiguousarray(item[1].pixels.T, dtype=np.float32) for item in decorated]
    data = np.stack(planes, axis=2)
    origin = decorated[0][1].image_position
    assert origin is not None
    uids = tuple(item[1].sop_instance_uid or "" for item in decorated)
    return BuiltVolume(
        data=data,
        pixel_spacing=first.pixel_spacing,
        slice_spacing=median,
        image_orientation=orientation,
        origin=origin,
        sop_instance_uids=uids,
        positions_mm=tuple(positions),
    )


def _normal(orientation: tuple[float, ...]) -> np.ndarray | None:
    column_direction = np.array(orientation[0:3], dtype=np.float64)
    row_direction = np.array(orientation[3:6], dtype=np.float64)
    normal = np.cross(column_direction, row_direction)
    length = float(np.linalg.norm(normal))
    if length < 1e-6:
        return None
    return normal / length


def _close_orientation(
    left: tuple[float, ...], right: tuple[float, ...]
) -> bool:
    return bool(np.allclose(left, right, rtol=0.0, atol=1e-4))


def _close_spacing(
    left: tuple[float, float], right: tuple[float, float]
) -> bool:
    return bool(np.allclose(left, right, rtol=0.0, atol=1e-4))
