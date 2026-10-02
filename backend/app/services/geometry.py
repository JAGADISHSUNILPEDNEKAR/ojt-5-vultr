"""Mask geometry: extents, diameters and scanner-space coordinates.

Everything here is computed from voxel centres scaled by the NIfTI header
spacing. A distance between two voxel centres is therefore up to one voxel
width shorter than the edge-to-edge distance a reader measures with an
on-screen caliper; that is stated wherever these numbers surface, and no
value here is presented as a radiologist's measurement.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import ConvexHull, QhullError

# All-pairs is O(n²); above this many candidate points, fall back to a
# chunked scan rather than allocating an n×n matrix.
_PAIRWISE_CHUNK = 2048


def surface_points_mm(mask: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Physical coordinates of the mask's border voxel centres.

    The maximum distance across a solid is always attained on its surface, so
    restricting to the border is exact and much cheaper than using every
    interior voxel.
    """
    eroded = binary_erosion(mask)
    border = np.logical_and(mask, np.logical_not(eroded))
    coords = np.argwhere(border)
    if coords.size == 0:
        # A mask thin enough to be fully eroded away has no interior; every
        # voxel is its own surface.
        coords = np.argwhere(mask)
    return coords * np.asarray(spacing, dtype=np.float64)


def _hull_vertices(points: np.ndarray) -> np.ndarray:
    """Reduce a point cloud to its convex-hull vertices.

    The farthest pair in a cloud is always a pair of hull vertices. Degenerate
    clouds (collinear, coplanar, or too few points) have no hull in the
    requested dimension; those are returned unreduced, which stays correct and
    is cheap because such a cloud is small by construction.
    """
    if len(points) <= 4:
        return points
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        try:
            return points[ConvexHull(points, qhull_options="QJ").vertices]
        except QhullError:
            return points


def _max_pairwise_distance(points: np.ndarray) -> float:
    """Largest Euclidean distance between any two of these points."""
    if len(points) < 2:
        return 0.0
    if len(points) <= _PAIRWISE_CHUNK:
        diff = points[:, None, :] - points[None, :, :]
        return float(np.sqrt((diff * diff).sum(axis=-1)).max())
    best = 0.0
    for start in range(0, len(points), _PAIRWISE_CHUNK):
        block = points[start : start + _PAIRWISE_CHUNK]
        diff = block[:, None, :] - points[None, :, :]
        best = max(best, float(np.sqrt((diff * diff).sum(axis=-1)).max()))
    return best


def max_extent_mm(mask: np.ndarray, spacing: tuple[float, float, float]) -> float:
    """Longest straight-line distance between two voxel centres in the mask."""
    points = surface_points_mm(mask, spacing)
    if len(points) < 2:
        return 0.0
    return _max_pairwise_distance(_hull_vertices(points))


def axial_axis(affine: np.ndarray | None) -> int:
    """Which array axis the axial plane slices along.

    Derived from the affine as the axis most aligned with the
    superior-inferior direction. Without an affine this falls back to axis 2,
    the BraTS/RAS+ convention the rest of the application assumes.
    """
    if affine is None:
        return 2
    direction = np.asarray(affine, dtype=np.float64)[:3, :3]
    if not np.all(np.isfinite(direction)):
        return 2
    return int(np.argmax(np.abs(direction[2, :])))


def in_plane_extent(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    slice_axis: int,
) -> tuple[float, float, int]:
    """Major and minor in-plane diameters, and the slice they were taken on.

    The slice is the one holding the most voxels of this mask — the largest
    cross-section. On it, the major diameter is the longest distance between
    two voxel centres. The minor is the widest *crossing* of the mask
    perpendicular to that direction: the points are rotated into the major
    axis frame and the perpendicular extent is taken within one-voxel-wide
    bands along it, then maximised over bands.

    Measuring within a band rather than over the whole cross-section matters.
    The total perpendicular width of a 5 × 9 mm rectangle measured across its
    own diagonal is 8.7 mm — wider than the rectangle's short side, because it
    spans two corners that no single line through the shape touches. The
    banded measurement returns 5.7 mm, a width that exists inside the mask.

    A band can still bridge a hole, so an annular cross-section reports its
    outer width. That is a property of the definition, not a defect, and the
    number is labelled an automated extent wherever it surfaces.

    This is still an automated extent and not a RANO measurement: RANO
    requires a reader-chosen slice and reader-drawn perpendiculars.

    Returns ``(major_mm, minor_mm, slice_index)``.
    """
    per_slice = mask.sum(axis=tuple(a for a in range(3) if a != slice_axis))
    slice_index = int(np.argmax(per_slice))
    if per_slice[slice_index] == 0:
        return 0.0, 0.0, slice_index

    plane_axes = [a for a in range(3) if a != slice_axis]
    plane_spacing = np.array([spacing[a] for a in plane_axes], dtype=np.float64)
    coords = np.argwhere(np.take(mask, slice_index, axis=slice_axis))
    points = coords * plane_spacing

    if len(points) < 2:
        return 0.0, 0.0, slice_index

    vertices = _hull_vertices(points)
    diff = vertices[:, None, :] - vertices[None, :, :]
    distances = np.sqrt((diff * diff).sum(axis=-1))
    i, j = np.unravel_index(int(np.argmax(distances)), distances.shape)
    major = float(distances[i, j])
    if major == 0.0:
        return 0.0, 0.0, slice_index

    axis_direction = (vertices[j] - vertices[i]) / major
    perpendicular = np.array([-axis_direction[1], axis_direction[0]])

    along = points @ axis_direction
    across = points @ perpendicular

    # One band per voxel step along the major axis, so a band is as thin as
    # the data allows and its perpendicular extent is a crossing of the mask.
    band_width = float(min(plane_spacing))
    if not band_width > 0.0:
        band_width = 1.0
    bands = np.floor((along - along.min()) / band_width).astype(np.int64)

    highest = np.full(int(bands.max()) + 1, -np.inf)
    lowest = np.full(int(bands.max()) + 1, np.inf)
    np.maximum.at(highest, bands, across)
    np.minimum.at(lowest, bands, across)

    widths = highest - lowest
    populated = np.isfinite(widths)
    minor = float(widths[populated].max()) if populated.any() else 0.0
    return major, minor, slice_index


def centroid_voxel(mask: np.ndarray) -> np.ndarray:
    """Centre of mass of the mask, in fractional voxel indices."""
    return np.argwhere(mask).mean(axis=0)


def to_scanner_mm(voxel_index: np.ndarray, affine: np.ndarray | None) -> list[float] | None:
    """Map a voxel index to scanner space through the affine.

    Returns ``None`` when no usable affine was recorded, rather than a number
    that silently means something else.
    """
    if affine is None:
        return None
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return None
    homogeneous = np.append(np.asarray(voxel_index, dtype=np.float64), 1.0)
    return (matrix @ homogeneous)[:3].tolist()
