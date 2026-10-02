import math

import numpy as np
import pytest

from app.services import geometry


def test_axial_axis_follows_the_affine_not_the_array_order():
    ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    assert geometry.axial_axis(ras) == 2

    # A volume stored with the superior-inferior direction on axis 0.
    permuted = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert geometry.axial_axis(permuted) == 0


def test_axial_axis_falls_back_to_the_ras_convention():
    assert geometry.axial_axis(None) == 2
    assert geometry.axial_axis(np.full((4, 4), np.nan)) == 2


def test_max_extent_of_a_collinear_mask_is_exact():
    # A degenerate cloud: a convex hull does not exist in three dimensions,
    # so the fallback path has to produce the right answer anyway.
    mask = np.zeros((20, 6, 6), dtype=bool)
    mask[2:15, 3, 3] = True

    assert geometry.max_extent_mm(mask, (1.0, 1.0, 1.0)) == pytest.approx(12.0)


def test_max_extent_of_a_coplanar_mask_is_exact():
    mask = np.zeros((12, 12, 12), dtype=bool)
    mask[2:6, 3:10, 5] = True  # 3 mm × 6 mm rectangle in one plane

    expected = math.sqrt(3**2 + 6**2)
    assert geometry.max_extent_mm(mask, (1.0, 1.0, 1.0)) == pytest.approx(expected)


def test_max_extent_matches_brute_force_on_a_solid_sphere():
    size = 24
    grid = np.indices((size, size, size)) - (size - 1) / 2.0
    mask = (grid**2).sum(axis=0) <= 9.0**2
    spacing = (1.0, 1.5, 2.0)

    points = np.argwhere(mask) * np.asarray(spacing)
    diff = points[:, None, :] - points[None, :, :]
    brute_force = float(np.sqrt((diff * diff).sum(axis=-1)).max())

    assert geometry.max_extent_mm(mask, spacing) == pytest.approx(brute_force)


def test_in_plane_extent_picks_the_largest_cross_section():
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[2:4, 2:4, 1] = True  # small cross-section
    mask[1:9, 1:9, 7] = True  # largest cross-section

    major, minor, index = geometry.in_plane_extent(mask, (1.0, 1.0, 1.0), slice_axis=2)

    assert index == 7
    assert major == pytest.approx(math.sqrt(7**2 + 7**2))
    assert minor > 0.0


def test_in_plane_extent_of_an_empty_mask_is_zero():
    mask = np.zeros((8, 8, 8), dtype=bool)

    major, minor, _ = geometry.in_plane_extent(mask, (1.0, 1.0, 1.0), slice_axis=2)

    assert (major, minor) == (0.0, 0.0)


def test_in_plane_minor_axis_is_a_crossing_not_a_total_width():
    # A 5 mm × 9 mm rectangle. Its major axis is the diagonal. The *total*
    # perpendicular width across that diagonal is 2ab/d = 8.74 mm, which is
    # wider than the short side and touches no single line through the shape.
    # The widest actual crossing perpendicular to the diagonal is a·d/b.
    mask = np.zeros((14, 14, 3), dtype=bool)
    mask[2:8, 2:12, 1] = True

    major, minor, _ = geometry.in_plane_extent(mask, (1.0, 1.0, 1.0), slice_axis=2)

    diagonal = math.sqrt(5**2 + 9**2)
    assert major == pytest.approx(diagonal)
    assert minor == pytest.approx(5 * diagonal / 9, rel=0.05)
    assert minor < 2 * 5 * 9 / diagonal
    # A crossing can never exceed the longest diameter.
    assert minor <= major


def test_to_scanner_mm_rejects_a_malformed_affine():
    assert geometry.to_scanner_mm(np.array([1.0, 2.0, 3.0]), None) is None
    assert geometry.to_scanner_mm(np.array([1.0, 2.0, 3.0]), np.eye(3)) is None
    assert geometry.to_scanner_mm(np.array([1.0, 2.0, 3.0]), np.full((4, 4), np.inf)) is None


def test_surface_points_survive_a_fully_erodable_mask():
    # A one-voxel-thick sheet erodes to nothing; its own voxels are its surface.
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[2:6, 2:6, 4] = True

    points = geometry.surface_points_mm(mask, (1.0, 1.0, 1.0))

    assert len(points) == 16
