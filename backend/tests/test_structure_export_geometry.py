"""Item 21 geometry: contour tracing, atlas-to-native mapping, region nesting."""

from __future__ import annotations

import numpy as np
import pytest

from app.dicom.contours import contours_for_slice, trace_plane
from app.dicom.native_space import (
    NativeSpaceError,
    SeriesGrid,
    compose_atlas_to_native,
    is_rigid,
    resample_mask_to_series,
)
from app.services.structure_export import REGION_ORDER, _segments


def grid(shape=(8, 8, 4), spacing=(1.5, 1.5), slice_spacing=3.0) -> SeriesGrid:
    return SeriesGrid(
        shape=shape,
        image_orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin_lps=(-10.0, -20.0, 5.0),
        pixel_spacing=spacing,
        slice_spacing=slice_spacing,
        sop_instance_uids=tuple(f"1.{i}" for i in range(shape[2])),
        series_instance_uid="2.9",
        frame_of_reference_uid="3.7",
        sop_class_uid="1.2.840.10008.5.1.4.1.1.4",
    )


# -- the contour tracer ----------------------------------------------------------------

def test_a_solid_block_is_one_loop_of_four_corners():
    plane = np.zeros((7, 7), bool)
    plane[2:5, 2:5] = True
    loops = trace_plane(plane)
    assert len(loops) == 1
    # Collinear corners are dropped, so a rectangle is four points, not twelve.
    assert len(loops[0]) == 4


def test_a_ring_traces_its_hole_as_a_second_loop():
    plane = np.zeros((7, 7), bool)
    plane[1:6, 1:6] = True
    plane[3, 3] = False
    loops = trace_plane(plane)
    assert len(loops) == 2
    assert sorted(len(loop) for loop in loops) == [4, 4]


def test_two_separate_blobs_trace_separately():
    plane = np.zeros((9, 9), bool)
    plane[1:3, 1:3] = True
    plane[5:8, 5:8] = True
    assert len(trace_plane(plane)) == 2


def test_an_empty_plane_has_no_contour():
    assert trace_plane(np.zeros((5, 5), bool)) == []


def test_a_single_voxel_is_a_four_corner_square():
    plane = np.zeros((5, 5), bool)
    plane[2, 2] = True
    loops = trace_plane(plane)
    assert len(loops) == 1 and len(loops[0]) == 4


def test_contours_are_voxel_boundaries_not_centres():
    """A one-voxel mask must enclose the voxel, not collapse onto its centre."""
    plane = np.zeros((5, 5), bool)
    plane[2, 2] = True
    points = contours_for_slice(plane, np.eye(4), 0)[0]
    xs = sorted({round(p[0], 3) for p in points})
    ys = sorted({round(p[1], 3) for p in points})
    # Centre of voxel (2,2) is at 2.0; the boundary is 1.5 and 2.5. In LPS the
    # sign flips, so the pair is -2.5 and -1.5.
    assert xs == [-2.5, -1.5]
    assert ys == [-2.5, -1.5]


def test_contour_area_equals_the_painted_voxel_area():
    """The polygon is the mask, so the shoelace area is the voxel count times area."""
    plane = np.zeros((9, 9), bool)
    plane[2:6, 3:5] = True              # 4 x 2 voxels
    series = grid(shape=(9, 9, 1))
    points = contours_for_slice(plane, series.affine, 0)[0]
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    area = 0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))
    expected = 8 * series.pixel_spacing[0] * series.pixel_spacing[1]
    assert area == pytest.approx(expected)


def test_every_contour_point_sits_on_its_own_slice_plane():
    plane = np.zeros((6, 6), bool)
    plane[2:4, 2:4] = True
    series = grid()
    for index in range(series.shape[2]):
        expected = series.slice_origin_lps(index)[2]
        for polygon in contours_for_slice(plane, series.affine, index):
            assert {round(p[2], 4) for p in polygon} == {round(expected, 4)}


# -- the rigid transform ---------------------------------------------------------------

def test_is_rigid_accepts_a_rotation_and_rejects_a_scale():
    angle = np.deg2rad(30.0)
    rotation = np.eye(4)
    rotation[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    rotation[:3, 3] = [4.0, -2.0, 1.0]
    assert is_rigid(rotation)

    scaled = rotation.copy()
    scaled[:3, :3] *= 1.05
    assert not is_rigid(scaled)


def test_is_rigid_rejects_a_reflection():
    reflection = np.eye(4)
    reflection[0, 0] = -1.0
    assert not is_rigid(reflection)


def test_compose_chains_a_modality_through_t1ce():
    shift_t1ce = np.eye(4)
    shift_t1ce[:3, 3] = [1.0, 0.0, 0.0]
    shift_flair = np.eye(4)
    shift_flair[:3, 3] = [0.0, 2.0, 0.0]
    matrices = {
        "t1ce": {"matrix": shift_t1ce.tolist()},
        "flair": {"matrix": shift_flair.tolist()},
    }
    assert np.allclose(compose_atlas_to_native(matrices, "t1ce"), shift_t1ce)
    # atlas -> t1ce -> flair
    assert np.allclose(
        compose_atlas_to_native(matrices, "flair"), shift_flair @ shift_t1ce
    )


def test_compose_refuses_without_the_t1ce_transform():
    with pytest.raises(NativeSpaceError, match="t1ce"):
        compose_atlas_to_native({"flair": {"matrix": np.eye(4).tolist()}}, "flair")


def test_compose_refuses_a_non_rigid_matrix():
    bad = np.eye(4)
    bad[0, 0] = 2.0
    with pytest.raises(NativeSpaceError, match="rigid"):
        compose_atlas_to_native({"t1ce": {"matrix": bad.tolist()}}, "t1ce")


# -- resampling ------------------------------------------------------------------------

def test_identity_resampling_returns_the_same_voxels():
    series = grid(shape=(6, 6, 3), spacing=(1.0, 1.0), slice_spacing=1.0)
    mask = np.zeros(series.shape, dtype=np.int16)
    mask[2:4, 2:4, 1] = 1
    out = resample_mask_to_series(mask, series.affine, series, np.eye(4))
    assert out.shape == tuple(series.shape)
    assert int(out.sum()) == int(mask.sum())
    assert np.array_equal(out, mask)


def test_a_translation_moves_the_mask_by_whole_voxels():
    series = grid(shape=(8, 8, 3), spacing=(1.0, 1.0), slice_spacing=1.0)
    mask = np.zeros(series.shape, dtype=np.int16)
    mask[3, 3, 1] = 1
    # The matrix maps atlas points to native points; one voxel along +x in RAS.
    shift = np.eye(4)
    shift[0, 3] = 1.0
    out = resample_mask_to_series(mask, series.affine, series, shift)
    assert int(out.sum()) == 1
    moved = np.argwhere(out == 1)[0]
    assert tuple(moved) != (3, 3, 1)
    assert abs(int(moved[0]) - 3) == 1


def test_resampling_keeps_labels_discrete():
    series = grid(shape=(6, 6, 2), spacing=(1.0, 1.0), slice_spacing=1.0)
    mask = np.zeros(series.shape, dtype=np.int16)
    mask[1:5, 1:5, 0] = 2
    mask[2:4, 2:4, 0] = 3
    out = resample_mask_to_series(mask, series.affine, series, np.eye(4))
    # Nearest neighbour only: no interpolated label appears.
    assert set(np.unique(out)).issubset({0, 2, 3})


def test_resampling_refuses_a_non_rigid_transform():
    series = grid()
    mask = np.zeros(series.shape, dtype=np.int16)
    bad = np.eye(4)
    bad[1, 1] = 3.0
    with pytest.raises(NativeSpaceError, match="rigid"):
        resample_mask_to_series(mask, series.affine, series, bad)


def test_a_mask_entirely_outside_the_grid_comes_back_empty():
    series = grid(shape=(6, 6, 2), spacing=(1.0, 1.0), slice_spacing=1.0)
    mask = np.zeros(series.shape, dtype=np.int16)
    mask[1, 1, 0] = 1
    far = np.eye(4)
    far[:3, 3] = [500.0, 500.0, 500.0]
    out = resample_mask_to_series(mask, series.affine, series, far)
    assert int(out.sum()) == 0


# -- the grid contract -----------------------------------------------------------------

def test_the_grid_refuses_a_uid_count_that_does_not_match_its_slices():
    with pytest.raises(NativeSpaceError, match="SOP Instance UIDs"):
        SeriesGrid(
            shape=(4, 4, 3),
            image_orientation=(1, 0, 0, 0, 1, 0),
            origin_lps=(0, 0, 0),
            pixel_spacing=(1.0, 1.0),
            slice_spacing=1.0,
            sop_instance_uids=("a", "b"),
        )


def test_the_grid_refuses_a_blank_uid():
    with pytest.raises(NativeSpaceError, match="no SOP Instance UID"):
        SeriesGrid(
            shape=(4, 4, 2),
            image_orientation=(1, 0, 0, 0, 1, 0),
            origin_lps=(0, 0, 0),
            pixel_spacing=(1.0, 1.0),
            slice_spacing=1.0,
            sop_instance_uids=("a", ""),
        )


def test_slice_origins_advance_by_the_slice_spacing():
    series = grid(slice_spacing=3.0)
    first = series.slice_origin_lps(0)
    second = series.slice_origin_lps(1)
    assert second[2] - first[2] == pytest.approx(3.0)
    assert first == pytest.approx(series.origin_lps)


# -- region nesting --------------------------------------------------------------------

def test_regions_nest_so_whole_tumour_includes_its_own_core():
    labels = np.zeros((6, 6, 2), dtype=np.int16)
    labels[1:5, 1:5, 0] = 2        # oedema
    labels[2:4, 2:4, 0] = 1        # necrotic core
    labels[2, 2, 0] = 4            # enhancing
    region_map, segments, convention = _segments(labels)
    assert convention == "brats2021"
    by_label = {segment.label: segment for segment in segments}
    assert tuple(by_label) == REGION_ORDER
    assert int(by_label["WT"].select(region_map).sum()) == 16
    assert int(by_label["TC"].select(region_map).sum()) == 4
    assert int(by_label["ET"].select(region_map).sum()) == 1


def test_a_region_absent_from_the_mask_is_not_exported():
    labels = np.zeros((5, 5, 1), dtype=np.int16)
    labels[1:3, 1:3, 0] = 2        # oedema only: no core, no enhancement
    _, segments, _ = _segments(labels)
    assert [segment.label for segment in segments] == ["WT"]


def test_the_2023_convention_is_read_as_enhancing_tumour():
    labels = np.zeros((5, 5, 1), dtype=np.int16)
    labels[1:4, 1:4, 0] = 3        # BraTS 2023 ET
    region_map, segments, convention = _segments(labels)
    assert convention == "brats2023"
    by_label = {segment.label: segment for segment in segments}
    assert int(by_label["ET"].select(region_map).sum()) == 9
