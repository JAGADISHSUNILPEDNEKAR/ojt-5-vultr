"""Geometry: DICOM LPS, nibabel RAS, and 1 mm linear resampling."""

from __future__ import annotations

import numpy as np

from app.dicom.geometry import dicom_affine, resample_isotropic, to_lps
from app.dicom.objects import parse_dicom
from app.dicom.series import assemble_series
from tests.dicom_factory import encode_slice, series_bytes
from pydicom.uid import generate_uid


def test_axial_stack_is_lps_and_instance_number_is_not_the_order() -> None:
    study = generate_uid()
    series = generate_uid()
    frame = generate_uid()
    blobs = []
    for index, value in enumerate((7, 8, 9)):
        plane = np.full((4, 4), value, dtype=np.uint16)
        blobs.append(
            encode_slice(
                pixels=plane,
                study_uid=study,
                series_uid=series,
                frame_uid=frame,
                z_mm=float(index * 2),
                instance_number=3 - index,
                spacing_mm=2.0,
                thickness_mm=2.0,
            )
        )
    instances = [parse_dicom(blob) for blob in blobs]
    built = assemble_series(instances)
    assert not hasattr(built, "code")
    assert built.data.shape == (4, 4, 3)
    assert float(built.data[0, 0, 0]) == 7.0
    assert float(built.data[0, 0, 2]) == 9.0
    affine = dicom_affine(
        built.image_orientation,
        built.origin,
        built.pixel_spacing,
        built.slice_spacing,
    )
    oriented, oriented_affine = to_lps(built.data, affine)
    from nibabel.orientations import aff2axcodes

    assert tuple(aff2axcodes(oriented_affine)) == ("L", "P", "S")
    world = affine @ np.array([1.0, 0.0, 0.0, 1.0])
    back = np.linalg.inv(oriented_affine) @ world
    point = tuple(int(round(value)) for value in back[:3])
    assert oriented[point] == built.data[1, 0, 0]


def test_linear_resample_to_one_millimetre() -> None:
    data = np.zeros((2, 2, 2), dtype=np.float32)
    data[:, :, 1] = 100.0
    affine = dicom_affine((1, 0, 0, 0, 1, 0), (0, 0, 0), (2.0, 2.0), 2.0)
    resampled, code = resample_isotropic(data, affine)
    assert code is None and resampled is not None
    assert resampled.orientation == ("L", "P", "S")
    assert all(abs(value - 1.0) < 1e-6 for value in resampled.spacing)
    midpoint = float(resampled.data[0, 0, resampled.data.shape[2] // 2])
    assert 20.0 < midpoint < 80.0


def test_right_left_orientation_is_actually_reoriented() -> None:
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    # Row direction toward the patient's right: DICOM -X.
    affine = dicom_affine((-1, 0, 0, 0, -1, 0), (0, 0, 0), (1.0, 1.0), 1.0)
    from nibabel.orientations import aff2axcodes

    assert aff2axcodes(affine)[0] == "R"
    oriented, oriented_affine = to_lps(data, affine)
    assert tuple(aff2axcodes(oriented_affine)) == ("L", "P", "S")
    world = affine @ np.array([0.0, 0.0, 0.0, 1.0])
    back = np.linalg.inv(oriented_affine) @ world
    assert oriented[tuple(int(round(v)) for v in back[:3])] == data[0, 0, 0]


def test_missing_slice_is_refused() -> None:
    study = generate_uid()
    blobs = series_bytes(
        study_uid=study,
        frame_uid=generate_uid(),
        description="AX T1",
        echo_time=10,
        repetition_time=500,
        positions=[0.0, 2.0, 10.0],
        spacing_mm=2.0,
        thickness_mm=2.0,
    )
    built = assemble_series([parse_dicom(blob) for blob in blobs])
    assert getattr(built, "code", None) == "incomplete_series"
