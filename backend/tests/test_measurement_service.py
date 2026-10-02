import math

import numpy as np
import pytest

from app.schemas.results import MeasurementsInfo
from app.services.measurement_service import MeasurementService


def test_measurement_service_empty():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_measurements(seg, spacing, is_synthetic=True)
    
    assert res.foreground_voxels == 0
    assert res.foreground_volume_mm3 == 0.0
    assert res.foreground_volume_cm3 == 0.0
    
    for region in res.regions:
        assert region.voxel_count == 0
        assert region.present is False
        assert region.bounding_box is None
        assert region.centroid_voxel_mm_offset is None
        assert region.centroid_scanner_mm is None
        assert region.extent is None


def test_measurement_service_single_region():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[4:6, 4:6, 4:6] = 1  # 2x2x2 = 8 voxels of NCR
    spacing = (2.0, 2.0, 2.0)  # Voxel volume = 8.0 mm3

    res = svc.compute_measurements(seg, spacing, is_synthetic=True)
    
    assert res.voxel_volume_mm3 == 8.0
    assert res.foreground_voxels == 8
    assert res.foreground_volume_mm3 == 64.0
    assert res.foreground_volume_cm3 == 0.064
    
    ncr_region = next(r for r in res.regions if r.label == 1)
    assert ncr_region.voxel_count == 8
    assert ncr_region.present is True
    assert ncr_region.volume_mm3 == 64.0
    
    assert ncr_region.bounding_box is not None
    assert ncr_region.bounding_box["min"] == [4, 4, 4]
    assert ncr_region.bounding_box["max"] == [5, 5, 5]
    
    # centroid vox is 4.5, 4.5, 4.5
    # spacing is 2.0, so the voxel offset is 9.0, 9.0, 9.0
    assert ncr_region.centroid_voxel_mm_offset == [9.0, 9.0, 9.0]
    # No affine was passed, so no scanner coordinate is claimed.
    assert ncr_region.centroid_scanner_mm is None


def test_measurement_service_multiple_regions():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[0, 0, 0] = 1 # 1 NCR
    seg[1, 1, 1] = 2 # 1 ED
    seg[2, 2, 2] = 4 # 1 ET
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_measurements(seg, spacing)
    
    assert res.foreground_voxels == 3
    assert res.foreground_volume_mm3 == 3.0
    
    for r in res.regions:
        assert r.present is True
        assert r.voxel_count == 1
        assert r.volume_mm3 == 1.0


def test_composite_regions_are_unions_of_their_labels():
    svc = MeasurementService()
    seg = np.zeros((12, 12, 12), dtype=np.int16)
    seg[2:4, 2:4, 2:4] = 1  # 8 NCR
    seg[6:8, 6:8, 6:8] = 2  # 8 ED
    seg[2:3, 2:3, 2:3] = 4  # 1 voxel of the NCR block reassigned to ET
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_measurements(seg, spacing)
    by_key = {c.key: c for c in res.composites}

    ncr = sum(r.voxel_count for r in res.regions if r.label == 1)
    ed = sum(r.voxel_count for r in res.regions if r.label == 2)
    et = sum(r.voxel_count for r in res.regions if r.label == 4)

    assert (ncr, ed, et) == (7, 8, 1)
    assert by_key["WT"].voxel_count == ncr + ed + et
    assert by_key["TC"].voxel_count == ncr + et
    assert by_key["ET"].voxel_count == et
    # A composite carries its member labels, never a single label value.
    assert by_key["TC"].labels == [1, 4]


def test_composite_volumes_sum_to_the_foreground():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[1:4, 1:4, 1:4] = 1
    seg[5:8, 5:8, 5:8] = 2
    seg[1:2, 5:8, 1:4] = 4

    res = svc.compute_measurements(seg, (1.5, 1.5, 2.0))
    whole = next(c for c in res.composites if c.key == "WT")

    assert whole.voxel_count == res.foreground_voxels
    assert whole.volume_mm3 == pytest.approx(res.foreground_volume_mm3)


def test_extent_of_a_flat_slab_matches_hand_computation():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    # i spans 2..7 (5 mm centre to centre), j spans 3..5 (2 mm), single k.
    seg[2:8, 3:6, 4:5] = 4
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_measurements(seg, spacing)
    extent = next(c for c in res.composites if c.key == "ET").extent

    assert extent is not None
    assert extent.max_3d_mm == pytest.approx(math.sqrt(5**2 + 2**2))
    # Largest cross-section is the only populated axial slice.
    assert extent.reference_slice_index == 4
    assert extent.reference_slice_axis == 2
    assert extent.major_axis_mm == pytest.approx(math.sqrt(29))
    assert extent.bidimensional_product_mm2 == pytest.approx(
        extent.major_axis_mm * extent.minor_axis_mm
    )


def test_extent_scales_with_voxel_spacing():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[2:8, 4:5, 4:5] = 4

    at_1mm = svc.compute_measurements(seg, (1.0, 1.0, 1.0))
    at_2mm = svc.compute_measurements(seg, (2.0, 2.0, 2.0))

    one = next(c for c in at_1mm.composites if c.key == "ET").extent
    two = next(c for c in at_2mm.composites if c.key == "ET").extent
    assert one is not None and two is not None
    assert one.max_3d_mm == pytest.approx(5.0)
    assert two.max_3d_mm == pytest.approx(10.0)


def test_single_voxel_region_has_zero_extent_not_an_error():
    svc = MeasurementService()
    seg = np.zeros((6, 6, 6), dtype=np.int16)
    seg[3, 3, 3] = 4

    res = svc.compute_measurements(seg, (1.0, 1.0, 1.0))
    extent = next(c for c in res.composites if c.key == "ET").extent

    assert extent is not None
    # Centre-to-centre distance across one voxel is zero by definition.
    assert extent.max_3d_mm == 0.0
    assert extent.bidimensional_product_mm2 == 0.0


def test_scanner_centroid_applies_the_affine_and_offset():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[4:6, 4:6, 4:6] = 1
    # Radiological LPS-style affine with a non-zero origin.
    affine = np.array(
        [
            [-1.0, 0.0, 0.0, 120.0],
            [0.0, -1.0, 0.0, 80.0],
            [0.0, 0.0, 1.0, -60.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    res = svc.compute_measurements(seg, (1.0, 1.0, 1.0), affine=affine)
    ncr = next(r for r in res.regions if r.label == 1)

    # Centroid voxel index is 4.5 in every axis.
    assert ncr.centroid_voxel_mm_offset == pytest.approx([4.5, 4.5, 4.5])
    assert ncr.centroid_scanner_mm == pytest.approx([115.5, 75.5, -55.5])


def test_unusable_affine_yields_no_scanner_centroid():
    svc = MeasurementService()
    seg = np.zeros((8, 8, 8), dtype=np.int16)
    seg[2:4, 2:4, 2:4] = 1
    affine = np.full((4, 4), np.nan)

    res = svc.compute_measurements(seg, (1.0, 1.0, 1.0), affine=affine)
    ncr = next(r for r in res.regions if r.label == 1)

    assert ncr.centroid_voxel_mm_offset is not None
    assert ncr.centroid_scanner_mm is None


def test_derived_ratios_are_none_when_the_core_is_empty():
    svc = MeasurementService()
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[2:5, 2:5, 2:5] = 2  # edema only: no NCR, no ET, so no tumour core

    res = svc.compute_measurements(seg, (1.0, 1.0, 1.0))

    assert res.derived is not None
    assert res.derived.enhancing_tumor_present is False
    # An empty denominator is not a zero ratio.
    assert res.derived.necrotic_fraction_of_core is None
    assert res.derived.edema_to_core_ratio is None


def test_derived_ratios_against_known_volumes():
    svc = MeasurementService()
    seg = np.zeros((12, 12, 12), dtype=np.int16)
    seg[0:3, 0:3, 0:3] = 1  # 27 NCR
    seg[4:5, 0:3, 0:3] = 4  # 9 ET  -> core = 36
    seg[6:9, 0:6, 0:1] = 2  # 18 ED

    res = svc.compute_measurements(seg, (1.0, 1.0, 1.0))

    assert res.derived is not None
    assert res.derived.enhancing_tumor_present is True
    assert res.derived.necrotic_fraction_of_core == pytest.approx(27 / 36)
    assert res.derived.edema_to_core_ratio == pytest.approx(18 / 36)
