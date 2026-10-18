"""Hand-computable checks for ml.eval.metrics (RRD EV-03 to EV-05)."""

import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from ml.eval import metrics as m

SHAPE = (24, 24, 24)


def box(lo, hi, shape=SHAPE):
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
    return mask


def brute_force_hd95(pred, ref, spacing):
    """Independent reference: explicit pairwise distances between surface voxels."""
    def surface(mask):
        from scipy import ndimage as ndi
        return mask & ~ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1), border_value=0)

    sp = np.asarray(spacing)
    a = np.argwhere(surface(pred)) * sp
    b = np.argwhere(surface(ref)) * sp
    d = cdist(a, b)
    return max(np.percentile(d.min(axis=1), 95), np.percentile(d.min(axis=0), 95))


# -- label mapping and regions ------------------------------------------------

def test_region_derivation_from_raw_labels():
    labels = np.zeros((4, 1, 1), dtype=np.uint8)
    labels[:, 0, 0] = [0, 1, 2, 4]
    assert m.region_mask(labels, "WT")[:, 0, 0].tolist() == [False, True, True, True]
    assert m.region_mask(labels, "TC")[:, 0, 0].tolist() == [False, True, False, True]
    assert m.region_mask(labels, "ET")[:, 0, 0].tolist() == [False, False, False, True]


def test_raw_scoring_rejects_label_3():
    labels = np.zeros((2, 2, 2), dtype=np.uint8)
    labels[0, 0, 0] = 3
    with pytest.raises(ValueError, match="Label 3"):
        m.region_mask(labels, "ET")


@pytest.mark.parametrize("convention", ["internal", "brats2023"])
def test_label_3_conventions_map_to_et(convention):
    labels = np.array([0, 1, 2, 3], dtype=np.uint8).reshape(4, 1, 1)
    raw = m.to_raw_brats(labels, convention)
    assert raw[:, 0, 0].tolist() == [0, 1, 2, 4]


def test_brats2021_convention_rejects_label_3_and_others_reject_4():
    with pytest.raises(ValueError, match="not defined"):
        m.to_raw_brats(np.full((1, 1, 1), 3), "brats2021")
    with pytest.raises(ValueError, match="not defined"):
        m.to_raw_brats(np.full((1, 1, 1), 4), "brats2023")
    with pytest.raises(ValueError, match="unknown label convention"):
        m.to_raw_brats(np.zeros((1, 1, 1)), "brats2020")


def test_brats_africa_mask_scores_like_its_brats2021_equivalent():
    ref_2021 = np.zeros(SHAPE, dtype=np.uint8)
    ref_2021[box((4, 4, 4), (12, 12, 12))] = 2
    ref_2021[box((6, 6, 6), (10, 10, 10))] = 4
    ref_2023 = np.where(ref_2021 == 4, 3, ref_2021)
    a = m.score_case(ref_2021, ref_2021, (1, 1, 1))
    b = m.score_case(ref_2021, ref_2023, (1, 1, 1), ref_convention="brats2023")
    assert [r["dice"] for r in a] == [r["dice"] for r in b] == [1.0, 1.0, 1.0]


# -- Dice --------------------------------------------------------------------

def test_dice_identical_and_partial_overlap():
    cube = box((5, 5, 5), (12, 12, 12))
    assert m.dice(cube, cube) == (1.0, m.TAG_OK)
    shifted = box((7, 5, 5), (14, 12, 12))
    expected = 2 * (5 * 7 * 7) / (343 + 343)
    value, tag = m.dice(cube, shifted)
    assert tag == m.TAG_OK and value == pytest.approx(expected, abs=1e-12)


def test_dice_disjoint_is_zero_with_ok_tag():
    assert m.dice(box((0, 0, 0), (3, 3, 3)), box((10, 10, 10), (13, 13, 13))) == (0.0, m.TAG_OK)


@pytest.mark.parametrize(
    "pred_empty, ref_empty, expected",
    [
        (True, True, (1.0, m.TAG_BOTH_EMPTY)),
        (False, True, (0.0, m.TAG_REF_EMPTY)),
        (True, False, (0.0, m.TAG_PRED_EMPTY)),
    ],
)
def test_dice_empty_mask_rules(pred_empty, ref_empty, expected):
    empty, cube = np.zeros(SHAPE, bool), box((5, 5, 5), (9, 9, 9))
    pred = empty if pred_empty else cube
    ref = empty if ref_empty else cube
    assert m.dice(pred, ref) == expected


def test_dice_requires_boolean_masks_of_equal_shape():
    with pytest.raises(TypeError):
        m.dice(np.zeros(SHAPE, np.uint8), np.zeros(SHAPE, bool))
    with pytest.raises(ValueError, match="shape"):
        m.dice(np.zeros(SHAPE, bool), np.zeros((2, 2, 2), bool))


# -- HD95 ----------------------------------------------------------------------

def test_hd95_identical_masks_is_zero():
    cube = box((5, 5, 5), (12, 12, 12))
    assert m.hd95(cube, cube, (1, 1, 1)) == (0.0, m.TAG_OK)


@pytest.mark.parametrize(
    "pred_empty, ref_empty, expected",
    [
        (True, True, (0.0, m.TAG_BOTH_EMPTY)),
        (False, True, (374.0, m.TAG_REF_EMPTY)),
        (True, False, (374.0, m.TAG_PRED_EMPTY)),
    ],
)
def test_hd95_empty_mask_rules(pred_empty, ref_empty, expected):
    empty, cube = np.zeros(SHAPE, bool), box((5, 5, 5), (9, 9, 9))
    pred = empty if pred_empty else cube
    ref = empty if ref_empty else cube
    assert m.hd95(pred, ref, (1.0, 1.0, 1.0)) == expected


def test_hd95_single_voxels_in_physical_units():
    a = box((2, 2, 2), (3, 3, 3))
    b = box((2, 2, 5), (3, 3, 6))  # 3 voxels apart along axis 2
    assert m.hd95(a, b, (1, 1, 1))[0] == pytest.approx(3.0)
    assert m.hd95(a, b, (1, 1, 2.5))[0] == pytest.approx(7.5)
    # Spacing on the other axes must not matter for an axis-2 offset.
    assert m.hd95(a, b, (4, 4, 1))[0] == pytest.approx(3.0)


def test_hd95_parallel_slabs_with_anisotropic_spacing():
    a = np.zeros((12, 6, 6), bool)
    b = np.zeros((12, 6, 6), bool)
    a[2], b[5] = True, True  # one-voxel slabs, 3 voxels apart along axis 0
    assert m.hd95(a, b, (2.0, 1.0, 1.0))[0] == pytest.approx(6.0)
    assert m.hd95(a, b, (0.5, 3.0, 3.0))[0] == pytest.approx(1.5)


def test_hd95_disjoint_nonempty_masks_use_real_distance_not_374():
    a = box((1, 1, 1), (4, 4, 4))
    b = box((15, 1, 1), (18, 4, 4))
    value, tag = m.hd95(a, b, (1, 1, 1))
    assert tag == m.TAG_OK
    assert value == pytest.approx(brute_force_hd95(a, b, (1, 1, 1)))
    assert value < 374.0


def sphere(center, radius, shape=(40, 40, 40)):
    grid = np.indices(shape)
    return sum((g - c) ** 2 for g, c in zip(grid, center)) <= radius**2


@pytest.mark.parametrize("spacing", [(1, 1, 1), (1.0, 1.0, 2.0)])
def test_regression_separated_spheres_score_their_distance_not_374(spacing):
    """implementation.md (Week 1, Day 2) once expected 374 here. The convention
    applies only when a mask is *empty*; separated non-empty masks are scored by
    their real surface distance (prereg_v1.md, decision A)."""
    a = sphere((10, 20, 12), 4)
    b = sphere((30, 20, 12), 4)  # 20 voxels apart along axis 0 -> surfaces about 12 mm apart
    value, tag = m.hd95(a, b, spacing)
    assert tag == m.TAG_OK
    assert value == pytest.approx(brute_force_hd95(a, b, spacing), abs=1e-9)
    assert 11.0 <= value <= 21.0
    assert value != m.HD95_EMPTY_PENALTY_MM
    assert m.dice(a, b) == (0.0, m.TAG_OK)


@pytest.mark.parametrize("spacing", [(1, 1, 1), (1.0, 1.0, 2.5), (0.7, 1.3, 3.0)])
def test_hd95_matches_brute_force_on_shifted_cubes(spacing):
    a = box((5, 5, 5), (13, 13, 11))
    b = box((7, 4, 6), (15, 12, 14))
    assert m.hd95(a, b, spacing)[0] == pytest.approx(brute_force_hd95(a, b, spacing), abs=1e-9)


def test_hd95_crop_is_exact_when_masks_touch_the_volume_border():
    a = box((0, 0, 0), (6, 6, 6))
    b = box((2, 0, 0), (9, 8, 6))
    assert m.hd95(a, b, (1, 1, 2))[0] == pytest.approx(brute_force_hd95(a, b, (1, 1, 2)), abs=1e-9)


def test_hd95_doubles_when_spacing_doubles():
    a = box((5, 5, 5), (12, 12, 12))
    b = box((7, 6, 5), (14, 13, 12))
    h1 = m.hd95(a, b, (1, 1, 1))[0]
    assert m.hd95(a, b, (2, 2, 2))[0] == pytest.approx(2 * h1)


@pytest.mark.parametrize("spacing", [(1, 1), (1, 0, 1), (1, -1, 1), (1, math.nan, 1)])
def test_invalid_spacing_rejected(spacing):
    cube = box((5, 5, 5), (8, 8, 8))
    with pytest.raises(ValueError, match="spacing"):
        m.hd95(cube, cube, spacing)


# -- volume, sensitivity, precision ------------------------------------------------

def test_volume_ml_uses_voxel_spacing():
    mask = box((0, 0, 0), (10, 10, 10))  # 1000 voxels
    assert m.volume_ml(mask, (1, 1, 1)) == pytest.approx(1.0)
    assert m.volume_ml(mask, (2, 1, 1)) == pytest.approx(2.0)
    assert m.volume_ml(mask, (0.5, 0.5, 2.0)) == pytest.approx(0.5)


def test_sensitivity_precision_and_undefined_cases():
    ref = box((0, 0, 0), (4, 1, 1))   # 4 voxels
    pred = box((2, 0, 0), (8, 1, 1))  # 6 voxels, 2 overlap
    out = m.sensitivity_precision(pred, ref)
    assert out["sensitivity"] == pytest.approx(0.5) and out["precision"] == pytest.approx(2 / 6)
    empty = np.zeros(SHAPE, bool)
    out = m.sensitivity_precision(empty, empty)
    assert math.isnan(out["sensitivity"]) and out["sensitivity_tag"] == m.TAG_UNDEFINED_REF_EMPTY
    assert math.isnan(out["precision"]) and out["precision_tag"] == m.TAG_UNDEFINED_PRED_EMPTY


# -- ET edge cases through score_case -----------------------------------------------

def _tumour(et: bool) -> np.ndarray:
    labels = np.zeros(SHAPE, dtype=np.uint8)
    labels[box((4, 4, 4), (14, 14, 14))] = 2
    labels[box((6, 6, 6), (11, 11, 11))] = 1
    if et:
        labels[box((8, 8, 8), (10, 10, 10))] = 4
    return labels


def _by_region(rows):
    return {r["region"]: r for r in rows}


def test_et_absent_in_reference_and_predicted_scores_as_failure_case():
    rows = _by_region(m.score_case(_tumour(et=True), _tumour(et=False), (1, 1, 1)))
    et = rows["ET"]
    assert (et["dice"], et["dice_tag"]) == (0.0, m.TAG_REF_EMPTY)
    assert (et["hd95_mm"], et["hd95_tag"]) == (374.0, m.TAG_REF_EMPTY)
    assert et["vol_ref_ml"] == 0.0 and et["vol_err_ml"] == pytest.approx(8 / 1000)
    assert math.isnan(et["sensitivity"])
    # TC still scores normally: the predicted ET voxels sit inside reference NCR.
    assert rows["TC"]["dice_tag"] == m.TAG_OK and rows["TC"]["dice"] == pytest.approx(1.0)


def test_et_absent_in_both_is_both_empty():
    rows = _by_region(m.score_case(_tumour(et=False), _tumour(et=False), (1, 1, 1)))
    assert (rows["ET"]["dice"], rows["ET"]["dice_tag"]) == (1.0, m.TAG_BOTH_EMPTY)
    assert (rows["ET"]["hd95_mm"], rows["ET"]["hd95_tag"]) == (0.0, m.TAG_BOTH_EMPTY)


def test_et_missed_by_prediction():
    rows = _by_region(m.score_case(_tumour(et=False), _tumour(et=True), (1, 1, 1)))
    assert (rows["ET"]["dice"], rows["ET"]["dice_tag"], rows["ET"]["hd95_mm"]) == (0.0, m.TAG_PRED_EMPTY, 374.0)


def test_score_case_maps_internal_predictions_and_records_version():
    ref = _tumour(et=True)
    internal = np.where(ref == 4, 3, ref)
    rows = m.score_case(internal, ref, (1, 1, 1), pred_convention="internal")
    assert [r["dice"] for r in rows] == [1.0, 1.0, 1.0]
    assert {r["metric_impl"] for r in rows} == {m.METRIC_IMPL_VERSION}
    with pytest.raises(ValueError):
        m.score_case(internal, ref, (1, 1, 1))  # label 3 under the default brats2021 convention
