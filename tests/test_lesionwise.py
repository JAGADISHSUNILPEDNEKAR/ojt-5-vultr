"""Checks for ml.eval.lesionwise (official BraTS 2023 rules, S8; area-weighted HD95, S8a).

Hand-computed cases, pinned outputs of the official code on deterministic
synthetic cases (GOLDEN_OFFICIAL), and the vendored surface-distance source.
The full independent comparison with the official code runs separately, in
its own environment: tests/official/check_lesionwise_brats2023.py.
"""

import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from ml.eval import lesionwise as lw
from ml.eval import metrics as m
from ml.eval import protocol

SHAPE = (32, 32, 32)
ONE = (1.0, 1.0, 1.0)
VENDOR = Path(lw.__file__).parent / "_vendor" / "deepmind_surface_distance"


def box(lo, hi, shape=SHAPE):
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
    return mask


A = box((4, 4, 4), (8, 8, 8))  # 64 voxels, x = 4..7; its 3-step dilation reaches x = 10


def score(pred, ref, spacing=ONE):
    return lw.lesion_wise(pred, ref, spacing)


# -- matching and scoring rules (hand-computed) ----------------------------------

def test_perfect_single_lesion():
    s = score(A, A)
    assert (s["lesion_dice"], s["lesion_hd95_mm"], s["lesion_tag"]) == (1.0, 0.0, lw.TAG_OK)
    assert (s["lesion_n_ref"], s["lesion_n_detected"], s["lesion_n_missed"], s["lesion_n_fp"]) == (1, 1, 0, 0)


def test_fragments_of_one_lesion_pool_instead_of_counting_as_false_positives():
    ref = box((4, 4, 4), (14, 10, 10))  # 360 voxels
    pred = ref & ~box((7, 0, 0), (8, 32, 32)) & ~box((10, 0, 0), (11, 32, 32))  # 3 fragments, 288 voxels
    s = score(pred, ref)
    assert s["lesion_n_fp"] == 0 and s["lesion_n_detected"] == 1
    assert s["lesion_dice"] == pytest.approx(2 * 288 / (288 + 360))


def test_one_blob_covering_two_lesions_matches_both():
    ref = A | box((20, 4, 4), (24, 8, 8))
    pred = box((4, 4, 4), (24, 8, 8))  # 320 voxels
    s = score(pred, ref)
    assert (s["lesion_n_ref"], s["lesion_n_detected"], s["lesion_n_fp"]) == (2, 2, 0)
    assert s["lesion_dice"] == pytest.approx(2 * 64 / (320 + 64))


def test_reference_components_within_the_dilation_are_one_lesion():
    grouped = score(A, A | box((10, 4, 4), (14, 8, 8)))  # 2-voxel gap
    assert grouped["lesion_n_ref"] == 1 and grouped["lesion_dice"] == pytest.approx(2 * 64 / (64 + 128))
    separate = score(A, A | box((16, 4, 4), (20, 8, 8)))  # 8-voxel gap
    assert (separate["lesion_n_ref"], separate["lesion_n_detected"], separate["lesion_n_missed"]) == (2, 1, 1)
    assert separate["lesion_dice"] == pytest.approx(0.5) and separate["lesion_hd95_mm"] == pytest.approx(374 / 2)


def test_a_near_miss_inside_the_dilation_matches_with_dice_zero():
    near = score(box((9, 4, 4), (12, 8, 8)), A)  # 1-voxel gap, no overlap
    assert (near["lesion_n_detected"], near["lesion_n_fp"], near["lesion_dice"]) == (1, 0, 0.0)
    assert 0 < near["lesion_hd95_mm"] < 374
    far = score(box((12, 4, 4), (16, 8, 8)), A)  # beyond the 3-voxel reach
    assert (far["lesion_n_missed"], far["lesion_n_fp"]) == (1, 1)
    assert (far["lesion_dice"], far["lesion_hd95_mm"]) == (0.0, 374.0)


def test_false_positives_have_no_size_threshold_and_use_26_connectivity():
    single = score(A | box((20, 20, 20), (21, 21, 21)), A)
    assert single["lesion_n_fp"] == 1
    assert (single["lesion_dice"], single["lesion_hd95_mm"]) == (0.5, 187.0)
    diagonal = A | box((20, 20, 20), (21, 21, 21)) | box((21, 21, 21), (22, 22, 22))  # corner contact
    assert score(diagonal, A)["lesion_n_fp"] == 1


def test_small_lesion_threshold_is_strict_at_50_mm3():
    at_50 = A | box((20, 20, 20), (25, 25, 22))  # 50 voxels, missed
    s = score(A, at_50)
    assert (s["lesion_n_ref"], s["lesion_n_small_excluded"], s["lesion_dice"]) == (1, 1, 1.0)
    at_51 = at_50 | box((25, 20, 20), (26, 21, 21))
    s = score(A, at_51)
    assert (s["lesion_n_ref"], s["lesion_n_missed"], s["lesion_dice"]) == (2, 1, 0.5)


def test_a_component_matching_only_a_small_lesion_is_not_a_false_positive():
    small = box((20, 20, 20), (23, 23, 23))  # 27 voxels
    s = score(A | small, A | small)
    assert (s["lesion_n_fp"], s["lesion_n_small_excluded"], s["lesion_dice"]) == (0, 1, 1.0)


def test_threshold_is_in_mm3_so_spacing_matters():
    small = box((20, 20, 20), (24, 24, 22))  # 32 voxels
    assert score(A, A | small, ONE)["lesion_dice"] == 1.0  # 32 mm³, excluded
    assert score(A, A | small, (1.0, 1.0, 2.0))["lesion_dice"] == 0.5  # 64 mm³, missed


def test_empty_cases():
    empty = np.zeros(SHAPE, dtype=bool)
    assert (score(A, empty)["lesion_dice"], score(A, empty)["lesion_hd95_mm"]) == (0.0, 374.0)
    missed = score(empty, A)
    assert (missed["lesion_n_missed"], missed["lesion_dice"], missed["lesion_hd95_mm"]) == (1, 0.0, 374.0)
    both = score(empty, empty)
    assert (both["lesion_dice"], both["lesion_hd95_mm"], both["lesion_tag"]) == (1.0, 0.0, lw.TAG_NOTHING_SCORED)
    only_small = score(empty, box((4, 4, 4), (7, 7, 7)))
    assert (only_small["lesion_dice"], only_small["lesion_tag"], only_small["lesion_n_small_excluded"]) == (1.0, lw.TAG_NOTHING_SCORED, 1)


def test_cropping_and_volume_border_do_not_change_results():
    rng = np.random.default_rng(3)
    ref = A | box((0, 0, 20), (6, 6, 32))  # touches three borders
    pred = (ref & (rng.random(SHAPE) < 0.9)) | box((25, 25, 0), (27, 27, 2))
    padded = [np.pad(mask, 9) for mask in (pred, ref)]
    a, b = score(pred, ref), score(*padded)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key] == pytest.approx(b[key]) if isinstance(a[key], float) else a[key] == b[key]


# -- the per-lesion distance is the official area-weighted one (S8a), not S12 --------

@pytest.mark.parametrize("spacing, shift, expected_mm", [(ONE, 2, 2.0), ((2.0, 1.0, 1.0), 2, 4.0), ((1.0, 1.0, 2.0), 3, 3.0)])
def test_area_weighted_hd95_of_a_translated_cube_is_the_shift(spacing, shift, expected_mm):
    # Faces perpendicular to the shift lie exactly `shift` voxels apart and carry
    # more than 5% of the surface area, and no surface point is farther away.
    ref = box((4, 4, 4), (10, 10, 10))
    pred = box((4 + shift, 4, 4), (10 + shift, 10, 10))
    assert lw.hd95_brats2023_area_weighted(pred, ref, spacing) == pytest.approx(expected_mm)


def test_lesion_hd95_uses_the_area_weighted_distance_and_whole_region_hd95_keeps_s12():
    ref, pred = box((4, 4, 4), (10, 10, 10)), box((2, 2, 2), (12, 12, 12))  # 2-voxel margin all round
    official, s12 = lw.hd95_brats2023_area_weighted(pred, ref, ONE), m.hd95(pred, ref, ONE)[0]
    # edge points sit 2*sqrt(2) away and carry the top 5% of area; S12's linear
    # percentile over voxel centres is pulled towards the corners (sqrt(12))
    assert official == pytest.approx(2 * math.sqrt(2)) and s12 == pytest.approx(3.0)
    assert score(pred, ref)["lesion_hd95_mm"] == pytest.approx(official)
    rows = m.score_case(pred.astype(np.uint8) * 4, ref.astype(np.uint8) * 4, ONE, regions=["ET"])
    assert rows[0]["hd95_mm"] == pytest.approx(s12)  # S12 unchanged


def test_area_weighted_distance_scores_an_empty_side_374():
    empty = np.zeros(SHAPE, dtype=bool)
    assert lw.hd95_brats2023_area_weighted(empty, A, ONE) == 374.0
    assert lw.hd95_brats2023_area_weighted(A, A, ONE) == 0.0


# -- case scoring, labels and metadata -------------------------------------------

def test_case_scoring_maps_labels_and_labels_the_convention():
    ref = np.zeros(SHAPE, dtype=np.uint8)
    ref[box((4, 4, 4), (12, 12, 12))] = 2
    ref[box((6, 6, 6), (10, 10, 10))] = 3  # BraTS 2023 ET
    rows = lw.score_case_lesionwise(ref, ref, ONE, pred_convention="brats2023", ref_convention="brats2023")
    assert [r["region"] for r in rows] == ["WT", "TC", "ET"]
    assert all(set(r) == {"region", *lw.LESION_COLUMNS} for r in rows)
    assert all(r["lesion_dice"] == 1.0 for r in rows)
    assert {(r["lesion_hd95_convention"], r["lesion_impl"]) for r in rows} == {(lw.LESION_HD95_CONVENTION, lw.LESION_IMPL_VERSION)}
    with pytest.raises(ValueError, match="not defined"):
        lw.score_case_lesionwise(ref, ref, ONE)  # label 3 under the default brats2021 convention


def test_lesion_convention_is_distinct_from_the_whole_region_one():
    from ml.eval import results

    assert lw.LESION_HD95_CONVENTION != results.HD95_ML_EVAL
    assert "area_weighted" in lw.LESION_HD95_CONVENTION and "a8c4f77" in lw.LESION_HD95_CONVENTION


def test_merge_adds_lesion_columns_without_touching_case_level_values():
    pred = np.zeros(SHAPE, dtype=np.uint8)
    pred[box((4, 4, 4), (12, 12, 12))] = 2
    pred[box((6, 6, 6), (10, 10, 10))] = 4
    ref = np.roll(pred, 1, axis=0)
    case_rows = m.score_case(pred, ref, ONE)
    merged = lw.merge_case_rows(case_rows, lw.score_case_lesionwise(pred, ref, ONE))
    for before, after in zip(case_rows, merged):
        assert {k: after[k] for k in before} == before
        assert set(after) == set(before) | set(lw.LESION_COLUMNS)
    with pytest.raises(ValueError, match="same regions"):
        lw.merge_case_rows(case_rows, lw.score_case_lesionwise(pred, ref, ONE, regions=["WT"]))
    with pytest.raises(ValueError, match="overwrite"):
        lw.merge_case_rows(case_rows, [{**r, "hd95_mm": 0.0} for r in lw.score_case_lesionwise(pred, ref, ONE)])


def test_constants_match_the_approved_definitions():
    definition = protocol.PARAMS_BY_KEY["lesion_wise_definition"]
    assert lw.REFERENCE_COMMIT in definition.source
    assert "3x dilation" in definition.value and "<= 50 mm3 excluded" in definition.value
    assert (lw.DILATION_ITERATIONS, lw.MIN_LESION_MM3) == (3, 50.0)
    distance = protocol.PARAMS_BY_KEY["lesion_wise_hd95_distance"]
    assert distance.review_status == "APPROVED" and distance.decision == "S8a"
    assert lw.SURFACE_DISTANCE_COMMIT[:7] in distance.value and "whole-region HD95 keeps" in distance.value


# -- vendored DeepMind surface-distance (Apache-2.0) -------------------------------

UPSTREAM_SHA256 = {  # github.com/deepmind/surface-distance @ f850c1640cd26c8cf6fa6095e7464db695406fd5
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "lookup_tables.py": "5afe4ed100bef6e912c560a9cc1d295e6bd1c19c37a17f2a10d2b3d5bf95348d",
    "metrics.py": "ee2bbc5fb36965432d865e55521fc90097e304d57ffa7f8659f7eb8f2c9a0e66",
}


def test_vendored_surface_distance_matches_upstream_bytes():
    for name in ("LICENSE", "lookup_tables.py"):  # vendored unchanged
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == UPSTREAM_SHA256[name], name
    text = (VENDOR / "metrics.py").read_text(encoding="utf-8")
    assert "Licensed under the Apache License, Version 2.0" in text and "BEGIN MODIFICATION NOTICE" in text
    upstream = re.sub(r"#\n# --- BEGIN MODIFICATION NOTICE.*?# --- END MODIFICATION NOTICE ---\n", "", text, flags=re.S)
    upstream = (upstream.replace("ndimage.correlate(", "ndimage.filters.correlate(")
                .replace("ndimage.distance_transform_edt(", "ndimage.morphology.distance_transform_edt(")
                .replace("np.inf", "np.Inf"))
    # removing the notice and reversing the three documented changes restores upstream exactly
    assert hashlib.sha256(upstream.encode("utf-8")).hexdigest() == UPSTREAM_SHA256["metrics.py"]
    assert (VENDOR / "PROVENANCE.md").is_file()


# -- pinned outputs of the official code (independent calculation) ------------------

def _f32(*spacing):
    return tuple(float(np.float32(s)) for s in spacing)  # NIfTI zooms, as the official code reads them


def _ball(shape, center, radii):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, center, radii)) <= 1.0


def _paint(shape, *layers):
    out = np.zeros(shape, dtype=np.uint8)
    for mask, label in layers:
        out[mask] = label
    return out


def _field(shape, seed, sigma):
    rs = np.random.RandomState(seed)  # legacy generator: its stream is frozen across NumPy versions
    f = ndi.gaussian_filter(rs.standard_normal(shape), sigma)
    return f / f.std(), rs


def golden_cases():
    """Deterministic synthetic cases (BraTS 2021 labels); official outputs in GOLDEN_OFFICIAL."""
    s = (40, 44, 36)

    def nested(field, t):
        return _paint(s, (field > t[0], 2), (field > t[1], 4), (field > t[2], 1))

    def lesion(center, radii, core=0.5, ncr=True):
        layers = [(_ball(s, center, radii), 2), (_ball(s, center, [r * core for r in radii]), 4)]
        return layers + ([(_ball(s, center, [r * core * 0.5 for r in radii]), 1)] if ncr else [])

    cases = []
    ref = _paint(s, *lesion((10, 10, 10), (6, 5, 5)), *lesion((28, 30, 22), (5, 6, 4), ncr=False), *lesion((30, 10, 28), (4, 4, 4)))
    pred = _paint(s, *lesion((11, 10, 10), (6, 5, 6)), *lesion((26, 31, 22), (4, 6, 4), core=0.4), (_ball(s, (5, 38, 5), (2, 2, 2)), 4))
    cases.append(("multi-lesion, isotropic", pred, ref, _f32(1, 1, 1)))
    f, rs = _field(s, 7, 2.5)
    g = np.roll(f + ndi.gaussian_filter(rs.standard_normal(s), 1.0), (1, -1, 0), axis=(0, 1, 2))
    cases.append(("irregular, 1 x 1 x 2", nested(g, (1.1, 1.6, 2.2)), nested(f, (1.0, 1.5, 2.1)), _f32(1, 1, 2)))
    f, rs = _field(s, 11, 2.0)
    g = np.roll(f + 0.5 * ndi.gaussian_filter(rs.standard_normal(s), 1.5), (0, 2, -1), axis=(0, 1, 2))
    cases.append(("irregular, 1.2 x 0.8 x 3 (float32 spacing)", nested(g, (0.9, 1.4, 2.0)), nested(f, (1.0, 1.5, 2.0)), _f32(1.2, 0.8, 3.0)))
    big = _ball(s, (20, 22, 18), (9, 10, 8))
    cut = big & ~(np.abs(np.arange(s[0]) - 20) < 1)[:, None, None]
    near = _ball(s, (20, 36, 18), (3, 2, 3)) & ~big
    cases.append(("fragments and a near miss, 0.5 x 1 x 1.5", _paint(s, (cut, 4), (near, 4)), _paint(s, (big, 4), (_ball(s, (20, 39, 18), (2, 2, 2)), 4)), _f32(0.5, 1, 1.5)))
    cases.append(("false positives only", _paint(s, *lesion((12, 12, 12), (5, 5, 5)), (_ball(s, (30, 32, 26), (1, 1, 1)), 4)), _paint(s), _f32(1, 1, 1)))
    ref = _paint(s, *lesion((12, 12, 12), (6, 6, 5)), (_ball(s, (30, 34, 26), (1.5, 1.5, 1.5)), 4))
    cases.append(("missed lesion, small lesion, far false positive", _paint(s, (_ball(s, (32, 8, 30), (3, 3, 3)), 2)), ref, _f32(1, 1, 1)))
    cases.append(("both empty", _paint(s), _paint(s), _f32(1, 1, 1)))
    edge = _ball(s, (0, 0, 0), (9, 8, 7))
    cases.append(("lesion on the volume border, 0.9375 x 0.9375 x 1.25", _paint(s, (np.roll(edge, 1, axis=2), 2), (_ball(s, (0, 0, 1), (5, 4, 4)), 4)),
                  _paint(s, (edge, 2), (_ball(s, (0, 0, 0), (5, 5, 4)), 4)), _f32(0.9375, 0.9375, 1.25)))
    return cases


# (Num_TP, Num_FN, Num_FP, LesionWise_Score_Dice, LesionWise_Score_HD95) per region, from the
# unmodified official get_LesionWiseResults (BraTS-GLI) at a8c4f77 with its vendored
# surface_distance, Python 3.10 / numpy 1.24.3 / scipy 1.11.1 / pandas 1.3.4 / cc3d 3.12.1,
# run on `check_lesionwise_brats2023.py generate --golden` (2026-10-17).
GOLDEN_OFFICIAL: dict = {
    'multi-lesion, isotropic': {
        'WT': (2, 1, 1, 0.3712576678790511, 187.95710678118655),
        'TC': (2, 0, 1, 0.354122621564482, 126.0),
        'ET': (2, 0, 1, 0.31056786350904, 126.0),
    },
    'irregular, 1 x 1 x 2': {
        'WT': (1, 0, 4, 0.13845222887110872, 300.1165151389912),
        'TC': (4, 0, 8, 0.21301995112971392, 250.34425185319006),
        'ET': (3, 0, 11, 0.10091925340383315, 294.52393482079236),
    },
    'irregular, 1.2 x 0.8 x 3 (float32 spacing)': {
        'WT': (1, 0, 1, 0.2764454288551134, 188.5524174711618),
        'TC': (1, 0, 4, 0.09423976856972688, 300.1600000143051),
        'ET': (1, 0, 6, 0.032984113526716326, 321.05714285874564),
    },
    'fragments and a near miss, 0.5 x 1 x 1.5': {
        'WT': (1, 0, 0, 0.9403677607836398, 3.640054944640259),
        'TC': (1, 0, 0, 0.9403677607836398, 3.640054944640259),
        'ET': (1, 0, 0, 0.9403677607836398, 3.640054944640259),
    },
    'false positives only': {
        'WT': (0, 0, 2, 0.0, 374.0),
        'TC': (0, 0, 2, 0.0, 374.0),
        'ET': (0, 0, 2, 0.0, 374.0),
    },
    'missed lesion, small lesion, far false positive': {
        'WT': (0, 1, 1, 0.0, 374.0),
        'TC': (0, 1, 0, 0.0, 374.0),
        'ET': (0, 1, 0, 0.0, 374.0),
    },
    'both empty': {
        'WT': (0, 0, 0, 1.0, 0.0),
        'TC': (0, 0, 0, 1.0, 0.0),
        'ET': (0, 0, 0, 1.0, 0.0),
    },
    'lesion on the volume border, 0.9375 x 0.9375 x 1.25': {
        'WT': (1, 0, 0, 0.8425531914893617, 1.25),
        'TC': (1, 0, 0, 0.8352941176470589, 1.25),
        'ET': (1, 0, 0, 0.8352941176470589, 1.25),
    },
}


@pytest.mark.parametrize("name, pred, ref, spacing", golden_cases(), ids=lambda v: v if isinstance(v, str) else "")
def test_agrees_with_pinned_official_outputs(name, pred, ref, spacing):
    rows = {r["region"]: r for r in lw.score_case_lesionwise(pred, ref, spacing)}
    for region, (tp, fn, fp, dice, hd95) in GOLDEN_OFFICIAL[name].items():
        r = rows[region]
        assert (r["lesion_n_detected"], r["lesion_n_missed"], r["lesion_n_fp"]) == (tp, fn, fp), region
        assert r["lesion_dice"] == pytest.approx(dice, abs=1e-9), region
        assert r["lesion_hd95_mm"] == pytest.approx(hd95, abs=1e-9), region
