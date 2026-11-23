"""L-2 detector signals: entropy, pairwise disagreement, per-case rows. Synthetic inputs only.

The tests check the mechanism. Where a choice is undecided (empty regions, both-empty pairs, aggregation,
band, region combination, members), every allowed setting is exercised and none is treated as correct.
"""

import ast
import inspect
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ml.eval import detector_signals as ds
from ml.eval import inference as inf
from ml.eval import protocol
from ml.train import data as d
from ml.train.model import UNet3D
from ml.train.recipe import ModelConfig
from tests._synthetic import SYN_VAL, synthetic_root, syn_locked  # noqa: F401

LOG4, LOG2 = math.log(4), math.log(2)
CASE = {"case_id": "synthetic-case", "cohort": "synthetic", "condition_id": "clean"}


def _uniform(shape=(3, 3, 3), dtype=np.float32):
    return np.full((4, *shape), 0.25, dtype=dtype)


def _one_hot(labels_internal):
    p = np.zeros((4, *labels_internal.shape), dtype=np.float32)
    for c in range(4):
        p[c][labels_internal == c] = 1.0
    return p


def _dirichlet(seed, shape=(5, 6, 4)):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(4), size=shape).transpose(3, 0, 1, 2).astype(np.float32)


def _consistent(labels_raw, seed):
    """Random probabilities whose argmax is `labels_raw` (internal classes 0, 1, 2, 3 = raw 0, 1, 2, 4)."""
    internal = np.searchsorted(np.array([0, 1, 2, 4]), labels_raw)
    return (0.4 * _dirichlet(seed, shape=labels_raw.shape) + 0.6 * _one_hot(internal)).astype(np.float32)


def _nested_labels(shape=(7, 7, 7)):
    """WT = a 5x5x5 cube, TC = a 3x3x3 cube inside it, ET = the centre voxel (raw labels 2, 1, 4)."""
    lab = np.zeros(shape, dtype=np.uint8)
    lab[1:6, 1:6, 1:6] = 2
    lab[2:5, 2:5, 2:5] = 1
    lab[3, 3, 3] = 4
    return lab


# -- entropy -----------------------------------------------------------------------------

def test_entropy_of_known_distributions():
    assert np.allclose(ds.voxel_entropy(_uniform()), LOG4)
    assert np.allclose(ds.voxel_entropy(_one_hot(np.zeros((2, 2, 2), np.uint8))), 0.0)
    half = np.zeros((4, 2, 2, 2), np.float32)
    half[0] = half[3] = 0.5
    assert np.allclose(ds.voxel_entropy(half), LOG2)
    p = _dirichlet(0)
    expected = -(p.astype(np.float64) * np.log(p.astype(np.float64))).sum(axis=0)
    h = ds.voxel_entropy(p)
    assert h.shape == p.shape[1:] and h.dtype == np.float64 and np.allclose(h, expected)
    assert (h >= 0).all() and (h <= LOG4 + 1e-12).all()


def test_entropy_is_numerically_stable_at_zero_and_extreme_probabilities():
    p = np.zeros((4, 1, 1, 3), np.float64)
    p[:, 0, 0, 0] = [1.0, 0.0, 0.0, 0.0]
    p[:, 0, 0, 1] = [1.0 - 3e-300, 1e-300, 1e-300, 1e-300]
    p[:, 0, 0, 2] = [1.0 - 1e-7, 1e-7, 0.0, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            h = ds.voxel_entropy(p)
    assert np.isfinite(h).all() and h[0, 0, 0] == 0.0 and 0 <= h[0, 0, 1] < 1e-296
    assert h[0, 0, 2] == pytest.approx(-(1 - 1e-7) * math.log(1 - 1e-7) - 1e-7 * math.log(1e-7))
    assert np.allclose(ds.voxel_entropy(_uniform(dtype=np.float16)), LOG4, atol=1e-3)


@pytest.mark.parametrize("bad, message", [
    (None, "missing"),
    (np.full((3, 2, 2, 2), 1 / 3, np.float32), "shape"),
    (np.full((4, 2, 2), 0.25, np.float32), "shape"),
    (np.zeros((4, 0, 2, 2), np.float32), "empty"),
    (np.ones((4, 2, 2, 2), np.int64), "floating"),
    (np.where(np.arange(32).reshape(4, 2, 2, 2) == 5, np.nan, 0.25), "non-finite"),
    (np.where(np.arange(32).reshape(4, 2, 2, 2) == 5, np.inf, 0.25), "non-finite"),
    (np.stack([np.full((2, 2, 2), v) for v in (1.2, -0.2, 0.0, 0.0)]), r"outside \[0, 1\]"),
    (np.stack([np.full((2, 2, 2), v) for v in (0.6, 0.6, -0.2, 0.0)]), r"outside \[0, 1\]"),  # sums to 1, max <= 1
    (np.full((4, 2, 2, 2), 0.3), "sum to 1"),
])
def test_invalid_probabilities_are_refused(bad, message):
    with pytest.raises(ds.DetectorInputError, match=message):
        ds.voxel_entropy(bad)


def test_probability_grid_must_match_the_labels_and_labels_must_be_raw_brats():
    lab = _nested_labels()
    with pytest.raises(ds.DetectorInputError, match="differs"):
        ds.entropy_components(_uniform((7, 7, 6)), lab, band_voxels=0, band_connectivity=None)
    for bad, message in ((np.where(lab == 4, 3, lab).astype(np.uint8), "not raw BraTS"), (lab.astype(np.float32), "integers"),
                         (lab[0], "volume"), (None, "missing")):
        with pytest.raises(ds.DetectorInputError, match=message):
            ds.entropy_components(_uniform((7, 7, 7)), bad, band_voxels=0, band_connectivity=None)


def test_entropy_components_are_per_region_and_follow_the_band():
    lab = _nested_labels()
    p = _dirichlet(1, shape=lab.shape)
    h = ds.voxel_entropy(p)
    comps = ds.entropy_components(p, lab, band_voxels=0, band_connectivity=None)
    assert list(comps) == ["WT", "TC", "ET"]
    assert [comps[r].n_voxels for r in ("WT", "TC", "ET")] == [125, 27, 1]
    assert comps["ET"].entropy_sum == pytest.approx(h[3, 3, 3])
    assert comps["TC"].entropy_sum == pytest.approx(h[2:5, 2:5, 2:5].sum())
    six = ds.entropy_components(p, lab, band_voxels=1, band_connectivity=1)
    cube = ds.entropy_components(p, lab, band_voxels=1, band_connectivity=3)
    assert (six["ET"].n_voxels, cube["ET"].n_voxels, cube["TC"].n_voxels, cube["WT"].n_voxels) == (7, 27, 125, 343)
    assert six["ET"].entropy_sum == pytest.approx(h[3, 3, 3] + h[2, 3, 3] + h[4, 3, 3] + h[3, 2, 3] + h[3, 4, 3] + h[3, 3, 2] + h[3, 3, 4])
    assert all(cube[r].n_region_voxels == comps[r].n_voxels for r in comps)  # the band never changes the region's own count
    value, status = ds.mean_entropy(comps["TC"], empty_region="refuse")
    assert status == ds.STATUS_OK and value == pytest.approx(h[2:5, 2:5, 2:5].mean())


def test_empty_predicted_region_gives_components_and_each_policy_does_what_it_says():
    empty = np.zeros((5, 5, 5), np.uint8)
    comps = ds.entropy_components(_uniform((5, 5, 5)), empty, band_voxels=2, band_connectivity=3)
    assert all(c.n_voxels == 0 and c.n_region_voxels == 0 and c.entropy_sum == 0.0 for c in comps.values())
    with pytest.raises(ds.SignalUndefined, match="empty"):
        ds.mean_entropy(comps["WT"], empty_region="refuse")
    value, status = ds.mean_entropy(comps["WT"], empty_region="undefined")
    assert math.isnan(value) and status == ds.STATUS_UNDEFINED_EMPTY_REGION
    for assigned in (0.0, 1, LOG4):
        assert ds.mean_entropy(comps["WT"], empty_region=assigned) == (float(assigned), ds.STATUS_ASSIGNED_EMPTY_REGION)
    for bad in (LOG4 + 0.01, -0.1, math.nan, "zero", None, True):
        with pytest.raises(ds.DetectorConfigError):
            ds.mean_entropy(comps["WT"], empty_region=bad)


# -- disagreement ----------------------------------------------------------------------

def _blocks():
    """Three members; ET = a block of 8, 8 and 4 voxels with known overlaps."""
    a = np.zeros((6, 6, 6), np.uint8)
    b, c = a.copy(), a.copy()
    a[0:2, 0:2, 0:2] = 4
    b[1:3, 0:2, 0:2] = 4  # 4 voxels shared with a
    c[0:1, 0:2, 0:2] = 4  # 4 voxels, all inside a; 0 shared with b
    return {"a": a, "b": b, "c": c}


def test_pairwise_dice_and_disagreement_with_explicit_members():
    comps = ds.pairwise_dice_components(_blocks(), expected_members=["a", "b", "c"])
    et = comps["ET"]
    assert list(comps) == ["WT", "TC", "ET"] and et.members == ("a", "b", "c")
    assert et.pair_dice == pytest.approx((2 * 4 / 16, 2 * 4 / 12, 0.0))  # (a,b), (a,c), (b,c)
    assert et.both_empty == (False, False, False) and et.member_voxels == (8, 8, 4) and et.union_voxels == 12
    value, status = ds.mean_pairwise_disagreement(et, both_empty_pair="refuse")
    assert status == ds.STATUS_OK and value == pytest.approx(1 - (0.5 + 2 / 3 + 0.0) / 3)
    assert comps["WT"].pair_dice == et.pair_dice  # label 4 belongs to WT, TC and ET


def test_identical_members_agree_and_disjoint_members_disagree():
    same = {m: _blocks()["a"] for m in ("x", "y", "z")}
    v, _ = ds.mean_pairwise_disagreement(ds.pairwise_dice_components(same, expected_members=["x", "y", "z"])["ET"], both_empty_pair="refuse")
    assert v == 0.0
    a = np.zeros((4, 4, 4), np.uint8)
    b = a.copy()
    a[0, 0, 0], b[3, 3, 3] = 4, 4
    v, _ = ds.mean_pairwise_disagreement(ds.pairwise_dice_components({"x": a, "y": b}, expected_members=["x", "y"])["ET"],
                                         both_empty_pair="refuse")
    assert v == 1.0


def test_both_empty_pairs_are_flagged_and_each_policy_does_what_it_says():
    a = np.zeros((4, 4, 4), np.uint8)
    b, c = a.copy(), a.copy()
    c[1, 1, 1] = 2  # WT only: ET is empty in every member, WT in two of three
    comps = ds.pairwise_dice_components({"a": a, "b": b, "c": c}, expected_members=["a", "b", "c"])
    wt, et = comps["WT"], comps["ET"]
    assert wt.both_empty == (True, False, False) and math.isnan(wt.pair_dice[0]) and wt.pair_dice[1:] == (0.0, 0.0)
    assert et.both_empty == (True, True, True) and et.union_voxels == 0
    with pytest.raises(ds.SignalUndefined, match="both predict WT empty"):
        ds.mean_pairwise_disagreement(wt, both_empty_pair="refuse")
    value, status = ds.mean_pairwise_disagreement(wt, both_empty_pair="undefined")
    assert math.isnan(value) and status == ds.STATUS_UNDEFINED_BOTH_EMPTY
    assert ds.mean_pairwise_disagreement(wt, both_empty_pair=1.0) == (pytest.approx(1 - 1 / 3), ds.STATUS_ASSIGNED_BOTH_EMPTY)
    assert ds.mean_pairwise_disagreement(wt, both_empty_pair=0) == (1.0, ds.STATUS_ASSIGNED_BOTH_EMPTY)
    assert ds.mean_pairwise_disagreement(et, both_empty_pair=1.0) == (0.0, ds.STATUS_ASSIGNED_BOTH_EMPTY)
    for bad in (1.5, -0.1, None, "agree", math.inf):
        with pytest.raises(ds.DetectorConfigError):
            ds.mean_pairwise_disagreement(wt, both_empty_pair=bad)


def test_missing_extra_or_malformed_members_are_refused():
    blocks = _blocks()
    cases = [
        (dict(blocks, c=None), ["a", "b", "c"], ds.DetectorInputError, "missing member"),
        ({"a": blocks["a"], "b": blocks["b"]}, ["a", "b", "c"], ds.DetectorInputError, r"missing member input\(s\): \['c'\]"),
        (blocks, ["a", "b"], ds.DetectorInputError, r"not in expected_members: \['c'\]"),
        (blocks, ["a", "a", "b"], ds.DetectorConfigError, "duplicates"),
        ({"a": blocks["a"]}, ["a"], ds.DetectorConfigError, "at least 2"),
        (blocks, "abc", ds.DetectorConfigError, "explicitly"),
        (blocks, None, ds.DetectorConfigError, "explicitly"),
        (blocks, ["a", "", "c"], ds.DetectorConfigError, "non-empty"),
        (list(blocks.values()), ["a", "b", "c"], ds.DetectorInputError, "mapping"),
        (dict(blocks, c=np.zeros((5, 6, 6), np.uint8)), ["a", "b", "c"], ds.DetectorInputError, "differs"),
    ]
    for members, expected, exc, message in cases:
        with pytest.raises(exc, match=message):
            ds.pairwise_dice_components(members, expected_members=expected)


# -- aggregation and combination -------------------------------------------------------

def test_probability_aggregation_methods():
    members = {f"m{i}": _dirichlet(i) for i in range(3)}
    ids = sorted(members)
    stack = np.stack([members[m].astype(np.float64) for m in ids])
    mean = ds.aggregate_probabilities(members, expected_members=ids, method="arithmetic_mean")
    assert np.allclose(mean, stack.mean(axis=0)) and np.allclose(mean.sum(axis=0), 1.0)
    geo = ds.aggregate_probabilities(members, expected_members=ids, method="geometric_mean")
    g = np.exp(np.log(stack).mean(axis=0))
    assert np.allclose(geo, g / g.sum(axis=0)) and np.allclose(geo.sum(axis=0), 1.0)
    assert not np.allclose(mean, geo)
    disjoint = {"x": _one_hot(np.zeros((2, 2, 2), np.uint8)), "y": _one_hot(np.full((2, 2, 2), 3, np.uint8))}
    with pytest.raises(ds.DetectorInputError, match="geometric mean undefined"):
        ds.aggregate_probabilities(disjoint, expected_members=["x", "y"], method="geometric_mean")
    for bad in (None, "mean", "median"):
        with pytest.raises(ds.DetectorConfigError, match="method"):
            ds.aggregate_probabilities(members, expected_members=ids, method=bad)
    with pytest.raises(ds.DetectorInputError, match="sum to 1"):
        ds.aggregate_probabilities(dict(members, m2=np.full((4, 5, 6, 4), 0.3, np.float32)), expected_members=ids, method="arithmetic_mean")


def test_region_combination_is_explicit_and_refuses_undefined_values():
    values = {"WT": 0.9, "TC": 0.2, "ET": 0.6}
    assert ds.combine_regions(values, regions=("ET", "TC"), method="mean") == pytest.approx(0.4)
    assert ds.combine_regions(values, regions=["TC", "ET"], method="max") == 0.6
    assert ds.combine_regions(values, regions=("WT",), method="mean") == 0.9
    with pytest.raises(ds.SignalUndefined):
        ds.combine_regions(dict(values, ET=math.nan), regions=("ET", "TC"), method="max")
    with pytest.raises(ds.DetectorInputError, match="no value"):
        ds.combine_regions({"TC": 0.2}, regions=("ET", "TC"), method="mean")
    for regions, method in ((("ET", "TC"), None), (("ET", "TC"), "min"), (None, "mean"), ("ET", "mean"), ((), "mean"),
                            (("ET", "ET"), "mean"), (("NCR",), "mean")):
        with pytest.raises(ds.DetectorConfigError):
            ds.combine_regions(values, regions=regions, method=method)


# -- explicit configuration --------------------------------------------------------------

UNDECIDED = {
    ds.entropy_components: ("band_voxels", "band_connectivity"),
    ds.mean_entropy: ("empty_region",),
    ds.aggregate_probabilities: ("expected_members", "method"),
    ds.pairwise_dice_components: ("expected_members",),
    ds.mean_pairwise_disagreement: ("both_empty_pair",),
    ds.combine_regions: ("regions", "method"),
    ds.entropy_rows: ("probabilities", "expected_members", "aggregation", "region_labels", "band_voxels", "band_connectivity",
                      "empty_region"),
    ds.disagreement_rows: ("signal", "predictions", "expected_members", "both_empty_pair"),
}


def test_undecided_choices_have_no_default_and_are_keyword_only():
    for fn, names in UNDECIDED.items():
        params = inspect.signature(fn).parameters
        for name in names:
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, (fn.__name__, name)
            assert params[name].default is inspect.Parameter.empty, (fn.__name__, name)


def test_missing_or_null_configuration_is_refused():
    lab, p = _nested_labels(), _dirichlet(2, shape=(7, 7, 7))
    comp = ds.entropy_components(p, lab, band_voxels=0, band_connectivity=None)["ET"]
    pair = ds.pairwise_dice_components(_blocks(), expected_members=["a", "b", "c"])["ET"]
    with pytest.raises(TypeError):
        ds.entropy_components(p, lab)
    with pytest.raises(TypeError):
        ds.mean_entropy(comp)
    with pytest.raises(TypeError):
        ds.mean_pairwise_disagreement(pair)
    with pytest.raises(TypeError):
        ds.combine_regions({"ET": 0.1})
    for kw in (dict(band_voxels=None, band_connectivity=None), dict(band_voxels=1, band_connectivity=None),
               dict(band_voxels=0, band_connectivity=3), dict(band_voxels=-1, band_connectivity=None),
               dict(band_voxels=1.0, band_connectivity=1), dict(band_voxels=True, band_connectivity=None),
               dict(band_voxels=1, band_connectivity=4)):
        with pytest.raises(ds.DetectorConfigError):
            ds.entropy_components(p, lab, **kw)
    q = _consistent(lab, 2)
    single = dict(probabilities={"m": q}, expected_members=["m"], region_labels=lab, region_labels_from="m", band_voxels=0,
                  band_connectivity=None, empty_region="undefined")
    with pytest.raises(ds.DetectorConfigError, match="pass None for one"):
        ds.entropy_rows(CASE, aggregation="arithmetic_mean", **single)
    two = dict(single, probabilities={"m": q, "n": q}, expected_members=["m", "n"])
    with pytest.raises(ds.DetectorConfigError, match="method"):
        ds.entropy_rows(CASE, aggregation=None, **two)
    no_source = {k: v for k, v in single.items() if k != "region_labels_from"}
    with pytest.raises(TypeError):
        ds.entropy_rows(CASE, aggregation=None, **no_source)
    for source in (None, ds.AGGREGATE_LABELS, "n"):
        with pytest.raises(ds.DetectorConfigError, match="region_labels_from"):
            ds.entropy_rows(CASE, aggregation=None, **dict(single, region_labels_from=source))
    with pytest.raises(ds.DetectorConfigError, match="region_labels_from"):
        ds.entropy_rows(CASE, aggregation="arithmetic_mean", **dict(two, region_labels_from="other"))
    with pytest.raises(ds.DetectorConfigError, match="signal"):
        ds.disagreement_rows(CASE, signal="entropy", predictions=_blocks(), expected_members=["a", "b", "c"], both_empty_pair=1.0)
    with pytest.raises(ds.DetectorInputError, match="case lacks"):
        ds.entropy_rows({"case_id": "x", "cohort": "y"}, aggregation=None, **single)


# -- determinism -----------------------------------------------------------------------

def test_results_are_repeatable_and_do_not_depend_on_member_order():
    probs = {f"m{i}": _dirichlet(10 + i) for i in range(4)}
    shuffled = {k: probs[k] for k in ("m2", "m0", "m3", "m1")}
    ids = sorted(probs)
    for method in ds.AGGREGATION_METHODS:
        first = ds.aggregate_probabilities(probs, expected_members=ids, method=method)
        again = ds.aggregate_probabilities(probs, expected_members=ids, method=method)
        other = ds.aggregate_probabilities(shuffled, expected_members=list(reversed(ids)), method=method)
        assert first.tobytes() == again.tobytes() == other.tobytes()
    blocks = _blocks()
    forward = ds.disagreement_rows(CASE, signal="ensemble_disagreement", predictions=blocks, expected_members=["a", "b", "c"],
                                   both_empty_pair="undefined")
    backward = ds.disagreement_rows(CASE, signal="ensemble_disagreement", predictions={k: blocks[k] for k in "cba"},
                                    expected_members=["c", "b", "a"], both_empty_pair="undefined")
    assert pd.DataFrame(forward).equals(pd.DataFrame(backward))
    lab = _nested_labels()
    p = _consistent(lab, 3)
    kw = dict(probabilities={"m": p}, expected_members=["m"], aggregation=None, region_labels=lab, region_labels_from="m",
              band_voxels=1, band_connectivity=2, empty_region="refuse")
    assert pd.DataFrame(ds.entropy_rows(CASE, **kw)).equals(pd.DataFrame(ds.entropy_rows(CASE, **kw)))


# -- per-case rows, the softmax of patch 12, and the table ------------------------------

def _members_on_a_synthetic_case(synthetic_root, syn_locked, tmp_path, n=3):
    src = d.GuardedCaseSource(synthetic_root, SYN_VAL[:1], mode="validation", purpose="t", log_path=tmp_path / "log", locked=syn_locked)
    pre = d.preprocess(src.load(SYN_VAL[0])["volumes"], None)
    out = {}
    for s in range(n):
        torch.manual_seed(s)
        model = UNet3D(ModelConfig(base_channels=2, max_channels=4, num_stages=2))
        labels, probs = inf.predict_case(pre, model, device="cpu", patch_size=(16, 16, 16), return_probs=True)
        assert np.array_equal(labels, inf.predict_case(pre, model, device="cpu", patch_size=(16, 16, 16)))  # labels unchanged
        out[f"seed{s}"] = (labels, probs)
    return out


def test_signals_from_the_softmax_of_predict_case_round_trip_through_the_table(synthetic_root, syn_locked, tmp_path):
    members = _members_on_a_synthetic_case(synthetic_root, syn_locked, tmp_path)
    ids = sorted(members)
    labels0, probs0 = members["seed0"]
    single = ds.entropy_rows(CASE, probabilities={"seed0": probs0}, expected_members=["seed0"], aggregation=None,
                             region_labels=labels0, region_labels_from="seed0", band_voxels=0, band_connectivity=None,
                             empty_region="undefined")
    h = ds.voxel_entropy(probs0)
    for row in single:
        mask = np.isin(labels0, {"WT": (1, 2, 4), "TC": (1, 4), "ET": (4,)}[row["region"]])
        assert row["n_voxels"] == int(mask.sum())
        if mask.any():
            assert row["status"] == ds.STATUS_OK and row["value"] == pytest.approx(h[mask].mean())
        else:
            assert row["status"] == ds.STATUS_UNDEFINED_EMPTY_REGION and math.isnan(row["value"])
    # the region labels for an ensemble's entropy are the caller's choice; this test uses seed0's, for the mechanism only
    ensemble_entropy = ds.entropy_rows(CASE, probabilities={m: members[m][1] for m in ids}, expected_members=ids,
                                       aggregation="arithmetic_mean", region_labels=labels0, region_labels_from="seed0",
                                       band_voxels=1, band_connectivity=3, empty_region="undefined")
    disagreement = ds.disagreement_rows(CASE, signal="ensemble_disagreement", predictions={m: members[m][0] for m in ids},
                                        expected_members=ids, both_empty_pair="undefined")
    rows = single + ensemble_entropy + disagreement
    table = pd.DataFrame(rows)
    per_signal = table.groupby(["members", "signal"]).region.apply(list)
    assert len(table) == 9 and len(per_signal) == 3 and all(v == ["WT", "TC", "ET"] for v in per_signal)
    assert set(table.members) == {"seed0", "seed0;seed1;seed2"}
    store = tmp_path / "signals"
    pointer = ds.publish_signal_table(rows, store)
    reread, manifest = ds.read_published_signals(store)
    issues = ds.validate_signals(reread)
    assert issues[(issues.severity == "error") & (issues.n > 0)].empty
    assert list(reread.columns) == ds.SIGNAL_COLUMNS and len(reread) == 9
    assert np.array_equal(reread.value.to_numpy(), table.value.to_numpy(), equal_nan=True)  # floats round-trip exactly
    saved = json.loads((store / pointer["manifest"]).read_text())
    assert saved == manifest and manifest["n_rows"] == 9 and manifest["signal_impl"] == ds.SIGNAL_IMPL_VERSION
    assert manifest["configs"]["ensemble_disagreement [seed0;seed1;seed2]"] == {"both_empty_pair": "undefined", "signal_impl": ds.SIGNAL_IMPL_VERSION}
    assert all("BraTS2021" not in p.read_text() for p in (store / pointer["manifest"], store / ds.POINTER_NAME))


def test_one_table_holds_one_configuration_per_signal_and_the_writer_refuses_bad_rows(tmp_path):
    lab = _nested_labels()
    p = _consistent(lab, 4)
    base = dict(probabilities={"m": p}, expected_members=["m"], aggregation=None, region_labels=lab, region_labels_from="m",
                band_connectivity=None, empty_region="undefined")
    a = ds.entropy_rows(CASE, band_voxels=0, **base)
    b = ds.entropy_rows(dict(CASE, case_id="other"), band_voxels=0, **base)
    c = ds.entropy_rows(dict(CASE, case_id="third"), **dict(base, band_connectivity=1), band_voxels=1)
    good = pd.DataFrame(a + b)

    def errors(df):
        i = ds.validate_signals(df)
        return set(i[(i.severity == "error") & (i.n > 0)].check)

    assert not errors(good)
    assert "more than one configuration per signal and member set in one table" in errors(pd.DataFrame(a + c))
    other_set = ds.entropy_rows(dict(CASE, case_id="third"), **dict(base, probabilities={"n": p}, expected_members=["n"],
                                                                    region_labels_from="n", band_connectivity=1), band_voxels=1)
    allowed = ds.validate_signals(pd.DataFrame(a + other_set))
    assert not errors(pd.DataFrame(a + other_set))  # a different member set may have its own configuration, and is reported
    assert int(allowed.loc[allowed.check.str.startswith("signals whose configuration differs"), "n"].iloc[0]) == 1
    assert "duplicate (case, cohort, condition, members, signal, region) keys" in errors(pd.DataFrame(a + a))
    assert "undefined status with a value, or a value missing" in errors(good.assign(value=np.nan))
    assert "entropy outside [0, log 4]" in errors(good.assign(value=2.0))
    assert "members disagree with n_members" in errors(good.assign(n_members=2))
    assert "entropy rows: status disagrees with the voxel count" in errors(good.assign(n_voxels=0))
    dis = pd.DataFrame(ds.disagreement_rows(CASE, signal="tta_disagreement", predictions=_blocks(), expected_members=["a", "b", "c"],
                                            both_empty_pair=1.0))
    assert not errors(dis)
    assert "disagreement rows: fewer than 2 members or wrong pair count" in errors(dis.assign(n_pairs=2))
    assert "disagreement rows: status disagrees with the both-empty pair count" in errors(dis.assign(n_both_empty_pairs=1))
    assert "unknown signal" in errors(dis.assign(signal="volume"))
    with pytest.raises(ds.DetectorInputError, match="nothing written"):
        ds.publish_signal_table(a + c, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


# -- separation from the rest of H3 ------------------------------------------------------

def test_the_module_is_separate_from_detection_statistics_calibration_and_the_register():
    tree = ast.parse(Path(ds.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported |= {f"{node.module}.{a.name}" for a in node.names} | {node.module}
        elif isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
    forbidden = {"detection", "stats", "hypotheses", "bootstrap_calibration", "protocol", "analysis", "allowlist", "runs"}
    assert not {i for i in imported if i.split(".")[-1] in forbidden}, imported
    constants = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not constants & {"M0", "M1", "M2", "M3"}  # no detector model is chosen here
    assert set(ds.SIGNALS) <= set(protocol.DETECTORS)  # the names, not the definitions, follow the protocol


# -- review items (2026-11-06) -----------------------------------------------------------

def test_member_ids_are_unambiguous_and_survive_a_csv_round_trip(tmp_path):
    blocks = _blocks()
    for bad in (["1", "b"], ["nan", "b"], ["NA", "b"], ["True", "b"], [" a", "b"], ["a b", "c"], ["a;b", "c"], ["Seed0", "seed0"],
                ["<aggregate>", "b"], [3, "b"]):
        members = {m: blocks["a"] for m in bad}
        with pytest.raises(ds.DetectorConfigError):
            ds.pairwise_dice_components(members, expected_members=bad)
    ids = ["M0.seed-1", "pass_7", "Nano"]
    rows = ds.disagreement_rows(dict(CASE, case_id="NA"), signal="tta_disagreement", predictions=dict(zip(ids, blocks.values())),
                                expected_members=ids, both_empty_pair="undefined")
    lab = _nested_labels()
    rows += ds.entropy_rows(dict(CASE, case_id="NA"), probabilities={"Nano": _consistent(lab, 5)}, expected_members=["Nano"],
                            aggregation=None, region_labels=lab, region_labels_from="Nano", band_voxels=0, band_connectivity=None,
                            empty_region="refuse")
    ds.publish_signal_table(rows, tmp_path / "ids")
    back, _ = ds.read_published_signals(tmp_path / "ids")
    assert list(back.members) == [r["members"] for r in rows] and set(back.members) == {"M0.seed-1;Nano;pass_7", "Nano"}
    assert set(back.case_id) == {"NA"}
    i = ds.validate_signals(back)
    assert i[(i.severity == "error") & (i.n > 0)].empty
    unsorted = back.assign(members=back.members.str.replace("M0.seed-1;Nano;pass_7", "pass_7;Nano;M0.seed-1", regex=False))
    i = ds.validate_signals(unsorted)
    assert "members not a sorted list of valid, distinct member IDs" in set(i[(i.severity == "error") & (i.n > 0)].check)


def test_region_labels_must_be_the_prediction_of_the_named_distribution():
    lab = _nested_labels()
    shifted = np.roll(lab, 1, axis=0)
    pa, pb = _consistent(lab, 6), _consistent(shifted, 7)
    kw = dict(expected_members=["a", "b"], aggregation="arithmetic_mean", band_voxels=0, band_connectivity=None, empty_region="refuse")
    rows = ds.entropy_rows(CASE, probabilities={"a": pa, "b": pb}, region_labels=lab, region_labels_from="a", **kw)
    assert all(json.loads(r["config"])["region_labels_from"] == "a" for r in rows)
    mean = ds.aggregate_probabilities({"a": pa, "b": pb}, expected_members=["a", "b"], method="arithmetic_mean")
    h = ds.voxel_entropy(mean)  # entropy of the combined distribution, summed in member a's regions
    assert rows[1]["region"] == "TC" and rows[1]["value"] == pytest.approx(h[np.isin(lab, (1, 4))].mean())
    with pytest.raises(ds.DetectorInputError, match="not the prediction of b"):
        ds.entropy_rows(CASE, probabilities={"a": pa, "b": pb}, region_labels=lab, region_labels_from="b", **kw)
    agg_labels = np.array([0, 1, 2, 4], np.uint8)[np.argmax(mean, axis=0)]
    agg = ds.entropy_rows(CASE, probabilities={"a": pa, "b": pb}, region_labels=agg_labels, region_labels_from=ds.AGGREGATE_LABELS,
                          **dict(kw, empty_region="undefined"))  # the members' ET voxels differ, so the combined prediction has none
    assert json.loads(agg[0]["config"])["region_labels_from"] == ds.AGGREGATE_LABELS
    assert agg[2]["region"] == "ET" and agg[2]["status"] == ds.STATUS_UNDEFINED_EMPTY_REGION
    filtered = lab.copy()
    filtered[3, 3, 3] = 0  # a component filter may remove predicted voxels; that is accepted
    single = dict(expected_members=["a"], aggregation=None, region_labels_from="a", band_voxels=0, band_connectivity=None,
                  empty_region="undefined")
    out = ds.entropy_rows(CASE, probabilities={"a": pa}, region_labels=filtered, **single)
    assert out[2]["region"] == "ET" and out[2]["status"] == ds.STATUS_UNDEFINED_EMPTY_REGION
    added = lab.copy()
    added[0, 0, 0] = 4  # a voxel the distribution does not predict is refused
    with pytest.raises(ds.DetectorInputError, match="not the prediction of a"):
        ds.entropy_rows(CASE, probabilities={"a": pa}, region_labels=added, **single)


def test_the_validator_refuses_configurations_that_disagree_with_the_rows():
    lab = _nested_labels()
    empty = np.zeros_like(lab)
    q = _consistent(empty, 8)
    undefined = pd.DataFrame(ds.entropy_rows(CASE, probabilities={"m": q}, expected_members=["m"], aggregation=None, region_labels=empty,
                                             region_labels_from="m", band_voxels=0, band_connectivity=None, empty_region="undefined"))
    assigned = pd.DataFrame(ds.entropy_rows(CASE, probabilities={"m": q}, expected_members=["m"], aggregation=None, region_labels=empty,
                                            region_labels_from="m", band_voxels=0, band_connectivity=None, empty_region=0.5))
    dis = pd.DataFrame(ds.disagreement_rows(CASE, signal="ensemble_disagreement", predictions={"a": empty, "b": empty},
                                            expected_members=["a", "b"], both_empty_pair="undefined"))

    def errors(df):
        i = ds.validate_signals(df)
        return set(i[(i.severity == "error") & (i.n > 0)].check)

    mismatch = "status disagrees with the policy in the configuration"
    keys = "configuration not of this implementation, or keys wrong for the signal"
    assert not errors(undefined) and not errors(assigned) and not errors(dis)
    refuse_cfg = json.dumps({**json.loads(undefined.config[0]), "empty_region": "refuse"}, sort_keys=True, separators=(",", ":"))
    assert mismatch in errors(undefined.assign(config=refuse_cfg))
    assert mismatch in errors(assigned.assign(value=0.25))
    many = json.dumps({**json.loads(undefined.config[0])}, sort_keys=True, separators=(",", ":"))
    assert mismatch in errors(undefined.assign(config=many, n_members=3, members="a;b;c"))  # aggregation None with three members
    assert keys in errors(undefined.assign(config="not json"))
    assert keys in errors(undefined.assign(config=dis.config[0]))
    assert keys in errors(dis.assign(config=dis.config[0].replace(ds.SIGNAL_IMPL_VERSION, "detector_signals.v0")))
    assert mismatch in errors(dis.assign(config=dis.config[0].replace('"undefined"', '"refuse"')))
