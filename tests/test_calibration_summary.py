"""Tests for the descriptive, unregistered region-wise calibration summary (work-plan item L-3; EVAL-1 Q5).

Synthetic arrays only; the case IDs are in the synthetic range. Every number is checked against a naive per-voxel reference.
"""

import ast
import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.eval import calibration_summary as cs
from ml.eval import metrics

CASE = "BraTS2021_90001"
EDGES5 = cs.equal_width_edges(5)


def softmax_case(shape=(6, 7, 8), seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 2.0, size=(4, *shape))
    probs = np.exp(logits) / np.exp(logits).sum(axis=0, keepdims=True)
    truth = rng.choice(np.array([0, 1, 2, 4]), size=shape, p=[0.5, 0.15, 0.2, 0.15]).astype(np.uint8)
    mask = rng.random(shape) < 0.8
    return probs.astype(np.float32), truth, mask


def naive_bins(probs, truth, mask, region, edges):
    """Per voxel, in plain Python: the reference for the bin sums."""
    labels = metrics.REGION_LABELS[region]
    channels = [{0: 0, 1: 1, 2: 2, 4: 3}[x] for x in labels]
    k = len(edges) - 1
    n, sp, so = [0] * k, [0.0] * k, [0] * k
    for idx in zip(*np.nonzero(mask)):
        p = min(max(sum(float(probs[(c, *idx)]) for c in channels), 0.0), 1.0)
        b = next(i for i in range(k) if edges[i] <= p < edges[i + 1]) if p < 1.0 else k - 1
        n[b] += 1
        sp[b] += p
        so[b] += int(truth[idx] in labels)
    return n, sp, so


def naive_ece(n, sp, so):
    total = sum(n)
    return sum((nb / total) * abs(sob / nb - spb / nb) for nb, spb, sob in zip(n, sp, so) if nb)


def rows_for(case_id=CASE, model_id="M0", seed=0, condition="clean", regions=metrics.REGIONS, edges=EDGES5, data_seed=0):
    probs, truth, mask = softmax_case(seed=data_seed)
    return cs.case_bin_rows(probs, truth, mask, edges=edges, regions=regions, case_id=case_id, model_id=model_id, seed=seed, condition=condition)


# -- the edges, the regions and the label mapping ---------------------------------------------------------------------------

def test_equal_width_edges_and_their_checks():
    assert cs.equal_width_edges(15)[0] == 0.0 and cs.equal_width_edges(15)[-1] == 1.0 and len(cs.equal_width_edges(15)) == 16
    assert cs.equal_width_edges(4) == (0.0, 0.25, 0.5, 0.75, 1.0)
    for bad in (0, -1, 2.0, True, None):
        with pytest.raises(cs.CalibrationConfigError):
            cs.equal_width_edges(bad)
    assert cs.check_edges([0, 0.3, 1]) == (0.0, 0.3, 1.0)
    for bad in (None, "0,1", [0.0], [0.1, 1.0], [0.0, 0.9], [0.0, 0.5, 0.5, 1.0], [0.0, 0.6, 0.4, 1.0], [0.0, float("nan"), 1.0], [0.0, "x", 1.0]):
        with pytest.raises(cs.CalibrationConfigError):
            cs.check_edges(bad)


def test_regions_are_explicit_distinct_and_known():
    assert cs.check_regions(["ET", "WT"]) == ("ET", "WT")
    for bad in (None, (), "WT", ["WT", "WT"], ["NCR"]):
        with pytest.raises(cs.CalibrationConfigError):
            cs.check_regions(bad)


def test_region_channels_follow_the_label_maps():
    from ml.train.data import LABEL_MAP_RAW_TO_INTERNAL

    assert cs.RAW_TO_INTERNAL == LABEL_MAP_RAW_TO_INTERNAL
    assert cs.REGION_CHANNELS == {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
    assert set(cs.REGION_CHANNELS) == set(metrics.REGIONS)


def test_undecided_choices_have_no_default():
    for fn, names in ((cs.bin_sums, {"region", "edges"}), (cs.case_bin_rows, {"edges", "regions", "case_id", "model_id", "seed", "condition"})):
        params = inspect.signature(fn).parameters
        assert all(params[n].kind is inspect.Parameter.KEYWORD_ONLY and params[n].default is inspect.Parameter.empty for n in names)
    probs, truth, mask = softmax_case()
    with pytest.raises(TypeError):
        cs.bin_sums(probs, truth, mask, region="WT")
    with pytest.raises(TypeError):
        cs.case_bin_rows(probs, truth, mask, edges=EDGES5, case_id=CASE, model_id="M0", seed=0, condition="clean")
    with pytest.raises(cs.CalibrationConfigError):
        cs.bin_sums(probs, truth, None, region="WT", edges=EDGES5)


# -- the bin sums and the ECE, against the naive reference ------------------------------------------------------------------

@pytest.mark.parametrize("region", metrics.REGIONS)
@pytest.mark.parametrize("edges", [cs.equal_width_edges(15), cs.equal_width_edges(1), (0.0, 0.05, 0.3, 0.31, 0.9, 1.0)])
def test_bin_sums_and_ece_equal_the_per_voxel_reference(region, edges):
    probs, truth, mask = softmax_case(seed=3)
    s = cs.bin_sums(probs, truth, mask, region=region, edges=edges)
    n, sp, so = naive_bins(probs, truth, mask, region, edges)
    assert s.n.tolist() == n and s.sum_outcome.tolist() == so and np.allclose(s.sum_probability, sp, rtol=0, atol=1e-9)
    assert s.n.sum() == mask.sum() and s.edges == tuple(edges) and s.region == region
    assert cs.ece_from_bin_sums(s.n, s.sum_probability, s.sum_outcome) == pytest.approx(naive_ece(n, sp, so), abs=1e-12)


def test_the_bin_rule_puts_an_edge_in_the_upper_bin_and_one_in_the_last():
    edges = (0.0, 0.25, 0.5, 0.75, 1.0)
    p = np.array([0.0, 0.25, 0.4999, 0.5, 0.75, 0.999, 1.0])
    assert cs.bin_index(p, edges).tolist() == [0, 1, 1, 2, 3, 3, 3]


def test_a_perfectly_calibrated_case_has_ece_zero_and_a_confident_wrong_one_has_ece_one():
    shape = (1, 1, 8)
    probs = np.zeros((4, *shape), dtype=np.float64)
    et = np.full(8, 0.125)
    probs[3, 0, 0] = et
    probs[0, 0, 0] = 1 - et
    truth = np.zeros(shape, dtype=np.uint8)
    truth[0, 0, 0] = 4  # one of eight voxels is ET, each with p_ET = 0.125
    mask = np.ones(shape, dtype=bool)
    s = cs.bin_sums(probs, truth, mask, region="ET", edges=cs.equal_width_edges(4))
    assert cs.ece_from_bin_sums(s.n, s.sum_probability, s.sum_outcome) == pytest.approx(0.0, abs=1e-15)
    wrong = np.zeros((4, *shape))
    wrong[3] = 1.0
    s = cs.bin_sums(wrong, np.zeros(shape, dtype=np.uint8), mask, region="ET", edges=cs.equal_width_edges(4))
    assert cs.ece_from_bin_sums(s.n, s.sum_probability, s.sum_outcome) == pytest.approx(1.0)


def test_only_voxels_inside_the_mask_count():
    probs, truth, mask = softmax_case(seed=5)
    before = cs.bin_sums(probs, truth, mask, region="WT", edges=EDGES5)
    probs2, truth2 = probs.copy(), truth.copy()
    probs2[:, ~mask] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)[:, None]
    truth2[~mask] = 4
    after = cs.bin_sums(probs2, truth2, mask, region="WT", edges=EDGES5)
    assert after.n.tolist() == before.n.tolist() and after.sum_outcome.tolist() == before.sum_outcome.tolist()
    assert np.array_equal(after.sum_probability, before.sum_probability)


def test_rounding_above_one_is_clipped_and_more_is_refused():
    shape = (1, 1, 2)
    probs = np.zeros((4, *shape))
    probs[1], probs[2], probs[3] = 0.5, 0.3, 0.2 + 5e-6  # WT sums to 1 + 5e-6: rounding
    probs[0] = 0.0
    mask = np.ones(shape, dtype=bool)
    s = cs.bin_sums(probs, np.full(shape, 2, dtype=np.uint8), mask, region="WT", edges=EDGES5)
    assert s.n.tolist() == [0, 0, 0, 0, 2] and s.sum_probability[-1] == 2.0
    probs[3] = 0.2 + 1e-4
    with pytest.raises(ValueError, match="outside"):
        cs.bin_sums(probs, np.full(shape, 2, dtype=np.uint8), mask, region="WT", edges=EDGES5)


@pytest.mark.parametrize("damage, message", [
    (lambda p, t, m: (p[:3], t, m), "shape"),
    (lambda p, t, m: (p.astype(np.int64), t, m), "floating"),
    (lambda p, t, m: (p, t[:-1], m), "spatial shape"),
    (lambda p, t, m: (p, t, m.astype(np.uint8)), "boolean"),
    (lambda p, t, m: (p, t, np.zeros_like(m)), "no voxel"),
    (lambda p, t, m: (p, np.where(t == 4, 3, t), m), "raw BraTS"),
    (lambda p, t, m: (np.where(np.arange(p.size).reshape(p.shape) == 0, np.nan, p), t, np.ones_like(m)), "non-finite"),
    (lambda p, t, m: (p * 2.0, t, m), "not a softmax"),
    (lambda p, t, m: (np.log(p), t, m), "not a softmax"),
])
def test_inputs_are_checked(damage, message):
    p, t, m = damage(*softmax_case(seed=7))
    with pytest.raises(ValueError, match=message):
        cs.bin_sums(p, t, m, region="TC", edges=EDGES5)


def test_a_negative_channel_is_refused_even_when_the_region_ignores_it():
    shape = (1, 1, 2)
    probs = np.zeros((4, *shape))
    probs[0], probs[2] = 1.2, -0.2  # sums to 1; ET's own channel is 0
    with pytest.raises(ValueError, match="not a softmax"):
        cs.bin_sums(probs, np.zeros(shape, dtype=np.uint8), np.ones(shape, dtype=bool), region="ET", edges=EDGES5)


def test_unknown_regions_and_bad_identities_are_refused():
    probs, truth, mask = softmax_case()
    with pytest.raises(cs.CalibrationConfigError):
        cs.bin_sums(probs, truth, mask, region="NCR", edges=EDGES5)
    for over in (dict(case_id=""), dict(model_id=None), dict(condition=3), dict(seed=True), dict(seed=1.0)):
        kw = dict(edges=EDGES5, regions=metrics.REGIONS, case_id=CASE, model_id="M0", seed=0, condition="clean") | over
        with pytest.raises(cs.CalibrationConfigError):
            cs.case_bin_rows(probs, truth, mask, **kw)


def test_ece_from_bin_sums_refuses_malformed_sums():
    assert cs.ece_from_bin_sums([2, 2], [0.5, 1.5], [0, 2]) == pytest.approx((0.5 + 0.5) / 4)
    for bad in (([], [], []), ([1, 2], [0.1], [0, 1]), ([0, 0], [0.0, 0.0], [0, 0]), ([-1, 3], [0.0, 1.0], [0, 1])):
        with pytest.raises(ValueError):
            cs.ece_from_bin_sums(*bad)


# -- the table and the per-case ECE ------------------------------------------------------------------------------------------

def table_of(*row_sets):
    return cs.bin_table([r for rows in row_sets for r in rows])


def test_rows_make_a_valid_table_and_the_per_case_ece_matches_the_reference():
    rows = rows_for() + rows_for(case_id="BraTS2021_90002", data_seed=1) + rows_for(model_id="M3", seed=2, data_seed=2)
    df = table_of(rows)
    assert tuple(df.columns) == cs.CALIBRATION_COLUMNS and len(df) == 3 * 3 * 5
    out = cs.per_case_ece(df)
    assert tuple(out.columns) == cs.ECE_COLUMNS and len(out) == 9 and set(out["label"]) == {cs.LABEL}
    probs, truth, mask = softmax_case(seed=1)
    ref = naive_ece(*naive_bins(probs, truth, mask, "TC", EDGES5))
    got = out[(out["case_id"] == "BraTS2021_90002") & (out["region"] == "TC")]
    assert len(got) == 1 and got["ece"].item() == pytest.approx(ref, abs=1e-12) and got["n_voxels"].item() == mask.sum()
    assert "descriptive" in cs.LABEL and "unregistered" in cs.LABEL


def test_the_table_survives_a_csv_round_trip(tmp_path):
    df = table_of(rows_for())
    path = tmp_path / "bins.csv"
    df.to_csv(path, index=False)
    back = pd.read_csv(path)
    cs.validate_bin_table(back)
    assert cs.per_case_ece(back)["ece"].tolist() == pytest.approx(cs.per_case_ece(df)["ece"].tolist(), abs=1e-15)


def _bump_first_et_bin(d):
    i = d.index[(d["region"] == "ET") & (d["bin"] == 0)][0]
    d.loc[i, "n_voxels"] = int(d.loc[i, "n_voxels"]) + 1  # still within the bin's bounds: lower is 0
    return d


def _over_upper(d):
    i = d.index[(d["region"] == "WT") & (d["bin"] == 0) & (d["n_voxels"] > 0)][0]
    d.loc[i, "sum_probability"] = 0.2 * int(d.loc[i, "n_voxels"]) + 1.0  # above the bin's upper bound; WT only grows
    return d


def _damaged(change):
    df = table_of(rows_for(), rows_for(case_id="BraTS2021_90002", data_seed=1))
    return change(df.copy())


def _set(df, mask, column, value):
    df.loc[mask, column] = value
    return df


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(columns=["bin_rule"]), "columns"),
    (lambda d: d.iloc[0:0], "empty"),
    (lambda d: _set(d, d.index[0], "n_voxels", np.nan), "missing"),
    (lambda d: _set(d, d.index[0], "bin_rule", "right-closed"), "bin rule"),
    (lambda d: _set(d, d.index[0], "impl_version", "calibration_summary.v0"), "implementation version"),
    (lambda d: _set(d, d.index[0], "region", "NCR"), "region"),
    (lambda d: _set(d.astype({"n_voxels": float}), d.index[0], "n_voxels", 2.5), "whole numbers"),
    (lambda d: _set(d, d.index[0], "sum_probability", np.inf), "finite"),
    (lambda d: pd.concat([d, d.iloc[[0]]], ignore_index=True), "repeats"),
    (lambda d: _set(d, d.index[0], "sum_outcome", -1), "negative"),
    (lambda d: _set(d, d.index[0], "sum_outcome", int(d.loc[d.index[0], "n_voxels"]) + 1), "more positive voxels"),
    (lambda d: _set(d, (d["bin"] == 4) & (d["n_voxels"] > 0), "sum_probability", 0.0), r"\[lower × n, upper × n\]"),
    (lambda d: d.drop(index=d.index[2]), "bins 0 to"),
    (lambda d: _set(d, d["bin"] == 1, "upper", 0.41), "contiguous"),
    (lambda d: _set(_set(d, (d["case_id"] == CASE) & (d["bin"] == 0), "upper", 0.1999),
                    (d["case_id"] == CASE) & (d["bin"] == 1), "lower", 0.1999), r"different bin edges|lower × n"),
    (lambda d: _bump_first_et_bin(d), "different voxels"),
    (lambda d: _over_upper(d), r"\[lower × n, upper × n\]"),
    (lambda d: _set(d, d["bin"] == 0, "lower", -0.1), "edges are invalid"),
])
def test_a_damaged_table_is_refused(change, message):
    with pytest.raises(cs.CalibrationTableError, match=message):
        cs.validate_bin_table(_damaged(change))


def test_et_tc_wt_nesting_is_checked_for_outcomes():
    df = table_of(rows_for())
    et = df["region"] == "ET"
    df.loc[et, "sum_outcome"] = df.loc[et, "n_voxels"]  # every ET voxel positive: more than TC, which lacks label 2
    with pytest.raises(cs.CalibrationTableError, match="ET exceeds its TC"):
        cs.validate_bin_table(df)


def test_et_tc_wt_nesting_is_checked_for_probabilities():
    probs, truth, mask = softmax_case(seed=11)
    probs[1] = 0.0  # no necrotic-core probability, so p_TC equals p_ET exactly
    probs /= probs.sum(axis=0, keepdims=True)
    truth[truth == 1] = 4
    df = cs.bin_table(cs.case_bin_rows(probs, truth, mask, edges=EDGES5, regions=("ET", "TC"), case_id=CASE, model_id="M0", seed=0,
                                       condition="clean"))
    cs.validate_bin_table(df)
    room = (df["region"] == "ET") & (df["upper"] * df["n_voxels"] - df["sum_probability"] > 0.05)
    df.loc[df.index[room][0], "sum_probability"] += 0.05  # within the bin's bounds, but ET's total now exceeds TC's
    with pytest.raises(cs.CalibrationTableError, match="ET exceeds its TC"):
        cs.validate_bin_table(df)


def test_the_per_case_ece_refuses_a_damaged_table():
    with pytest.raises(cs.CalibrationTableError):
        cs.per_case_ece(_damaged(lambda d: d.drop(index=d.index[2])))


def test_one_table_holds_one_binning():
    with pytest.raises(cs.CalibrationTableError, match="different bin edges"):
        table_of(rows_for(), rows_for(case_id="BraTS2021_90002", edges=(0.0, 0.1, 0.4, 0.6, 0.9, 1.0)))


def test_a_group_with_no_voxels_is_refused():
    df = table_of(rows_for(regions=("WT",)))
    df["n_voxels"], df["sum_outcome"], df["sum_probability"] = 0, 0, 0.0
    with pytest.raises(cs.CalibrationTableError, match="no voxel"):
        cs.validate_bin_table(df)


# -- isolation: descriptive, unregistered, wired into nothing ------------------------------------------------------------------

def test_the_module_is_wired_into_nothing_and_reads_no_register_or_file():
    source = Path(cs.__file__).read_text()
    imported = {n.module if isinstance(n, ast.ImportFrom) else a.name for n in ast.walk(ast.parse(source))
                if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [None])}
    imported |= {f"ml.eval.{a.name}" for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom) and n.module == "ml.eval" for a in n.names}
    assert imported <= {"__future__", "math", "dataclasses", "typing", "numpy", "pandas", "ml.eval", "ml.eval.metrics"}
    assert not any(word in source for word in ("open(", "read_csv", "to_csv", "Path(", "protocol"))
    root = Path(cs.__file__).resolve().parents[2]

    def imports_it(path):
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n, ast.Import) and any("calibration_summary" in a.name for a in n.names):
                return True
            if isinstance(n, ast.ImportFrom) and ("calibration_summary" in (n.module or "") or any(a.name == "calibration_summary" for a in n.names)):
                return True
        return False

    assert [p for p in (root / "ml").rglob("*.py") if p.name != "calibration_summary.py" and imports_it(p)] == []
    assert "DESCRIPTIVE ONLY, UNREGISTERED" in cs.__doc__


def test_no_case_id_appears_in_an_error_message():
    df = _damaged(lambda d: d.drop(index=d.index[2]))
    with pytest.raises(cs.CalibrationTableError) as info:
        cs.validate_bin_table(df)
    assert "BraTS" not in str(info.value)
    assert math.isfinite(cs.PROBABILITY_TOLERANCE)
