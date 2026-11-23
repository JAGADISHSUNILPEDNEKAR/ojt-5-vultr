"""H3's case-level detector scores (DD-12 Set A, REG-12 P1). Synthetic arrays only."""
import math

import numpy as np
import pandas as pd
import pytest

from ml.eval import detector_signals as ds
from ml.eval import h3_signals as h

CASE = {"case_id": "SYN-0001", "cohort": "synthetic", "condition_id": "clean"}
SHAPE = (10, 10, 10)


def _probs(seed=0):
    p = np.random.default_rng(seed).dirichlet(np.ones(4), size=SHAPE).astype(np.float64)
    return np.moveaxis(p, -1, 0)


def _labels_from(probs):
    return np.array([0, 1, 2, 4], dtype=np.uint8)[np.argmax(probs, axis=0)]


def _box(lo, hi, label=4, base=None):
    out = np.zeros(SHAPE, dtype=np.uint8) if base is None else base.copy()
    out[lo:hi, lo:hi, lo:hi] = label
    return out


def test_entropy_is_the_mean_inside_the_predicted_wt():
    probs = _probs()
    labels = _labels_from(probs)
    wt = labels > 0
    expected = ds.voxel_entropy(probs)[wt].mean()
    value, status = h.entropy_score(CASE, probs, labels, np.ones(SHAPE, bool))
    assert status == h.STATUS_OK and value == pytest.approx(expected)


def test_an_empty_predicted_wt_falls_back_to_the_brain_mask():
    probs = np.zeros((4, *SHAPE)); probs[0] = 0.7; probs[1:] = 0.1  # argmax background everywhere
    brain = np.zeros(SHAPE, bool); brain[2:8, 2:8, 2:8] = True
    value, status = h.entropy_score(CASE, probs, np.zeros(SHAPE, np.uint8), brain)
    assert status == h.STATUS_BRAIN_FALLBACK and value == pytest.approx(ds.voxel_entropy(probs)[brain].mean())
    with pytest.raises(ds.SignalUndefined):
        h.entropy_score(CASE, probs, np.zeros(SHAPE, np.uint8), np.zeros(SHAPE, bool))


def test_disagreement_is_the_maximum_over_et_and_tc_and_both_empty_pairs_agree():
    same = {f"p{i}": _box(2, 6) for i in range(8)}
    assert h.disagreement_score(CASE, "tta_disagreement", same) == 0.0
    empty = {f"p{i}": np.zeros(SHAPE, np.uint8) for i in range(8)}
    assert h.disagreement_score(CASE, "tta_disagreement", empty) == 0.0  # every pair both-empty: Dice 1
    # ET disagrees strongly between two seeds; TC (labels 1 and 4) much less
    core = _box(1, 9, label=1)
    a, b, c = _box(2, 5, base=core), _box(5, 8, base=core), _box(2, 5, base=core)
    rows = ds.disagreement_rows(CASE, signal="ensemble_disagreement", predictions={"s0": a, "s1": b, "s2": c},
                                expected_members=["s0", "s1", "s2"], both_empty_pair=1.0)
    by = {r["region"]: r["value"] for r in rows}
    assert by["ET"] > by["TC"]
    assert h.disagreement_score(CASE, "ensemble_disagreement", {"s0": a, "s1": b, "s2": c}) == pytest.approx(max(by["ET"], by["TC"]))


def test_the_tc_volume_cv_uses_the_population_sd_and_its_maximum_is_root_seven():
    passes = {f"p{i}": _box(0, i + 1, label=1) for i in range(8)}
    vols = np.array([(i + 1) ** 3 for i in range(8)], float)
    assert h.tc_volume_cv(passes) == pytest.approx(vols.std(ddof=0) / vols.mean())
    one = {f"p{i}": (_box(0, 5, label=1) if i == 0 else np.zeros(SHAPE, np.uint8)) for i in range(8)}
    assert h.tc_volume_cv(one) == pytest.approx(math.sqrt(7)) == pytest.approx(h.LEAST_CONFIDENT["tta_volume_variance"])
    assert h.tc_volume_cv({f"p{i}": np.zeros(SHAPE, np.uint8) for i in range(8)}) == 0.0
    with pytest.raises(ValueError):
        h.tc_volume_cv({"p0": _box(0, 3)})


def _scores(**failed):
    probs = _probs()
    labels = _labels_from(probs)
    kw = dict(identity_probs=probs, identity_labels=labels, brain=np.ones(SHAPE, bool),
              tta_labels={f"p{i}": labels for i in range(8)}, seed_labels={f"s{i}": labels for i in range(3)},
              identity_failed=False, tta_failed=False, seeds_failed=False)
    kw.update(failed)
    return h.case_scores(CASE, **kw)


def test_failures_take_the_least_confident_value_only_where_they_apply():
    ok = _scores()
    assert all(st == h.STATUS_OK for _, st in ok.values()) and ok["tta_disagreement"][0] == ok["ensemble_disagreement"][0] == 0.0
    all_failed = _scores(identity_failed=True)
    assert all_failed == {d: (h.LEAST_CONFIDENT[d], h.STATUS_FAILED) for d in h.DETECTORS}
    tta = _scores(tta_failed=True)
    assert {d for d, (_, st) in tta.items() if st == h.STATUS_FAILED} == {"tta_disagreement", "tta_volume_variance"}
    seeds = _scores(seeds_failed=True)
    assert {d for d, (_, st) in seeds.items() if st == h.STATUS_FAILED} == {"ensemble_disagreement"}
    with pytest.raises(ValueError):
        h.case_scores(CASE, identity_probs=_probs(), identity_labels=_labels_from(_probs()), brain=np.ones(SHAPE, bool),
                      tta_labels={"p0": _labels_from(_probs())}, seed_labels={}, identity_failed=False, tta_failed=False, seeds_failed=True)


def test_score_rows_have_the_detector_columns_and_the_validator_catches_bad_tables():
    rows = h.score_rows(CASE, _scores(), model_id="M0", seed=0, source_file="$DATA_ROOT/x", source_sha256="0" * 64)
    df = pd.DataFrame(rows)
    assert list(df.columns) == h.SCORE_COLUMNS and h.validate_scores(df) == []
    assert "duplicate (case, model, seed, condition, detector) rows" in h.validate_scores(pd.concat([df, df.iloc[:1]]))
    assert "entropy score outside [0, 1.38629]" in h.validate_scores(df.assign(score=np.where(df.detector == "entropy", 2.0, df.score)))
    bad = df.assign(status=np.where(df.detector == "tta_disagreement", h.STATUS_FAILED, df.status))
    assert "tta_disagreement: a failed case-condition not at the least confident value" in h.validate_scores(bad)
    assert "brain-mask fallback outside entropy" in h.validate_scores(df.assign(status=h.STATUS_BRAIN_FALLBACK))
    assert "non-finite score" in h.validate_scores(df.assign(score=np.nan))


def test_the_fallback_uses_only_the_brain_mask():
    probs = np.zeros((4, *SHAPE)); probs[0] = 0.97; probs[1:] = 0.01  # confident background outside the brain
    brain = np.zeros(SHAPE, bool); brain[3:7, 3:7, 3:7] = True
    probs[:, brain] = np.array([0.4, 0.2, 0.2, 0.2])[:, None]  # uncertain, still background, inside it
    value, status = h.entropy_score(CASE, probs, np.zeros(SHAPE, np.uint8), brain)
    inside = ds.voxel_entropy(probs)[brain].mean()
    assert status == h.STATUS_BRAIN_FALLBACK and value == pytest.approx(inside) and value > ds.voxel_entropy(probs).mean() + 0.1


def test_tc_alone_can_set_the_score_and_wt_never_does():
    edema = _box(0, 10, label=2)
    a = _box(2, 4, base=_box(2, 8, label=1, base=edema))   # same ET (2:4), very different necrotic core
    b = _box(2, 4, base=_box(2, 4, label=1, base=edema))
    c = _box(2, 4, base=_box(2, 8, label=1, base=edema))
    rows = ds.disagreement_rows(CASE, signal="ensemble_disagreement", predictions={"s0": a, "s1": b, "s2": c},
                                expected_members=["s0", "s1", "s2"], both_empty_pair=1.0)
    by = {r["region"]: r["value"] for r in rows}
    assert by["ET"] == 0.0 and by["TC"] > 0.3 and by["WT"] == 0.0
    assert h.disagreement_score(CASE, "ensemble_disagreement", {"s0": a, "s1": b, "s2": c}) == pytest.approx(by["TC"])


def test_the_ensemble_needs_exactly_three_seeds():
    probs = _probs(); labels = _labels_from(probs)
    with pytest.raises(ValueError, match="exactly 3 seeds"):
        h.case_scores(CASE, identity_probs=probs, identity_labels=labels, brain=np.ones(SHAPE, bool),
                      tta_labels={f"p{i}": labels for i in range(8)}, seed_labels={"s0": labels, "s1": labels},
                      identity_failed=False, tta_failed=False, seeds_failed=False)
