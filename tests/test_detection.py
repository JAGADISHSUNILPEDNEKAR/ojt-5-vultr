"""Hand-computed checks for ml.eval.detection (RRD FD-02 to FD-08)."""

import math

import numpy as np
import pandas as pd
import pytest

from ml.eval import detection as d
from ml.eval.metrics import TAG_BOTH_EMPTY, TAG_OK, TAG_PRED_EMPTY, TAG_REF_EMPTY


@pytest.mark.parametrize(
    "dice, tag, threshold, expected",
    [
        (0.49, TAG_OK, 0.5, True),
        (0.50, TAG_OK, 0.5, False),
        (0.40, TAG_OK, 0.3, False),
        (0.65, TAG_OK, 0.7, True),
        (1.0, TAG_BOTH_EMPTY, 0.7, False),
        (0.0, TAG_REF_EMPTY, 0.3, True),   # empty reference ET, ET predicted (FD-03)
        (0.0, TAG_PRED_EMPTY, 0.3, True),
        (0.0, d.LEGACY_ONE_SIDED_TAG, 0.5, True),
    ],
)
def test_region_failure_rule(dice, tag, threshold, expected):
    assert d.region_failed(dice, tag, threshold) is expected


def test_unknown_tag_and_nan_dice_are_errors():
    with pytest.raises(ValueError, match="unknown"):
        d.region_failed(0.9, "mystery", 0.5)
    with pytest.raises(ValueError, match="finite"):
        d.region_failed(math.nan, TAG_OK, 0.5)


def test_failure_table_uses_et_or_tc():
    rows = []
    for case, (et, et_tag, tc) in {
        "a": (0.9, TAG_OK, 0.9),
        "b": (0.4, TAG_OK, 0.9),            # ET failure
        "c": (0.9, TAG_OK, 0.3),            # TC failure
        "d": (1.0, TAG_BOTH_EMPTY, 0.9),    # no ET anywhere: fine
        "e": (0.0, TAG_REF_EMPTY, 0.9),     # ET predicted with no reference ET
    }.items():
        rows += [
            {"case_id": case, "model_id": "M0", "seed": 0, "condition_id": "clean", "region": "ET", "dice": et, "dice_tag": et_tag},
            {"case_id": case, "model_id": "M0", "seed": 0, "condition_id": "clean", "region": "TC", "dice": tc, "dice_tag": TAG_OK},
        ]
    table = d.failure_table(pd.DataFrame(rows), 0.5).set_index("case_id")
    assert table["failed"].to_dict() == {"a": False, "b": True, "c": True, "d": False, "e": True}


def test_failure_table_refuses_missing_regions():
    frame = pd.DataFrame([{"case_id": "a", "region": "ET", "dice": 0.9, "dice_tag": TAG_OK}])
    with pytest.raises(ValueError, match="lack"):
        d.failure_table(frame, 0.5)


def test_aurc_hand_example():
    risk = [0.1, 0.5, 0.2, 0.9]
    confidence = [0.9, 0.2, 0.8, 0.1]
    # most confident first: risks 0.1, 0.2, 0.5, 0.9 -> selective risks 0.1, 0.15, 0.8/3, 0.425
    coverage, selective = d.risk_coverage_curve(risk, confidence)
    assert coverage.tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert selective.tolist() == pytest.approx([0.1, 0.15, 0.8 / 3, 0.425])
    assert d.aurc(risk, confidence) == pytest.approx((0.1 + 0.15 + 0.8 / 3 + 0.425) / 4)


def test_ties_are_averaged_not_order_dependent():
    risk = np.array([0.0, 1.0, 0.0, 1.0])
    conf = np.ones(4)
    assert d.aurc(risk, conf) == pytest.approx(0.5)
    assert d.aurc(risk[::-1], conf) == pytest.approx(0.5)


def test_perfect_ranking_beats_reversed_ranking():
    risk = np.linspace(0, 1, 20)
    assert d.aurc(risk, -risk) < d.aurc(risk, risk)


def test_selective_dice_at_coverage():
    dice = [0.9, 0.5, 0.8, 0.1]
    conf = [0.9, 0.2, 0.8, 0.1]
    assert d.selective_dice(dice, conf, 0.5) == pytest.approx(0.85)
    assert d.selective_dice(dice, conf, 0.75) == pytest.approx((0.9 + 0.8 + 0.5) / 3)
    # ceil(0.8 * 4) = 4: 80% coverage of 4 cases keeps all of them.
    assert d.selective_dice(dice, conf, 0.8) == pytest.approx(np.mean(dice))


def test_auroc_withheld_below_min_positives():
    labels = [True] * 4 + [False] * 30
    scores = np.linspace(0, 1, 34)[::-1]
    out = d.auroc_with_rule(labels, scores)
    assert out["auroc"] is None and out["status"].startswith("withheld") and out["n_pos"] == 4
    out = d.auroc_with_rule([True] * 10 + [False] * 10, np.r_[np.ones(10), np.zeros(10)])
    assert out["auroc"] == pytest.approx(1.0) and out["status"] == "ok"
    assert d.auroc_with_rule([False] * 5, np.zeros(5))["status"].startswith("undefined")


def test_threshold_fitting_only_on_validation():
    scores, labels = np.r_[np.zeros(5), np.ones(5)], np.r_[np.zeros(5, bool), np.ones(5, bool)]
    assert d.fit_threshold_youden(scores, labels, split="val") == pytest.approx(1.0)
    for split in ("test", "external", "train"):
        with pytest.raises(PermissionError):
            d.fit_threshold_youden(scores, labels, split=split)
