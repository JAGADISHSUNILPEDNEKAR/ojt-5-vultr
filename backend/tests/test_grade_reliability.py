"""The grade's reliability block, and the defect it exists to catch.

`BraTS-SSA-00040` produced mean 0.5176 from seeds 0.4106 / 0.7762 / 0.3660 —
two of three ensemble members predict grade 2-3 — and the panel rendered
"WHO CNS Grade 4" in the same type it uses for 0.9989. These tests pin that a
split ensemble is reported as split, that the probability's measured worth is
carried with it, and that none of it ever edits the grade.
"""

from __future__ import annotations

import pytest

from app.inference.grade.reliability import (
    CALIBRATION_BINS,
    OPERATING_POINT,
    calibration_bin_for,
    reliability_for,
)
from app.services.result_service import build_who_grade_info

SSA_00040_SEEDS = [
    {"seed": 20240517, "probability_grade_4": 0.4106},
    {"seed": 20240518, "probability_grade_4": 0.7762},
    {"seed": 20240519, "probability_grade_4": 0.3660},
]
UNANIMOUS_SEEDS = [
    {"seed": 20240517, "probability_grade_4": 1.0},
    {"seed": 20240518, "probability_grade_4": 1.0},
    {"seed": 20240519, "probability_grade_4": 0.9946},
]


def _grade(probability: float, group: str, per_model: list | None) -> dict:
    return {
        "status": "completed",
        "grade_group": group,
        "classification": f"WHO CNS Grade {group}",
        "probability_grade_4": probability,
        "probability_grade_2_3": 1 - probability,
        "threshold": 0.5,
        "provenance": {"per_model": per_model} if per_model else {},
    }


# ── Seed agreement ──────────────────────────────────────────────────────────


def test_a_split_ensemble_is_reported_as_unresolved():
    r = reliability_for(0.5176, "4", SSA_00040_SEEDS)

    assert r["status"] == "unresolved"
    assert r["seed_agreement"]["unanimous"] is False
    assert r["seed_agreement"]["below_threshold"] == 2
    assert "2 of 3 predict grade 2-3" in r["message"]


def test_a_unanimous_ensemble_is_decisive():
    r = reliability_for(0.9982, "4", UNANIMOUS_SEEDS)

    assert r["status"] == "decisive"
    assert r["seed_agreement"]["unanimous"] is True


def test_the_split_is_detected_from_the_seeds_not_from_the_mean():
    """A mean far from the threshold can still hide a split member, and a mean
    near it can still be unanimous. The signal is the members, not the mean."""
    near_but_unanimous = [
        {"seed": 1, "probability_grade_4": 0.51},
        {"seed": 2, "probability_grade_4": 0.52},
        {"seed": 3, "probability_grade_4": 0.53},
    ]
    assert reliability_for(0.52, "4", near_but_unanimous)["status"] == "decisive"

    far_but_split = [
        {"seed": 1, "probability_grade_4": 0.99},
        {"seed": 2, "probability_grade_4": 0.99},
        {"seed": 3, "probability_grade_4": 0.30},
    ]
    assert reliability_for(0.76, "4", far_but_split)["status"] == "unresolved"


def test_a_lower_grade_call_names_grade_4_as_the_other_side():
    split = [
        {"seed": 1, "probability_grade_4": 0.10},
        {"seed": 2, "probability_grade_4": 0.80},
        {"seed": 3, "probability_grade_4": 0.20},
    ]
    r = reliability_for(0.3667, "2-3", split)

    assert r["status"] == "unresolved"
    assert "predict grade 4" in r["message"]


# ── Calibration bins ────────────────────────────────────────────────────────


def test_the_empty_bin_is_reported_as_never_measured():
    """0.5-0.6 holds no calibration patients, which is exactly where the two
    Africa studies landed. An empty bin must not read as a good one."""
    assert calibration_bin_for(0.5176)["n"] == 0
    assert calibration_bin_for(0.5176)["observed"] is None


def test_the_reliable_bin_reports_its_observed_rate():
    top = calibration_bin_for(0.9982)

    assert top["n"] == 49
    assert top["observed"] == pytest.approx(0.959)


def test_a_probability_of_exactly_one_lands_in_a_bin():
    assert calibration_bin_for(1.0) is not None


@pytest.mark.parametrize("bad", [None, "0.5", -0.1, 1.1, float("nan")])
def test_an_unusable_probability_yields_no_bin(bad):
    assert calibration_bin_for(bad) is None


def test_the_bins_are_contiguous_and_carry_their_sample_size():
    for previous, entry in zip(CALIBRATION_BINS, CALIBRATION_BINS[1:]):
        assert entry["lower"] == pytest.approx(previous["upper"])
        assert "n" in entry


# ── The operating point ─────────────────────────────────────────────────────


def test_the_operating_point_states_the_grade_4_bias():
    assert OPERATING_POINT["specificity_grade_2_3"] == pytest.approx(0.4737)
    assert OPERATING_POINT["predicted_grade_4_rate"] == pytest.approx(87 / 98)
    assert "majority answer" in OPERATING_POINT["summary"]


# ── Nothing it touches ──────────────────────────────────────────────────────


def test_reliability_never_edits_the_grade():
    info = build_who_grade_info(_grade(0.5176, "4", SSA_00040_SEEDS), None)

    assert info.reliability.status == "unresolved"
    # The locked output is untouched: the mean is still the mean.
    assert info.grade_group == "4"
    assert info.probability_grade_4 == pytest.approx(0.5176)
    assert info.classification == "WHO CNS Grade 4"
    assert info.status == "completed"


def test_a_result_stored_before_this_field_existed_gains_it():
    info = build_who_grade_info(_grade(0.9982, "4", UNANIMOUS_SEEDS), None)

    assert info.reliability is not None
    assert info.reliability.calibration_bin["n"] == 49


def test_a_record_with_no_per_seed_data_still_reports_the_bin():
    info = build_who_grade_info(_grade(0.78, "4", None), None)

    assert info.reliability.status == "decisive"
    assert info.reliability.seed_agreement is None
    assert info.reliability.calibration_bin["observed"] == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [None, "x", -1.0, 2.0])
def test_an_unreadable_probability_is_unknown_not_decisive(bad):
    r = reliability_for(bad, "4", UNANIMOUS_SEEDS)

    assert r["status"] == "unknown"


def test_a_malformed_per_model_entry_is_skipped_not_fatal():
    r = reliability_for(0.5176, "4", [{"seed": 1}, "nonsense", SSA_00040_SEEDS[0]])

    assert r["status"] in {"decisive", "unresolved"}
