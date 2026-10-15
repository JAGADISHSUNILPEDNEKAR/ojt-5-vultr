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
    CALIBRATION_PATIENTS,
    CALIBRATION_SUPPORT_NOTE,
    LARGEST_BIN_N,
    MIN_PATIENTS_FOR_A_RATE,
    OPERATING_POINT,
    calibration_artifact_bins,
    calibration_bin_for,
    reliability_for,
    support_for,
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
    assert info.reliability.calibration_bin.n == 49


def test_a_record_with_no_per_seed_data_still_reports_the_bin():
    info = build_who_grade_info(_grade(0.78, "4", None), None)

    assert info.reliability.status == "decisive"
    assert info.reliability.seed_agreement is None
    assert info.reliability.calibration_bin.observed == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [None, "x", -1.0, 2.0])
def test_an_unreadable_probability_is_unknown_not_decisive(bad):
    r = reliability_for(bad, "4", UNANIMOUS_SEEDS)

    assert r["status"] == "unknown"


def test_a_malformed_per_model_entry_is_skipped_not_fatal():
    r = reliability_for(0.5176, "4", [{"seed": 1}, "nonsense", SSA_00040_SEEDS[0]])

    assert r["status"] in {"decisive", "unresolved"}


# ── Evidential support for the probability (target.md item 1) ───────────────
#
# The grade probability was always shown; how much evaluation data stands
# behind a probability of that size was not. These pin the half that makes the
# number readable: the count, the tier, and the words — and in particular that
# an empty bin can never leave the server as a percentage.


def test_the_shipped_bins_match_the_committed_calibration_artifact():
    """The bin table is a copy, so it is a copy that cannot drift.

    `docs/` is not in the deployment image, so the table ships as a Python
    constant rather than a read of the artifact. This is what keeps the two
    honest: every bound, count, mean and observed rate is asserted against
    `docs/grade_resnet18_roi_v2_calibration.json`.
    """
    artifact = calibration_artifact_bins()
    assert artifact is not None, (
        "docs/grade_resnet18_roi_v2_calibration.json must be committed"
    )
    assert len(artifact) == len(CALIBRATION_BINS)

    for shipped, stored in zip(CALIBRATION_BINS, artifact):
        assert shipped["lower"] == pytest.approx(stored["lower"], abs=5e-4)
        assert shipped["upper"] == pytest.approx(stored["upper"], abs=5e-4)
        assert shipped["n"] == stored["n"]
        if stored["predicted"] is None:
            assert shipped["predicted"] is None
        else:
            assert shipped["predicted"] == pytest.approx(stored["predicted"], abs=5e-4)
        if stored["observed"] is None:
            assert shipped["observed"] is None
        else:
            assert shipped["observed"] == pytest.approx(stored["observed"], abs=5e-4)


def test_the_cohort_size_is_the_sum_of_the_bins():
    """75 patients, derived rather than restated: a count beside a bin and the
    cohort it is a fraction of cannot disagree."""
    assert CALIBRATION_PATIENTS == 75
    assert CALIBRATION_PATIENTS == sum(entry["n"] for entry in CALIBRATION_BINS)


def test_an_empty_bin_is_stated_in_words_and_never_as_a_percentage():
    """The acceptance condition for item 1. p = 0.5176 — the real Africa case —
    lands in the one bin with no patients, and the 0.5 threshold hides it."""
    bin_ = calibration_bin_for(0.5176)

    assert bin_["support"] == "none"
    assert bin_["n"] == 0
    assert bin_["observed_patients"] is None
    assert "no evaluation patients in this probability band" in (
        bin_["support_statement"].lower()
    )
    # The band's own bounds are percentages of probability and belong here.
    # What must not appear is a RATE: no observed fraction, no "x% were grade
    # 4", from zero patients.
    assert "grade 4" not in bin_["support_statement"]
    assert "has not been measured" in bin_["support_statement"]


def test_a_thinly_populated_bin_says_so_in_words():
    """n = 6 and observed 0.5 is three patients. The rate is shown, and so is
    what a single patient is worth in it."""
    bin_ = calibration_bin_for(0.757)

    assert bin_["support"] == "thin"
    assert bin_["n"] == 6
    assert bin_["observed_patients"] == 3
    assert "3 of 6 evaluation patients" in bin_["support_statement"]
    assert "not an accuracy for this band" in bin_["support_statement"]


def test_a_bin_of_one_is_not_phrased_as_a_fraction():
    bin_ = calibration_bin_for(0.45)

    assert bin_["n"] == 1
    assert "1 of 1" not in bin_["support_statement"]
    assert "single patient is the whole band" in bin_["support_statement"]


def test_a_measured_bin_reports_its_count_and_its_rate():
    bin_ = calibration_bin_for(0.9982)

    assert bin_["support"] == "measured"
    assert bin_["observed_patients"] == 47
    assert "47 of 49 evaluation patients" in bin_["support_statement"]
    assert "96%" in bin_["support_statement"]


def test_only_the_two_top_bins_clear_the_bar_for_a_rate():
    """Where the thin/measured line falls is a claim in itself, so it is pinned.
    Everything below 0.8 is a handful of patients."""
    measured = [
        (entry["lower"], entry["upper"])
        for entry in CALIBRATION_BINS
        if support_for(entry["n"]) == "measured"
    ]

    assert measured == [(0.8, 0.9), (0.9, 1.0)]
    assert MIN_PATIENTS_FOR_A_RATE == 10


@pytest.mark.parametrize(
    "n,expected",
    [(0, "none"), (-1, "none"), (None, "none"), (True, "none"), (1, "thin"),
     (9, "thin"), (10, "measured"), (49, "measured")],
)
def test_the_support_tier_of_a_count(n, expected):
    assert support_for(n) == expected


def test_the_support_bar_is_a_fraction_of_the_best_populated_bin():
    """A width to draw, not a statistic. Scaled to the top bin so the reader
    sees this band against the best this model has."""
    assert calibration_bin_for(0.9982)["support_bar"] == pytest.approx(1.0)
    assert calibration_bin_for(0.5176)["support_bar"] == pytest.approx(0.0)
    assert calibration_bin_for(0.85)["support_bar"] == pytest.approx(10 / LARGEST_BIN_N, abs=1e-4)

    for entry in CALIBRATION_BINS:
        bar = calibration_bin_for((entry["lower"] + entry["upper"]) / 2)["support_bar"]
        assert 0.0 <= bar <= 1.0


def test_the_note_ships_with_the_readout_from_the_servers_own_copy():
    """Rendered by the client rather than written there, exactly as
    CORRECTION_NOTE is, so the two cannot drift."""
    r = reliability_for(0.5176, "4", SSA_00040_SEEDS)

    assert r["calibration_note"] == CALIBRATION_SUPPORT_NOTE
    assert r["calibration_patients"] == CALIBRATION_PATIENTS
    assert "has not been measured" in CALIBRATION_SUPPORT_NOTE
    assert "it is unverified" in CALIBRATION_SUPPORT_NOTE
    assert "was not evaluated on" in CALIBRATION_SUPPORT_NOTE


def test_the_note_does_not_call_the_probability_a_confidence():
    """The banned feature is a confidence badge (target.md §6.2). This item is
    its inverse and must not acquire its vocabulary."""
    assert "confiden" not in CALIBRATION_SUPPORT_NOTE.lower()


def test_the_support_block_reaches_the_api_shape():
    info = build_who_grade_info(_grade(0.5176, "4", SSA_00040_SEEDS), None)

    assert info.reliability.calibration_bin.support == "none"
    assert info.reliability.calibration_bin.support_bar == 0.0
    assert info.reliability.calibration_note == CALIBRATION_SUPPORT_NOTE
    assert info.reliability.calibration_patients == 75
    # And still never touches the locked output.
    assert info.probability_grade_4 == pytest.approx(0.5176)
    assert info.grade_group == "4"
