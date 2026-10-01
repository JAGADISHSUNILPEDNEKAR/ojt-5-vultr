"""Tests for the Phase 25 exploratory 3-class WHO-grade experiment.

What this file asserts
----------------------
The **protocol**, not the performance — the same division as
``test_grade_roi_v2.py``, for the same reason: nothing here has the UCSF-PDGM
package, the SSD or a trained checkpoint, and a test that checked accuracy
would be checking a number this file cannot produce.

Phase 25 merges train and validation into one cross-validation cohort, which
removes a guard the earlier phases relied on (``val`` being untouchable) and
makes two new mistakes possible. Both are covered here:

- the frozen **test** split must still be unreachable, and the widened
  ``allowed_splits`` on ``channel_statistics`` must not have widened far enough
  to admit it;
- the out-of-fold estimate must stay honest — no epoch chosen on the data it is
  measured on, class weights fitted per fold rather than cohort-wide, and every
  patient scored exactly once by a model that did not train on it.

The decision rule of pre-registration §7.3 is also tested directly, because it
is the one piece of logic that decides what reaches a user.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("torch", reason="Phase 25 needs PyTorch")
pytest.importorskip("torchvision", reason="Phase 25 needs torchvision")

from training.grade import cnn_data, three_class  # noqa: E402
# Aliased on import: pytest tries to collect any module-level name starting
# with "Test" as a test class and warns when it cannot.
from training.grade.features import (  # noqa: E402
    TestSplitAccessError as SplitAccessError,
)


# ── The pre-registration, as code ───────────────────────────────────────────


def test_the_preregistration_exists_and_is_binding():
    text = (DOCS_DIR / "grade_3class_exploratory_preregistration.md").read_text()

    assert "Status: binding" in text
    assert "EXPLORATORY, and permanently so" in text


def test_the_constants_match_the_preregistration():
    assert three_class.CV_FOLDS == 5
    assert three_class.REPEAT_SEEDS == (20240517, 20240518, 20240519)
    assert three_class.REPORTED_EPOCH == 8
    assert three_class.EPOCH_BUDGET == 15
    assert three_class.CONTEXT_FACTOR == 1.75
    assert three_class.GRADES == (2, 3, 4)
    assert three_class.EXPECTED_DEVELOPMENT_PATIENTS == 397
    assert three_class.EXPECTED_BY_GRADE == {2: 45, 3: 35, 4: 317}


def test_the_development_splits_do_not_include_test():
    assert "test" not in three_class.DEVELOPMENT_SPLITS


# ── The frozen split stays frozen ───────────────────────────────────────────


def test_channel_statistics_still_refuse_the_test_split_outright():
    """The widened ``allowed_splits`` must not be wide enough to admit test.

    Phase 25 opened this parameter so a fold of train+val patients could fit
    its own statistics. The refusal that matters is the one that cannot be
    passed around: naming ``test`` fails regardless of what the records hold.
    """
    with pytest.raises(cnn_data.CacheError, match="never be fitted on"):
        cnn_data.channel_statistics({}, [], allowed_splits=("train", "test"))


def test_channel_statistics_default_is_unchanged_for_every_earlier_caller():
    default = inspect.signature(cnn_data.channel_statistics).parameters[
        "allowed_splits"
    ].default

    assert default == ("train",)


def test_loading_records_refuses_anything_outside_the_development_splits(monkeypatch):
    """A record list carrying a test row stops the phase rather than training on it."""
    monkeypatch.setattr(
        three_class,
        "load_patient_index",
        lambda *a, **k: [
            {"patient_id": "P1", "dataset_split": "test", "original_who_grade": 4},
        ],
    )

    with pytest.raises(SplitAccessError):
        three_class.load_development_records(Path("m.csv"), Path("c"))


@pytest.mark.parametrize(
    "records, match",
    [
        ([], "expected 397 development patients"),
        (
            [{"patient_id": f"P{i}", "dataset_split": "train", "original_who_grade": 4}
             for i in range(397)],
            "is not the pre-registered",
        ),
    ],
)
def test_a_cohort_that_is_not_the_preregistered_one_stops_the_phase(
    monkeypatch, records, match
):
    """A mis-pointed cache would otherwise produce plausible numbers for the
    wrong population, which is the failure nobody notices."""
    monkeypatch.setattr(three_class, "load_patient_index", lambda *a, **k: records)

    with pytest.raises(three_class.ExperimentError, match=match):
        three_class.load_development_records(Path("m.csv"), Path("c"))


def test_cross_validation_refuses_records_from_outside_the_cohort():
    records = [
        {"patient_id": "P1", "dataset_split": "test", "original_who_grade": 2},
    ]

    with pytest.raises(three_class.ExperimentError, match="cross-validation must run on"):
        three_class.cv_folds(records, seed=1)


# ── The out-of-fold estimate stays honest ───────────────────────────────────


def _cohort(n_by_grade=(45, 35, 317)):
    records, index = [], 0
    for grade, count in zip(three_class.GRADES, n_by_grade):
        for _ in range(count):
            records.append(
                {
                    "patient_id": f"P{index:04d}",
                    "study_id": f"S{index:04d}",
                    "dataset_split": "train" if index % 4 else "val",
                    "original_who_grade": grade,
                }
            )
            index += 1
    return records


def test_every_patient_is_held_out_exactly_once_per_repeat():
    """The defining property of a CV estimate: one out-of-fold score each."""
    records = _cohort()
    folds = three_class.cv_folds(records, seed=three_class.REPEAT_SEEDS[0])

    held_out = [i for _, evaluation in folds for i in evaluation]

    assert sorted(held_out) == list(range(len(records)))
    assert len(folds) == three_class.CV_FOLDS


def test_a_fold_never_trains_on_a_patient_it_scores():
    for train_positions, eval_positions in three_class.cv_folds(_cohort(), seed=1):
        assert set(train_positions).isdisjoint(eval_positions)


def test_folds_are_stratified_on_the_three_class_grade_not_the_binary_one():
    """With 35 grade-3 patients, binary stratification would let one fold take
    10 and another 2, and the fold spread would then measure the partition."""
    records = _cohort()

    for _, eval_positions in three_class.cv_folds(records, seed=1):
        grade_3 = sum(
            1 for i in eval_positions if records[i]["original_who_grade"] == 3
        )
        # 35 patients over 5 folds is 7 each, give or take the remainder.
        assert 6 <= grade_3 <= 8


def test_a_different_repeat_seed_gives_a_different_partition():
    """Three repeats of one fixed partition would measure initialisation spread,
    not run-to-run variability."""
    first = three_class.cv_folds(_cohort(), seed=three_class.REPEAT_SEEDS[0])
    second = three_class.cv_folds(_cohort(), seed=three_class.REPEAT_SEEDS[1])

    assert [list(e) for _, e in first] != [list(e) for _, e in second]


def test_the_partition_is_a_function_of_the_seed_alone():
    assert [
        list(e) for _, e in three_class.cv_folds(_cohort(), seed=7)
    ] == [list(e) for _, e in three_class.cv_folds(_cohort(), seed=7)]


def test_the_reported_epoch_is_fixed_and_nothing_selects_it():
    """§4.1 — selecting an epoch on the held-out fold would make the
    out-of-fold estimate optimistic, so no selection function exists here."""
    assert isinstance(three_class.REPORTED_EPOCH, int)
    assert not [n for n in dir(three_class) if "select" in n.lower()]


def test_class_weights_are_computed_from_the_slices_they_are_given():
    """Per fold, on that fold's training slices. A cohort-wide weight would
    carry the held-out fold's class frequencies into the loss."""
    table = (
        [{"label": 0}] * 100 + [{"label": 1}] * 50 + [{"label": 2}] * 850
    )

    weights = three_class.class_weights(table)

    assert weights == pytest.approx([1000 / 300, 1000 / 150, 1000 / 2550])
    # The rarest class gets the largest weight.
    assert weights.argmax() == 1


def test_class_weights_refuse_a_fold_missing_a_grade():
    with pytest.raises(three_class.ExperimentError, match="no training slices"):
        three_class.class_weights([{"label": 0}] * 10 + [{"label": 2}] * 10)


# ── Aggregation and the label vocabulary ────────────────────────────────────


def test_patient_aggregation_is_the_mean_of_the_slice_vectors():
    table = [
        {"patient_id": "P1", "label": 2},
        {"patient_id": "P1", "label": 2},
        {"patient_id": "P0", "label": 0},
    ]
    probabilities = np.array(
        [[0.1, 0.1, 0.8], [0.3, 0.1, 0.6], [0.7, 0.2, 0.1]], dtype=np.float64
    )

    aggregated = three_class.aggregate_to_patients(table, probabilities)

    # Sorted patient order, so two calls line up element-wise.
    assert aggregated["patient_ids"] == ["P0", "P1"]
    assert aggregated["probability"][1] == pytest.approx([0.2, 0.1, 0.7])
    assert aggregated["label"].tolist() == [0, 2]


def test_aggregated_rows_are_probability_vectors():
    table = [{"patient_id": "P1", "label": 0}] * 3
    probabilities = np.array(
        [[0.2, 0.3, 0.5], [0.1, 0.1, 0.8], [0.6, 0.2, 0.2]], dtype=np.float64
    )

    aggregated = three_class.aggregate_to_patients(table, probabilities)

    assert aggregated["probability"].sum(axis=1) == pytest.approx([1.0])


def test_aggregation_refuses_a_probability_array_of_the_wrong_shape():
    table = [{"patient_id": "P1", "label": 0}]

    with pytest.raises(three_class.ExperimentError, match=r"expected \(1, 3\)"):
        three_class.aggregate_to_patients(table, np.zeros((1, 2)))


def test_the_grade_index_mapping_is_the_one_the_checkpoints_record():
    """An off-by-one here would silently relabel every output."""
    assert three_class.GRADE_TO_INDEX == {2: 0, 3: 1, 4: 2}
    assert [three_class.GRADES[i] for i in range(3)] == [2, 3, 4]


def test_a_grade_outside_the_vocabulary_stops_the_run():
    records = [{"patient_id": "P1", "study_id": "S1", "dataset_split": "train",
                "original_who_grade": 1}]
    stacks = {"P1": np.zeros((2, 4, 8, 8), dtype=np.float32)}

    with pytest.raises(three_class.ExperimentError, match="outside the declared vocabulary"):
        three_class.build_slice_table(records, stacks)


def test_the_slice_table_gives_every_slice_its_patients_grade():
    records = [{"patient_id": "P1", "study_id": "S1", "dataset_split": "train",
                "original_who_grade": 3}]
    stacks = {"P1": np.zeros((3, 4, 8, 8), dtype=np.float32)}

    table = three_class.build_slice_table(records, stacks)

    assert len(table) == 3
    assert {row["label"] for row in table} == {1}
    assert {row["who_grade"] for row in table} == {3}


# ── §7.2 and the §7.3 decision rule ─────────────────────────────────────────


def _lower_grade_probabilities(scores):
    """Build a (n, 3) array whose 2-vs-3 preference is exactly ``scores``."""
    return np.array([[1.0 - s, s, 0.0] for s in scores], dtype=np.float64)


def test_auc_two_vs_three_conditions_grade_4_away():
    """Two patients with identical 2-vs-3 preference must score identically
    however much mass sits on grade 4, or the measurement would be reading
    distance-from-grade-4 instead."""
    label = np.array([0, 1], dtype=np.int64)
    without_4 = np.array([[0.8, 0.2, 0.0], [0.2, 0.8, 0.0]])
    with_4 = np.array([[0.08, 0.02, 0.90], [0.02, 0.08, 0.90]])

    assert three_class.auc_two_vs_three(label, without_4)["auc"] == pytest.approx(
        three_class.auc_two_vs_three(label, with_4)["auc"]
    )


def test_a_patient_with_no_2_vs_3_preference_scores_neutral_rather_than_dropping_out():
    """The denominator of this measurement stays all 80 lower-grade patients."""
    label = np.array([0, 1], dtype=np.int64)
    degenerate = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])

    result = three_class.auc_two_vs_three(label, degenerate)

    assert result["n_patients"] == 2
    assert result["degenerate_patients"] == 2
    assert result["auc"] == pytest.approx(0.5)


def test_perfect_separation_is_reported_as_separation():
    label = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    probabilities = _lower_grade_probabilities([0.1] * 20 + [0.9] * 20)

    result = three_class.auc_two_vs_three(label, probabilities)

    assert result["auc"] == pytest.approx(1.0)
    assert result["verdict"] == "SEPARATION"
    assert result["ci_excludes_chance"] is True


def test_a_coin_flip_is_reported_as_no_separation():
    """The null result the phase expects must be reported, not explained away."""
    rng = np.random.default_rng(0)
    label = np.array([0] * 45 + [1] * 35, dtype=np.int64)
    probabilities = _lower_grade_probabilities(rng.random(80))

    result = three_class.auc_two_vs_three(label, probabilities)

    assert result["verdict"] == "NO_SEPARATION"
    assert result["ci_excludes_chance"] is False
    assert result["ci_95"][0] <= 0.5 <= result["ci_95"][1]


def test_the_verdict_threshold_is_the_preregistered_one():
    assert three_class.SEPARATION_AUC_THRESHOLD == 0.70


def test_the_verdict_always_carries_what_it_obliges():
    label = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    probabilities = _lower_grade_probabilities([0.1] * 20 + [0.9] * 20)

    result = three_class.auc_two_vs_three(label, probabilities)

    assert result["verdict_meaning"]
    assert result["bootstrap_resamples"] == 2000
    assert result["bootstrap_seed"] == 20240517


# ── Metrics ─────────────────────────────────────────────────────────────────


def test_the_no_information_floor_is_printed_beside_the_headline():
    """At 80 % grade-4 prevalence, "always grade 4" scores 0.798 accuracy. Any
    headline accuracy must be read against it."""
    label = np.array([0] * 45 + [1] * 35 + [2] * 317, dtype=np.int64)

    floor = three_class.no_information_floor(label)

    assert floor["accuracy"] == pytest.approx(317 / 397, abs=1e-4)
    assert floor["balanced_accuracy"] == pytest.approx(1 / 3)


def test_a_perfect_classifier_scores_one_and_a_constant_one_scores_the_floor():
    label = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    perfect = np.eye(3, dtype=np.float64)[label]
    constant = np.tile([0.0, 0.0, 1.0], (6, 1))

    assert three_class.classification_report(label, perfect)["balanced_accuracy"] == 1.0
    assert three_class.classification_report(label, constant)[
        "balanced_accuracy"
    ] == pytest.approx(1 / 3)


def test_every_grade_gets_a_recall_interval_so_a_wide_one_cannot_be_hidden():
    label = np.array([0] * 5 + [1] * 5 + [2] * 5, dtype=np.int64)
    probabilities = np.eye(3, dtype=np.float64)[label]

    report = three_class.classification_report(label, probabilities)

    for grade in ("2", "3", "4"):
        assert len(report["per_grade"][grade]["recall_ci"]) == 2
        assert report["per_grade"][grade]["support"] == 5


def test_the_confusion_matrix_labels_its_own_axes():
    label = np.array([0, 1, 2], dtype=np.int64)
    report = three_class.classification_report(label, np.eye(3, dtype=np.float64))

    matrix = report["confusion_matrix"]
    assert matrix["order"] == ["grade_2", "grade_3", "grade_4"]
    assert matrix["rows_are"] == "actual"
    assert matrix["columns_are"] == "predicted"


def test_wilson_intervals_bracket_their_estimate():
    low, high = three_class.wilson_interval(9, 19)

    assert low < 9 / 19 < high
    assert 0.0 <= low and high <= 1.0


def test_the_collapsed_binary_report_refuses_to_pose_as_a_test_result():
    """§7.4 — it is an out-of-fold number on the development cohort, and the
    Phase 24 test figures describe a different cohort entirely."""
    label = np.array([0, 1, 2, 2], dtype=np.int64)
    probabilities = np.eye(3, dtype=np.float64)[label]

    result = three_class.collapsed_binary_report(label, probabilities)

    assert "NOT comparable to the Phase 24 held-out test figures" in result["note"]
    assert result["n_grade_2_3"] == 2
    assert result["n_grade_4"] == 2
    assert result["sensitivity_grade_4"] == pytest.approx(1.0)


def test_the_collapsed_report_reads_grade_4_probability_off_the_same_vector():
    """It is the same model's opinion, not a second model."""
    label = np.array([2, 0], dtype=np.int64)
    probabilities = np.array([[0.1, 0.1, 0.8], [0.6, 0.3, 0.1]])

    result = three_class.collapsed_binary_report(label, probabilities)

    assert result["roc_auc"] == pytest.approx(1.0)


# ── The finding, as the product serves it ───────────────────────────────────


def test_the_results_document_records_the_null_outcome():
    text = (DOCS_DIR / "grade_3class_exploratory_results.md").read_text()

    assert "NO_SEPARATION" in text
    assert "0.489" in text and "0.363" in text and "0.629" in text
    assert "frozen test split was not opened" in text


def test_the_served_constant_matches_the_cross_validation_artefact():
    """The number on the page and the number in the run must be the same one.

    The UI reads a constant, and the constant is the measurement. Rounding
    them apart here is the quiet way a published figure stops matching what
    was actually computed, so the constant is checked against the run's own
    JSON rather than against the prose.
    """
    import json

    from app.inference.grade.config import GRADE_2_3_SEPARATION

    measured = json.loads(
        (DOCS_DIR / "grade_3class_exploratory_cv_results.json").read_text()
    )["auc_2_vs_3"]

    assert GRADE_2_3_SEPARATION["auc_2_vs_3"] == pytest.approx(measured["auc"], abs=5e-5)
    assert GRADE_2_3_SEPARATION["ci_95"] == pytest.approx(measured["ci_95"], abs=5e-5)
    assert GRADE_2_3_SEPARATION["n_patients"] == measured["n_patients"]
    assert GRADE_2_3_SEPARATION["n_grade_2"] == measured["n_grade_2"]
    assert GRADE_2_3_SEPARATION["n_grade_3"] == measured["n_grade_3"]
    assert GRADE_2_3_SEPARATION["verdict"] == measured["verdict"].lower()


def test_the_served_grade_3_recall_matches_the_run():
    import json

    from app.inference.grade.config import GRADE_2_3_SEPARATION

    per_grade = json.loads(
        (DOCS_DIR / "grade_3class_exploratory_cv_results.json").read_text()
    )["out_of_fold"]["per_grade"]["3"]

    assert GRADE_2_3_SEPARATION["grade_3_recall"] == pytest.approx(per_grade["recall"])
    assert per_grade["recall"] == 0.0, "the published claim is that it found none"


def test_the_finding_is_labelled_exploratory_and_names_its_source():
    from app.inference.grade.config import GRADE_2_3_SEPARATION

    assert GRADE_2_3_SEPARATION["status"] == "exploratory"
    assert GRADE_2_3_SEPARATION["phase"] == "25"
    assert GRADE_2_3_SEPARATION["reference"] == "docs/grade_3class_exploratory_results.md"
    assert "test split was not opened" in GRADE_2_3_SEPARATION["evaluation"]


def test_the_confidence_interval_contains_chance_which_is_what_makes_it_null():
    from app.inference.grade.config import GRADE_2_3_SEPARATION

    low, high = GRADE_2_3_SEPARATION["ci_95"]

    assert low <= 0.5 <= high
    assert GRADE_2_3_SEPARATION["verdict"] == "no_separation"


def test_no_three_class_checkpoint_is_shipped():
    """§9.3 — under NO_SEPARATION there is nothing to serve, so nothing was
    refit and nothing may be loadable."""
    assert not list((REPO_ROOT / "models").glob("*three_class*"))


def test_the_binary_grade_group_vocabulary_is_unchanged():
    """The whole point of the null result: the API still cannot say "2" or "3"."""
    from app.schemas.grade import WhoGradeInfo

    import typing

    annotation = WhoGradeInfo.model_fields["grade_group"].annotation
    assert set(typing.get_args(typing.get_args(annotation)[0])) == {"4", "2-3"}
