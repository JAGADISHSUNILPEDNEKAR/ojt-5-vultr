"""Input-similarity check tests.

Two things matter here and both are tested: the statistic measures what it
claims to (distribution shape, invariant to intensity scale), and an absent or
unusable comparison reports `not_available` rather than the reassuring
`within_reference`.
"""

import json

import numpy as np
import pytest

from app.schemas.results import InputSimilarityInfo
from app.services.result_service import build_input_similarity_info
from app.validation import input_domain


def lesion_volume(spread: float, seed: int = 0, size: int = 40) -> np.ndarray:
    """A brain-like foreground whose intensity spread is controllable."""
    rng = np.random.default_rng(seed)
    volume = np.zeros((size, size, size), dtype=np.float32)
    grid = np.indices((size, size, size)) - (size - 1) / 2.0
    brain = (grid**2).sum(axis=0) <= (size * 0.35) ** 2
    volume[brain] = rng.normal(500.0, spread, int(brain.sum())).astype(np.float32)
    # Keep the foreground strictly positive so `volume != 0` is the brain mask.
    volume[brain] = np.clip(volume[brain], 1.0, None)
    return volume


def four_modalities(spread: float, seed: int = 0) -> dict[str, np.ndarray]:
    return {
        modality: lesion_volume(spread, seed=seed + index)
        for index, modality in enumerate(input_domain.DOMAIN_MODALITIES)
    }


# ── The statistic ────────────────────────────────────────────────────────────

def test_bulk_fraction_is_invariant_to_intensity_rescaling():
    volume = lesion_volume(80.0, seed=5)

    baseline = input_domain.modality_features(volume).bulk_fraction
    scaled = input_domain.modality_features(volume * 7.3).bulk_fraction

    # A scanner's gain, a header rescale factor, or the model's own per-case
    # z-score must not be able to move this number.
    assert scaled == pytest.approx(baseline, rel=1e-5)


def test_bulk_fraction_falls_when_the_distribution_grows_heavier_tails():
    rng = np.random.default_rng(11)
    size = 40
    grid = np.indices((size, size, size)) - (size - 1) / 2.0
    brain = (grid**2).sum(axis=0) <= (size * 0.35) ** 2

    gaussian = np.zeros((size, size, size), dtype=np.float32)
    gaussian[brain] = np.clip(rng.normal(500.0, 60.0, int(brain.sum())), 1.0, None)

    heavy = np.zeros((size, size, size), dtype=np.float32)
    heavy[brain] = np.clip(rng.standard_t(2.0, int(brain.sum())) * 60.0 + 500.0, 1.0, None)

    assert (
        input_domain.modality_features(heavy).bulk_fraction
        < input_domain.modality_features(gaussian).bulk_fraction
    )


def test_brain_fraction_tracks_the_non_zero_share_of_the_volume():
    volume = np.zeros((10, 10, 10), dtype=np.float32)
    volume[:5] = 3.0  # half the voxels

    assert input_domain.modality_features(volume).brain_fraction == pytest.approx(0.5)


def test_too_few_foreground_voxels_yields_no_statistic():
    volume = np.zeros((10, 10, 10), dtype=np.float32)
    volume[0, 0, :5] = 2.0

    features = input_domain.modality_features(volume)

    # A fabricated percentile on five voxels would be worse than no number.
    assert np.isnan(features.bulk_fraction)
    assert features.brain_fraction > 0.0


def test_a_constant_foreground_yields_no_statistic():
    volume = np.zeros((20, 20, 20), dtype=np.float32)
    volume[5:15, 5:15, 5:15] = 42.0

    # Zero spread: the ratio is undefined, not zero.
    assert np.isnan(input_domain.modality_features(volume).bulk_fraction)


# ── The assessment ───────────────────────────────────────────────────────────

def test_assessment_reports_not_available_without_all_four_modalities():
    volumes = four_modalities(70.0)
    del volumes["flair"]

    assessment = input_domain.assess(volumes)

    # The reference range is defined over four modalities; a mean over three is
    # not comparable to it.
    assert assessment.status == "not_available"
    assert "flair" in assessment.detail
    assert assessment.mean_bulk_fraction is None


def test_assessment_reports_not_available_when_no_statistic_can_be_formed():
    empty = {m: np.zeros((12, 12, 12), dtype=np.float32) for m in input_domain.DOMAIN_MODALITIES}

    assessment = input_domain.assess(empty)

    assert assessment.status == "not_available"
    assert assessment.mean_bulk_fraction is None


def test_assessment_classifies_against_the_committed_reference_range():
    reference = input_domain.load_reference()
    assert reference is not None, "docs/input_domain_reference.json must be committed"

    low, high = reference["observed_separation"]["reference_range"]
    volumes = four_modalities(70.0)
    assessment = input_domain.assess(volumes)

    assert assessment.reference_range == [low, high]
    assert assessment.mean_bulk_fraction is not None
    if assessment.mean_bulk_fraction < low:
        assert assessment.status == "below_reference"
    elif assessment.mean_bulk_fraction > high:
        assert assessment.status == "above_reference"
    else:
        assert assessment.status == "within_reference"


def test_every_status_carries_a_detail_that_refuses_to_overclaim():
    volumes = four_modalities(70.0)
    assessment = input_domain.assess(volumes)

    assert assessment.detail
    if assessment.status == "within_reference":
        # Sitting inside a seven-study range is not a clean bill of health.
        assert "not a clean bill of health" in assessment.detail
    if assessment.status == "below_reference":
        assert "not a validated detector" in assessment.detail


def test_the_committed_reference_records_its_own_limits():
    reference = input_domain.load_reference()
    assert reference is not None

    assert "not the 1251-case training set" in reference["reference"]["limitation"]
    separation = reference["observed_separation"]
    # The honest numbers, both directions: what it caught and what it misfired on.
    assert separation["comparison_studies_below_reference_range"] == reference["comparison"]["n"]
    assert isinstance(separation["reference_studies_below_leave_one_out_range"], list)
    assert "not a verdict" in separation["interpretation"]


def test_assessment_survives_a_reference_file_that_cannot_be_read(monkeypatch):
    monkeypatch.setattr(input_domain, "load_reference", lambda: None)

    assessment = input_domain.assess(four_modalities(70.0))

    assert assessment.status == "not_available"
    assert assessment.reference_range is None


# ── The stored record ────────────────────────────────────────────────────────

def test_a_missing_stored_block_becomes_an_explicit_not_available():
    info = build_input_similarity_info(None)

    assert info.status == "not_available"
    assert "No input-similarity comparison was recorded" in info.detail


def test_a_malformed_stored_block_never_reads_as_within_reference():
    info = build_input_similarity_info({"status": "definitely_fine", "detail": "trust me"})

    # An unparsable record must not be able to reassure a reader.
    assert info.status == "not_available"
    assert "could not be read" in info.detail


def test_a_valid_stored_block_round_trips():
    stored = input_domain.assess(four_modalities(70.0)).as_dict()

    info = build_input_similarity_info(stored)

    assert isinstance(info, InputSimilarityInfo)
    assert info.status == stored["status"]
    assert info.detail == stored["detail"]
    assert json.loads(info.model_dump_json())["per_modality_bulk_fraction"] == (
        stored["per_modality_bulk_fraction"]
    )
