"""The modality slot plausibility warning, and the failure it exists to catch.

A reader who uploads T1ce into the T2 slot gets a convincing, completely wrong
segmentation and — before this check — no warning at all. That is the
highest-severity silent failure in the application.

The check is five ordering relations between the four co-registered volumes,
each a physical fact about brain MRI rather than a fitted threshold. These
tests use a phantom built from those physics: CSF bright on T2 and suppressed
on FLAIR, CSF dark on T1, T1ce a copy of T1 plus enhancement. The measured
behaviour on real studies lives in `docs/slot_plausibility_reference.json` and
is asserted against the shipped constants below.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from app.validation.input_domain import (
    DOMAIN_MODALITIES,
    SLOT_BLIND_SPOT,
    SLOT_MIN_SHARED_VOXELS,
    SLOT_PLAUSIBILITY_NOTE,
    SLOT_RELATIONS,
    SLOT_SWAP_DETECTION,
    assess_slots,
    slot_relation_margins,
)
from app.services.result_service import build_slot_plausibility_info

REFERENCE_PATH = (
    __import__("pathlib").Path(__file__).resolve().parents[2]
    / "docs"
    / "slot_plausibility_reference.json"
)


def phantom(seed: int = 0) -> dict[str, np.ndarray]:
    """Four co-registered volumes with the real inter-sequence relationships.

    Tissue classes over a 48x48x48 grid: background (excluded by the shared
    foreground), white matter, grey matter, CSF and a lesion with an enhancing
    rim. Intensities per class follow the weighting each sequence actually has
    — that, and not any particular number, is what the check measures.
    """
    rng = np.random.default_rng(seed)
    shape = (48, 48, 48)
    label = np.zeros(shape, dtype=np.int8)

    zz, yy, xx = np.meshgrid(*(np.arange(s) for s in shape), indexing="ij")
    centre = (zz - 24) ** 2 + (yy - 24) ** 2 + (xx - 24) ** 2
    label[centre < 20**2] = 1  # white matter
    label[centre < 14**2] = 2  # grey matter
    # Ventricles: a slab of CSF through the middle.
    label[(centre < 20**2) & (np.abs(xx - 24) < 3) & (np.abs(yy - 24) < 9)] = 3
    # Lesion, off centre, with an enhancing rim.
    lesion = (zz - 16) ** 2 + (yy - 30) ** 2 + (xx - 30) ** 2
    label[lesion < 6**2] = 4
    rim = (lesion >= 6**2) & (lesion < 8**2) & (centre < 20**2)
    label[rim] = 5

    # class -> (t1, t1ce, t2, flair) mean intensity. CSF is the discriminator:
    # bright on T2, dark on T1, suppressed on FLAIR.
    means = {
        1: (620.0, 620.0, 300.0, 300.0),   # white matter
        2: (520.0, 520.0, 460.0, 440.0),   # grey matter
        3: (180.0, 180.0, 1400.0, 150.0),  # CSF
        4: (300.0, 300.0, 1000.0, 950.0),  # lesion core
        5: (320.0, 900.0, 900.0, 880.0),   # enhancing rim: T1ce only
    }

    volumes = {}
    for index, modality in enumerate(DOMAIN_MODALITIES):
        volume = np.zeros(shape, dtype=np.float32)
        for klass, tissue in means.items():
            selection = label == klass
            volume[selection] = tissue[index] + rng.normal(
                0.0, 25.0, int(selection.sum())
            )
        volumes[modality] = np.clip(volume, 1.0, None) * (label > 0)
    return volumes


def swapped(volumes: dict[str, np.ndarray], a: str, b: str) -> dict[str, np.ndarray]:
    """The same case with two slots exchanged — the realistic upload error."""
    out = dict(volumes)
    out[a], out[b] = volumes[b], volumes[a]
    return out


# ── The phantom itself ──────────────────────────────────────────────────────


def test_the_phantom_is_a_plausible_assignment():
    """If this fails, every test below is measuring the phantom, not the check."""
    assessment = assess_slots(phantom())

    assert assessment.status == "plausible"
    assert assessment.failed == []
    assert all(margin > 0 for margin in assessment.margins.values())


# ── The failure this exists for ─────────────────────────────────────────────


def test_t1ce_in_the_t2_slot_is_flagged():
    """The named highest-severity silent failure. Caught 15 of 15 on real
    studies; it must also be caught on the phantom."""
    assessment = assess_slots(swapped(phantom(), "t1ce", "t2"))

    assert assessment.status == "implausible"
    assert assessment.failed


def test_every_t1_weighted_for_t2_weighted_swap_is_flagged():
    """The swaps that cross the T1/T2 weighting boundary are the ones that
    produce a confident, invalid segmentation, and the ones real studies showed
    15 of 15 detection for."""
    volumes = phantom()
    for a, b in (("t1", "t2"), ("t1ce", "t2"), ("t2", "flair"), ("t1", "flair")):
        assert assess_slots(swapped(volumes, a, b)).status == "implausible", f"{a}<->{b}"


def test_the_t1_t1ce_blind_spot_is_declared_rather_than_hidden():
    """T1 and T1ce differ only where contrast enhances, so no whole-volume
    intensity ordering separates them. The check does not pretend otherwise:
    whatever it returns here, the blind spot is stated on the result."""
    assessment = assess_slots(swapped(phantom(), "t1", "t1ce"))

    assert "1 of 15" in SLOT_BLIND_SPOT
    assert "T1/T1ce" in SLOT_BLIND_SPOT
    assert SLOT_BLIND_SPOT in assessment.as_dict()["blind_spot"]


# ── What it must never do ───────────────────────────────────────────────────


def test_a_flag_never_reassigns_a_slot():
    """Slot identity stays the reader's declaration. The assessment carries no
    field that could be read as a corrected assignment."""
    payload = assess_slots(swapped(phantom(), "t1ce", "t2")).as_dict()

    for banned in ("suggested", "corrected", "reassigned", "likely_modality", "inferred"):
        assert not any(banned in key for key in payload), banned


def test_a_flag_never_alters_the_volumes():
    volumes = phantom()
    before = {m: v.copy() for m, v in volumes.items()}

    assess_slots(volumes)

    for modality in DOMAIN_MODALITIES:
        assert np.array_equal(volumes[modality], before[modality])


def test_the_warning_is_the_servers_wording():
    """Rendered by the client rather than written there, as CORRECTION_NOTE is."""
    assessment = assess_slots(swapped(phantom(), "t1ce", "t2"))

    assert assessment.note == SLOT_PLAUSIBILITY_NOTE
    assert "Nothing has been changed and nothing has been reassigned" in SLOT_PLAUSIBILITY_NOTE
    assert "Please confirm each file is in the correct slot" in SLOT_PLAUSIBILITY_NOTE


def test_a_plausible_result_carries_no_warning_note():
    assert assess_slots(phantom()).note is None


def test_the_detail_names_what_was_contradicted():
    assessment = assess_slots(swapped(phantom(), "t2", "flair"))

    assert "did not hold" in assessment.detail
    for relation in SLOT_RELATIONS:
        if relation["id"] in assessment.failed:
            assert relation["asserts"] in assessment.detail


# ── When it cannot run ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda v: {k: a for k, a in v.items() if k != "flair"}, id="missing-slot"),
        pytest.param(
            lambda v: {**v, "t2": np.zeros((8, 8, 8), dtype=np.float32)}, id="wrong-shape"
        ),
        pytest.param(
            lambda v: {k: np.ones_like(a) for k, a in v.items()}, id="flat-volumes"
        ),
        pytest.param(lambda v: {}, id="no-volumes"),
    ],
)
def test_what_cannot_be_compared_is_not_available_not_plausible(mutate):
    """An absent check must never render as a passing one."""
    volumes = mutate(phantom())

    assessment = assess_slots(volumes)

    assert assessment.status == "not_available"
    assert assessment.note is None


def test_a_foreground_too_small_for_percentiles_is_refused():
    volumes = phantom()
    tiny = {}
    for modality, volume in volumes.items():
        kept = np.zeros_like(volume)
        flat_index = np.flatnonzero(volume)[: SLOT_MIN_SHARED_VOXELS // 2]
        kept.flat[flat_index] = volume.flat[flat_index]
        tiny[modality] = kept

    assert assess_slots(tiny).status == "not_available"
    assert slot_relation_margins(tiny) is None


# ── Scale invariance ────────────────────────────────────────────────────────


def test_the_relations_are_invariant_to_per_slot_rescaling():
    """A scanner's gain, a rescale factor in a header and the model's own
    per-case z-score must not be able to move this check."""
    volumes = phantom()
    base = slot_relation_margins(volumes)

    scaled = {m: v * factor for (m, v), factor in zip(volumes.items(), (3.0, 0.1, 17.0, 0.5))}
    rescaled = slot_relation_margins(scaled)

    for name in base:
        assert rescaled[name] == pytest.approx(base[name], abs=1e-3)


# ── The measured evidence ───────────────────────────────────────────────────


def test_the_shipped_detection_figures_match_the_committed_artifact():
    """The constants are a copy, because `docs/` is not in the deployment
    image. This is what keeps the copy honest."""
    record = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

    stored = {
        tuple(entry["swap"]): (entry["caught"], entry["of"])
        for entry in record["observed"]["per_swap"]
    }
    shipped = {
        tuple(entry["swap"]): (entry["caught"], entry["of"])
        for entry in SLOT_SWAP_DETECTION
    }

    assert shipped == stored
    assert record["observed"]["correct_assignments_flagged"] == 0
    assert record["observed"]["single_pair_swaps_caught"] == 61
    assert record["n_studies"] == 15


def test_the_artifact_covers_every_single_pair_swap():
    record = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    pairs = {tuple(entry["swap"]) for entry in record["observed"]["per_swap"]}

    assert pairs == set(itertools.combinations(DOMAIN_MODALITIES, 2))


def test_no_detection_figure_is_quoted_without_its_denominator():
    for entry in SLOT_SWAP_DETECTION:
        assert entry["of"] == 15
        assert 0 <= entry["caught"] <= entry["of"]


# ── The API shape ───────────────────────────────────────────────────────────


def test_an_absent_record_reads_as_not_available():
    info = build_slot_plausibility_info(None)

    assert info.status == "not_available"
    assert info.note is None


def test_an_unknown_status_is_refused_rather_than_trusted():
    info = build_slot_plausibility_info({"status": "looks_fine", "detail": "trust me"})

    assert info.status == "not_available"


def test_a_stored_implausible_record_survives_the_round_trip():
    stored = assess_slots(swapped(phantom(), "t1ce", "t2")).as_dict()

    info = build_slot_plausibility_info(stored)

    assert info.status == "implausible"
    assert info.failed_relations
    assert info.note == SLOT_PLAUSIBILITY_NOTE
    assert info.blind_spot == SLOT_BLIND_SPOT
