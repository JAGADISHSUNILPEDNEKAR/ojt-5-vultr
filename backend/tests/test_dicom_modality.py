"""Metadata modality assignment. Pixels are not an input."""

from __future__ import annotations

from app.dicom.modality import ReaderOverride, SeriesEvidence, assign_slots, decide_series


def _evidence(**overrides) -> SeriesEvidence:
    base = dict(
        series_instance_uid="1.2.3",
        series_description=None,
        protocol_name=None,
        sequence_name=None,
        scanning_sequence="SE",
        sequence_variant="SK",
        echo_time=None,
        repetition_time=None,
        inversion_time=None,
        contrast_agent=None,
        image_type=("ORIGINAL", "PRIMARY"),
        excluded=False,
    )
    base.update(overrides)
    return SeriesEvidence(**base)


def test_clear_assignments_use_metadata() -> None:
    t1 = decide_series(_evidence(series_description="AX T1", echo_time=10, repetition_time=500))
    t1ce = decide_series(
        _evidence(
            series_instance_uid="ce",
            series_description="AX T1 GAD",
            echo_time=12,
            repetition_time=600,
            contrast_agent="GADOLINIUM",
        )
    )
    t2 = decide_series(_evidence(series_instance_uid="t2", series_description="AX T2", echo_time=100, repetition_time=4000))
    flair = decide_series(
        _evidence(
            series_instance_uid="fl",
            series_description="AX FLAIR",
            echo_time=90,
            repetition_time=9000,
            inversion_time=2500,
        )
    )
    assert (t1.state, t1.modality) == ("identified", "t1")
    assert (t1ce.state, t1ce.modality) == ("identified", "t1ce")
    assert (t2.state, t2.modality) == ("identified", "t2")
    assert (flair.state, flair.modality) == ("identified", "flair")
    assignment = assign_slots([t1, t1ce, t2, flair])
    assert assignment.state == "identified"
    assert set(assignment.slots) == {"t1", "t1ce", "t2", "flair"}


def test_description_alone_is_a_candidate() -> None:
    decision = decide_series(_evidence(series_description="AX T2"))
    assert decision.state == "candidate"
    assert decision.modality == "t2"
    assert decision.conflicts


def test_description_conflicts_with_timing() -> None:
    decision = decide_series(
        _evidence(series_description="AX T1", echo_time=120, repetition_time=8000)
    )
    assert decision.state == "ambiguous"
    assert decision.modality is None


def test_missing_description_is_not_an_identification() -> None:
    decision = decide_series(_evidence(echo_time=100, repetition_time=4000))
    assert decision.state == "candidate"
    assert decision.modality is None


def test_vendor_name_with_timing_identifies_t1() -> None:
    decision = decide_series(
        _evidence(series_description="SAG MPRAGE", echo_time=3, repetition_time=1900)
    )
    assert decision.state == "identified"
    assert decision.modality == "t1"


def test_two_t1_series_are_not_silently_chosen() -> None:
    first = decide_series(_evidence(series_instance_uid="a", series_description="AX T1", echo_time=10, repetition_time=400))
    second = decide_series(_evidence(series_instance_uid="b", series_description="SAG T1", echo_time=12, repetition_time=500))
    other_t2 = decide_series(_evidence(series_instance_uid="c", series_description="AX T2", echo_time=90, repetition_time=3000))
    other_flair = decide_series(
        _evidence(series_instance_uid="d", series_description="AX FLAIR", echo_time=90, repetition_time=9000, inversion_time=2500)
    )
    other_ce = decide_series(
        _evidence(series_instance_uid="e", series_description="AX T1 GAD", echo_time=10, repetition_time=600, contrast_agent="GADOLINIUM")
    )
    assignment = assign_slots([first, second, other_t2, other_flair, other_ce])
    assert assignment.state == "needs_reader"
    assert "t1" not in assignment.slots


def test_reader_override_is_explicit_and_rejects_duplicates() -> None:
    decisions = [
        decide_series(_evidence(series_instance_uid=uid, series_description="SERIES", echo_time=10, repetition_time=500))
        for uid in ("a", "b", "c", "d")
    ]
    overrides = [
        ReaderOverride(series_instance_uid=uid, modality=slot, actor="reader", recorded_at="2026-11-14T00:00:00Z", reason="selected")
        for uid, slot in zip(("a", "b", "c", "d"), ("t1", "t1ce", "t2", "flair"))
    ]
    # Description "SERIES" is unsupported or candidate with no modality. Override still records the reader choice.
    assignment = assign_slots(decisions, overrides)
    assert assignment.state == "reader_confirmed"
    duplicate = [
        ReaderOverride("a", "t1", "reader", "2026-11-14T00:00:00Z"),
        ReaderOverride("a", "t2", "reader", "2026-11-14T00:00:00Z"),
        ReaderOverride("c", "flair", "reader", "2026-11-14T00:00:00Z"),
        ReaderOverride("d", "t1ce", "reader", "2026-11-14T00:00:00Z"),
    ]
    refused = assign_slots(decisions, duplicate)
    assert refused.state == "refused"
    assert refused.refusal_code == "invalid_modality_assignment"


def test_localizer_cannot_be_assigned() -> None:
    localizer = decide_series(_evidence(excluded=True, series_description="SCOUT"))
    assert localizer.state == "excluded"
    refused = assign_slots(
        [localizer],
        [ReaderOverride("1.2.3", "t1", "reader", "2026-11-14T00:00:00Z")],
    )
    assert refused.refusal_code == "invalid_modality_assignment"


def test_decision_does_not_accept_pixels() -> None:
    assert "pixels" not in SeriesEvidence.__dataclass_fields__
