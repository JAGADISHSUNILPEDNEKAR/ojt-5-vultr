"""Item 20F synthetic preflight: gaps in the DICOM refusal-path coverage.

Synthetic objects only (tests/dicom_factory.py). Each test closes a scenario
that had no direct test before 20F. None of this is evidence of clinical or
multi-site validity; it shows that refusals are specific and that an
incomplete pipeline cannot become inference-eligible.
"""

from __future__ import annotations

import pytest
from pydicom.uid import generate_uid

from app.dicom.modality import ReaderOverride
from app.dicom.objects import parse_dicom
from app.dicom.pipeline import STAGE_ORDER, inference_eligible, preprocess
from tests.dicom_factory import four_modality_study, series_bytes

SPECS = (
    ("t1.dcm", "AX T1", 10.0, 500.0, None, None, 30),
    ("t1ce.dcm", "AX T1 GAD", 10.0, 600.0, None, "GADOLINIUM", 80),
    ("t2.dcm", "AX T2", 100.0, 4000.0, None, None, 50),
    ("flair.dcm", "AX FLAIR", 90.0, 9000.0, 2500.0, None, 20),
)


def _parsed(files):
    return [parse_dicom(blob) for _name, blob in files]


def _never_eligible(document: dict) -> None:
    assert document["inference_eligible"] is False
    assert inference_eligible(document) is False
    assert document["similarity"]["status"] == "not_run"
    assert document["similarity"]["treated_as_pass"] is False


# -- missing sequence ------------------------------------------------------------------------

@pytest.mark.parametrize("dropped", ["t1.dcm", "t1ce.dcm", "t2.dcm", "flair.dcm"])
def test_missing_sequence_waits_for_a_reader_and_is_never_eligible(dropped) -> None:
    document = preprocess(_parsed([f for f in four_modality_study() if f[0] != dropped]))
    assert document["status"] in {"awaiting_review", "refused"}
    assert document["reason_code"] in {"ambiguous_modality", "missing_required_modality"}
    assert document["reason_code"]  # a specific reason, never empty
    _never_eligible(document)


def test_reader_cannot_complete_a_study_with_a_missing_sequence() -> None:
    files = [f for f in four_modality_study() if f[0] != "t1.dcm"]
    parsed = _parsed(files)
    uid = {item.series_description: item.series_instance_uid for item in parsed}
    overrides = [
        ReaderOverride(series_instance_uid=uid[desc], modality=slot, actor="synthetic-reader",
                       recorded_at="2026-11-18T00:00:00Z", reason="synthetic preflight")
        for desc, slot in (("AX T1 GAD", "t1ce"), ("AX T2", "t2"), ("AX FLAIR", "flair"))
    ]
    document = preprocess(parsed, overrides=overrides)
    assert document["status"] == "refused"
    assert document["reason_code"] == "missing_required_modality"
    _never_eligible(document)


# -- large head offset -------------------------------------------------------------------------

def test_large_head_offset_is_isolated_and_still_refused_at_the_contract() -> None:
    """A study placed far from the scanner isocentre must not crash or slip past the SRI24 gate."""
    study, frame = generate_uid(), generate_uid()
    offset_mm = 600.0
    files = []
    for name, description, te, tr, ti, contrast, fill in SPECS:
        for blob in series_bytes(study_uid=study, frame_uid=frame, description=description, echo_time=te,
                                 repetition_time=tr, inversion_time=ti, contrast=contrast, fill=fill,
                                 positions=[offset_mm + 2.0 * k for k in range(4)]):
            files.append((name, blob))
    document = preprocess(_parsed(files))
    assert document["status"] == "refused"
    assert document["reason_code"] == "missing_required_training_contract_parameter"
    stages = {stage["name"]: stage for stage in document["stages"]}
    assert stages["resample_1mm"]["status"] == "passed"
    assert stages["sri24_registration"]["status"] == "unavailable"
    assert stages["sri24_registration"]["transform_sha256"] is None
    _never_eligible(document)


# -- provenance: source references and step records ---------------------------------------------

def test_every_slot_references_a_source_series_and_every_instance_is_hashed() -> None:
    document = preprocess(_parsed(four_modality_study()))
    slots = document["modality_assignment"]["slots"]
    assert set(slots) == {"t1", "t1ce", "t2", "flair"}
    instance_series = {row["series_instance_uid"] for row in document["instances"]}
    assert all(uid and uid in instance_series for uid in slots.values())
    assert len(set(slots.values())) == 4
    assert all(len(row["sha256"]) == 64 for row in document["instances"])
    assert document["study_instance_uid"]
    for stage in document["stages"]:
        assert stage["name"] in STAGE_ORDER and stage["status"]
        if stage["status"] in {"failed", "unavailable", "refused"}:
            assert stage.get("reason_code"), stage["name"]
    assert {"sri24_registration", "skull_stripping"} <= set(document["software_versions"])


def _forged_complete() -> dict:
    # Item 20G: the positive control is the full-contract synthetic document.
    from tests.dicom_factory import complete_provenance_document

    return complete_provenance_document()


def test_forged_complete_document_is_the_only_eligible_shape() -> None:
    assert inference_eligible(_forged_complete()) is True  # control: the shape that would be eligible


@pytest.mark.parametrize("missing", list(STAGE_ORDER))
def test_any_missing_stage_record_blocks_eligibility(missing) -> None:
    document = _forged_complete()
    document["stages"] = [s for s in document["stages"] if s["name"] != missing]
    assert inference_eligible(document) is False


@pytest.mark.parametrize("status", ["failed", "unavailable", "not_run", "refused", "", None])
def test_any_non_passed_stage_blocks_eligibility(status) -> None:
    for name in STAGE_ORDER:
        document = _forged_complete()
        next(s for s in document["stages"] if s["name"] == name)["status"] = status
        assert inference_eligible(document) is False, name
