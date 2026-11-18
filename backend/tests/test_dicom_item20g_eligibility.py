"""Item 20G (F-1): fail-closed provenance contract for DICOM inference eligibility.

Synthetic data only. The positive control (`complete_provenance_document`) is a
synthetic document that no profile in the repository produces. Every other test
removes or corrupts one element and expects a specific machine-readable reason.
None of this enables DICOM inference: `clinical-dicom-v1` still refuses every study.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.dicom import eligibility
from app.dicom.objects import parse_dicom
from app.dicom.pipeline import STAGE_ORDER, inference_eligible, preprocess
from tests.dicom_factory import complete_provenance_document, four_modality_study


def _stage(doc: dict, name: str) -> dict:
    return next(s for s in doc["stages"] if s["name"] == name)


def _expect(doc: dict, reason: str) -> None:
    found = eligibility.problems(doc)
    assert reason in found, found
    assert inference_eligible(doc) is False


# -- the contract and its positive control ---------------------------------------------------

def test_mandatory_stages_match_the_pipeline_order() -> None:
    assert eligibility.MANDATORY_STAGES == STAGE_ORDER


def test_complete_synthetic_provenance_passes() -> None:
    doc = complete_provenance_document()
    assert eligibility.problems(doc) == []
    assert inference_eligible(doc) is True


def test_current_profile_output_is_never_eligible_and_says_why() -> None:
    doc = preprocess([parse_dicom(b) for _n, b in four_modality_study()])
    found = eligibility.problems(doc)
    assert doc["inference_eligible"] is False
    for reason in ("document_status_not_preprocessed", "stage_not_passed:sri24_registration",
                   "stage_not_passed:skull_stripping", "input_similarity_not_usable"):
        assert reason in found


# -- software versions --------------------------------------------------------------------

@pytest.mark.parametrize("version", [None, "", "unknown", "UNKNOWN", "n/a", "latest", "dev", "v1.2", "1.2 beta", 3, "x" * 70])
@pytest.mark.parametrize("stage", ["resample_1mm", "sri24_registration", "skull_stripping"])
def test_missing_or_invalid_software_version_refuses(stage, version) -> None:
    doc = complete_provenance_document()
    _stage(doc, stage)["software"] = {"synthetic-tool": version}
    _expect(doc, f"software_version_missing_or_invalid:{stage}")


@pytest.mark.parametrize("software", [None, {}, "1.0.0", ["1.0.0"]])
def test_missing_software_record_refuses(software) -> None:
    doc = complete_provenance_document()
    _stage(doc, "sri24_registration")["software"] = software
    _expect(doc, "software_missing:sri24_registration")


@pytest.mark.parametrize("tool", ["", " ", "-tool", "tool name with spaces"])
def test_invalid_tool_name_refuses(tool) -> None:
    doc = complete_provenance_document()
    _stage(doc, "skull_stripping")["software"] = {tool: "1.0.0"}
    _expect(doc, "software_tool_name_invalid:skull_stripping")


# -- parameters, I/O provenance, geometry -------------------------------------------------------

@pytest.mark.parametrize("parameters, reason", [
    (None, "parameters_missing"), ({}, "parameters_missing"), ({"method": None}, "parameter_value_null"),
])
def test_parameter_record_is_required(parameters, reason) -> None:
    doc = complete_provenance_document()
    _stage(doc, "orientation_lps")["parameters"] = parameters
    _expect(doc, f"{reason}:orientation_lps")


@pytest.mark.parametrize("provenance, reason", [
    (None, "io_provenance_missing:common_grid"),
    ({"inputs_sha256": [], "outputs_sha256": ["a" * 64]}, "io_provenance_invalid:common_grid:inputs_sha256"),
    ({"inputs_sha256": ["a" * 64]}, "io_provenance_invalid:common_grid:outputs_sha256"),
    ({"inputs_sha256": ["not-a-hash"], "outputs_sha256": ["a" * 64]}, "io_provenance_invalid:common_grid:inputs_sha256"),
])
def test_input_and_output_provenance_is_required(provenance, reason) -> None:
    doc = complete_provenance_document()
    _stage(doc, "common_grid")["provenance"] = provenance
    _expect(doc, reason)


@pytest.mark.parametrize("change, reason", [
    (lambda g: None, "geometry_missing:resample_1mm"),
    (lambda g: {**g, "orientation": "RAS"}, "geometry_orientation_not_lps:resample_1mm"),
    (lambda g: {**g, "spacing_mm": [1.0, 1.0, 5.0]}, "geometry_spacing_not_1mm:resample_1mm"),
    (lambda g: {**g, "spacing_mm": None}, "geometry_spacing_invalid:resample_1mm"),
    (lambda g: {**g, "shape": [240, 240]}, "geometry_shape_invalid:resample_1mm"),
])
def test_geometry_is_required_and_must_be_1mm_lps(change, reason) -> None:
    doc = complete_provenance_document()
    stage = _stage(doc, "resample_1mm")
    stage["geometry"] = change(stage["geometry"])
    _expect(doc, reason)


@pytest.mark.parametrize("change, reason", [
    (lambda g: {k: v for k, v in g.items() if k != "reference_space"}, "geometry_reference_space_not_sri24:sri24_registration"),
    (lambda g: {**g, "shape": [256, 256, 256]}, "geometry_shape_not_sri24:sri24_registration"),
])
def test_registration_output_must_be_in_sri24(change, reason) -> None:
    doc = complete_provenance_document()
    stage = _stage(doc, "sri24_registration")
    stage["geometry"] = change(stage["geometry"])
    _expect(doc, reason)


# -- incomplete transformation provenance --------------------------------------------------------

@pytest.mark.parametrize("mutate, reason", [
    (lambda s: s.update(transform_sha256=None), "transform_checksum_missing:sri24_registration"),
    (lambda s: s.update(transform_sha256="abc"), "transform_checksum_missing:sri24_registration"),
    (lambda s: s["parameters"].pop("atlas_sha256"), "atlas_checksum_missing:sri24_registration"),
    (lambda s: s["parameters"].pop("transform_direction"), "transform_direction_missing:sri24_registration"),
    (lambda s: s["parameters"].update(transform_direction="unspecified"), "transform_direction_missing:sri24_registration"),
    (lambda s: s["parameters"].pop("matrix_frame"), "matrix_frame_missing:sri24_registration"),
])
def test_incomplete_transform_provenance_refuses(mutate, reason) -> None:
    doc = complete_provenance_document()
    mutate(_stage(doc, "sri24_registration"))
    _expect(doc, reason)


def test_missing_mask_checksum_refuses() -> None:
    doc = complete_provenance_document()
    _stage(doc, "skull_stripping")["mask_sha256"] = None
    _expect(doc, "mask_checksum_missing:skull_stripping")


# -- failed, partial, missing and contradictory stages ------------------------------------------

@pytest.mark.parametrize("name", list(STAGE_ORDER))
def test_registration_or_extraction_failure_and_any_failed_stage_refuse(name) -> None:
    doc = complete_provenance_document()
    stage = _stage(doc, name)
    stage.update(status="failed", reason_code="registration_failure")
    _expect(doc, f"stage_not_passed:{name}")


def test_failed_stage_without_a_reason_is_reported() -> None:
    doc = complete_provenance_document()
    _stage(doc, "skull_stripping").update(status="failed", reason_code=None)
    _expect(doc, "failed_stage_without_reason:skull_stripping")


@pytest.mark.parametrize("name", list(STAGE_ORDER))
def test_missing_stage_refuses(name) -> None:
    doc = complete_provenance_document()
    doc["stages"] = [s for s in doc["stages"] if s["name"] != name]
    _expect(doc, f"stage_missing:{name}")


def test_later_success_cannot_override_an_earlier_failure() -> None:
    doc = complete_provenance_document()
    failed = copy.deepcopy(_stage(doc, "sri24_registration"))
    failed.update(status="failed", reason_code="registration_failure")
    index = next(i for i, s in enumerate(doc["stages"]) if s["name"] == "sri24_registration")
    doc["stages"].insert(index, failed)  # failure first, then the passed record
    _expect(doc, "stage_repeated:sri24_registration")


def test_out_of_order_and_unknown_stages_refuse() -> None:
    doc = complete_provenance_document()
    doc["stages"][7], doc["stages"][8] = doc["stages"][8], doc["stages"][7]
    _expect(doc, "stage_order_mismatch")
    doc = complete_provenance_document()
    doc["stages"].append({**copy.deepcopy(doc["stages"][0]), "name": "extra_stage"})
    _expect(doc, "unknown_stage")


@pytest.mark.parametrize("field, value, reason", [
    ("status", "refused", "document_status_not_preprocessed"),
    ("status", "awaiting_review", "document_status_not_preprocessed"),
    ("reason_code", "missing_required_modality", "document_carries_reason_code"),
    ("finished_at", None, "execution_timestamp_missing"),
    ("finished_at", "yesterday", "execution_timestamp_missing"),
    ("pipeline_order", list(reversed(STAGE_ORDER)), "pipeline_order_mismatch"),
    ("profile", None, "profile_missing"),
])
def test_document_level_contradictions_refuse(field, value, reason) -> None:
    doc = complete_provenance_document()
    doc[field] = value
    _expect(doc, reason)


def test_passed_stage_with_a_reason_code_is_contradictory() -> None:
    doc = complete_provenance_document()
    _stage(doc, "contract_validation")["reason_code"] = "missing_required_training_contract_parameter"
    _expect(doc, "passed_stage_carries_reason_code:contract_validation")


# -- source-series references (four-modality contract) ------------------------------------------

def test_missing_source_series_slot_refuses() -> None:
    doc = complete_provenance_document()
    doc["modality_assignment"]["slots"].pop("flair")
    _expect(doc, "source_series_slots_incomplete")


def test_extra_modality_slot_refuses() -> None:
    doc = complete_provenance_document()
    doc["modality_assignment"]["slots"]["adc"] = doc["modality_assignment"]["slots"]["t2"] + ".9"
    _expect(doc, "source_series_slots_incomplete")


def test_two_slots_sharing_one_series_refuse() -> None:
    doc = complete_provenance_document()
    doc["modality_assignment"]["slots"]["t2"] = doc["modality_assignment"]["slots"]["t1"]
    _expect(doc, "source_series_slots_invalid")


def test_slot_series_absent_from_instances_refuses() -> None:
    doc = complete_provenance_document()
    doc["modality_assignment"]["slots"]["t1"] = "1.2.3.4.5"
    _expect(doc, "source_series_not_in_instances")


def test_source_instance_checksums_are_required() -> None:
    doc = complete_provenance_document()
    doc["instances"][0]["sha256"] = None
    _expect(doc, "source_instance_checksums_missing")


# -- input-domain check --------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"status": "not_run"}, {"status": "not_available"}, {"treated_as_pass": True},
    {"source": "dicom_pixels"}, {"input_checksums": {"t1": "a"}},
])
def test_unusable_input_similarity_refuses(change) -> None:
    doc = complete_provenance_document()
    doc["similarity"].update(change)
    _expect(doc, "input_similarity_not_usable")


# -- service level: repeated runs and the stored flag --------------------------------------------

def _ready(client: TestClient, tmp_path: Path) -> str:
    from tests.conftest import create_ready_case_files

    files = create_ready_case_files(client, tmp_path)
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for name, payload in files.items():
        assert client.post(f"/api/v1/cases/{case_id}/files/{name}", files={"file": payload}).status_code == 200
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    return case_id


def _attach_runs(case_id: str, runs: list[tuple[int, bool, dict]]) -> None:
    from app.db.models import DicomPreprocessingRunRecord, DicomStudyRecord
    from app.db.session import SessionLocal

    session = SessionLocal()
    try:
        study = DicomStudyRecord(study_row_id=str(uuid4()), case_id=case_id, transport="upload", status="preprocessed")
        session.add(study)
        session.flush()
        for attempt, flag, document in runs:
            session.add(DicomPreprocessingRunRecord(
                run_id=str(uuid4()), study_row_id=study.study_row_id, case_id=case_id, attempt=attempt,
                profile="clinical-dicom-v1", profile_version=1, status=document.get("status", "x") if isinstance(document, dict) else "x",
                inference_eligible=flag, provenance_json=json.dumps(document)))
        session.commit()
    finally:
        session.close()


def _blocked(case_id: str) -> bool:
    from app.db.session import SessionLocal
    from app.dicom.service import case_blocks_inference

    session = SessionLocal()
    try:
        return case_blocks_inference(session, case_id)
    finally:
        session.close()


def test_nifti_case_without_a_dicom_study_is_unchanged(client: TestClient, tmp_path: Path) -> None:
    assert _blocked(_ready(client, tmp_path)) is False


def test_latest_complete_run_is_the_only_unblocking_shape(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    _attach_runs(case_id, [(0, True, complete_provenance_document())])
    assert _blocked(case_id) is False  # positive control for the service path


def test_stored_flag_without_contract_provenance_stays_blocked(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    forged = preprocess([parse_dicom(b) for _n, b in four_modality_study()])
    _attach_runs(case_id, [(0, True, forged)])
    assert _blocked(case_id) is True


def test_an_earlier_eligible_run_does_not_outlive_a_later_failure(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    refused = preprocess([parse_dicom(b) for _n, b in four_modality_study()])
    _attach_runs(case_id, [(0, True, complete_provenance_document()), (1, False, refused)])
    assert _blocked(case_id) is True


def test_two_runs_sharing_the_latest_attempt_are_contradictory(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    _attach_runs(case_id, [(2, True, complete_provenance_document()), (2, True, complete_provenance_document())])
    assert _blocked(case_id) is True


def test_a_study_with_no_runs_is_blocked(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    _attach_runs(case_id, [])
    assert _blocked(case_id) is True


def test_unreadable_stored_provenance_is_blocked(client: TestClient, tmp_path: Path) -> None:
    from app.db.models import DicomPreprocessingRunRecord
    from app.db.session import SessionLocal

    case_id = _ready(client, tmp_path)
    _attach_runs(case_id, [(0, True, complete_provenance_document())])
    session = SessionLocal()
    try:
        run = session.query(DicomPreprocessingRunRecord).filter_by(case_id=case_id).one()
        run.provenance_json = "{not json"
        session.commit()
    finally:
        session.close()
    assert _blocked(case_id) is True


def test_refused_document_records_specific_reasons_for_audit() -> None:
    doc = preprocess([parse_dicom(b) for _n, b in four_modality_study()])
    assert doc["reason_code"] == "missing_required_training_contract_parameter"  # machine-readable refusal
    assert "refused before inference" in doc["detail"]                          # user-facing explanation
    assert doc["eligibility_problems"] and len(doc["eligibility_problems"]) == len(set(doc["eligibility_problems"]))
    assert "stage_not_passed:sri24_registration" in doc["eligibility_problems"]
    assert doc["inference_eligible"] is False


# -- Item 20H regressions: malformed stored provenance never raises; bool is not a number ---------

_MALFORMED = {
    "shape_int": lambda d: _stage(d, "sri24_registration")["geometry"].update(shape=5),
    "series_uid_unhashable": lambda d: d["instances"][0].update(series_instance_uid=["x"]),
    "similarity_not_a_dict": lambda d: d.update(similarity=["x"]),
    "pipeline_order_int": lambda d: d.update(pipeline_order=5),
    "stage_name_unhashable": lambda d: d["stages"][0].update(name=["x"]),
}


@pytest.mark.parametrize("name", sorted(_MALFORMED))
def test_malformed_provenance_is_a_refusal_not_an_exception(name) -> None:
    doc = complete_provenance_document()
    _MALFORMED[name](doc)
    found = eligibility.problems(doc)  # must not raise
    assert found, name
    assert inference_eligible(doc) is False


@pytest.mark.parametrize("field, value", [("spacing_mm", [True, True, True]), ("shape", [True, 240, 155])])
def test_booleans_are_not_geometry_numbers(field, value) -> None:
    doc = complete_provenance_document()
    _stage(doc, "resample_1mm")["geometry"][field] = value
    found = eligibility.problems(doc)
    assert any(r.startswith("geometry_") for r in found), found
    assert inference_eligible(doc) is False


def test_service_blocks_malformed_stored_provenance_without_raising(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    doc = complete_provenance_document()
    _stage(doc, "sri24_registration")["geometry"]["shape"] = 5
    _attach_runs(case_id, [(0, True, doc)])
    assert _blocked(case_id) is True


def test_service_blocks_stored_provenance_that_is_not_an_object(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    _attach_runs(case_id, [(0, True, ["not", "a", "document"])])
    assert _blocked(case_id) is True
