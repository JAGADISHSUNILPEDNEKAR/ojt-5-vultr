"""Item 22: the FHIR bundle, the ORU message, and the inbound reconciliation."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from app.interop.designation import SECURITY_LABEL, SHORT, disclaimer
from app.interop.fhir import ReportInput, build_bundle, build_diagnostic_report
from app.interop.hl7v2 import (
    MessageInput,
    build_oru,
    components,
    escape,
    parse_segments,
)
from app.interop.inbound_molecular import (
    AGREE,
    CONFLICT,
    FILL,
    IGNORED,
    reconcile_molecular,
)
from app.services.interop_service import (
    InteropRefusal,
    TRANSMIT_DISABLED,
    TRANSMIT_NO_ENDPOINT,
    apply_fills,
    build_fhir_payload,
    build_hl7_payload,
    transmission_target,
)

WHEN = datetime(2026, 11, 21, 10, 30, 0, tzinfo=timezone.utc)
VOLUMES = {"WT": 42.5, "TC": 18.25, "ET": 9.1}


def report_input(**overrides) -> ReportInput:
    base = dict(
        case_id="CASE-1",
        subject_identifier="SUBJ-1",
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc",
        volumes_ml=dict(VOLUMES),
        findings_text="Enhancing lesion, right frontal lobe.",
        study_instance_uid="1.2.3.4",
        series_instance_uids=("1.2.3.4.5",),
        effective_at=WHEN,
    )
    base.update(overrides)
    return ReportInput(**base)


def message_input(**overrides) -> MessageInput:
    base = dict(
        case_id="CASE-1",
        subject_identifier="SUBJ-1",
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc",
        volumes_ml=dict(VOLUMES),
        effective_at=WHEN,
    )
    base.update(overrides)
    return MessageInput(**base)


# -- FHIR ----------------------------------------------------------------------------

def test_the_report_is_preliminary_and_never_final():
    report = build_diagnostic_report(report_input())
    assert report["status"] == "preliminary"
    for entry in build_bundle(report_input())["entry"]:
        assert entry["resource"].get("status") != "final"


def test_the_designation_is_in_the_conclusion_not_a_separate_note():
    report = build_diagnostic_report(report_input())
    assert report["conclusion"].startswith(SHORT)
    assert "not clinically validated" in report["conclusion"]
    assert "unet3d-v1" in report["conclusion"]
    assert "ckpt-abc" in report["conclusion"]


def test_the_report_carries_a_research_security_label_and_tag():
    report = build_diagnostic_report(report_input())
    assert SECURITY_LABEL in report["meta"]["security"]
    assert report["meta"]["tag"][0]["code"] == "research-use-only"
    assert report["meta"]["extension"][0]["valueString"].startswith("Research prototype")


def test_one_observation_per_volume_with_ucum_units():
    report_in = report_input()
    report = build_diagnostic_report(report_in)
    assert len(report["result"]) == len(VOLUMES)
    bundle = build_bundle(report_in)
    observations = [
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "Observation"
    ]
    assert len(observations) == len(VOLUMES)
    for observation in observations:
        quantity = observation["valueQuantity"]
        assert quantity["unit"] == "mL"
        assert quantity["code"] == "mL"
        assert quantity["system"] == "http://unitsofmeasure.org"
        assert observation["status"] == "preliminary"
        assert observation["note"][0]["text"].startswith("Research prototype")


def test_no_patient_resource_is_invented():
    """The application stores no name or birth date, so it writes no Patient."""
    bundle = build_bundle(report_input())
    kinds = [entry["resource"]["resourceType"] for entry in bundle["entry"]]
    assert "Patient" not in kinds
    assert kinds.count("DiagnosticReport") == 1


def test_the_imaging_study_appears_only_for_a_dicom_case():
    with_dicom = build_bundle(report_input())
    kinds = [entry["resource"]["resourceType"] for entry in with_dicom["entry"]]
    assert "ImagingStudy" in kinds

    without = build_bundle(report_input(study_instance_uid=None, series_instance_uids=()))
    kinds = [entry["resource"]["resourceType"] for entry in without["entry"]]
    assert "ImagingStudy" not in kinds
    assert "imagingStudy" not in build_diagnostic_report(
        report_input(study_instance_uid=None)
    )


def test_the_study_uid_is_an_oid_urn():
    bundle = build_bundle(report_input())
    study = next(
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "ImagingStudy"
    )
    assert study["identifier"][0]["value"] == "urn:oid:1.2.3.4"
    assert study["identifier"][0]["system"] == "urn:dicom:uid"


def test_the_bundle_is_valid_json_and_a_transaction():
    payload = build_fhir_payload(
        case_id="CASE-1",
        subject_identifier="SUBJ-1",
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc",
        volumes_ml=dict(VOLUMES),
        effective_at=WHEN,
    )
    document = json.loads(payload.body)
    assert document["resourceType"] == "Bundle"
    assert document["type"] == "transaction"
    assert payload.media_type == "application/fhir+json"
    for entry in document["entry"]:
        assert entry["request"]["method"] == "POST"


def test_findings_text_follows_the_designation_rather_than_replacing_it():
    report = build_diagnostic_report(report_input())
    assert report["conclusion"].index(SHORT) == 0
    assert "Enhancing lesion" in report["conclusion"]


# -- HL7 v2 ---------------------------------------------------------------------------

def test_segments_are_separated_by_carriage_returns():
    message = build_oru(message_input())
    assert "\r" in message
    assert "\n" not in message


def test_the_message_header_declares_oru_and_a_non_production_processing_id():
    rows = parse_segments(build_oru(message_input()))
    header = rows[0]
    assert header[0] == "MSH"
    assert header[8] == "ORU^R01^ORU_R01"
    assert header[10] == "P"          # processing ID, not production
    assert header[11] == "2.5.1"


def test_the_order_segment_reports_a_preliminary_status_in_obr_25():
    rows = parse_segments(build_oru(message_input()))
    order = next(row for row in rows if row[0] == "OBR")
    assert order[25] == "P"
    assert order[4] == components("24590-2", "MR Brain WO and W contrast IV", "LN")


def test_every_observation_is_preliminary_with_ucum_units():
    rows = parse_segments(build_oru(message_input()))
    observations = [row for row in rows if row[0] == "OBX"]
    assert len(observations) == len(VOLUMES)
    for row in observations:
        assert row[2] == "NM"
        assert row[6] == components("mL", "milliliter", "UCUM")
        assert row[11] == "P"
        # No reference range: there is no normal range for a tumour volume, and
        # an invented one reads as clinical guidance.
        assert row[7] == ""


def test_a_note_is_attached_to_every_observation_not_only_the_message():
    rows = parse_segments(build_oru(message_input()))
    observations = [row for row in rows if row[0] == "OBX"]
    notes = [row for row in rows if row[0] == "NTE"]
    # One header note plus one per observation.
    assert len(notes) == len(observations) + 1
    for note in notes:
        assert "Research prototype" in note[3] or SHORT in note[3]


def test_separators_inside_a_narrative_are_escaped():
    message = build_oru(message_input(findings_text="pipe | caret ^ amp & tilde ~"))
    rows = parse_segments(message)
    narrative = next(row for row in rows if row[0] == "OBX" and row[2] == "TX")
    assert "\\F\\" in narrative[5]
    assert "\\S\\" in narrative[5]
    assert "\\T\\" in narrative[5]
    assert "\\R\\" in narrative[5]
    # The escaped value must not introduce a new field or component.
    assert "|" not in narrative[5]
    assert "^" not in narrative[5]


def test_a_coded_field_keeps_its_component_separators():
    """Escaping the whole coded field would turn it into one literal component."""
    rows = parse_segments(build_oru(message_input()))
    observation = next(row for row in rows if row[0] == "OBX")
    assert observation[3].count("^") == 2
    assert "\\S\\" not in observation[3]


def test_components_escapes_values_but_not_the_separator():
    assert components("a|b", "c^d") == "a\\F\\b^c\\S\\d"


def test_escape_handles_the_backslash_first():
    assert escape("a\\b") == "a\\E\\b"
    assert escape("a|b\\c") == "a\\F\\b\\E\\c"


def test_no_patient_name_is_written_in_pid():
    rows = parse_segments(build_oru(message_input()))
    patient = next(row for row in rows if row[0] == "PID")
    assert patient[3] == "SUBJ-1"
    # PID-5 (patient name) is absent, not blank-but-present-then-filled later.
    assert len(patient) <= 4


def test_a_narrative_observation_is_added_only_when_there_is_one():
    without = parse_segments(build_oru(message_input()))
    assert not any(row[0] == "OBX" and row[2] == "TX" for row in without)
    with_text = parse_segments(build_oru(message_input(findings_text="Lesion.")))
    assert any(row[0] == "OBX" and row[2] == "TX" for row in with_text)


def test_the_payload_wrapper_reports_its_own_status():
    payload = build_hl7_payload(
        case_id="CASE-1",
        subject_identifier="SUBJ-1",
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc",
        volumes_ml=dict(VOLUMES),
        effective_at=WHEN,
    )
    assert payload.fmt == "hl7v2"
    assert payload.filename.endswith(".hl7")
    assert payload.designation == disclaimer("unet3d-v1", "ckpt-abc")


# -- transmission is a separate, gated act ---------------------------------------------

class FakeSettings:
    def __init__(self, **kwargs):
        self.interop_transmit_enabled = kwargs.get("enabled", False)
        self.interop_fhir_base_url = kwargs.get("fhir", None)
        self.interop_hl7_endpoint = kwargs.get("hl7", None)


def test_transmission_is_refused_when_disabled():
    outcome = transmission_target(FakeSettings(fhir="https://example.invalid"), "fhir")
    assert isinstance(outcome, InteropRefusal)
    assert outcome.code == TRANSMIT_DISABLED


def test_transmission_is_refused_without_an_endpoint():
    outcome = transmission_target(FakeSettings(enabled=True), "fhir")
    assert isinstance(outcome, InteropRefusal)
    assert outcome.code == TRANSMIT_NO_ENDPOINT


def test_transmission_never_guesses_a_default_destination():
    outcome = transmission_target(FakeSettings(enabled=True, fhir="   "), "fhir")
    assert isinstance(outcome, InteropRefusal)
    assert outcome.code == TRANSMIT_NO_ENDPOINT


def test_a_configured_endpoint_is_returned_per_format():
    settings = FakeSettings(enabled=True, fhir="https://fhir.invalid", hl7="hl7://host:2575")
    assert transmission_target(settings, "fhir") == "https://fhir.invalid"
    assert transmission_target(settings, "hl7v2") == "hl7://host:2575"


# -- inbound molecular reconciliation ---------------------------------------------------

def test_an_absent_field_is_fillable():
    outcome = reconcile_molecular(
        subject_id="S1",
        stored={"mgmt_promoter": "unknown"},
        incoming={"mgmt_promoter": "methylated"},
    )
    assert outcome.fills == {"mgmt_promoter": "methylated"}
    assert not outcome.has_conflicts


def test_a_disagreement_is_a_conflict_and_is_never_filled():
    outcome = reconcile_molecular(
        subject_id="S1",
        stored={"idh_status": "wildtype"},
        incoming={"idh_status": "mutant"},
    )
    assert outcome.has_conflicts
    assert outcome.fills == {}
    assert outcome.of(CONFLICT)[0].stored == "wildtype"
    assert outcome.payload()["applied_automatically"] is False


def test_matching_values_agree_and_change_nothing():
    outcome = reconcile_molecular(
        subject_id="S1",
        stored={"idh_status": "mutant"},
        incoming={"idh_status": "Mutant"},
    )
    assert [item.field_name for item in outcome.of(AGREE)] == ["idh_status"]
    assert outcome.fills == {}


def test_synonyms_are_mapped_but_unknown_words_are_not_guessed():
    outcome = reconcile_molecular(
        subject_id="S1",
        stored={"idh_status": "unknown", "atrx_status": "unknown"},
        incoming={"idh_status": "wild-type", "atrx_status": "banana"},
    )
    assert outcome.fills == {"idh_status": "wildtype"}
    ignored = {item.field_name for item in outcome.of(IGNORED)}
    assert "atrx_status" in ignored


def test_a_field_this_application_does_not_model_is_ignored():
    outcome = reconcile_molecular(
        subject_id="S1", stored={}, incoming={"braf_v600e": "positive"}
    )
    assert outcome.fills == {}
    assert outcome.of(IGNORED)[0].field_name == "braf_v600e"


def test_a_marker_reported_as_unknown_does_not_overwrite_a_value():
    outcome = reconcile_molecular(
        subject_id="S1",
        stored={"idh_status": "mutant"},
        incoming={"idh_status": "unknown"},
    )
    assert outcome.fills == {}
    assert not outcome.has_conflicts
    assert outcome.of(IGNORED)[0].field_name == "idh_status"


def test_a_grade_disagreement_is_a_conflict_with_its_reason():
    outcome = reconcile_molecular(
        subject_id="S1", stored={"who_grade": 4}, incoming={"who_grade": "III"}
    )
    conflict = outcome.of(CONFLICT)[0]
    assert conflict.field_name == "who_grade"
    assert conflict.incoming == 3
    assert "cohort premise" in conflict.detail


def test_roman_and_arabic_grades_are_read_the_same_way():
    for value in ("IV", "4", "WHO IV", " iv "):
        outcome = reconcile_molecular(
            subject_id="S1", stored={"who_grade": None}, incoming={"who_grade": value}
        )
        assert outcome.fills == {"who_grade": 4}, value


def test_a_percentage_is_parsed_and_bounded():
    good = reconcile_molecular(
        subject_id="S1", stored={"ki67_percent": None}, incoming={"ki67_percent": "12.4%"}
    )
    assert good.fills == {"ki67_percent": 12.4}
    bad = reconcile_molecular(
        subject_id="S1", stored={"ki67_percent": None}, incoming={"ki67_percent": "140"}
    )
    assert bad.fills == {}
    assert bad.of(IGNORED)[0].detail.startswith("Outside")


def test_apply_fills_writes_only_the_fillable_fields():
    class Record:
        idh_status = "wildtype"
        mgmt_promoter = "unknown"

    record = Record()
    outcome = reconcile_molecular(
        subject_id="S1",
        stored={"idh_status": "wildtype", "mgmt_promoter": "unknown"},
        incoming={"idh_status": "mutant", "mgmt_promoter": "methylated"},
    )
    changed = apply_fills(record, outcome)
    assert changed == ["mgmt_promoter"]
    assert record.mgmt_promoter == "methylated"
    # The conflict was not applied, whatever the caller wanted.
    assert record.idh_status == "wildtype"


def test_the_payload_says_nothing_was_written():
    payload = reconcile_molecular(
        subject_id="S1", stored={"idh_status": "wildtype"}, incoming={"idh_status": "mutant"}
    ).payload()
    assert payload["applied_automatically"] is False
    assert payload["safe_to_fill"] == {}
    assert payload["conflicts"][0]["field"] == "idh_status"
    assert "Nothing has been written" in payload["note"]
