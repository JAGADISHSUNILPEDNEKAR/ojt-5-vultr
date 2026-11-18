"""Preprocessing refuses a study before inference when the training contract is unmet."""

from __future__ import annotations

from pydicom import dcmread
from pydicom.filebase import DicomBytesIO
from pydicom.uid import generate_uid

from app.dicom.deidentify import DeidentificationRefusal, deidentify_bytes
from app.dicom.modality import ReaderOverride
from app.dicom.objects import parse_dicom
from app.dicom.pipeline import inference_eligible, preprocess
from app.validation.input_domain import assess
from tests.dicom_factory import (
    PATIENT_SENTINEL,
    complete_provenance_document,
    encode_slice,
    four_modality_study,
    series_bytes,
)

import numpy as np


def _parsed(files: list[tuple[str, bytes]]):
    return [parse_dicom(blob) for _name, blob in files]


def test_identified_study_is_refused_before_similarity(monkeypatch) -> None:
    calls = {"n": 0}

    def _boom(_volumes):
        calls["n"] += 1
        raise AssertionError("similarity ran")

    monkeypatch.setattr("app.validation.input_domain.assess", _boom)
    monkeypatch.setattr("app.dicom.similarity.assess", _boom)
    document = preprocess(_parsed(four_modality_study()))
    assert document["status"] == "refused"
    assert document["reason_code"] == "missing_required_training_contract_parameter"
    assert document["inference_eligible"] is False
    assert document["similarity"]["status"] == "not_run"
    assert document["similarity"]["treated_as_pass"] is False
    assert document["similarity"]["source"] is None
    assert calls["n"] == 0
    by_name = {stage["name"]: stage for stage in document["stages"]}
    assert by_name["resample_1mm"]["status"] == "passed"
    assert by_name["sri24_registration"]["status"] == "unavailable"
    assert by_name["sri24_registration"]["transform_sha256"] is None
    assert by_name["skull_stripping"]["status"] == "unavailable"
    assert by_name["skull_stripping"]["mask_sha256"] is None
    assert by_name["input_similarity"]["status"] == "not_run"
    assert "incomplete" in document["disclaimer"]
    assert "Preprocessing changes the images the models see." in document["disclaimer"]
    assert inference_eligible(document) is False


def test_anisotropic_flair_does_not_share_a_grid() -> None:
    files = four_modality_study()
    study = parse_dicom(files[0][1]).study_instance_uid
    frame = parse_dicom(files[0][1]).frame_of_reference_uid
    # Replace FLAIR slices with a thicker stack. Do not invent a common atlas grid.
    files = [(name, blob) for name, blob in files if name != "flair.dcm"]
    for blob in series_bytes(
        study_uid=study,
        frame_uid=frame,
        description="AX FLAIR",
        echo_time=90,
        repetition_time=9000,
        inversion_time=2500,
        slices=3,
        spacing_mm=5.0,
        thickness_mm=5.0,
        fill=20,
    ):
        files.append(("flair.dcm", blob))
    document = preprocess(_parsed(files))
    assert document["status"] == "refused"
    assert document["reason_code"] == "incompatible_reference_space_geometry"
    assert document["inference_eligible"] is False
    assert document["similarity"]["status"] == "not_run"


def test_duplicate_sop_is_refused() -> None:
    study = generate_uid()
    frame = generate_uid()
    blobs = series_bytes(
        study_uid=study,
        frame_uid=frame,
        description="AX T1",
        echo_time=10,
        repetition_time=500,
        duplicate_sop=True,
    )
    document = preprocess([parse_dicom(blob) for blob in blobs])
    assert document["reason_code"] == "duplicate_instance"
    assert document["inference_eligible"] is False


def test_enhanced_mr_and_compressed_transfer_are_refused() -> None:
    plane = np.zeros((4, 4), dtype=np.uint16)
    study = generate_uid()
    enhanced = encode_slice(
        pixels=plane,
        study_uid=study,
        series_uid=generate_uid(),
        frame_uid=generate_uid(),
        sop_class="1.2.840.10008.5.1.4.1.1.4.1",
    )
    compressed = encode_slice(
        pixels=plane,
        study_uid=study,
        series_uid=generate_uid(),
        frame_uid=generate_uid(),
        transfer_syntax="1.2.840.10008.1.2.4.50",
        include_pixels=False,
    )
    assert preprocess([parse_dicom(enhanced)])["reason_code"] == "unsupported_multiframe"
    assert preprocess([parse_dicom(compressed)])["reason_code"] == "unsupported_transfer_syntax"


def test_mixed_studies_are_not_combined() -> None:
    left = four_modality_study()
    right = four_modality_study()
    document = preprocess(_parsed(left[:2] + right[:2]))
    assert document["reason_code"] == "mixed_study"


def test_corrupt_bytes_are_refused() -> None:
    document = preprocess([parse_dicom(b"not-a-dicom-object")])
    assert document["reason_code"] == "corrupt_dicom"
    assert document["similarity"]["status"] == "not_run"


def test_two_t1_series_wait_for_a_reader() -> None:
    files = four_modality_study()
    first = parse_dicom(files[0][1])
    extra = series_bytes(
        study_uid=first.study_instance_uid,
        frame_uid=first.frame_of_reference_uid,
        description="SAG T1",
        echo_time=11,
        repetition_time=480,
        fill=15,
    )
    files = files + [("t1b.dcm", blob) for blob in extra]
    document = preprocess(_parsed(files))
    assert document["status"] == "awaiting_review"
    assert document["reader_intervention_possible"] is True
    assert document["similarity"]["status"] == "not_run"
    assert document["inference_eligible"] is False


def test_reader_override_is_recorded_and_still_not_inferable() -> None:
    files = four_modality_study()
    instances = _parsed(files)
    # Drop the automatic T1 series and leave two undescribed series plus the other three.
    kept = [item for item in instances if item.series_description != "AX T1"]
    study = kept[0].study_instance_uid
    frame = kept[0].frame_of_reference_uid
    ambiguous = series_bytes(
        study_uid=study,
        frame_uid=frame,
        description="PRE",
        echo_time=None,
        repetition_time=None,
        fill=11,
    )
    other = series_bytes(
        study_uid=study,
        frame_uid=frame,
        description="POST",
        echo_time=None,
        repetition_time=None,
        fill=12,
    )
    instances = kept + [parse_dicom(blob) for blob in ambiguous + other]
    waiting = preprocess(instances)
    assert waiting["status"] == "awaiting_review"
    by_description: dict[str, str] = {}
    for item in instances:
        if item.series_description and item.series_instance_uid:
            by_description[item.series_description] = item.series_instance_uid
    overrides = [
        ReaderOverride(by_description["PRE"], "t1", "reader-1", "2026-11-14T00:00:00Z", "pre-contrast"),
        ReaderOverride(by_description["AX T1 GAD"], "t1ce", "reader-1", "2026-11-14T00:00:00Z", None),
        ReaderOverride(by_description["AX T2"], "t2", "reader-1", "2026-11-14T00:00:00Z", None),
        ReaderOverride(by_description["AX FLAIR"], "flair", "reader-1", "2026-11-14T00:00:00Z", None),
    ]
    confirmed = preprocess(instances, overrides=overrides)
    assert confirmed["modality_assignment"]["state"] == "reader_confirmed"
    assert confirmed["modality_assignment"]["overrides"][0]["actor"] == "reader-1"
    assert confirmed["status"] == "refused"
    assert confirmed["reason_code"] == "missing_required_training_contract_parameter"
    assert confirmed["inference_eligible"] is False


def test_deidentification_drops_the_sentinel_and_keeps_geometry() -> None:
    blob = four_modality_study()[0][1]
    cleaned, manifest = deidentify_bytes(blob)
    assert PATIENT_SENTINEL.encode() not in cleaned
    assert b"MRN-SECRET" not in cleaned
    assert manifest.claim.startswith("de-identification")
    assert manifest.pixel_embedded_annotations == "not_inspected"
    dataset = dcmread(DicomBytesIO(cleaned))
    assert "PatientName" not in dataset
    assert "PatientID" not in dataset
    assert dataset.SeriesDescription == "AX T1"
    assert dataset.ImagePositionPatient is not None
    burned = encode_slice(
        pixels=np.zeros((4, 4), dtype=np.uint16),
        study_uid=generate_uid(),
        series_uid=generate_uid(),
        frame_uid=generate_uid(),
    )
    burned_ds = dcmread(DicomBytesIO(burned))
    burned_ds.BurnedInAnnotation = "YES"
    raw = DicomBytesIO()
    burned_ds.save_as(raw)
    try:
        deidentify_bytes(raw.getvalue())
    except DeidentificationRefusal as exc:
        assert exc.code == "unsupported_identifying_content"
    else:
        raise AssertionError("burned-in annotation was stored")


def test_localizer_is_excluded_and_not_a_model_slot() -> None:
    files = four_modality_study()
    first = parse_dicom(files[0][1])
    scout = series_bytes(
        study_uid=first.study_instance_uid,
        frame_uid=first.frame_of_reference_uid,
        description="SCOUT",
        echo_time=10,
        repetition_time=500,
        slices=3,
        image_type=["ORIGINAL", "PRIMARY", "LOCALIZER"],
        positions=[0.0, 5.0, 40.0],
        fill=1,
    )
    files = files + [("scout.dcm", blob) for blob in scout]
    document = preprocess(_parsed(files))
    assert document["reason_code"] == "missing_required_training_contract_parameter"
    scouts = [row for row in document["series"] if row["excluded_reason"] == "localizer"]
    assert scouts
    assert all(row["assigned_modality"] != "t1" for row in scouts)


def test_eligibility_requires_real_artifacts() -> None:
    document = preprocess(_parsed(four_modality_study()))
    forged = {
        "stages": [
            {"name": name, "status": "passed", "transform_sha256": None, "mask_sha256": None}
            for name in (
                "instance_validation",
                "series_integrity",
                "modality_identification",
                "volume_assembly",
                "orientation_lps",
                "resample_1mm",
                "common_grid",
                "sri24_registration",
                "skull_stripping",
                "contract_validation",
                "input_similarity",
            )
        ],
        "similarity": {
            "status": "within_reference",
            "source": "preprocessed_model_inputs",
            "treated_as_pass": False,
            "input_checksums": {"t1": "a", "t1ce": "b", "t2": "c", "flair": "d"},
        },
    }
    assert inference_eligible(forged) is False
    forged["stages"][7]["transform_sha256"] = "abc"
    forged["stages"][8]["mask_sha256"] = "def"
    # Item 20G: checksums alone are no longer enough. Without software
    # versions, parameters, I/O checksums, geometry and source references,
    # an all-"passed" document stays ineligible.
    assert inference_eligible(forged) is False
    complete = complete_provenance_document()
    assert inference_eligible(complete) is True
    complete["similarity"]["status"] = "not_available"
    assert inference_eligible(complete) is False
    complete["similarity"]["status"] = "not_run"
    assert inference_eligible(complete) is False
    # The real assess function is what a passed contract would call. This test
    # only checks that a not_available result cannot be treated as eligible.
    assert assess({}) .status == "not_available"
