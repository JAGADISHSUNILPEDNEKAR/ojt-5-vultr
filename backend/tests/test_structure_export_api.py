"""Items 21 and 22 over HTTP: the refusal path, the audit rows, and the gates.

A NIfTI-uploaded case is the common case in this test suite and it is exactly the
case item 21 must refuse: no DICOM ingest means no source SOP Instance UIDs. So
these tests assert the refusal is the one that happens, with its reason, and that
the refusal itself is recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.dicom.export_eligibility import (
    NOT_A_DICOM_CASE,
    NO_ATLAS_TRANSFORM_RECORDED,
    NO_SOURCE_GEOMETRY_RECORDED,
    MIN_PROVENANCE_SCHEMA,
    Refusal,
    atlas_transforms,
    plan_export,
)
from tests.conftest import file_tuple, wait_for_job, write_nifti


def completed(client: TestClient, tmp_path: Path) -> dict:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for name in ("t1", "t1ce", "t2", "flair"):
        path = write_nifti(tmp_path / f"{name}.nii.gz", shape=(8, 8, 8))
        assert (
            client.post(
                f"/api/v1/cases/{case_id}/files/{name}", files={"file": file_tuple(path)}
            ).status_code
            == 200
        )
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    job = wait_for_job(client, job_id, timeout=30.0)
    assert job["status"] == "COMPLETED", job
    return {"case_id": case_id, "result_id": job["result_id"]}


# -- item 21 over HTTP -----------------------------------------------------------------

def test_a_nifti_case_is_refused_for_both_object_types(client, tmp_path):
    ids = completed(client, tmp_path)
    for route in ("dicom-seg", "rtstruct"):
        response = client.post(
            f"/api/v1/results/{ids['result_id']}/export/{route}"
        )
        assert response.status_code == 409, response.text
        body = response.json()
        detail = json.dumps(body)
        assert "SOP Instance UID" in detail
        assert "misregister" in detail or "wrong coordinates" in detail


def test_the_eligibility_route_explains_why_before_the_reader_tries(client, tmp_path):
    ids = completed(client, tmp_path)
    response = client.get(
        f"/api/v1/results/{ids['result_id']}/export/structure-eligibility"
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["eligible"] is False
    assert body["reason_code"] == NOT_A_DICOM_CASE
    assert "SOP Instance UID" in body["detail"]


def test_a_refusal_is_itself_recorded_in_the_audit_trail(client, tmp_path):
    ids = completed(client, tmp_path)
    client.post(f"/api/v1/results/{ids['result_id']}/export/dicom-seg")
    events = client.get("/api/v1/activity?limit=50").json()
    rows = events["events"] if isinstance(events, dict) else events
    actions = [row["action"] for row in rows]
    assert "export.structure_refused" in actions
    row = next(r for r in rows if r["action"] == "export.structure_refused")
    assert NOT_A_DICOM_CASE in (row.get("detail") or "")


def test_export_needs_the_export_permission(anon_client, tmp_path):
    response = anon_client.post("/api/v1/results/whatever/export/dicom-seg")
    assert response.status_code in (401, 403)


def test_an_unknown_result_is_not_found(client):
    response = client.post("/api/v1/results/does-not-exist/export/rtstruct")
    assert response.status_code == 404


def test_the_origin_query_only_accepts_model_or_reader(client, tmp_path):
    ids = completed(client, tmp_path)
    response = client.post(
        f"/api/v1/results/{ids['result_id']}/export/dicom-seg?origin=somethingelse"
    )
    assert response.status_code == 422


# -- the eligibility gate, directly ----------------------------------------------------

def test_an_old_provenance_schema_is_refused_by_version():
    plan = plan_export(provenance={"schema_version": 1}, run_id="r1")
    assert isinstance(plan, Refusal)
    assert plan.code == NO_SOURCE_GEOMETRY_RECORDED


def test_an_empty_provenance_is_refused_as_not_a_dicom_case():
    plan = plan_export(provenance=None, run_id="r1")
    assert isinstance(plan, Refusal)
    assert plan.code == NOT_A_DICOM_CASE


def test_geometry_without_a_transform_is_refused():
    provenance = {
        "schema_version": MIN_PROVENANCE_SCHEMA,
        "export_geometry": [
            {
                "assigned_modality": "t1ce",
                "series_instance_uid": "1.2.8.80",
                "frame_of_reference_uid": "1.2.7.70",
                "shape": [4, 4, 2],
                "image_orientation": [1, 0, 0, 0, 1, 0],
                "origin_lps": [0, 0, 0],
                "pixel_spacing": [1.0, 1.0],
                "slice_spacing": 1.0,
                "sop_instance_uids": ["1.1", "1.2"],
            }
        ],
        "stages": [],
    }
    plan = plan_export(provenance=provenance, run_id="r1")
    assert isinstance(plan, Refusal)
    assert plan.code == NO_ATLAS_TRANSFORM_RECORDED


def test_the_transform_is_read_only_from_a_passed_stage_with_the_right_convention():
    identity = np.eye(4).tolist()
    def stage(status="passed", frame="RAS", direction="fixed_to_moving"):
        return {
            "name": "sri24_registration",
            "status": status,
            "parameters": {
                "matrix_frame": frame,
                "transform_direction": direction,
                "matrices": {"t1ce": identity},
            },
        }

    assert atlas_transforms({"stages": [stage()]}) == {"t1ce": identity}
    # A failed stage, a different frame or a different direction are all treated
    # as having no usable transform rather than being reinterpreted.
    assert atlas_transforms({"stages": [stage(status="failed")]}) == {}
    assert atlas_transforms({"stages": [stage(frame="LPS")]}) == {}
    assert atlas_transforms({"stages": [stage(direction="moving_to_fixed")]}) == {}


def test_a_series_that_was_never_assigned_is_refused_by_uid():
    provenance = {
        "schema_version": MIN_PROVENANCE_SCHEMA,
        "export_geometry": [
            {
                "assigned_modality": None,
                "series_instance_uid": "1.2.8.80",
                "frame_of_reference_uid": "1.2.7.70",
                "shape": [4, 4, 2],
                "image_orientation": [1, 0, 0, 0, 1, 0],
                "origin_lps": [0, 0, 0],
                "pixel_spacing": [1.0, 1.0],
                "slice_spacing": 1.0,
                "sop_instance_uids": ["1.1", "1.2"],
            }
        ],
    }
    plan = plan_export(
        provenance=provenance, run_id="r1", series_instance_uid="1.2.8.80"
    )
    assert isinstance(plan, Refusal)
    assert plan.code == "series_not_assigned"


def test_geometry_without_a_frame_of_reference_is_refused():
    provenance = {
        "schema_version": MIN_PROVENANCE_SCHEMA,
        "export_geometry": [
            {
                "assigned_modality": "t1ce",
                "series_instance_uid": "1.2.8.80",
                "frame_of_reference_uid": None,
                "shape": [4, 4, 2],
                "image_orientation": [1, 0, 0, 0, 1, 0],
                "origin_lps": [0, 0, 0],
                "pixel_spacing": [1.0, 1.0],
                "slice_spacing": 1.0,
                "sop_instance_uids": ["1.1", "1.2"],
            }
        ],
    }
    plan = plan_export(provenance=provenance, run_id="r1")
    assert isinstance(plan, Refusal)
    assert plan.code == "no_frame_of_reference_recorded"


def test_a_complete_record_plans_an_export():
    provenance = {
        "schema_version": MIN_PROVENANCE_SCHEMA,
        "profile": "clinical-dicom-v2",
        "profile_version": 1,
        "study_instance_uid": "1.2.6.60",
        "software_versions": {"numpy": "2.5.3"},
        "export_geometry": [
            {
                "assigned_modality": "t1ce",
                "series_instance_uid": "1.2.8.80",
                "frame_of_reference_uid": "1.2.7.70",
                "sop_class_uid": "1.2.840.10008.5.1.4.1.1.4",
                "shape": [4, 4, 2],
                "image_orientation": [1, 0, 0, 0, 1, 0],
                "origin_lps": [0, 0, 0],
                "pixel_spacing": [1.0, 1.0],
                "slice_spacing": 1.0,
                "sop_instance_uids": ["1.1", "1.2"],
            }
        ],
        "stages": [
            {
                "name": "sri24_registration",
                "status": "passed",
                "parameters": {
                    "matrix_frame": "RAS",
                    "transform_direction": "fixed_to_moving",
                    "matrices": {"t1ce": np.eye(4).tolist()},
                },
            }
        ],
    }
    plan = plan_export(provenance=provenance, run_id="run-1")
    assert not isinstance(plan, Refusal)
    assert plan.modality == "t1ce"
    assert plan.grid.series_instance_uid == "1.2.8.80"
    assert plan.grid.frame_of_reference_uid == "1.2.7.70"
    assert plan.software_versions == ("numpy=2.5.3",)
    assert plan.run_id == "run-1"


# -- item 22 over HTTP -----------------------------------------------------------------

def test_a_fhir_report_is_built_for_a_nifti_case(client, tmp_path):
    """Item 22 does not need DICOM: a report is a document, not a geometry object."""
    ids = completed(client, tmp_path)
    response = client.post(f"/api/v1/results/{ids['result_id']}/interop/fhir")
    assert response.status_code == 200, response.text
    assert response.headers["X-Research-Use-Only"] == "true"
    assert response.headers["X-Report-Status"] == "preliminary"
    assert response.headers["X-Transmitted"] == "false"
    bundle = response.json()
    assert bundle["resourceType"] == "Bundle"
    report = next(
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "DiagnosticReport"
    )
    assert report["status"] == "preliminary"
    assert "RESEARCH USE ONLY" in report["conclusion"]


def test_an_hl7_message_is_built_and_is_carriage_return_separated(client, tmp_path):
    ids = completed(client, tmp_path)
    response = client.post(f"/api/v1/results/{ids['result_id']}/interop/hl7-oru")
    assert response.status_code == 200, response.text
    body = response.text
    assert body.startswith("MSH|")
    assert "\r" in body
    assert "ORU^R01^ORU_R01" in body


def test_building_a_payload_is_recorded_as_its_own_act(client, tmp_path):
    ids = completed(client, tmp_path)
    client.post(f"/api/v1/results/{ids['result_id']}/interop/fhir")
    client.post(f"/api/v1/results/{ids['result_id']}/interop/hl7-oru")
    events = client.get("/api/v1/activity?limit=50").json()
    rows = events["events"] if isinstance(events, dict) else events
    actions = [row["action"] for row in rows]
    assert "interop.fhir_report_built" in actions
    assert "interop.hl7_oru_built" in actions
    for row in rows:
        if row["action"] in ("interop.fhir_report_built", "interop.hl7_oru_built"):
            assert "not transmitted" in (row.get("detail") or "")


def test_transmission_is_refused_by_default(client, tmp_path):
    ids = completed(client, tmp_path)
    response = client.post(f"/api/v1/results/{ids['result_id']}/interop/transmit?fmt=fhir")
    assert response.status_code == 409, response.text
    assert "disabled" in json.dumps(response.json()).lower()


def test_a_refused_transmission_is_recorded(client, tmp_path):
    ids = completed(client, tmp_path)
    client.post(f"/api/v1/results/{ids['result_id']}/interop/transmit?fmt=hl7v2")
    events = client.get("/api/v1/activity?limit=50").json()
    rows = events["events"] if isinstance(events, dict) else events
    assert "interop.transmission_refused" in [row["action"] for row in rows]


def test_inbound_molecular_reports_a_proposal_and_writes_nothing(client):
    response = client.post(
        "/api/v1/interop/molecular",
        json={
            "subject_id": "no-such-subject",
            "values": {"idh_status": "mutant"},
            "source": "lab-feed",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["applied_automatically"] is False
    assert body["applied"] == []
    assert "Nothing has been written" in body["note"]


def test_inbound_molecular_needs_the_clinical_write_permission(anon_client):
    response = anon_client.post(
        "/api/v1/interop/molecular", json={"subject_id": "s", "values": {}}
    )
    assert response.status_code in (401, 403)


# -- the happy path, through the service ------------------------------------------------

def _complete_provenance(slices: int = 4) -> dict:
    """A clinical-dicom-v2 record with geometry and an identity transform."""
    return {
        "schema_version": MIN_PROVENANCE_SCHEMA,
        "profile": "clinical-dicom-v2",
        "profile_version": 1,
        "study_instance_uid": "1.2.6.60",
        "software_versions": {"numpy": "2.5.3"},
        "export_geometry": [
            {
                "assigned_modality": "t1ce",
                "series_instance_uid": "1.2.8.80",
                "frame_of_reference_uid": "1.2.7.70",
                "sop_class_uid": "1.2.840.10008.5.1.4.1.1.4",
                "shape": [12, 12, slices],
                "image_orientation": [1, 0, 0, 0, 1, 0],
                "origin_lps": [-5.0, -6.0, 2.0],
                "pixel_spacing": [1.0, 1.0],
                "slice_spacing": 1.0,
                "sop_instance_uids": [f"1.2.9.{i}" for i in range(slices)],
            }
        ],
        "stages": [
            {
                "name": "sri24_registration",
                "status": "passed",
                "parameters": {
                    "matrix_frame": "RAS",
                    "transform_direction": "fixed_to_moving",
                    "matrices": {"t1ce": np.eye(4).tolist()},
                },
            }
        ],
    }


def _mask_file(tmp_path: Path, slices: int = 4) -> Path:
    """A label map on the same grid as the fake series, so identity maps it 1:1."""
    import nibabel as nib

    from app.dicom.export_eligibility import plan_export as _plan

    plan = _plan(provenance=_complete_provenance(slices), run_id="r")
    array = np.zeros(plan.grid.shape, dtype=np.int16)
    array[3:8, 3:8, 1] = 2          # oedema
    array[4:7, 4:7, 1] = 1          # necrotic core
    array[5, 5, 1] = 4              # enhancing
    path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(array, plan.grid.affine), str(path))
    return path


def test_a_complete_record_builds_a_conformant_segmentation(tmp_path):
    import io

    from pydicom import dcmread

    from app.services.structure_export import SEG, ExportResult, build_exports

    outcome = build_exports(
        mask_path=_mask_file(tmp_path),
        provenance=_complete_provenance(),
        run_id="run-1",
        object_type=SEG,
        origin="model",
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc",
        case_id="CASE-1",
    )
    assert isinstance(outcome, ExportResult), outcome
    assert outcome.structures == ("WT", "TC", "ET")
    assert outcome.frame_of_reference_uid == "1.2.7.70"
    assert outcome.series_instance_uid_source == "1.2.8.80"
    read = dcmread(io.BytesIO(outcome.content))
    assert read.Modality == "SEG"
    assert read.StudyInstanceUID == "1.2.6.60"
    assert read.FrameOfReferenceUID == "1.2.7.70"
    # Three segments, each present on exactly one slice.
    assert len(read.SegmentSequence) == 3
    assert int(read.NumberOfFrames) == 3
    for frame in read.PerFrameFunctionalGroupsSequence:
        source = frame.DerivationImageSequence[0].SourceImageSequence[0]
        assert source.ReferencedSOPInstanceUID == "1.2.9.1"


def test_a_complete_record_builds_a_structure_set_with_contours(tmp_path):
    import io

    from pydicom import dcmread

    from app.services.structure_export import RTSTRUCT, ExportResult, build_exports

    outcome = build_exports(
        mask_path=_mask_file(tmp_path),
        provenance=_complete_provenance(),
        run_id="run-1",
        object_type=RTSTRUCT,
        origin="model",
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc",
        case_id="CASE-1",
    )
    assert isinstance(outcome, ExportResult), outcome
    read = dcmread(io.BytesIO(outcome.content))
    assert read.Modality == "RTSTRUCT"
    assert [item.ROIName for item in read.StructureSetROISequence] == [
        "RESEARCH-WT",
        "RESEARCH-TC",
        "RESEARCH-ET",
    ]
    assert "RESEARCH" in read.StructureSetLabel
    for roi in read.ROIContourSequence:
        for contour in roi.ContourSequence:
            assert contour.ContourImageSequence[0].ReferencedSOPInstanceUID == "1.2.9.1"


def test_the_reader_object_is_named_and_numbered_apart_from_the_model_one(tmp_path):
    import io

    from pydicom import dcmread

    from app.services.structure_export import RTSTRUCT, build_exports

    common = dict(
        mask_path=_mask_file(tmp_path),
        provenance=_complete_provenance(),
        run_id="run-1",
        object_type=RTSTRUCT,
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc",
        case_id="CASE-1",
    )
    model = build_exports(origin="model", **common)
    reader = build_exports(origin="reader", interpreter="reader@example.com", **common)
    first = dcmread(io.BytesIO(model.content))
    second = dcmread(io.BytesIO(reader.content))
    assert first.SeriesInstanceUID != second.SeriesInstanceUID
    assert first.StructureSetName != second.StructureSetName
    assert first.StructureSetROISequence[0].ROIGenerationAlgorithm == "AUTOMATIC"
    assert second.StructureSetROISequence[0].ROIGenerationAlgorithm == "MANUAL"
    assert second.RTROIObservationsSequence[0].ROIInterpreter == "reader@example.com"
    assert model.filename != reader.filename


def test_an_empty_mask_is_refused_rather_than_exported_blank(tmp_path):
    import nibabel as nib

    from app.dicom.export_eligibility import EMPTY_SEGMENTATION, plan_export
    from app.services.structure_export import SEG, build_exports

    plan = plan_export(provenance=_complete_provenance(), run_id="r")
    path = tmp_path / "empty.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros(plan.grid.shape, dtype=np.int16), plan.grid.affine),
        str(path),
    )
    outcome = build_exports(
        mask_path=path,
        provenance=_complete_provenance(),
        run_id="run-1",
        object_type=SEG,
        origin="model",
        model_version="m",
        checkpoint_id="c",
        case_id="CASE-1",
    )
    assert isinstance(outcome, Refusal)
    assert outcome.code == EMPTY_SEGMENTATION


def test_a_missing_mask_file_is_refused(tmp_path):
    from app.dicom.export_eligibility import NO_SEGMENTATION
    from app.services.structure_export import SEG, build_exports

    outcome = build_exports(
        mask_path=tmp_path / "absent.nii.gz",
        provenance=_complete_provenance(),
        run_id="run-1",
        object_type=SEG,
        origin="model",
        model_version="m",
        checkpoint_id="c",
        case_id="CASE-1",
    )
    assert isinstance(outcome, Refusal)
    assert outcome.code == NO_SEGMENTATION


def test_the_exported_voxel_counts_match_the_nested_regions(tmp_path):
    import io

    from pydicom import dcmread
    from pydicom.pixels import unpack_bits

    from app.services.structure_export import SEG, build_exports

    outcome = build_exports(
        mask_path=_mask_file(tmp_path),
        provenance=_complete_provenance(),
        run_id="run-1",
        object_type=SEG,
        origin="model",
        model_version="m",
        checkpoint_id="c",
        case_id="CASE-1",
    )
    read = dcmread(io.BytesIO(outcome.content))
    bits = unpack_bits(read.PixelData)[
        : int(read.NumberOfFrames) * read.Rows * read.Columns
    ].reshape(int(read.NumberOfFrames), read.Rows, read.Columns)
    counts: dict[str, int] = {}
    for frame, group in zip(bits, read.PerFrameFunctionalGroupsSequence):
        number = int(group.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        label = read.SegmentSequence[number - 1].SegmentLabel
        counts[label] = counts.get(label, 0) + int(frame.sum())
    # 5x5 oedema block = 25 whole tumour; 3x3 core = 9; 1 enhancing voxel.
    assert counts == {"RESEARCH-WT": 25, "RESEARCH-TC": 9, "RESEARCH-ET": 1}


def test_the_fhir_report_actually_carries_the_measured_volumes(client, tmp_path):
    """A report with no observations is a silent failure, so assert they are there.

    `measurements` is a MeasurementsInfo object, not a list; reading it as a list
    produced a well-formed report with zero observations and no error.
    """
    ids = completed(client, tmp_path)
    measured = client.get(f"/api/v1/results/{ids['result_id']}/measurements").json()
    body = measured.get("measurements", measured)
    composites = body.get("composites") or []
    present = {item["key"]: item["volume_cm3"] for item in composites if item["present"]}

    bundle = client.post(f"/api/v1/results/{ids['result_id']}/interop/fhir").json()
    observations = [
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "Observation"
    ]
    reported = {
        observation["code"]["coding"][0]["code"]: observation["valueQuantity"]["value"]
        for observation in observations
    }
    assert observations, "the report carried no observations"
    for key, volume in present.items():
        code = f"{key.lower()}-volume"
        assert code in reported, f"{key} is measured but not reported"
        # cm3 and mL are the same unit; the value must not be rescaled.
        assert reported[code] == round(float(volume), 2)
    for observation in observations:
        assert observation["valueQuantity"]["code"] == "mL"


def test_the_hl7_message_carries_the_same_volumes(client, tmp_path):
    from app.interop.hl7v2 import parse_segments

    ids = completed(client, tmp_path)
    measured = client.get(f"/api/v1/results/{ids['result_id']}/measurements").json()
    body = measured.get("measurements", measured)
    composites = body.get("composites") or []
    expected = {item["key"] for item in composites if item["present"]}
    # The non-enhancing measurement (item 11) is reported too when it exists. It
    # is not a composite region, so it is not in `composites`.
    if body.get("non_enhancing"):
        expected.add("NE")

    message = client.post(f"/api/v1/results/{ids['result_id']}/interop/hl7-oru").text
    rows = parse_segments(message)
    numeric = [row for row in rows if row[0] == "OBX" and row[2] == "NM"]
    codes = {row[3].split("^")[0] for row in numeric}
    assert codes == {f"{key.lower()}-volume" for key in expected}
    assert len(numeric) == len(expected)


def test_a_region_that_is_absent_is_not_reported_as_zero(client, tmp_path):
    """"Absent" and "measured as zero" are different statements."""
    ids = completed(client, tmp_path)
    measured = client.get(f"/api/v1/results/{ids['result_id']}/measurements").json()
    body = measured.get("measurements", measured)
    composites = body.get("composites") or []
    absent = {item["key"] for item in composites if not item["present"]}

    bundle = client.post(f"/api/v1/results/{ids['result_id']}/interop/fhir").json()
    codes = {
        entry["resource"]["code"]["coding"][0]["code"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "Observation"
    }
    for key in absent:
        assert f"{key.lower()}-volume" not in codes
