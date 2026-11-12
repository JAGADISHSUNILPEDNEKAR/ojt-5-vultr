"""Tumor board packet.

The packet is assembled from stored records and stored PNGs. These tests open
the PDF, so a mocked composer would not count. They also check that
de-identification cannot be switched off, that missing records stay missing,
and that a failed assembly does not record an export.
"""

from __future__ import annotations

import json
import struct
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.db.models import CaseFileRecord, ResultRecord
from app.db.session import SessionLocal
from app.services.deidentify import scrub_free_text
from app.services.report_pdf import PDF_DISCLAIMER
from app.services.tumor_board_service import parse_stored_measurements
from tests.conftest import authenticate
from tests.test_slice_captures import _completed, _post, view


def _reader(data: bytes) -> PdfReader:
    return PdfReader(BytesIO(data))


def _pages(data: bytes) -> list[str]:
    return [page.extract_text() or "" for page in _reader(data).pages]


def _flat(data: bytes) -> str:
    return " ".join(" ".join(_pages(data)).split())


def _images(data: bytes) -> list[tuple[int, int]]:
    found: list[tuple[int, int]] = []
    for page in _reader(data).pages:
        for image in page.images:
            width, height = struct.unpack(">II", image.data[16:24])
            found.append((width, height))
    return found


def _exports(client: TestClient, case_id: str) -> list[dict]:
    body = client.get(f"/api/v1/activity?entity_id={case_id}&limit=100").json()
    return [event for event in body["events"] if event["action"] == "export.tumor_board_packet"]


def _packet(client: TestClient, case_id: str, **extra: object):
    return client.post(f"/api/v1/cases/{case_id}/tumor-board-packet.pdf", json=extra)


def test_scrub_removes_identifier_tokens_and_keeps_clinical_words() -> None:
    scrub = scrub_free_text(
        "baseline TMZ jane@hospital.test MRN 88442211 2026-01-10",
        field_name="treatment label",
    )
    assert scrub.text is not None
    assert "jane@hospital.test" not in scrub.text
    assert "88442211" not in scrub.text
    assert "baseline" in scrub.text
    assert "TMZ" in scrub.text
    assert "2026-01-10" in scrub.text
    assert scrub.omissions


def test_a_null_volume_stays_null_and_a_zero_stays_zero() -> None:
    parsed = parse_stored_measurements(
        json.dumps(
            {
                "composites": [
                    {"key": "WT", "volume_cm3": 1.25},
                    {"key": "TC", "volume_cm3": 0},
                    {"key": "ET", "volume_cm3": None},
                ],
                "regions": [{"region": "NCR (Necrotic Core)", "volume_cm3": 0.5}],
                "derived": {"necrotic_fraction_of_core": None, "edema_to_core_ratio": 1.5},
            }
        )
    )
    assert parsed is not None
    assert parsed.whole_tumor_cm3 == 1.25
    assert parsed.tumor_core_cm3 == 0.0
    assert parsed.enhancing_cm3 is None
    assert parsed.regions_cm3["NCR (Necrotic Core)"] == 0.5
    assert parsed.derived["necrotic fraction of core"] is None
    assert parsed.derived["edema-to-core ratio"] == 1.5
    assert parsed.legacy_foreground_only is False

    legacy = parse_stored_measurements(json.dumps({"foreground_volume_cm3": 3.5}))
    assert legacy is not None
    assert legacy.whole_tumor_cm3 == 3.5
    assert legacy.tumor_core_cm3 is None
    assert legacy.enhancing_cm3 is None
    assert legacy.legacy_foreground_only is True


def test_packet_pdf_uses_stored_records_and_strips_identifiers(
    client: TestClient, app, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    case_id = created["case_id"]
    capture_id = _post(client, created["result_id"], view()).json()["capture_id"]
    me = client.get("/api/v1/auth/me").json()["user"]

    subject = client.post(
        "/api/v1/subjects", json={"label": "Jane Q. Patient"}
    ).json()
    subject_id = subject["subject_id"]
    assert (
        client.patch(
            f"/api/v1/cases/{case_id}",
            json={
                "subject_id": subject_id,
                "study_date": "2026-01-10",
                "timepoint_label": "baseline jane@hospital.test",
            },
        ).status_code
        == 200
    )
    follow_up = client.post("/api/v1/cases").json()["case_id"]
    assert (
        client.patch(
            f"/api/v1/cases/{follow_up}",
            json={
                "subject_id": subject_id,
                "study_date": "2026-02-01",
                "timepoint_label": "follow-up",
            },
        ).status_code
        == 200
    )

    # A later event is recorded first. The packet must order by the entered date.
    assert (
        client.post(
            f"/api/v1/subjects/{subject_id}/treatment",
            json={"event_type": "systemic_therapy", "start_date": "2026-03-01", "label": "TMZ"},
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"/api/v1/subjects/{subject_id}/treatment",
            json={"event_type": "surgery", "start_date": "2026-01-15", "label": "craniotomy"},
        ).status_code
        == 201
    )
    assert (
        client.put(
            f"/api/v1/subjects/{subject_id}/pathology",
            json={
                "diagnosis": "Glioblastoma, IDH status not stated",
                "tumour_family": "adult_diffuse_glioma",
                "who_grade": 4,
                "idh_status": "unknown",
                "mgmt_promoter": "not_tested",
                "codeletion_1p19q": "unknown",
            },
        ).status_code
        == 200
    )
    assert (
        client.put(
            f"/api/v1/cases/{case_id}/rano",
            json={
                "spd_mm2": 400,
                "measurement_source": "reader_entered",
                "measurable_disease": True,
                "new_lesion": False,
                "non_enhancing_progression": False,
                "steroid_dose_mg": 2,
                "clinical_status": "stable",
            },
        ).status_code
        == 200
    )

    with SessionLocal() as session:
        for row in session.query(CaseFileRecord).filter_by(case_id=case_id):
            row.original_filename = "Jane_Patient_MRN884422.nii.gz"
        result = session.query(ResultRecord).filter_by(result_id=created["result_id"]).one()
        stored = json.loads(result.measurements_json or "{}")
        for entry in stored.get("composites") or []:
            if entry.get("key") == "WT":
                entry["volume_cm3"] = 1.25
            elif entry.get("key") == "TC":
                entry["volume_cm3"] = 0
            elif entry.get("key") == "ET":
                entry["volume_cm3"] = None
        if isinstance(stored.get("derived"), dict):
            stored["derived"]["necrotic_fraction_of_core"] = None
        result.measurements_json = json.dumps(stored)
        session.commit()
        original_measurements = result.measurements_json

    foreign = _completed(client, tmp_path)
    foreign_capture = _post(client, foreign["result_id"], view(caption="foreign slice")).json()[
        "capture_id"
    ]

    assert _exports(client, case_id) == []
    rejected = _packet(client, case_id, capture_ids=[foreign_capture])
    assert rejected.status_code == 404
    assert rejected.json()["error"] == "CAPTURE_NOT_FOUND"
    assert _exports(client, case_id) == []

    preview = client.get(f"/api/v1/cases/{case_id}/tumor-board-packet")
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["deidentification"]["profile_id"] == "packet-v1"
    assert body["deidentification"]["version"] == "1"
    assert body["deidentification"]["enabled"] is True
    assert body["deidentification"]["can_disable"] is False
    assert "anonymisation" in body["deidentification"]["statement"]
    assert "Jane Q. Patient" not in preview.text
    assert me["email"] not in preview.text
    assert me["full_name"] not in preview.text
    assert "Jane_Patient_MRN884422" not in preview.text
    titles = [section["id"] for section in body["sections"]]
    assert titles == [
        "cover",
        "imaging",
        "volumes",
        "rano",
        "treatment",
        "pathology",
        "clinical_context",
        "resection",
        "provenance",
    ]
    by_id = {section["id"]: section for section in body["sections"]}
    assert by_id["volumes"]["status"] == "partial"
    assert "1 of 2" in by_id["volumes"]["detail"]
    assert by_id["imaging"]["status"] == "included"
    assert {item["capture_id"] for item in body["captures"]} == {capture_id}
    assert "not a model prediction" in body["disclaimer"]

    response = _packet(client, case_id, capture_ids=[capture_id])
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["x-deidentification-profile"] == "packet-v1"
    assert "Jane" not in response.headers.get("content-disposition", "")

    text = _flat(response.content)
    pages = _pages(response.content)
    assert len(pages) >= 2
    assert _images(response.content) == [(4, 3)]
    assert "Tumor Board Packet" in pages[0]
    assert "De-identification profile: packet-v1 version 1" in text
    assert "not a medical device" in text.lower()
    assert "it is not a model prediction" in text
    assert "No item in this packet is a diagnosis." in text
    assert "not anonymisation" in text
    assert "1.25" in text
    assert "unavailable" in text
    assert "2. MRI imaging overview" in text
    assert "3. Longitudinal tumor volume table" in text
    assert "4. RANO response assessment" in text
    assert "5. Treatment chronology" in text
    assert "6. Pathology and molecular information" in text
    assert "7. Extent of resection" in text
    assert "8. Provenance and data limitations" in text
    for earlier, later in (
        ("1. Cover", "2. MRI"),
        ("2. MRI", "3. Longitudinal"),
        ("3. Longitudinal", "4. RANO"),
        ("4. RANO", "5. Treatment"),
        ("5. Treatment", "6. Pathology"),
        ("6. Pathology", "7. Extent"),
        ("7. Extent", "8. Provenance"),
    ):
        assert text.index(earlier) < text.index(later)
    assert "RANO 2010" in text
    assert "reader_entered" in text
    assert "400" in text
    assert "not a model prediction" in text
    reader = "reader-" + me["id"].replace("-", "")[:8]
    assert reader in text
    assert me["full_name"] not in text
    assert me["email"] not in text
    assert "Jane Q. Patient" not in text
    assert "jane@hospital.test" not in text
    assert "Jane_Patient_MRN884422" not in text
    assert "nii.gz" not in text
    assert "[redacted]" in text
    assert text.index("2026-01-15") < text.index("2026-03-01")
    assert "craniotomy" in text
    assert "TMZ" in text
    assert "not recorded (not inferred)" in text
    assert "unknown" in text
    assert "not_tested" in text
    assert "not a negative result" in text
    assert "2026-02-01" in text
    assert follow_up in text
    assert "No trend line or sparkline is drawn." in text
    assert "synthetic" in text
    assert created["result_id"] in text
    assert "Extent of resection" in text

    exports = _exports(client, case_id)
    assert len(exports) == 1
    assert exports[0]["action"] == "export.tumor_board_packet"
    assert "packet-v1" in exports[0]["detail"]
    assert "Jane" not in (exports[0]["detail"] or "")
    assert me["email"] not in (exports[0]["detail"] or "")
    assert "deidentification_profile" in exports[0]["changed_fields"]

    # Source rows are unchanged.
    assert client.get(f"/api/v1/subjects/{subject_id}").json()["label"] == "Jane Q. Patient"
    pathology = client.get(f"/api/v1/subjects/{subject_id}/pathology").json()["pathology"]
    assert pathology["idh_status"] == "unknown"
    assert pathology["mgmt_promoter"] == "not_tested"
    with SessionLocal() as session:
        result = session.query(ResultRecord).filter_by(result_id=created["result_id"]).one()
        assert result.measurements_json == original_measurements

    # Item 6 still uses its own disclaimer, not this packet's profile.
    report = client.post(
        f"/api/v1/results/{created['result_id']}/report.pdf",
        json={"capture_ids": [capture_id]},
    )
    assert report.status_code == 200, report.text
    report_text = _flat(report.content)
    assert PDF_DISCLAIMER in report_text
    assert "packet-v1" not in report_text
    assert "Prepared for discussion from a research prototype." not in report_text

    with TestClient(app) as other:
        authenticate(other, email="packet-other@example.com", full_name="Other Reader")
        assert other.get(f"/api/v1/cases/{case_id}/tumor-board-packet").status_code == 404
        denied = _packet(other, case_id, capture_ids=[capture_id])
        assert denied.status_code == 404
        assert denied.json()["error"] == "CASE_NOT_FOUND"


def test_missing_records_are_stated_and_deidentification_cannot_be_disabled(
    client: TestClient,
) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    response = _packet(client, case_id)
    assert response.status_code == 200, response.text
    text = _flat(response.content)
    assert "No captured MRI slices are stored" in text
    assert "No treatment chronology has been recorded." in text
    assert "No pathology or molecular record" in text
    assert "Extent of resection has not been recorded." in text
    assert "No RANO criteria have been entered." in text
    assert "packet-v1 version 1" in text
    assert len(_exports(client, case_id)) == 1

    disabled = client.post(
        f"/api/v1/cases/{case_id}/tumor-board-packet.pdf",
        json={"deidentify": False},
    )
    assert disabled.status_code == 422
    query = client.post(
        f"/api/v1/cases/{case_id}/tumor-board-packet.pdf?deidentify=false",
        json={},
    )
    assert query.status_code == 422
    assert query.json()["error"] == "PACKET_DEIDENTIFICATION_LOCKED"
    preview = client.get(f"/api/v1/cases/{case_id}/tumor-board-packet?anonymize=true")
    assert preview.status_code == 422
    # The failed attempts did not record another export.
    assert len(_exports(client, case_id)) == 1


def test_a_failed_assembly_does_not_record_an_export(
    client: TestClient, monkeypatch
) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]

    def boom(*_args, **_kwargs):
        raise RuntimeError("writer failed at /tmp/secret-packet.pdf")

    monkeypatch.setattr("app.api.v1.cases.tumor_board_pdf", boom)
    response = _packet(client, case_id)
    assert response.status_code == 500
    assert response.json()["error"] == "PACKET_PDF_FAILED"
    assert "secret-packet" not in response.text
    assert "/tmp/" not in response.text
    assert _exports(client, case_id) == []


def test_an_unknown_case_is_not_found(client: TestClient) -> None:
    response = _packet(client, "00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404
    assert response.json()["error"] == "CASE_NOT_FOUND"
