"""Ingest de-identification profile ingest-nifti-v1.

The profile runs on the stored NIfTI, not only on a later export. These tests
use the upload route, the case API, and the tumor board packet.
"""

from __future__ import annotations

import gzip
import io
import os
import struct
import tempfile
from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from nibabel.nifti1 import Nifti1Extension
from pypdf import PdfReader
from sqlalchemy import select

from app.auth.models import User
from app.auth.service import AuthService
from app.core.config import get_settings
from app.db.models import CaseRecord
from app.db.session import SessionLocal
from app.services.ingest_deidentify import (
    CATEGORY_ORDER,
    DISCLAIMER_TEMPLATE,
    INVENTORY_PATH,
    PROFILE_ID,
    PROFILE_LABEL,
    PROFILE_VERSION,
    RETAINED_FIELDS,
    disclaimer_text,
    profile_document,
    transform_nifti_bytes,
)
from tests.conftest import authenticate

TOKEN = "ZZ-IDENT-7781-JaneDoe"
EXACT_DISCLAIMER = disclaimer_text()


def _flat(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    return " ".join(" ".join((page.extract_text() or "") for page in reader.pages).split())


def _volume(**header) -> bytes:
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    affine = np.array(
        [[0.0, -1.2, 0.0, 4.0], [1.2, 0.0, 0.0, -2.5], [0.0, 0.0, 2.0, 7.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    image = nib.Nifti1Image(data, affine)
    for key, value in header.items():
        image.header[key] = value
    return image.to_bytes()


def _facts(raw: bytes) -> tuple:
    data = gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw
    fd, name = tempfile.mkstemp(suffix=".nii")
    os.close(fd)
    path = Path(name)
    path.write_bytes(data)
    try:
        image = nib.load(str(path))
        array = np.asanyarray(image.dataobj)
        return (
            array.tobytes(),
            tuple(int(v) for v in array.shape),
            np.asarray(image.affine),
            tuple(float(v) for v in image.header.get_zooms()[:3]),
            str(image.header.get_data_dtype()),
            tuple(nib.aff2axcodes(image.affine)),
        )
    finally:
        path.unlink(missing_ok=True)


def _upload_bytes(client: TestClient, case_id: str, modality: str, payload: bytes, filename: str):
    return client.post(
        f"/api/v1/cases/{case_id}/files/{modality}",
        files={"file": (filename, BytesIO(payload), "application/octet-stream")},
    )


# ── Profile ──────────────────────────────────────────────────────────────────


def test_profile_identity_inventory_and_disclaimer_are_stable() -> None:
    assert PROFILE_ID == "ingest-nifti-v1"
    assert PROFILE_VERSION == "1"
    assert PROFILE_LABEL == "ingest-nifti-v1 version 1"
    document = profile_document()
    assert document.profile_id == PROFILE_ID
    assert document.profile_version == PROFILE_VERSION
    assert document.inventory_path == INVENTORY_PATH
    assert document.disclaimer == EXACT_DISCLAIMER
    assert EXACT_DISCLAIMER == DISCLAIMER_TEMPLATE.format(profile=PROFILE_LABEL, link=INVENTORY_PATH)
    removed = [field.field for field in document.removed]
    assert removed[:6] == ["data_type", "db_name", "descrip", "aux_file", "intent_name", "unused_str"]
    assert "extension_payload" in removed
    assert "anonymisation" in document.disclaimer
    assert "anonymous data" in document.disclaimer
    assert "HIPAA" not in document.model_dump_json()
    retained = [field.field for field in document.retained]
    assert retained == [name for name, _ in RETAINED_FIELDS]
    assert "voxel_data" in retained
    assert "DICOM ingest" in document.out_of_scope


def test_transform_is_deterministic_and_reports_categories_without_values() -> None:
    raw = _volume(descrip=TOKEN.encode(), aux_file=b"notes.txt", intent_name=b"label")
    first, outcome = transform_nifti_bytes(raw)
    second, again = transform_nifti_bytes(raw)
    assert first == second
    assert outcome == again
    assert outcome.fields_cleared == ("descrip", "aux_file", "intent_name")
    assert TOKEN.encode() not in first
    assert b"notes.txt" not in first


def test_nifti1_and_nifti2_clear_text_and_keep_voxels_and_geometry() -> None:
    raw = _volume(descrip=TOKEN.encode(), aux_file=b"aux-id")
    before = _facts(raw)
    cleaned, outcome = transform_nifti_bytes(raw)
    after = _facts(cleaned)
    assert outcome.nifti_version == 1
    assert before[0] == after[0]
    assert before[1] == after[1]
    assert np.allclose(before[2], after[2])
    assert before[3] == after[3]
    assert before[4] == after[4]
    assert before[5] == after[5]
    image = nib.Nifti2Image(
        np.arange(24, dtype=np.float32).reshape(2, 3, 4),
        np.eye(4),
    )
    image.header["descrip"] = TOKEN.encode()
    image.header["aux_file"] = b"aux-id"
    nifti2 = image.to_bytes()
    before2 = _facts(nifti2)
    cleaned2, outcome2 = transform_nifti_bytes(nifti2)
    after2 = _facts(cleaned2)
    assert outcome2.nifti_version == 2
    assert outcome2.fields_cleared == ("descrip", "aux_file")
    assert TOKEN.encode() not in cleaned2
    assert before2[0] == after2[0]
    assert before2[1] == after2[1]
    assert np.allclose(before2[2], after2[2])
    assert before2[4] == after2[4]


def test_big_endian_header_text_is_cleared_and_voxel_bytes_stay() -> None:
    image = nib.Nifti1Image(np.arange(8, dtype=np.float32).reshape(2, 2, 2), np.eye(4))
    image.header["descrip"] = TOKEN.encode()
    header = image.header.as_byteswapped()
    swapped = nib.Nifti1Image(np.asanyarray(image.dataobj).byteswap(), np.eye(4), header=header)
    raw = swapped.to_bytes()
    assert int.from_bytes(raw[:4], "big") == 348
    cleaned, outcome = transform_nifti_bytes(raw)
    assert outcome.nifti_version == 1
    assert TOKEN.encode() not in cleaned
    vox = int(round(struct.unpack_from(">f", raw, 108)[0]))
    assert raw[vox:] == cleaned[vox:]


def test_extension_payload_is_cleared_and_malformed_or_trailing_bytes_are_rejected() -> None:
    image = nib.Nifti1Image(np.arange(8, dtype=np.float32).reshape(2, 2, 2), np.eye(4))
    image.header.extensions.append(Nifti1Extension(6, TOKEN.encode()))
    image.header.extensions.append(Nifti1Extension(2, b"DICOMBLOB"))
    raw = image.to_bytes()
    cleaned, outcome = transform_nifti_bytes(raw)
    assert outcome.extension_ecodes_cleared == (2, 6)
    assert TOKEN.encode() not in cleaned
    assert b"DICOMBLOB" not in cleaned
    assert _facts(raw)[0] == _facts(cleaned)[0]

    trailing = raw + b"\x00TAIL"
    with pytest.raises(Exception) as trailing_error:
        transform_nifti_bytes(trailing)
    assert getattr(trailing_error.value, "reason", "") == "trailing_bytes"

    clean = nib.Nifti1Image(np.arange(8, dtype=np.float32).reshape(2, 2, 2), np.eye(4)).to_bytes()
    broken = bytearray(clean)
    broken[348] = 1
    extra = struct.pack("<ii", 7, 6) + b"\x00" * 24
    broken = broken[:352] + extra + broken[352:]
    struct.pack_into("<f", broken, 108, 384.0)
    with pytest.raises(Exception) as malformed:
        transform_nifti_bytes(bytes(broken))
    assert getattr(malformed.value, "reason", "") == "malformed_extension"


def test_gzip_original_filename_is_not_kept() -> None:
    raw = _volume(descrip=TOKEN.encode())
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", filename="JaneDoe_MRN.nii", mtime=4) as handle:
        handle.write(raw)
    packed = buffer.getvalue()
    assert b"JaneDoe_MRN" in packed
    cleaned, _ = transform_nifti_bytes(packed)
    assert b"JaneDoe_MRN" not in cleaned
    assert TOKEN.encode() not in gzip.decompress(cleaned)
    assert transform_nifti_bytes(packed)[0] == cleaned


# ── Upload, API, authorization ───────────────────────────────────────────────


def test_upload_persists_profile_and_hides_the_client_filename(
    client: TestClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    payload = _volume(descrip=TOKEN.encode(), aux_file=b"aux-secret")
    before = _facts(payload)
    case_id = client.post("/api/v1/cases").json()["case_id"]
    filename = f"../../{TOKEN}.nii"
    response = _upload_bytes(client, case_id, "t1", payload, filename)
    assert response.status_code == 200, response.text
    body = response.json()
    ingest = body["ingest_deidentification"]
    assert ingest["status"] == "applied"
    assert ingest["recorded"] is True
    assert ingest["profile_id"] == PROFILE_ID
    assert ingest["profile_version"] == PROFILE_VERSION
    assert ingest["passed"] is True
    assert ingest["applied_at"]
    assert ingest["disclaimer"] == EXACT_DISCLAIMER
    assert "descrip" in ingest["categories_removed"]
    assert "aux_file" in ingest["categories_removed"]
    assert ingest["files"][0]["fields_cleared"] == ["descrip", "aux_file"]
    assert ingest["unsupported_fields"] == []
    assert body["files"][0]["original_filename"] == "t1.nii"
    assert body["inference"] == "not_started"
    assert TOKEN not in response.text
    assert "Fully anonymous" not in response.text
    assert "HIPAA" not in response.text

    stored = Path(get_settings().upload_dir) / "cases" / case_id / "input" / "t1.nii"
    assert stored.is_file()
    on_disk = stored.read_bytes()
    assert TOKEN.encode() not in on_disk
    after = _facts(on_disk)
    assert before[0] == after[0]
    assert before[1] == after[1]
    assert np.allclose(before[2], after[2])
    assert before[3] == after[3]
    assert before[4] == after[4]
    metadata = Path(get_settings().upload_dir) / "cases" / case_id / "metadata" / "case.json"
    assert TOKEN not in metadata.read_text()
    assert TOKEN not in caplog.text

    again = _upload_bytes(client, case_id, "t1", payload, filename)
    assert again.status_code == 400
    assert again.json()["error"] == "DUPLICATE_MODALITY"
    assert stored.read_bytes() == on_disk
    assert TOKEN not in again.text


def test_unsafe_metadata_is_rejected_without_storing_or_echoing_it(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    case_id = client.post("/api/v1/cases").json()["case_id"]
    raw = _volume(descrip=TOKEN.encode()) + TOKEN.encode()
    response = _upload_bytes(client, case_id, "t1", raw, f"{TOKEN}.nii")
    assert response.status_code == 422
    assert response.json()["error"] == "METADATA_REQUIRES_REVIEW"
    assert "Metadata requires review" in response.json()["detail"]
    assert TOKEN not in response.text
    assert TOKEN not in caplog.text
    stored = Path(get_settings().upload_dir) / "cases" / case_id / "input" / "t1.nii"
    assert not stored.exists()
    listed = client.get(f"/api/v1/cases/{case_id}")
    assert listed.json()["ingest_deidentification"]["status"] == "not_recorded"
    actions = [
        event["action"]
        for event in client.get("/api/v1/activity").json()["events"]
    ]
    assert "case.ingest_rejected" in actions
    detail = " ".join(
        event["detail"] or ""
        for event in client.get("/api/v1/activity").json()["events"]
    )
    assert TOKEN not in detail
    assert "trailing_bytes" in detail


def test_other_user_cannot_read_provenance_and_auditor_cannot_write(
    app, client: TestClient, tmp_path: Path
) -> None:
    payload = _volume()
    case_id = client.post("/api/v1/cases").json()["case_id"]
    assert _upload_bytes(client, case_id, "t1", payload, "mine.nii").status_code == 200
    other = TestClient(app)
    authenticate(other, email="other-ingest@example.com")
    assert other.get(f"/api/v1/cases/{case_id}").status_code == 404

    owner = client.get("/api/v1/auth/me").json()["user"]
    db = SessionLocal()
    try:
        user = db.scalar(select(User).where(User.email == owner["email"]))
        AuthService(db, get_settings()).assign_role(user, "auditor")
        db.commit()
    finally:
        db.close()
    denied = _upload_bytes(client, case_id, "t1ce", payload, "more.nii")
    assert denied.status_code == 403
    assert denied.json()["error"] == "ROLE_FORBIDDEN"
    profile = client.get("/api/v1/deidentification/profiles/ingest-nifti-v1")
    assert profile.status_code == 200
    assert profile.json()["profile_id"] == PROFILE_ID
    assert profile.json()["disclaimer"] == EXACT_DISCLAIMER
    changed = client.post("/api/v1/deidentification/profiles/ingest-nifti-v1", json={"profile_version": "9"})
    assert changed.status_code == 405
    # The auditor can still read their own case, and the record is the one upload wrote.
    own = client.get(f"/api/v1/cases/{case_id}")
    assert own.status_code == 200
    assert own.json()["ingest_deidentification"]["profile_id"] == PROFILE_ID


def test_historical_case_has_no_invented_profile(client: TestClient) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    payload = _volume(descrip=TOKEN.encode())
    assert _upload_bytes(client, case_id, "t1", payload, f"{TOKEN}.nii").status_code == 200
    db = SessionLocal()
    try:
        case = db.get(CaseRecord, case_id)
        case.ingest_deidentification_json = None
        case.files[0].original_filename = f"{TOKEN}.nii"
        db.commit()
    finally:
        db.close()
    body = client.get(f"/api/v1/cases/{case_id}").json()
    ingest = body["ingest_deidentification"]
    assert ingest["status"] == "not_recorded"
    assert ingest["recorded"] is False
    assert ingest["profile_id"] is None
    assert ingest["profile_version"] is None
    assert ingest["applied_at"] is None
    assert ingest["disclaimer"] is None
    assert ingest["statement"] == "No ingest profile recorded."
    assert TOKEN not in client.get(f"/api/v1/cases/{case_id}").text
    assert body["files"][0]["original_filename"] == "t1.nii"


def test_packet_shows_ingest_profile_and_historical_absence(client: TestClient) -> None:
    empty = client.post("/api/v1/cases").json()["case_id"]
    preview = client.get(f"/api/v1/cases/{empty}/tumor-board-packet")
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["deidentification"]["profile_id"] == "packet-v1"
    assert body["ingest_deidentification"]["status"] == "not_recorded"
    assert body["ingest_deidentification"]["disclaimer"] is None
    assert "packet-v1" in body["ingest_deidentification"]["packet_note"]
    assert "does not establish" in body["ingest_deidentification"]["packet_note"]
    empty_pdf = client.post(f"/api/v1/cases/{empty}/tumor-board-packet.pdf", json={})
    assert empty_pdf.status_code == 200, empty_pdf.text
    empty_text = _flat(empty_pdf.content)
    assert "No ingest profile recorded" in empty_text
    assert "packet-v1 version 1" in empty_text
    assert "removed the identifiers listed in" not in empty_text

    case_id = client.post("/api/v1/cases").json()["case_id"]
    assert _upload_bytes(client, case_id, "t1", _volume(descrip=TOKEN.encode()), f"{TOKEN}.nii").status_code == 200
    applied = client.get(f"/api/v1/cases/{case_id}/tumor-board-packet")
    assert applied.json()["deidentification"]["profile_id"] == "packet-v1"
    assert applied.json()["ingest_deidentification"]["disclaimer"] == EXACT_DISCLAIMER
    assert TOKEN not in applied.text
    pdf = client.post(f"/api/v1/cases/{case_id}/tumor-board-packet.pdf", json={})
    assert pdf.status_code == 200, pdf.text
    assert pdf.headers["x-deidentification-profile"] == "packet-v1"
    text = _flat(pdf.content)
    assert "De-identification applied" in text
    assert "ingest-nifti-v1 version 1" in text
    assert INVENTORY_PATH in text
    assert "not anonymisation" in text
    assert "facial structure" in text
    assert "packet-v1" in text
    assert "nii.gz" not in text
    assert TOKEN not in text
    # Helvetica cannot draw U+2014; the composer maps it, as it does for §7.6.
    assert "image content - facial structure in particular -" in text


def test_profile_route_requires_a_session(anon_client: TestClient) -> None:
    assert anon_client.get("/api/v1/deidentification/profiles/ingest-nifti-v1").status_code == 401


def test_categories_follow_the_stable_order() -> None:
    assert CATEGORY_ORDER.index("descrip") < CATEGORY_ORDER.index("aux_file")
    assert CATEGORY_ORDER.index("aux_file") < CATEGORY_ORDER.index("extension_payload")
