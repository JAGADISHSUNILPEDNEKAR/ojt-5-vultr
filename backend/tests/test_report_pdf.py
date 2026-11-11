"""Server-assembled report PDF.

The browser has already rendered the slices. These tests check that the
server places those PNGs next to the result it already stored, stamps the
result's own provenance on every page, and refuses a capture that is not
this result's. They do not accept a PDF that invents a measurement or a
verdict.
"""

from __future__ import annotations

import hashlib
import json
import struct
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.constants import NON_ENHANCING_CAVEAT, ErrorCode
from app.db.models import ResultRecord, SliceCaptureRecord
from app.db.session import SessionLocal
from app.schemas.classification import ClassificationInfo, UnsupportedTask
from app.schemas.grade import WhoGradeInfo
from app.schemas.results import (
    CompositeRegionStats,
    EvaluationInfo,
    ExtentStats,
    InputSimilarityInfo,
    MeasurementsInfo,
    NonEnhancingMeasurement,
    ProvenanceInfo,
    RegionStats,
    ReportResponse,
    SlotPlausibilityInfo,
)
from app.services.report_pdf import (
    PDF_DISCLAIMER,
    ReportCapture,
    display_size,
    report_pdf,
)
from app.services.slice_capture_store import PNG_MAGIC
from tests.conftest import authenticate
from tests.test_key_images import key_image
from tests.test_slice_captures import _captures_dir, _completed, _job_dir, _post, mri_only_view, png_bytes, view


def _pdf_request(client: TestClient, result_id: str, capture_ids: list[str], **extra: object):
    body = {"capture_ids": capture_ids, **extra}
    return client.post(f"/api/v1/results/{result_id}/report.pdf", json=body)


def _reader(data: bytes) -> PdfReader:
    return PdfReader(BytesIO(data))


def _pages(data: bytes) -> list[str]:
    return [page.extract_text() or "" for page in _reader(data).pages]


def _flat(text: str) -> str:
    return " ".join(text.split())


def _images(data: bytes) -> list[tuple[int, int]]:
    found: list[tuple[int, int]] = []
    for page in _reader(data).pages:
        for image in page.images:
            # The embedded file is the PNG the browser stored. Its IHDR is the
            # pixel size; a resampled image would not match.
            width, height = struct.unpack(">II", image.data[16:24])
            found.append((width, height))
    return found


def _capture(client: TestClient, result_id: str, **overrides: str) -> str:
    response = _post(client, result_id, view(**overrides))
    assert response.status_code == 201, response.text
    return response.json()["capture_id"]


def _rewrite_metadata(result_id: str, mutate) -> None:
    with SessionLocal() as session:
        row = session.get(ResultRecord, result_id)
        assert row is not None
        metadata = json.loads(row.metadata_json or "{}")
        mutate(metadata)
        row.metadata_json = json.dumps(metadata)
        session.commit()


def _minimal_report(**overrides: object) -> ReportResponse:
    provenance = overrides.pop(
        "provenance",
        ProvenanceInfo(
            inference_source="mock",
            model_version=None,
            checkpoint_id=None,
            synthetic=True,
            status="synthetic",
            description="A geometric fixture.",
        ),
    )
    payload = {
        "result_id": "result-1",
        "case_id": "case-1",
        "job_id": "job-1",
        "status": "COMPLETED",
        "measurements": MeasurementsInfo(
            synthetic=True,
            description="Stored measurements.",
            voxel_spacing_mm=[1.0, 1.0, 1.0],
            foreground_voxels=10,
            foreground_volume_mm3=12345.0,
            foreground_volume_cm3=12.345,
            regions=[
                RegionStats(
                    region="NCR",
                    label=1,
                    voxel_count=10,
                    volume_mm3=12345.0,
                    volume_cm3=12.345,
                    present=True,
                )
            ],
        ),
        "evaluation": EvaluationInfo(available=False),
        "classification": ClassificationInfo(
            status="not_available",
            who_grade=UnsupportedTask(status="not_implemented", reason="The dataset has no grade labels."),
            benign_malignant=UnsupportedTask(
                status="not_implemented", reason="The dataset has no malignancy labels."
            ),
            message="No classifier is loaded.",
        ),
        "who_grade": WhoGradeInfo(status="not_available", message="No grade model is loaded."),
        "input_similarity": InputSimilarityInfo(status="not_available", detail="No reference set is configured."),
        "slot_plausibility": SlotPlausibilityInfo(status="not_available", detail="The slot check did not run."),
        "provenance": provenance,
        "created_at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
    }
    payload.update(overrides)
    return ReportResponse.model_validate(payload)


def _one_capture(**overrides: object) -> ReportCapture:
    base = {
        "modality": "t1ce",
        "plane": "axial",
        "slice_index": 4,
        "window_p_low": 2.0,
        "window_p_high": 98.0,
        "brightness": 0.0,
        "contrast": 1.0,
        "overlay_visible": True,
        "overlay_opacity": 0.38,
        "view_mode": "overlay",
        "regions_visible": (1, 2, 4),
        "caption": "Largest cross-section",
        "provenance_verdict": "synthetic",
        "model_version": None,
        "checkpoint_id": None,
        "png": png_bytes(40, 20),
    }
    base.update(overrides)
    return ReportCapture(**base)


# ── Composer: serialise, do not invent ───────────────────────────────────────


def test_display_size_keeps_the_png_aspect_ratio() -> None:
    wide_w, wide_h = display_size(40, 20)
    tall_w, tall_h = display_size(20, 40)
    assert wide_w / wide_h == pytest.approx(2.0)
    assert tall_w / tall_h == pytest.approx(0.5)
    assert wide_h <= 78 and tall_h <= 78


def test_a_missing_model_identity_is_not_filled_in() -> None:
    generated = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    data = report_pdf(_minimal_report(), [_one_capture()], generated_at=generated)
    pages = _pages(data)
    assert pages
    for page in pages:
        flat = _flat(page)
        assert PDF_DISCLAIMER in flat
        assert "Model output: synthetic · not recorded · not recorded." in flat
        assert "PROVENANCE: synthetic" in flat
        assert "verified_real" not in flat
    flat = _flat(" ".join(pages))
    # The volume is the one handed in, printed, not recomputed from a mask.
    assert "12.35" in flat
    assert "12345.0" in flat
    assert "forged-checkpoint" not in flat
    assert _reader(data).metadata is not None
    assert _reader(data).metadata.subject == "synthetic"
    assert _images(data) == [(40, 20)]


def test_report_pdf_prints_the_stored_non_enhancing_measurement() -> None:
    report = _minimal_report(
        measurements=MeasurementsInfo(
            synthetic=True,
            description="Stored measurements.",
            composites=[
                CompositeRegionStats(
                    key="WT",
                    region="WT (Whole Tumor)",
                    labels=[1, 2, 4],
                    voxel_count=10,
                    volume_mm3=3500.0,
                    volume_cm3=3.5,
                    present=True,
                    extent=ExtentStats(
                        max_3d_mm=20.0,
                        major_axis_mm=16.0,
                        minor_axis_mm=8.0,
                        bidimensional_product_mm2=128.0,
                        reference_slice_index=4,
                        reference_slice_axis=2,
                    ),
                )
            ],
            non_enhancing=NonEnhancingMeasurement(
                region="NE (Non-enhancing / T2-FLAIR signal)",
                labels=[1, 2],
                voxel_count=4,
                volume_mm3=7770.0,
                volume_cm3=7.77,
                present=True,
                extent=ExtentStats(
                    max_3d_mm=11.0,
                    major_axis_mm=9.0,
                    minor_axis_mm=3.0,
                    bidimensional_product_mm2=27.0,
                    reference_slice_index=4,
                    reference_slice_axis=2,
                ),
                caveat=NON_ENHANCING_CAVEAT,
            ),
        )
    )
    flat = _flat(" ".join(_pages(report_pdf(report, [_one_capture()], generated_at=datetime(2026, 3, 4, tzinfo=timezone.utc)))))
    assert "3.50 cm3" in flat
    assert "7.77 cm3" in flat
    assert "11.0 mm" in flat
    assert NON_ENHANCING_CAVEAT in flat
    assert "Not an additional model prediction." in flat


def test_report_pdf_leaves_a_missing_non_enhancing_measurement_unavailable() -> None:
    flat = _flat(
        " ".join(
            _pages(
                report_pdf(
                    _minimal_report(),
                    [_one_capture()],
                    generated_at=datetime(2026, 3, 4, tzinfo=timezone.utc),
                )
            )
        )
    )
    assert "Non-enhancing / T2-FLAIR signal" in flat
    assert NON_ENHANCING_CAVEAT in flat
    assert "Volume unavailable" in flat or "unavailable" in flat
    assert "7.77" not in flat


def test_an_invalid_verdict_is_stamped_on_every_page_and_not_promoted() -> None:
    report = _minimal_report(
        provenance=ProvenanceInfo(
            inference_source="unknown",
            model_version=None,
            checkpoint_id=None,
            synthetic=None,
            status="invalid",
            issues=["The segmentation artifact for this result does not exist."],
        )
    )
    captures = [
        _one_capture(
            provenance_verdict="invalid",
            overlay_visible=False,
            overlay_opacity=None,
            view_mode=None,
            regions_visible=(),
            png=png_bytes(8, 30 + index),
            slice_index=index,
        )
        for index in range(4)
    ]
    data = report_pdf(report, captures, generated_at=datetime(2026, 4, 1, tzinfo=timezone.utc))
    pages = _pages(data)
    assert len(pages) >= 2
    for page in pages:
        flat = _flat(page)
        assert PDF_DISCLAIMER in flat
        assert "PROVENANCE: invalid" in flat
        assert "Model output: invalid · not recorded · not recorded." in flat
        assert "verified_real" not in flat
    assert "could not be verified" in _flat(" ".join(pages))
    assert _reader(data).metadata.subject == "invalid"
    assert _images(data) == [(8, 30), (8, 31), (8, 32), (8, 33)]


def test_a_verified_result_carries_the_verdict_without_the_warning_stamp() -> None:
    report = _minimal_report(
        provenance=ProvenanceInfo(
            inference_source="pytorch",
            model_version="unet3d-v1",
            checkpoint_id="abc123def456",
            synthetic=False,
            status="verified_real",
        )
    )
    data = report_pdf(
        report,
        [_one_capture(provenance_verdict="verified_real", model_version="unet3d-v1", checkpoint_id="abc123def456")],
        generated_at=datetime(2026, 5, 1, tzinfo=timezone.utc),
    )
    pages = _pages(data)
    assert pages
    for page in pages:
        flat = _flat(page)
        assert PDF_DISCLAIMER in flat
        assert "Model output: verified_real · unet3d-v1 · abc123def456." in flat
        assert "PROVENANCE: synthetic" not in flat
        assert "PROVENANCE: invalid" not in flat
    assert _reader(data).metadata.subject == "verified_real"


def test_a_capture_under_a_different_verdict_is_refused() -> None:
    with pytest.raises(Exception) as raised:
        report_pdf(
            _minimal_report(),
            [_one_capture(provenance_verdict="verified_real")],
            generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
    assert getattr(raised.value, "error", None) == ErrorCode.CAPTURE_VIEW_STALE


def test_bytes_that_are_not_a_png_are_refused() -> None:
    with pytest.raises(Exception) as raised:
        report_pdf(
            _minimal_report(),
            [_one_capture(png=PNG_MAGIC + b"\x00" * 40)],
            generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
    assert getattr(raised.value, "error", None) == ErrorCode.INVALID_CAPTURE


# ── The route ────────────────────────────────────────────────────────────────


SECTIONS = (
    "1. Case Information",
    "2. Imaging Information",
    "3. Segmentation Findings",
    "4 & 5. Tumor Regions & Quantitative Measurements",
    "5b. Input Similarity",
    "6. AI Analysis (Tumour Type)",
    "WHO CNS grade",
    "7. Model Information (Provenance)",
    "8. Evaluation Metrics",
    "9. Limitations & Disclaimers",
)


def test_a_report_pdf_serialises_the_result_and_the_stored_png(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    image = png_bytes(32, 16)
    posted = _post(client, created["result_id"], view(), image=image)
    assert posted.status_code == 201, posted.text
    capture_id = posted.json()["capture_id"]
    report = client.get(f"/api/v1/results/{created['result_id']}/report").json()

    response = _pdf_request(
        client,
        created["result_id"],
        [capture_id],
        provenance_verdict="verified_real",
        model_version="forged-model",
        checkpoint_id="forged-checkpoint",
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert response.headers["x-provenance-verdict"] == report["provenance"]["status"] == "synthetic"
    disposition = response.headers["content-disposition"]
    assert disposition == f'attachment; filename="report_{created["result_id"]}.pdf"'
    assert "Test Researcher" not in disposition
    pages = _pages(response.content)
    document = _flat(" ".join(pages))
    for heading in SECTIONS:
        assert heading in document
    for page in pages:
        flat = _flat(page)
        assert PDF_DISCLAIMER in flat
        assert "PROVENANCE: synthetic" in flat
        assert "Model output: synthetic · not recorded · not recorded." in flat
        assert "verified_real" not in flat
    assert "forged-checkpoint" not in document
    assert "forged-model" not in document
    assert str(tmp_path) not in document
    assert "Test Researcher" not in document
    assert "researcher@example.com" not in document
    volume = f"{report['measurements']['foreground_volume_cm3']:.2f}"
    assert volume in document
    assert _images(response.content) == [(32, 16)]
    assert _reader(response.content).metadata.subject == "synthetic"

    events = client.get("/api/v1/activity").json()["events"]
    assert events[0]["action"] == "export.report_pdf"
    assert events[0]["entity_type"] == "result"
    assert events[0]["entity_id"] == created["result_id"]
    assert "synthetic" in events[0]["detail"]

    # The JSON report this PDF was built from is unchanged.
    again = client.get(f"/api/v1/results/{created['result_id']}/report")
    assert again.status_code == 200
    assert again.headers["content-type"].startswith("application/json")
    assert again.json()["measurements"] == report["measurements"]
    csv = client.get(f"/api/v1/results/{created['result_id']}/measurements.csv")
    assert csv.status_code == 200
    assert csv.headers["content-type"].startswith("text/csv")


def test_several_captures_span_pages_without_resampling(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    images = [png_bytes(48, 12), png_bytes(12, 48), png_bytes(20, 20), png_bytes(30, 10)]
    ids = []
    for index, image in enumerate(images):
        posted = _post(client, created["result_id"], view(slice_index=str(index + 1)), image=image)
        assert posted.status_code == 201, posted.text
        ids.append(posted.json()["capture_id"])

    response = _pdf_request(client, created["result_id"], ids)

    assert response.status_code == 200, response.text
    pages = _pages(response.content)
    assert len(pages) >= 2
    for page in pages:
        flat = _flat(page)
        assert PDF_DISCLAIMER in flat
        assert "PROVENANCE: synthetic" in flat
        assert "Page " in flat
    assert _images(response.content) == [(48, 12), (12, 48), (20, 20), (30, 10)]


def test_an_invalid_result_is_stamped_invalid_on_every_page(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    synthetic_id = _capture(client, created["result_id"])
    for artifact in _job_dir(tmp_path, created).glob("*.nii.gz"):
        artifact.unlink()
    assert client.get(f"/api/v1/results/{created['result_id']}").json()["provenance"]["status"] == "invalid"

    stale = _pdf_request(client, created["result_id"], [synthetic_id])
    assert stale.status_code == 409
    assert stale.json()["error"] == "CAPTURE_VIEW_STALE"

    fresh = _post(
        client,
        created["result_id"],
        mri_only_view(displayed_provenance_verdict="invalid"),
        image=png_bytes(18, 9),
    )
    assert fresh.status_code == 201, fresh.text
    response = _pdf_request(client, created["result_id"], [fresh.json()["capture_id"]])

    assert response.status_code == 200, response.text
    assert response.headers["x-provenance-verdict"] == "invalid"
    pages = _pages(response.content)
    assert pages
    for page in pages:
        flat = _flat(page)
        assert "PROVENANCE: invalid" in flat
        assert PDF_DISCLAIMER in flat
        assert "Model output: invalid ·" in flat
        assert "verified_real" not in flat
    assert _reader(response.content).metadata.subject == "invalid"
    assert "Do not treat this result as a verified model prediction." in _flat(" ".join(pages))


def test_another_account_cannot_assemble_the_pdf(client: TestClient, app, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    capture_id = _capture(client, created["result_id"])

    with TestClient(app) as other:
        authenticate(other, email="second@example.com")
        response = _pdf_request(other, created["result_id"], [capture_id])

    assert response.status_code == 404
    assert response.json()["error"] == "RESULT_NOT_FOUND"
    # The owner still can.
    assert _pdf_request(client, created["result_id"], [capture_id]).status_code == 200


def test_a_capture_from_another_result_is_rejected(client: TestClient, tmp_path: Path) -> None:
    first = _completed(client, tmp_path)
    second = _completed(client, tmp_path)
    foreign = _capture(client, first["result_id"])

    response = _pdf_request(client, second["result_id"], [foreign])

    assert response.status_code == 404
    assert response.json()["error"] == "CAPTURE_NOT_FOUND"
    assert str(tmp_path) not in response.text


def test_a_report_without_a_capture_is_rejected(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    empty = client.post(f"/api/v1/results/{created['result_id']}/report.pdf", json={"capture_ids": []})
    assert empty.status_code == 422

    missing = _pdf_request(client, created["result_id"], ["00000000-0000-0000-0000-000000000000"])
    assert missing.status_code == 404
    assert missing.json()["error"] == "CAPTURE_NOT_FOUND"

    capture_id = _capture(client, created["result_id"])
    duplicate = _pdf_request(client, created["result_id"], [capture_id, capture_id])
    assert duplicate.status_code == 422


def test_a_malformed_png_is_rejected_even_when_its_hash_matches(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    capture_id = _capture(client, created["result_id"])
    bad = PNG_MAGIC + b"\x00" * 40
    stored = _captures_dir(tmp_path, created) / f"{capture_id}.png"
    stored.write_bytes(bad)
    with SessionLocal() as session:
        row = session.query(SliceCaptureRecord).filter_by(capture_id=capture_id).one()
        row.sha256 = hashlib.sha256(bad).hexdigest()
        row.byte_size = len(bad)
        session.commit()

    response = _pdf_request(client, created["result_id"], [capture_id])

    assert response.status_code == 422
    assert response.json()["error"] == "INVALID_CAPTURE"
    assert str(tmp_path) not in response.text
    actions = [event["action"] for event in client.get("/api/v1/activity").json()["events"]]
    assert "export.report_pdf" not in actions


def test_stripping_the_model_identity_is_reported_as_absent(
    client: TestClient, tmp_path: Path
) -> None:
    """A result whose metadata names no model must not gain one in the PDF."""
    created = _completed(client, tmp_path)
    _rewrite_metadata(
        created["result_id"],
        lambda metadata: metadata.update(model_version=None, checkpoint_id=None),
    )
    report = client.get(f"/api/v1/results/{created['result_id']}/report").json()
    assert report["provenance"]["status"] == "synthetic"
    assert report["provenance"]["model_version"] is None
    assert report["provenance"]["checkpoint_id"] is None
    capture_id = _capture(client, created["result_id"])

    response = _pdf_request(client, created["result_id"], [capture_id])

    assert response.status_code == 200, response.text
    document = _flat(" ".join(_pages(response.content)))
    assert "Model output: synthetic · not recorded · not recorded." in document
    assert "best_model" not in document
    assert "unet" not in document.lower()


def test_a_composer_failure_does_not_leak_a_path_or_record_an_export(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = _completed(client, tmp_path)
    capture_id = _capture(client, created["result_id"])

    def explode(*_args, **_kwargs):
        raise RuntimeError(f"writer failed at {tmp_path}/secret-report.pdf")

    monkeypatch.setattr("app.api.v1.results.report_pdf", explode)
    response = _pdf_request(client, created["result_id"], [capture_id])

    assert response.status_code == 500
    assert response.json()["error"] == "REPORT_PDF_FAILED"
    assert "secret-report" not in response.text
    assert str(tmp_path) not in response.text
    actions = [event["action"] for event in client.get("/api/v1/activity").json()["events"]]
    assert "export.report_pdf" not in actions


def test_pdf_export_requires_a_session(anon_client: TestClient) -> None:
    response = anon_client.post(
        "/api/v1/results/00000000-0000-0000-0000-000000000000/report.pdf",
        json={"capture_ids": ["00000000-0000-0000-0000-000000000001"]},
    )
    assert response.status_code == 401
    assert response.json()["error"] == "AUTH_REQUIRED"


def test_existing_key_image_and_capture_routes_still_work(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    added = client.post(f"/api/v1/cases/{created['case_id']}/key-images", json=key_image())
    assert added.status_code == 201, added.text
    listed = client.get(f"/api/v1/cases/{created['case_id']}/key-images")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    capture_id = _capture(client, created["result_id"])
    listing = client.get(f"/api/v1/results/{created['result_id']}/captures")
    assert listing.status_code == 200
    assert listing.json()["total"] == 1
    image = client.get(f"/api/v1/results/{created['result_id']}/captures/{capture_id}")
    assert image.status_code == 200
    assert image.content == png_bytes()
