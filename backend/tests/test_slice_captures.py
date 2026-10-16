"""Captured slice image tests.

A capture is the one place this application stores imaging pixels, and the whole
point of the feature is what it refuses: a PNG with an incomplete view
reference, a PNG whose declared provenance is not the result's, and an overlay
claimed on a result whose segmentation the viewer withholds. The tests are
mostly about those refusals, and about what stays true once an image is stored —
that it can be traced back to the volume, the window and the model that made it.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

from fastapi.testclient import TestClient

from app.schemas.slice_captures import CAPTURE_NOTE
from app.services.slice_capture_store import MAX_CAPTURE_BYTES, PNG_MAGIC, read_png_facts
from tests.conftest import authenticate, create_ready_case_files, wait_for_job


# ── Fixtures and helpers ─────────────────────────────────────────────────────


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def png_bytes(width: int = 4, height: int = 3, *, interlace: int = 0) -> bytes:
    """A real, minimal RGBA PNG — not a fixture string that merely starts with
    the magic number, because the header is what the server reads."""
    rows = b"".join(b"\x00" + b"\x7f\x7f\x7f\xff" * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, interlace)
    return PNG_MAGIC + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(
        b"IEND", b""
    )


def _completed(client: TestClient, tmp_path: Path) -> dict:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        assert (
            client.post(
                f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload}
            ).status_code
            == 200
        )
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    job = wait_for_job(client, job_id, timeout=20.0)
    assert job["status"] == "COMPLETED", job
    return {"case_id": case_id, "job_id": job_id, "result_id": job["result_id"]}


def view(**overrides) -> dict:
    """A complete, consistent view reference. Mock inference is the backend in
    this suite, so the verdict on screen is `synthetic`."""
    payload = {
        "modality": "t1ce",
        "plane": "axial",
        "slice_index": "4",
        "window_p_low": "2",
        "window_p_high": "98",
        "brightness": "0.1",
        "contrast": "1.2",
        "overlay_visible": "true",
        "overlay_opacity": "0.38",
        "view_mode": "overlay",
        "regions_visible": ["1", "2", "4"],
        "displayed_provenance_verdict": "synthetic",
        "caption": "Enhancing rim at the largest cross-section",
    }
    payload.update(overrides)
    return {key: value for key, value in payload.items() if value is not None}


def mri_only_view(**overrides) -> dict:
    """A capture with no overlay in it: the three overlay fields are absent,
    not zeroed."""
    payload = view(**overrides)
    for key in ("overlay_opacity", "view_mode", "regions_visible"):
        payload.pop(key, None)
    payload["overlay_visible"] = "false"
    return payload


def _post(client: TestClient, result_id: str, data: dict, image: bytes | None = None):
    return client.post(
        f"/api/v1/results/{result_id}/captures",
        files={"file": ("slice.png", image if image is not None else png_bytes(), "image/png")},
        data=data,
    )


def _list(client: TestClient, result_id: str) -> dict:
    response = client.get(f"/api/v1/results/{result_id}/captures")
    assert response.status_code == 200, response.text
    return response.json()


def _captures_dir(tmp_path: Path, created: dict) -> Path:
    return (
        tmp_path
        / "uploads"
        / "cases"
        / created["case_id"]
        / "jobs"
        / created["job_id"]
        / "captures"
    )


# ── Storing a capture ────────────────────────────────────────────────────────


def test_a_capture_records_the_whole_stated_view(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = _post(client, created["result_id"], view())
    assert response.status_code == 201, response.text
    body = response.json()

    # Everything needed to find this picture again in the viewer.
    assert (body["modality"], body["plane"], body["slice_index"]) == ("t1ce", "axial", 4)
    assert (body["window_p_low"], body["window_p_high"]) == (2.0, 98.0)
    assert (body["brightness"], body["contrast"]) == (0.1, 1.2)
    assert body["overlay_visible"] is True
    assert body["overlay_opacity"] == 0.38
    assert body["view_mode"] == "overlay"
    assert body["regions_visible"] == [1, 2, 4]
    assert body["caption"] == "Enhancing rim at the largest cross-section"


def test_the_servers_provenance_is_stamped_on_the_image(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    result = client.get(f"/api/v1/results/{created['result_id']}").json()

    body = _post(client, created["result_id"], view()).json()

    # Not the client's words: the result's own verdict and model identity.
    assert body["provenance_verdict"] == result["provenance"]["status"] == "synthetic"
    assert body["model_version"] == result["provenance"]["model_version"]
    assert body["checkpoint_id"] == result["provenance"]["checkpoint_id"]
    # The exact mask whose contours are in the picture.
    assert body["segmentation_sha256"] == result["provenance"]["segmentation_sha256"]


def test_the_png_header_is_read_rather_than_the_clients_claim(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)

    body = _post(
        client,
        created["result_id"],
        # A client asserting dimensions is given no field to assert them in.
        view(width="999", height="999"),
        image=png_bytes(16, 9),
    ).json()

    assert (body["width"], body["height"]) == (16, 9)
    assert body["byte_size"] == len(png_bytes(16, 9))


def test_a_capture_of_an_unverified_result_is_stored_saying_so(
    client: TestClient, tmp_path: Path
) -> None:
    """The MRI is still on screen when a segmentation is withheld, so capturing
    it is legitimate — and the stored row carries the verdict that was shown."""
    created = _completed(client, tmp_path)
    for artifact in _job_dir(tmp_path, created).glob("*.nii.gz"):
        artifact.unlink()
    assert (
        client.get(f"/api/v1/results/{created['result_id']}").json()["provenance"]["status"]
        == "invalid"
    )

    response = _post(
        client,
        created["result_id"],
        mri_only_view(displayed_provenance_verdict="invalid"),
    )

    assert response.status_code == 201, response.text
    assert response.json()["provenance_verdict"] == "invalid"
    assert response.json()["overlay_visible"] is False
    # No mask was drawn, so none is claimed.
    assert response.json()["segmentation_sha256"] is None


def _job_dir(tmp_path: Path, created: dict) -> Path:
    return tmp_path / "uploads" / "cases" / created["case_id"] / "jobs" / created["job_id"]


def test_no_filesystem_path_is_exposed(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    body = _post(client, created["result_id"], view()).json()

    assert "stored_relpath" not in body
    assert str(tmp_path) not in str(body)


def test_the_file_is_written_inside_the_jobs_own_directory(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)

    body = _post(client, created["result_id"], view()).json()

    stored = _captures_dir(tmp_path, created) / f"{body['capture_id']}.png"
    assert stored.is_file()
    # Beside the segmentation it was drawn over, so it goes when the case goes.
    assert stored.read_bytes() == png_bytes()


# ── Refusing a capture without its full view reference ───────────────────────


def test_a_png_without_its_view_reference_is_refused(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)

    response = _post(client, created["result_id"], {"modality": "t1ce"})

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    missing = {item["field"] for item in response.json()["fields"]}
    # Every part of the view is required, with no default standing in for it.
    assert {
        "plane",
        "slice_index",
        "window_p_low",
        "window_p_high",
        "brightness",
        "contrast",
        "overlay_visible",
        "displayed_provenance_verdict",
    } <= missing


def test_nothing_is_written_when_a_capture_is_refused(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)

    assert _post(client, created["result_id"], {"modality": "t1ce"}).status_code == 422
    assert _post(client, created["result_id"], view(), image=b"not a png at all").status_code == 422

    directory = _captures_dir(tmp_path, created)
    assert not directory.exists() or list(directory.iterdir()) == []
    assert _list(client, created["result_id"])["total"] == 0


def test_an_incomplete_window_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    half = view()
    half.pop("window_p_high")
    assert _post(client, created["result_id"], half).status_code == 422

    inverted = _post(client, created["result_id"], view(window_p_low="98", window_p_high="2"))
    assert inverted.status_code == 422
    assert "window_p_low must be below window_p_high" in inverted.text


def test_an_overlay_with_no_drawn_region_is_refused(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)

    response = _post(client, created["result_id"], view(regions_visible=None))

    assert response.status_code == 422
    assert "no region was drawn" in response.text


def test_overlay_settings_without_an_overlay_are_refused(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)

    payload = mri_only_view()
    payload["overlay_opacity"] = "0.38"
    response = _post(client, created["result_id"], payload)

    assert response.status_code == 422
    assert "not in this image" in response.text


def test_an_undrawable_region_label_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = _post(client, created["result_id"], view(regions_visible=["1", "3"]))

    assert response.status_code == 422
    assert "[3]" in response.text


# ── Refusing bytes that are not a capture ────────────────────────────────────


def test_bytes_that_are_not_a_png_are_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = _post(client, created["result_id"], view(), image=b"\x00" * 64)

    assert response.status_code == 422
    assert response.json()["error"] == "INVALID_CAPTURE"


def test_a_truncated_png_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = _post(client, created["result_id"], view(), image=PNG_MAGIC + b"\x00" * 8)

    assert response.status_code == 422
    assert response.json()["error"] == "INVALID_CAPTURE"


def test_an_interlaced_png_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = _post(client, created["result_id"], view(), image=png_bytes(interlace=1))

    assert response.status_code == 422
    assert "interlaced" in response.text


def test_an_oversized_capture_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = _post(
        client, created["result_id"], view(), image=b"x" * (MAX_CAPTURE_BYTES + 1)
    )

    assert response.status_code == 413
    assert response.json()["error"] == "CAPTURE_TOO_LARGE"


def test_read_png_facts_reads_the_header(tmp_path: Path) -> None:
    facts = read_png_facts(png_bytes(24, 11))

    assert (facts.width, facts.height) == (24, 11)
    assert (facts.bit_depth, facts.color_type) == (8, 6)
    assert facts.interlaced is False


# ── Refusing a verdict that is no longer in force ────────────────────────────


def test_a_stale_provenance_verdict_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = _post(
        client, created["result_id"], view(displayed_provenance_verdict="verified_real")
    )

    assert response.status_code == 409
    assert response.json()["error"] == "CAPTURE_VIEW_STALE"
    # The reader is told what to do, not merely that something is wrong.
    assert "capture the view again" in response.text


def test_an_overlay_cannot_be_claimed_on_a_withheld_segmentation(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    for artifact in _job_dir(tmp_path, created).glob("*.nii.gz"):
        artifact.unlink()

    response = _post(
        client,
        created["result_id"],
        view(displayed_provenance_verdict="invalid"),
    )

    assert response.status_code == 422
    assert response.json()["error"] == "INVALID_CAPTURE"
    assert "withholds its" in response.text


# ── Listing, serving and deleting ────────────────────────────────────────────


def test_the_list_states_what_a_capture_is_before_there_is_one(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)

    body = _list(client, created["result_id"])

    assert body["total"] == 0 and body["captures"] == []
    # §7.4 of target.md, verbatim, from the server's own constant.
    assert body["capture_note"] == CAPTURE_NOTE
    assert "not the data" in body["capture_note"]
    assert "Measure on the volume in the viewer" in body["capture_note"]
    # And what is stored, including the fact that zoom is not in the picture.
    assert "zoom and pan" in body["storage_note"]


def test_captures_are_listed_newest_first(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    first = _post(client, created["result_id"], view(caption="first")).json()
    second = _post(client, created["result_id"], view(caption="second")).json()

    body = _list(client, created["result_id"])

    assert body["total"] == 2
    assert [item["capture_id"] for item in body["captures"]] == [
        second["capture_id"],
        first["capture_id"],
    ]
    assert body["captures"][0]["note"] == CAPTURE_NOTE


def test_the_image_served_is_the_image_stored(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    image = png_bytes(12, 7)
    capture = _post(client, created["result_id"], view(), image=image).json()

    response = client.get(
        f"/api/v1/results/{created['result_id']}/captures/{capture['capture_id']}"
    )

    assert response.status_code == 200
    assert response.content == image
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-content-type-options"] == "nosniff"
    # The verdict travels with the bytes.
    assert response.headers["x-provenance-verdict"] == "synthetic"


def test_a_tampered_image_is_refused_rather_than_served(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    capture = _post(client, created["result_id"], view()).json()
    stored = _captures_dir(tmp_path, created) / f"{capture['capture_id']}.png"
    stored.write_bytes(png_bytes(4, 4))

    response = client.get(
        f"/api/v1/results/{created['result_id']}/captures/{capture['capture_id']}"
    )

    assert response.status_code == 409
    assert response.json()["error"] == "ARTIFACT_INTEGRITY_ERROR"


def test_delete_removes_the_row_and_the_file(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    capture = _post(client, created["result_id"], view()).json()
    stored = _captures_dir(tmp_path, created) / f"{capture['capture_id']}.png"

    deleted = client.delete(
        f"/api/v1/results/{created['result_id']}/captures/{capture['capture_id']}"
    )

    assert deleted.status_code == 204
    assert not stored.exists()
    assert _list(client, created["result_id"])["total"] == 0
    assert (
        client.get(
            f"/api/v1/results/{created['result_id']}/captures/{capture['capture_id']}"
        ).status_code
        == 404
    )


def test_deleting_a_capture_leaves_the_segmentation_alone(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    capture = _post(client, created["result_id"], view()).json()

    client.delete(f"/api/v1/results/{created['result_id']}/captures/{capture['capture_id']}")

    assert (
        client.get(
            f"/api/v1/results/{created['result_id']}/artifacts/segmentation"
        ).status_code
        == 200
    )


def test_an_unknown_capture_is_not_found(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    response = client.get(
        f"/api/v1/results/{created['result_id']}/captures/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404
    assert response.json()["error"] == "CAPTURE_NOT_FOUND"


def test_a_capture_cannot_be_attached_to_an_unknown_result(client: TestClient) -> None:
    response = _post(client, "00000000-0000-0000-0000-000000000000", view())

    assert response.status_code == 404
    assert response.json()["error"] == "RESULT_NOT_FOUND"


def test_another_account_cannot_see_or_delete_a_capture(
    client: TestClient, app, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    capture = _post(client, created["result_id"], view()).json()

    with TestClient(app) as other:
        authenticate(other, email="second@example.com")
        assert other.get(f"/api/v1/results/{created['result_id']}/captures").status_code == 404
        assert (
            other.get(
                f"/api/v1/results/{created['result_id']}/captures/{capture['capture_id']}"
            ).status_code
            == 404
        )
        assert (
            other.delete(
                f"/api/v1/results/{created['result_id']}/captures/{capture['capture_id']}"
            ).status_code
            == 404
        )

    # Still there for the account that took it.
    assert _list(client, created["result_id"])["total"] == 1


def test_deleting_the_case_removes_the_pixels_it_stored(
    client: TestClient, tmp_path: Path
) -> None:
    """The only imaging pixels this application stores must not outlive the case.

    A capture is the one copy of imaging data held outside the uploaded NIfTIs,
    so a reader who deletes a case has to be able to rely on it going too — row
    and file.
    """
    created = _completed(client, tmp_path)
    capture = _post(client, created["result_id"], view()).json()
    stored = _captures_dir(tmp_path, created) / f"{capture['capture_id']}.png"
    assert stored.is_file()

    assert client.delete(f"/api/v1/cases/{created['case_id']}").status_code in (200, 204)

    assert not stored.exists()
    assert not _captures_dir(tmp_path, created).exists()
    assert (
        client.get(f"/api/v1/results/{created['result_id']}/captures").status_code == 404
    )


def test_a_capture_is_recorded_in_the_activity_feed(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    _post(client, created["result_id"], view())

    events = client.get("/api/v1/activity").json()["events"]

    created_events = [event for event in events if event["action"] == "capture.created"]
    assert len(created_events) == 1
    # The detail says which view was captured and under which verdict.
    assert "t1ce axial slice 4" in created_events[0]["detail"]
    assert "synthetic" in created_events[0]["detail"]
