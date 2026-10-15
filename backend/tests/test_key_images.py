"""Key image tests.

A key image is a reference to a view, not a stored picture. These cover what
that choice buys: it survives a re-run, it restores the exact view it recorded,
and no image bytes are kept anywhere.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import authenticate, create_ready_case_files, wait_for_job


def _ready_case(client: TestClient, tmp_path: Path) -> str:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        assert (
            client.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload}).status_code
            == 200
        )
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    return case_id


def key_image(**overrides) -> dict:
    payload = {
        "modality": "t1ce",
        "plane": "axial",
        "slice_index": 77,
        "brightness": 0.2,
        "contrast": 1.3,
        "overlay_visible": True,
        "caption": "Enhancing rim, largest cross-section",
    }
    payload.update(overrides)
    return payload


def _add(client: TestClient, case_id: str, payload: dict):
    return client.post(f"/api/v1/cases/{case_id}/key-images", json=payload)


def _list(client: TestClient, case_id: str) -> dict:
    response = client.get(f"/api/v1/cases/{case_id}/key-images")
    assert response.status_code == 200, response.text
    return response.json()


# ── Storing a view ───────────────────────────────────────────────────────────

def test_a_key_image_records_the_whole_view(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    created = _add(client, case_id, key_image())
    assert created.status_code == 201, created.text
    body = created.json()

    # Enough to restore exactly what the reader was looking at.
    assert (body["modality"], body["plane"], body["slice_index"]) == ("t1ce", "axial", 77)
    assert (body["brightness"], body["contrast"]) == (0.2, 1.3)
    assert body["overlay_visible"] is True
    assert body["caption"] == "Enhancing rim, largest cross-section"


def test_no_image_bytes_are_stored(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    _add(client, case_id, key_image())

    body = _list(client, case_id)

    # A stored picture would be a second copy of imaging with no link back to
    # the NIfTI, and would bake in a display window that is presentation only.
    serialised = str(body)
    assert "data:image" not in serialised
    assert "base64" not in serialised
    assert "no picture is stored" in body["storage_note"].lower()


def test_the_listing_explains_what_a_key_image_is(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    note = _list(client, case_id)["storage_note"]

    # "Key image" normally means a saved picture, and these are not that.
    assert "reference to a view" in note
    assert "re-rendered" in note
    assert "never voxel data" in note


def test_key_images_are_listed_newest_first(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    _add(client, case_id, key_image(caption="first"))
    _add(client, case_id, key_image(caption="second", slice_index=80))

    body = _list(client, case_id)

    assert body["total"] == 2
    assert body["key_images"][0]["caption"] == "second"


def test_a_key_image_survives_a_rerun_of_the_analysis(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    _add(client, case_id, key_image())

    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    assert wait_for_job(client, job_id, timeout=20.0)["status"] == "COMPLETED"

    # It points at the imaging, which is immutable once the case is READY.
    assert _list(client, case_id)["total"] == 1


def test_a_blank_caption_is_stored_as_absent(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    body = _add(client, case_id, key_image(caption="   ")).json()

    assert body["caption"] is None


# ── Refusing ─────────────────────────────────────────────────────────────────

def test_an_unknown_sequence_or_plane_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(client, case_id, key_image(modality="dwi")).status_code == 422
    assert _add(client, case_id, key_image(plane="oblique")).status_code == 422


def test_a_negative_slice_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(client, case_id, key_image(slice_index=-1)).status_code == 422


def test_a_window_outside_the_viewer_controls_is_refused(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    # Bounded to what the viewer's own brightness and contrast can produce.
    assert _add(client, case_id, key_image(brightness=5)).status_code == 422
    assert _add(client, case_id, key_image(contrast=0.1)).status_code == 422


# ── Removing and scoping ─────────────────────────────────────────────────────

def test_a_key_image_can_be_removed(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    key_image_id = _add(client, case_id, key_image()).json()["key_image_id"]

    assert client.delete(f"/api/v1/cases/key-images/{key_image_id}").status_code == 204

    assert _list(client, case_id)["total"] == 0


def test_removing_an_unknown_key_image_is_404(client: TestClient) -> None:
    response = client.delete("/api/v1/cases/key-images/00000000-0000-0000-0000-000000000000")

    assert response.status_code == 404
    assert response.json()["error"] == "KEY_IMAGE_NOT_FOUND"


def test_key_images_are_owner_scoped(client: TestClient, app, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    key_image_id = _add(client, case_id, key_image()).json()["key_image_id"]

    attacker = TestClient(app)
    authenticate(attacker, email="key-image-thief@example.com")

    assert attacker.get(f"/api/v1/cases/{case_id}/key-images").status_code == 404
    assert attacker.delete(f"/api/v1/cases/key-images/{key_image_id}").status_code == 404
    assert _list(client, case_id)["total"] == 1


def test_deleting_a_case_takes_its_key_images(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    key_image_id = _add(client, case_id, key_image()).json()["key_image_id"]

    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204

    assert client.delete(f"/api/v1/cases/key-images/{key_image_id}").status_code == 404


def test_key_images_are_recorded_in_the_activity_history(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    _add(client, case_id, key_image())

    latest = client.get("/api/v1/activity?limit=1").json()["events"][0]
    assert latest["action"] == "key_image.added"
    assert "t1ce axial slice 77" in latest["detail"]


# ── The percentile window (target.md item 3) ─────────────────────────────────
#
# A key image promises to restore what was on screen. The percentile pair is
# the larger half of that promise: the same slice at 1-99% and at 5-95% are two
# different pictures, so a view stored without it restores as a different
# picture of the right slice.


def test_a_key_image_records_the_percentile_window(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    created = _add(client, case_id, key_image(window_p_low=2, window_p_high=98))
    assert created.status_code == 201, created.text
    body = created.json()

    assert (body["window_p_low"], body["window_p_high"]) == (2.0, 98.0)
    assert _list(client, case_id)["key_images"][0]["window_p_low"] == 2.0


def test_a_view_saved_without_a_window_reports_null_not_a_default(
    client: TestClient, tmp_path: Path
) -> None:
    """The viewer restores these at its own default. A fabricated 1/99 here
    would be presented as what the reader saw, which it is not."""
    case_id = _ready_case(client, tmp_path)

    body = _add(client, case_id, key_image()).json()

    assert body["window_p_low"] is None
    assert body["window_p_high"] is None


def test_half_a_window_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(client, case_id, key_image(window_p_low=2)).status_code == 422
    assert _add(client, case_id, key_image(window_p_high=98)).status_code == 422


def test_an_inverted_or_degenerate_window_is_refused(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(
        client, case_id, key_image(window_p_low=98, window_p_high=2)
    ).status_code == 422
    assert _add(
        client, case_id, key_image(window_p_low=50, window_p_high=50)
    ).status_code == 422


def test_percentiles_outside_zero_to_one_hundred_are_refused(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(
        client, case_id, key_image(window_p_low=-1, window_p_high=98)
    ).status_code == 422
    assert _add(
        client, case_id, key_image(window_p_low=2, window_p_high=101)
    ).status_code == 422


def test_the_storage_note_does_not_call_the_window_calibrated(
    client: TestClient, tmp_path: Path
) -> None:
    """MRI has no absolute intensity units, so a stored window is meaningful
    for this study and no other. The note has to say so."""
    case_id = _ready_case(client, tmp_path)
    _add(client, case_id, key_image(window_p_low=2, window_p_high=98))

    note = _list(client, case_id)["storage_note"]

    assert "percentile range" in note
    assert "not a calibrated tissue window" in note
    assert "no absolute intensity units" in note
