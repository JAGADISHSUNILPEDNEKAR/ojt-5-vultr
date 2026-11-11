"""Reader-corrected segmentation tests.

The point of this feature is that a correction is usable *and* can never be
mistaken for model output. So the tests are mostly about what stays true after a
correction: the model's mask is still there, its measurements are unchanged, and
the grade and tumour type are explicitly not recomputed.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from tests.conftest import authenticate, create_ready_case_files, wait_for_job


def _completed(client: TestClient, tmp_path: Path) -> dict:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        assert (
            client.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload}).status_code
            == 200
        )
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    job = wait_for_job(client, job_id, timeout=20.0)
    assert job["status"] == "COMPLETED", job
    return {"case_id": case_id, "job_id": job_id, "result_id": job["result_id"]}


def _base_mask(client: TestClient, result_id: str) -> nib.Nifti1Image:
    response = client.get(f"/api/v1/results/{result_id}/artifacts/segmentation")
    assert response.status_code == 200
    path = Path("/tmp/_base_seg.nii.gz")
    path.write_bytes(response.content)
    return nib.load(str(path))


def _upload(client: TestClient, result_id: str, image: nib.Nifti1Image, **params):
    buffer = BytesIO()
    file_map = nib.Nifti1Image(image.get_fdata().astype(np.int16), image.affine, image.header)
    path = Path("/tmp/_correction.nii.gz")
    nib.save(file_map, str(path))
    buffer = BytesIO(path.read_bytes())
    return client.put(
        f"/api/v1/results/{result_id}/correction",
        files={"file": ("correction.nii.gz", buffer, "application/gzip")},
        params=params,
    )


def _corrected_copy(base: nib.Nifti1Image, mutate) -> nib.Nifti1Image:
    data = np.asanyarray(base.dataobj).astype(np.int16).copy()
    mutate(data)
    return nib.Nifti1Image(data, base.affine, base.header)


# ── Accepting a correction ───────────────────────────────────────────────────

def test_a_correction_is_stored_with_its_voxel_diff(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    # The mock mask is small, so the count is taken from the data rather than
    # assumed.
    erased: list[int] = []

    def erase_some(data):
        tumour = np.argwhere(data > 0)
        chosen = tumour[: max(1, len(tumour) // 3)]
        erased.append(len(chosen))
        for index in chosen:
            data[tuple(index)] = 0

    response = _upload(client, created["result_id"], _corrected_copy(base, erase_some),
                       note="Trimmed over-segmentation")
    assert response.status_code == 200, response.text
    body = response.json()

    assert erased[0] > 0
    assert body["voxels_removed"] == erased[0]
    assert body["voxels_added"] == 0
    assert body["note"] == "Trimmed over-segmentation"
    assert body["available"] is True


def test_relabelling_is_counted_separately_from_adding_or_removing(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    relabelled: list[int] = []

    def relabel(data):
        edema = np.argwhere(data == 2)
        chosen = edema[: max(1, len(edema) // 2)]
        relabelled.append(len(chosen))
        for index in chosen:
            data[tuple(index)] = 4

    body = _upload(client, created["result_id"], _corrected_copy(base, relabel)).json()

    # "Voxels changed" alone would not distinguish adding tumour from calling
    # one sub-region another.
    assert relabelled[0] > 0
    assert body["voxels_relabelled"] == relabelled[0]
    assert body["voxels_added"] == 0
    assert body["voxels_removed"] == 0


def test_the_model_mask_and_its_measurements_are_unchanged(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    before = client.get(f"/api/v1/results/{created['result_id']}").json()
    base = _base_mask(client, created["result_id"])

    _upload(client, created["result_id"], _corrected_copy(base, lambda d: d.__setitem__((slice(None),) * 3, 0)))

    after = client.get(f"/api/v1/results/{created['result_id']}").json()
    # The correction sits beside the model's output, never in place of it.
    assert after["measurements"] == before["measurements"]
    assert client.get(
        f"/api/v1/results/{created['result_id']}/artifacts/segmentation"
    ).status_code == 200


def test_corrected_measurements_are_reported_beside_the_originals(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    # Erase everything: the corrected volume must be zero, the original not.
    _upload(client, created["result_id"],
            _corrected_copy(base, lambda d: d.__setitem__((slice(None),) * 3, 0)))

    body = client.get(f"/api/v1/results/{created['result_id']}").json()
    assert body["measurements"]["foreground_voxels"] > 0
    assert body["correction"]["measurements"]["foreground_voxels"] == 0
    # The corrected mask is measured by the same service, beside the model
    # measurements. Erasing it is a measured empty mask, not a missing field,
    # and it does not become a new model prediction.
    assert [item["key"] for item in body["measurements"]["composites"]] == ["WT", "TC", "ET"]
    corrected = body["correction"]["measurements"]
    assert corrected["description"] == "Recomputed from a reader-corrected segmentation."
    signal = corrected["non_enhancing"]
    assert signal["key"] == "NE"
    assert signal["labels"] == [1, 2]
    assert signal["source"] == "segmentation_mask"
    assert signal["voxel_count"] == 0
    assert signal["volume_cm3"] == 0.0
    assert signal["present"] is False
    assert signal["extent"] is None
    assert signal["caveat"] == (
        "T2/FLAIR signal is not specific to tumour. "
        "It may include treatment effect and gliosis."
    )
    assert body["measurements"]["non_enhancing"]["voxel_count"] > 0
    assert body["correction"]["grade_and_type_recomputed"] is False


def test_the_grade_and_tumour_type_are_not_recomputed(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    before = client.get(f"/api/v1/results/{created['result_id']}").json()
    base = _base_mask(client, created["result_id"])

    _upload(client, created["result_id"],
            _corrected_copy(base, lambda d: d.__setitem__((slice(None),) * 3, 0)))

    after = client.get(f"/api/v1/results/{created['result_id']}").json()
    # Running them on a corrected mask would be a different inference that has
    # not been performed, and a client must read that structurally.
    assert after["correction"]["grade_and_type_recomputed"] is False
    assert after["who_grade"] == before["who_grade"]
    assert after["classification"] == before["classification"]
    assert "NOT recomputed" in after["correction"]["detail"]


def test_a_correction_records_the_mask_it_was_made_from(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    result = client.get(f"/api/v1/results/{created['result_id']}").json()
    base = _base_mask(client, created["result_id"])

    _upload(client, created["result_id"], _corrected_copy(base, lambda d: None))

    body = client.get(f"/api/v1/results/{created['result_id']}").json()["correction"]
    # So a correction cannot be silently re-attributed to another run.
    assert body["base_segmentation_sha256"] == result["provenance"]["segmentation_sha256"]


def test_an_identical_upload_is_accepted_and_reports_no_change(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    body = _upload(client, created["result_id"], _corrected_copy(base, lambda d: None)).json()

    assert (body["voxels_added"], body["voxels_removed"], body["voxels_relabelled"]) == (0, 0, 0)


def test_a_second_correction_replaces_the_first(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    _upload(client, created["result_id"],
            _corrected_copy(base, lambda d: d.__setitem__((slice(None),) * 3, 0)))
    second = _upload(client, created["result_id"], _corrected_copy(base, lambda d: None)).json()

    assert second["voxels_removed"] == 0
    assert client.get(f"/api/v1/results/{created['result_id']}").json()[
        "correction"
    ]["voxels_removed"] == 0


# ── Refusing a correction ────────────────────────────────────────────────────

def test_a_different_shape_is_refused_rather_than_resampled(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])
    wrong = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), base.affine)

    response = _upload(client, created["result_id"], wrong)

    # This application resamples nothing, anywhere.
    assert response.status_code == 400
    assert response.json()["error"] == "SHAPE_MISMATCH"
    assert "resamples nothing" in response.json()["detail"]


def test_a_different_affine_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])
    shifted = nib.Nifti1Image(
        np.asanyarray(base.dataobj).astype(np.int16), base.affine @ np.diag([2.0, 1, 1, 1])
    )

    response = _upload(client, created["result_id"], shifted)

    assert response.status_code == 400
    assert response.json()["error"] == "AFFINE_MISMATCH"


def test_a_label_outside_the_brats_set_is_refused(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    def bad_label(data):
        data[0, 0, 0] = 7

    response = _upload(client, created["result_id"], _corrected_copy(base, bad_label))

    assert response.status_code == 400
    assert response.json()["error"] == "INVALID_SEGMENTATION_LABEL"
    assert "[7]" in response.json()["detail"]


def test_a_refused_correction_leaves_no_file_behind(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    def bad_label(data):
        data[0, 0, 0] = 7

    assert _upload(client, created["result_id"], _corrected_copy(base, bad_label)).status_code == 400

    # A refused correction must not leave a partial file where a valid one goes.
    assert client.get(
        f"/api/v1/results/{created['result_id']}/artifacts/segmentation-corrected"
    ).status_code == 404
    assert client.get(f"/api/v1/results/{created['result_id']}").json()["correction"] is None


# ── Serving, removing and scoping ────────────────────────────────────────────

def test_the_corrected_mask_can_be_streamed_and_downloaded(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])
    _upload(client, created["result_id"], _corrected_copy(base, lambda d: None))
    url = f"/api/v1/results/{created['result_id']}/artifacts/segmentation-corrected"

    inline = client.get(url)
    download = client.get(url, params={"download": "true"})

    assert inline.status_code == 200
    assert "inline" in inline.headers["content-disposition"]
    assert "attachment" in download.headers["content-disposition"]
    assert created["result_id"] in download.headers["content-disposition"]


def test_a_result_with_no_correction_serves_404(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)

    assert client.get(
        f"/api/v1/results/{created['result_id']}/artifacts/segmentation-corrected"
    ).status_code == 404
    assert client.get(f"/api/v1/results/{created['result_id']}").json()["correction"] is None


def test_removing_a_correction_leaves_the_model_mask(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])
    _upload(client, created["result_id"], _corrected_copy(base, lambda d: None))

    assert client.delete(f"/api/v1/results/{created['result_id']}/correction").status_code == 204

    assert client.get(f"/api/v1/results/{created['result_id']}").json()["correction"] is None
    assert client.get(
        f"/api/v1/results/{created['result_id']}/artifacts/segmentation"
    ).status_code == 200


def test_corrections_are_owner_scoped(client: TestClient, app, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])
    _upload(client, created["result_id"], _corrected_copy(base, lambda d: None))

    attacker = TestClient(app)
    authenticate(attacker, email="correction-thief@example.com")

    assert attacker.get(
        f"/api/v1/results/{created['result_id']}/artifacts/segmentation-corrected"
    ).status_code == 404
    assert attacker.delete(
        f"/api/v1/results/{created['result_id']}/correction"
    ).status_code == 404


def test_a_correction_is_recorded_in_the_activity_history(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed(client, tmp_path)
    base = _base_mask(client, created["result_id"])

    removed: list[int] = []

    def erase(data):
        tumour = np.argwhere(data > 0)
        chosen = tumour[: max(1, len(tumour) // 4)]
        removed.append(len(chosen))
        for index in chosen:
            data[tuple(index)] = 0

    _upload(client, created["result_id"], _corrected_copy(base, erase))

    latest = client.get("/api/v1/activity?limit=1").json()["events"][0]
    assert latest["action"] == "result.corrected"
    assert f"-{removed[0]}" in latest["detail"]
