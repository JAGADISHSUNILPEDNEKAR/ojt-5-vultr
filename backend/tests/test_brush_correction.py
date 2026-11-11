"""A brush-edited mask, written by the Item 9 NIfTI writer, is a correction.

The brush is TypeScript. This runs one deterministic axial stroke on the
segmentation the backend just produced, then submits that file to the existing
correction endpoint. It does not add a second writer or a second endpoint.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from tests.conftest import file_tuple, wait_for_job, write_nifti

REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "frontend"
VITEST = FRONTEND / "node_modules" / ".bin" / "vitest"

AFFINE = np.array(
    [
        [0.0, -1.25, 0.0, 12.5],
        [0.8, 0.0, 0.0, -7.25],
        [0.0, 0.0, 2.5, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _completed(client: TestClient, tmp_path: Path) -> dict:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for name in ("t1", "t1ce", "t2", "flair"):
        path = write_nifti(tmp_path / f"{name}.nii.gz", affine=AFFINE, shape=(8, 8, 8))
        response = client.post(
            f"/api/v1/cases/{case_id}/files/{name}",
            files={"file": file_tuple(path)},
        )
        assert response.status_code == 200, response.text
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    job = wait_for_job(client, job_id, timeout=20.0)
    assert job["status"] == "COMPLETED", job
    return {"case_id": case_id, "job_id": job_id, "result_id": job["result_id"]}


def _brush_with_frontend(source: Path, edited: Path, meta: Path) -> None:
    assert VITEST.is_file(), f"frontend dependencies are not installed ({VITEST})"
    env = os.environ.copy()
    env["NIFTI_BRUSH_IN"] = str(source)
    env["NIFTI_BRUSH_OUT"] = str(edited)
    env["NIFTI_BRUSH_META"] = str(meta)
    result = subprocess.run(
        [str(VITEST), "run", "src/lib/maskEdit.test.ts", "-t", "brush bridge"],
        cwd=FRONTEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert edited.is_file() and meta.is_file()
    assert "1 passed" in result.stdout


def test_brush_correction_is_stored_beside_the_model_mask(client: TestClient, tmp_path: Path) -> None:
    created = _completed(client, tmp_path)
    result_url = f"/api/v1/results/{created['result_id']}"
    job_before = client.get(f"/api/v1/jobs/{created['job_id']}").json()
    before = client.get(result_url).json()
    mask_response = client.get(f"{result_url}/artifacts/segmentation")
    assert mask_response.status_code == 200
    original_bytes = mask_response.content
    original_path = tmp_path / "segmentation.nii.gz"
    edited_path = tmp_path / "brush-edited.nii.gz"
    meta_path = tmp_path / "brush-meta.json"
    original_path.write_bytes(original_bytes)

    _brush_with_frontend(original_path, edited_path, meta_path)

    assert original_path.read_bytes() == original_bytes
    meta = json.loads(meta_path.read_text())
    assert meta["changes"]

    original_image = nib.load(str(original_path))
    edited_image = nib.load(str(edited_path))
    original_voxels = np.asanyarray(original_image.dataobj)
    edited_voxels = np.asanyarray(edited_image.dataobj)
    assert edited_image.shape == original_image.shape
    assert np.array_equal(np.asarray(edited_image.affine), np.asarray(original_image.affine))
    assert np.array_equal(
        np.asarray(edited_image.header.get_zooms()[:3], dtype=np.float64),
        np.asarray(original_image.header.get_zooms()[:3], dtype=np.float64),
    )
    assert set(np.unique(edited_voxels).astype(int).tolist()) <= {0, 1, 2, 4}

    changed = np.argwhere(original_voxels != edited_voxels)
    assert len(changed) == len(meta["changes"])
    slice_axis = int(meta["sliceAxis"])
    for change in meta["changes"]:
        ijk = (change["i"], change["j"], change["k"])
        assert int(original_voxels[ijk]) == int(change["previous"])
        assert int(edited_voxels[ijk]) == int(change["next"])
        assert int(change["next"]) in {0, 1, 2, 4}
        assert [change["i"], change["j"], change["k"]][slice_axis] == 0

    response = client.put(
        f"{result_url}/correction",
        files={"file": ("correction.nii.gz", BytesIO(edited_path.read_bytes()), "application/gzip")},
        params={"note": "in-viewer brush"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["grade_and_type_recomputed"] is False
    assert body["base_segmentation_sha256"] == before["provenance"]["segmentation_sha256"]
    assert body["note"] == "in-viewer brush"

    after = client.get(result_url).json()
    assert after["measurements"] == before["measurements"]
    assert after["who_grade"] == before["who_grade"]
    assert after["classification"] == before["classification"]
    assert "NOT recomputed" in after["correction"]["detail"]
    job_after = client.get(f"/api/v1/jobs/{created['job_id']}").json()
    assert job_after["status"] == "COMPLETED"
    assert job_after["completed_at"] == job_before["completed_at"]
    assert client.get(f"{result_url}/artifacts/segmentation").content == original_bytes

    stored = client.get(f"{result_url}/artifacts/segmentation-corrected")
    assert stored.status_code == 200
    assert stored.content == edited_path.read_bytes()
    stored_path = tmp_path / "stored-correction.nii.gz"
    stored_path.write_bytes(stored.content)
    stored_image = nib.load(str(stored_path))
    stored_voxels = np.asanyarray(stored_image.dataobj)
    assert stored_image.shape == original_image.shape
    assert np.array_equal(np.asarray(stored_image.affine), np.asarray(original_image.affine))
    assert np.array_equal(stored_voxels, edited_voxels)
    assert gzip.decompress(stored.content)[:348] == gzip.decompress(edited_path.read_bytes())[:348]
