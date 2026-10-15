"""The BraTS 2024 post-treatment release, uploaded exactly as a reader would.

Kept as a test rather than a script because the failure it guards is a silent
one: a mask carrying 3 and 4 used to be refused outright, and the easy "fix"
— reading 4 as enhancing tumour, the 2021 meaning — would score a resection
cavity as tumour and report a plausible number for it.

The real files live outside the repository, so the test skips when they are
absent rather than shipping 130 MB of imaging.
"""

from __future__ import annotations

from pathlib import Path

import pytest

CASE_DIR = Path.home() / "Downloads"
CASE_STEM = "BraTS-GLI-00046-100"

SLOTS = {
    "t1": "t1n",
    "t1ce": "t1c",
    "t2": "t2w",
    "flair": "t2f",
    "seg": "seg",
}


def _case_files() -> dict[str, Path]:
    paths = {slot: CASE_DIR / f"{CASE_STEM}-{suffix}.nii" for slot, suffix in SLOTS.items()}
    if not all(path.is_file() for path in paths.values()):
        pytest.skip(f"BraTS 2024 sample case not present at {CASE_DIR}/{CASE_STEM}-*.nii")
    return paths


def test_a_real_brats2024_case_uploads_and_completes(client) -> None:
    paths = _case_files()

    case_id = client.post("/api/v1/cases").json()["case_id"]
    for slot, path in paths.items():
        with path.open("rb") as handle:
            response = client.post(
                f"/api/v1/cases/{case_id}/files/{slot}",
                files={"file": (path.name, handle, "application/octet-stream")},
            )
        assert response.status_code == 200, (slot, response.json())

    completed = client.post(f"/api/v1/cases/{case_id}/complete")
    assert completed.status_code == 200, completed.json()

    body = completed.json()
    assert body["has_ground_truth"] is True
    assert body["validation"]["ready_for_evaluation"] is True

    warnings = " ".join(body["validation"]["warnings"])
    assert "BraTS 2024 post-treatment label convention" in warnings
    assert "resection cavity" in warnings
