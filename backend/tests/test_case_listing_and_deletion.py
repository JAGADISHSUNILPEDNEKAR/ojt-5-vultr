"""Worklist, deletion and measurement export.

Three things get the most attention here, because each is the kind of mistake
that is expensive rather than merely wrong: a listing must never leak another
account's cases, a delete must remove the files as well as the rows, and a
delete must be refused while the case's own analysis still holds its files.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import get_settings

from tests.conftest import authenticate, create_ready_case_files, wait_for_job


def _ready_case(client: TestClient, tmp_path: Path, *, include_seg: bool = False) -> str:
    """Create a case, upload all four modalities, and complete it."""
    case_id = client.post("/api/v1/cases").json()["case_id"]
    files = create_ready_case_files(client, tmp_path, include_seg=include_seg)
    for modality, payload in files.items():
        response = client.post(
            f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload}
        )
        assert response.status_code == 200, response.text
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    return case_id


def _completed_result(client: TestClient, tmp_path: Path, *, include_seg: bool = False) -> dict:
    case_id = _ready_case(client, tmp_path, include_seg=include_seg)
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    job = wait_for_job(client, job_id, timeout=20.0)
    assert job["status"] == "COMPLETED", job
    return {"case_id": case_id, "job_id": job_id, "result_id": job["result_id"]}


# ── Worklist ─────────────────────────────────────────────────────────────────

def test_listing_is_empty_for_a_new_account(client: TestClient) -> None:

    body = client.get("/api/v1/cases").json()

    assert body["cases"] == []
    assert body["total"] == 0
    assert body["offset"] == 0


def test_listing_returns_cases_newest_first(client: TestClient, tmp_path: Path) -> None:
    first = _ready_case(client, tmp_path / "a")
    second = _ready_case(client, tmp_path / "b")

    body = client.get("/api/v1/cases").json()

    assert body["total"] == 2
    assert [row["case_id"] for row in body["cases"]] == [second, first]


def test_a_row_carries_what_is_needed_to_decide_what_to_open(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed_result(client, tmp_path, include_seg=True)

    row = next(
        r for r in client.get("/api/v1/cases").json()["cases"]
        if r["case_id"] == created["case_id"]
    )

    assert row["status"] == "READY"
    assert sorted(row["modalities_present"]) == ["flair", "seg", "t1", "t1ce", "t2"]
    assert row["has_ground_truth"] is True
    assert row["total_bytes"] > 0
    assert row["job_count"] == 1
    assert row["latest_job_id"] == created["job_id"]
    assert row["latest_job_status"] == "COMPLETED"
    # Straight to the result, with no extra request per row.
    assert row["latest_result_id"] == created["result_id"]


def test_a_case_with_no_job_reports_no_latest_job(client: TestClient, tmp_path: Path) -> None:
    _ready_case(client, tmp_path)

    row = client.get("/api/v1/cases").json()["cases"][0]

    assert row["job_count"] == 0
    assert row["latest_job_id"] is None
    assert row["latest_job_status"] is None
    assert row["latest_result_id"] is None


def test_listing_pages(client: TestClient, tmp_path: Path) -> None:
    for index in range(3):
        _ready_case(client, tmp_path / str(index))

    first = client.get("/api/v1/cases", params={"limit": 2, "offset": 0}).json()
    second = client.get("/api/v1/cases", params={"limit": 2, "offset": 2}).json()

    assert len(first["cases"]) == 2
    assert len(second["cases"]) == 1
    # `total` is the whole collection, not the page.
    assert first["total"] == second["total"] == 3
    ids = {row["case_id"] for row in first["cases"]} | {row["case_id"] for row in second["cases"]}
    assert len(ids) == 3


def test_listing_never_shows_another_accounts_cases(
    client: TestClient, app, tmp_path: Path
) -> None:
    hidden = _ready_case(client, tmp_path / "first")

    other = TestClient(app)
    authenticate(other, email="second@example.com")
    own = _ready_case(other, tmp_path / "second")

    body = other.get("/api/v1/cases").json()

    assert [row["case_id"] for row in body["cases"]] == [own]
    assert body["total"] == 1
    assert hidden not in {row["case_id"] for row in body["cases"]}


def test_listing_requires_authentication(anon_client: TestClient) -> None:
    assert anon_client.get("/api/v1/cases").status_code == 401


# ── Deletion ─────────────────────────────────────────────────────────────────

def test_deleting_a_case_removes_its_rows_and_its_files(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed_result(client, tmp_path)
    case_id = created["case_id"]

    case_dir = Path(get_settings().upload_dir) / "cases" / case_id
    assert case_dir.is_dir()

    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204

    # Rows gone, files gone, and the result is unreachable through its own id.
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404
    assert client.get(f"/api/v1/jobs/{created['job_id']}").status_code == 404
    assert client.get(f"/api/v1/results/{created['result_id']}").status_code == 404
    assert not case_dir.exists()
    assert client.get("/api/v1/cases").json()["total"] == 0


def test_deleting_a_case_leaves_other_cases_intact(client: TestClient, tmp_path: Path) -> None:
    keep = _ready_case(client, tmp_path / "keep")
    drop = _ready_case(client, tmp_path / "drop")

    assert client.delete(f"/api/v1/cases/{drop}").status_code == 204

    body = client.get("/api/v1/cases").json()
    assert [row["case_id"] for row in body["cases"]] == [keep]
    assert client.get(f"/api/v1/cases/{keep}").status_code == 200


def test_deleting_an_unknown_case_is_404(client: TestClient) -> None:

    response = client.delete("/api/v1/cases/00000000-0000-0000-0000-000000000000")

    assert response.status_code == 404
    assert response.json()["error"] == "CASE_NOT_FOUND"


def test_one_account_cannot_delete_anothers_case(
    client: TestClient, app, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path / "owner")

    attacker = TestClient(app)
    authenticate(attacker, email="attacker@example.com")
    response = attacker.delete(f"/api/v1/cases/{case_id}")

    # Indistinguishable from a case that does not exist, so ids cannot be probed.
    assert response.status_code == 404
    assert response.json()["error"] == "CASE_NOT_FOUND"
    # And the real owner still has it.
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200


def test_deletion_requires_authentication(anon_client: TestClient) -> None:
    response = anon_client.delete("/api/v1/cases/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 401


def test_deletion_is_refused_while_the_cases_own_analysis_is_running(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    case_id = _ready_case(client, tmp_path)

    # Hold the job in its non-terminal state by making the worker's pass over
    # it do nothing, so the row stays QUEUED for the duration of the test.
    import asyncio

    from app.services import job_queue as job_queue_module

    async def never_runs(self, item):  # noqa: ANN001, ARG001
        await asyncio.sleep(0)

    monkeypatch.setattr(job_queue_module.JobQueue, "_execute_job", never_runs)
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "QUEUED"

    response = client.delete(f"/api/v1/cases/{case_id}")

    # Deleting the input directory under a live worker would turn the user's
    # delete into a confusing job failure.
    assert response.status_code == 409
    assert response.json()["error"] == "CASE_HAS_ACTIVE_JOB"
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200


def test_storage_refuses_to_delete_a_root(tmp_path: Path) -> None:
    from app.storage.filesystem import CaseStorage

    storage = CaseStorage(tmp_path)

    # Traversal is rejected before any path is built.
    for identifier in ("..", "../..", "a/../..", ""):
        try:
            storage.delete_case(identifier)
        except Exception as error:  # noqa: BLE001 - any refusal is acceptable
            assert "Invalid case identifier" in str(error) or "Storage" in str(error)
        else:
            raise AssertionError(f"delete_case({identifier!r}) was not refused")
    assert tmp_path.is_dir()


def test_deleting_a_case_whose_directory_is_already_gone_still_clears_the_rows(
    client: TestClient, tmp_path: Path
) -> None:
    import shutil

    case_id = _ready_case(client, tmp_path)
    shutil.rmtree(Path(get_settings().upload_dir) / "cases" / case_id)

    # The caller's intent is that the case no longer exist; a missing directory
    # already satisfies half of that.
    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404


# ── Measurement export ───────────────────────────────────────────────────────

def test_measurements_csv_downloads_as_an_attachment(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed_result(client, tmp_path)

    response = client.get(f"/api/v1/results/{created['result_id']}/measurements.csv")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert created["result_id"] in response.headers["content-disposition"]
    assert "attachment" in response.headers["content-disposition"]


def test_measurements_csv_carries_a_row_per_region_and_a_total(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed_result(client, tmp_path)

    body = client.get(f"/api/v1/results/{created['result_id']}/measurements.csv").text
    rows = list(csv.DictReader(io.StringIO(body)))

    kinds = [row["region_kind"] for row in rows]
    assert kinds.count("composite") == 3
    assert kinds.count("label") == 3
    assert kinds.count("total") == 1
    # Nested regions come first: they are what a reader acts on.
    assert kinds[0] == "composite"

    composites = {row["composite_key"] for row in rows if row["region_kind"] == "composite"}
    assert composites == {"WT", "TC", "ET"}


def test_every_csv_row_is_self_describing(client: TestClient, tmp_path: Path) -> None:
    created = _completed_result(client, tmp_path)

    body = client.get(f"/api/v1/results/{created['result_id']}/measurements.csv").text
    rows = list(csv.DictReader(io.StringIO(body)))

    # Rows from several cases concatenate into one sheet without losing context.
    for row in rows:
        assert row["case_id"] == created["case_id"]
        assert row["result_id"] == created["result_id"]
        assert row["job_id"] == created["job_id"]
        assert row["inference_source"] == "mock"
        assert row["input_similarity_status"]


def test_csv_volumes_match_the_json_result(client: TestClient, tmp_path: Path) -> None:
    created = _completed_result(client, tmp_path)
    result = client.get(f"/api/v1/results/{created['result_id']}").json()

    body = client.get(f"/api/v1/results/{created['result_id']}/measurements.csv").text
    rows = {
        row["composite_key"]: row
        for row in csv.DictReader(io.StringIO(body))
        if row["region_kind"] == "composite"
    }

    # The export serialises the result; it must never recompute and disagree.
    for composite in result["measurements"]["composites"]:
        assert int(rows[composite["key"]]["voxel_count"]) == composite["voxel_count"]
        assert float(rows[composite["key"]]["volume_cm3"]) == round(composite["volume_cm3"], 6)


def test_csv_includes_dice_only_when_ground_truth_was_uploaded(
    client: TestClient, tmp_path: Path
) -> None:
    without = _completed_result(client, tmp_path / "no-gt")
    with_gt = _completed_result(client, tmp_path / "gt", include_seg=True)

    def dice_values(result_id: str) -> set[str]:
        body = client.get(f"/api/v1/results/{result_id}/measurements.csv").text
        return {
            row["dice"]
            for row in csv.DictReader(io.StringIO(body))
            if row["region_kind"] == "composite"
        }

    assert dice_values(without["result_id"]) == {""}
    assert dice_values(with_gt["result_id"]) != {""}


def test_segmentation_download_serves_an_attachment_named_for_the_result(
    client: TestClient, tmp_path: Path
) -> None:
    created = _completed_result(client, tmp_path)
    url = f"/api/v1/results/{created['result_id']}/artifacts/segmentation"

    inline = client.get(url)
    download = client.get(url, params={"download": "true"})

    assert "inline" in inline.headers["content-disposition"]
    assert "attachment" in download.headers["content-disposition"]
    # Two downloads from different jobs must not collide on disk.
    assert created["result_id"] in download.headers["content-disposition"]
    assert download.content == inline.content


def test_csv_export_is_owner_scoped(client: TestClient, app, tmp_path: Path) -> None:
    created = _completed_result(client, tmp_path)

    attacker = TestClient(app)
    authenticate(attacker, email="attacker2@example.com")

    response = attacker.get(f"/api/v1/results/{created['result_id']}/measurements.csv")
    assert response.status_code == 404


def test_a_filesystem_error_does_not_resurrect_the_deleted_rows(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    """A failed file removal must not undo the row deletion.

    `get_session` rolls back on any non-AppError, so a raising `rmtree` would
    restore the case rows while its directory is already partly gone — a case
    listed with broken files. The rows stay deleted and the orphaned bytes are
    logged instead.
    """
    case_id = _ready_case(client, tmp_path)

    from app.storage.filesystem import CaseStorage

    def explode(self, case_id: str) -> bool:  # noqa: ANN001, ARG001
        raise OSError("read-only file system")

    monkeypatch.setattr(CaseStorage, "delete_case", explode)

    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404
    assert client.get("/api/v1/cases").json()["total"] == 0
