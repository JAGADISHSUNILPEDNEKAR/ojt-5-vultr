"""API-level tests for the WHO CNS grade feature.

Two requirements these enforce.

**Failure isolation.** The grade is ADDITIVE, so no state of the grade model
may reduce what a user can see of their segmentation or of the tumour-type
classification. Every test drives a real job through the real queue and
asserts BOTH halves: the ``who_grade`` block says the right thing, and
everything that was already on the result is untouched.

**No fabrication.** This application has previously carried synthetic
inference paths, and a synthetic "WHO CNS Grade 4 — 91%" is indistinguishable
from a real one on screen. So: whenever the grade model is absent, broken, or
handed something it cannot score, the result must carry a status, a message,
and no grade group and no probability at all.

The matrix covered:

    segmentation   grade model        asserted
    ------------   ---------------    ---------------------------------------
    success        none registered    job COMPLETED, status not_available
    success        raises             job COMPLETED, status failed
    success        nothing to score   job COMPLETED, status not_applicable
    success        returns junk       job COMPLETED, status failed
    success        real forward pass  job COMPLETED, status completed
    failure        never runs         job FAILED, no grade claimed

The grade produced here comes from synthetic checkpoints over the mock
backend's segmentation. It is a software-path test; no prediction in this
file is medically meaningful. The bit-exact agreement with the frozen
research pipeline is asserted in ``test_grade_production_parity.py``, and the
real end-to-end run is recorded in
``docs/who_grade_production_integration.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import create_ready_case_files, wait_for_job

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
nib = pytest.importorskip("nibabel")

from app.inference.grade.config import GRADE_CONFIG  # noqa: E402
from app.inference.grade.service import (  # noqa: E402
    WhoGradeNotApplicableError,
    WhoGradeService,
)
from app.inference.grade.unavailable import UnavailableWhoGradeService  # noqa: E402
from tests.test_who_grade_service import write_ensemble  # noqa: E402

SEEDS = tuple(GRADE_CONFIG.ensemble.seeds)

#: Large enough that the mock backend's synthetic lesion clears the locked
#: 32-tumour-voxel floor on several axial slices.
CASE_SHAPE = (48, 48, 48)


def run_case(client: TestClient, tmp_path, *, shape=CASE_SHAPE, **kwargs) -> dict:
    files = create_ready_case_files(client, tmp_path, shape=shape, **kwargs)
    response = client.post("/api/v1/predict", files=files)
    assert response.status_code == 202, response.text
    job = wait_for_job(client, response.json()["job_id"], timeout=60.0)
    assert job["status"] == "COMPLETED", job
    result = client.get(f"/api/v1/results/{job['result_id']}")
    assert result.status_code == 200, result.text
    return result.json()


def install_grade_model(app, service) -> None:
    """Swap the grade model on the live queue, as the lifespan would have."""
    app.state.who_grade_service = service
    app.state.job_queue._who_grade_service = service


def real_grade_service(tmp_path: Path, *, biases=None) -> WhoGradeService:
    paths, digests = write_ensemble(tmp_path / "who_ckpt", biases=biases)
    service = WhoGradeService(paths, device_preference="cpu", expected_sha256=digests)
    service.load()
    return service


def assert_everything_else_is_intact(result: dict) -> None:
    """Whatever the grade model did, this must still hold."""
    assert result["status"] == "COMPLETED"
    assert result["segmentation"]["available"] is True
    assert result["measurements"]["foreground_voxels"] > 0
    assert result["measurements"]["regions"], "regional measurements disappeared"
    assert "evaluation" in result
    assert "classification" in result
    assert result["classification"]["status"] in {
        "completed",
        "not_available",
        "failed",
        "not_applicable",
    }


def assert_no_grade_is_shown(who_grade: dict) -> None:
    """A non-completed status must carry no grade and no probability at all."""
    assert who_grade["grade_group"] is None
    assert who_grade["classification"] is None
    assert who_grade["probability_grade_4"] is None
    assert who_grade["probability_grade_2_3"] is None
    assert who_grade["provenance"] is None
    assert who_grade["message"], "a non-completed status must explain itself"


# ── Default server: no grade model registered ────────────────────────────────


def test_result_reports_not_available_when_no_grade_model_is_registered(client, tmp_path):
    result = run_case(client, tmp_path)
    who_grade = result["who_grade"]

    assert who_grade["status"] == "not_available"
    assert_no_grade_is_shown(who_grade)
    assert_everything_else_is_intact(result)


def test_the_who_grade_block_is_always_present(client, tmp_path):
    """Absence of a grade is stated, never left as a missing field.

    A missing key reads as "grade unknown". The truth on a default server is
    "no grade model ran", and the two are not the same thing.
    """
    result = run_case(client, tmp_path)
    assert "who_grade" in result
    assert result["who_grade"]["status"]
    assert result["who_grade"]["disclaimer"]


def test_health_reports_the_grade_model_as_not_loaded_by_default(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok", "an absent grade model is not an outage"
    assert body["who_grade_loaded"] is False


# ── A loaded grade model ─────────────────────────────────────────────────────


def test_a_registered_grade_model_grades_the_uploaded_study(client, app, tmp_path):
    install_grade_model(app, real_grade_service(tmp_path))
    result = run_case(client, tmp_path / "case")
    who_grade = result["who_grade"]

    assert who_grade["status"] == "completed"
    assert who_grade["grade_group"] in {"4", "2-3"}
    assert who_grade["classification"] in {"WHO CNS Grade 4", "WHO CNS Grade 2–3"}
    assert 0.0 <= who_grade["probability_grade_4"] <= 1.0
    assert who_grade["probability_grade_2_3"] == pytest.approx(
        1.0 - who_grade["probability_grade_4"]
    )
    assert who_grade["threshold"] == 0.5
    assert who_grade["limitations"]
    assert "not a clinical diagnosis" in who_grade["disclaimer"]

    provenance = who_grade["provenance"]
    assert provenance["model_version"] == "who-grade-resnet18-roi-v2"
    assert provenance["roi_context_factor"] == 1.75
    assert provenance["roi_size"] == 128
    assert provenance["epoch"] == 8
    assert provenance["ensemble_size"] == 3
    assert provenance["seeds"] == list(SEEDS)
    assert provenance["valid_slices"] >= 1
    assert provenance["input_channels"] == ["t1c", "flair", "t2", "mask"]
    assert "segmentation" in provenance["mask_source"]
    assert_everything_else_is_intact(result)


def test_the_grade_uses_this_job_s_own_segmentation(client, app, tmp_path):
    """The mask is the artifact this job wrote, not a bundled or demo file."""
    captured: dict = {}
    service = real_grade_service(tmp_path)
    original = service.predict

    def recording(*, case_dir, segmentation_path, case_id):
        captured["case_dir"] = Path(case_dir)
        captured["segmentation_path"] = Path(segmentation_path)
        captured["case_id"] = case_id
        return original(
            case_dir=case_dir, segmentation_path=segmentation_path, case_id=case_id
        )

    service.predict = recording  # type: ignore[method-assign]
    install_grade_model(app, service)
    result = run_case(client, tmp_path / "case")

    assert result["who_grade"]["status"] == "completed"
    assert captured["case_id"] == result["case_id"]
    # jobs/<job_id>/segmentation.nii.gz inside THIS case's own directory.
    assert captured["segmentation_path"].is_file()
    assert captured["segmentation_path"].parent.name == result["job_id"]
    assert result["case_id"] in str(captured["segmentation_path"])
    assert captured["case_dir"].name == "input"
    assert result["case_id"] in str(captured["case_dir"])
    # And the modalities it read are this case's uploads.
    assert (captured["case_dir"] / "t1ce.nii.gz").is_file()


def test_the_grade_endpoint_returns_the_same_block(client, app, tmp_path):
    install_grade_model(app, real_grade_service(tmp_path))
    result = run_case(client, tmp_path / "case")
    response = client.get(f"/api/v1/results/{result['result_id']}/who-grade")
    assert response.status_code == 200
    assert response.json() == result["who_grade"]


def test_the_grade_endpoint_is_200_even_with_no_grade_model(client, tmp_path):
    """A 404 would be indistinguishable from an unknown result id."""
    result = run_case(client, tmp_path)
    response = client.get(f"/api/v1/results/{result['result_id']}/who-grade")
    assert response.status_code == 200
    assert response.json()["status"] == "not_available"


def test_the_report_carries_the_grade(client, app, tmp_path):
    install_grade_model(app, real_grade_service(tmp_path))
    result = run_case(client, tmp_path / "case")
    report = client.get(f"/api/v1/results/{result['result_id']}/report")
    assert report.status_code == 200
    assert report.json()["who_grade"] == result["who_grade"]


def test_model_info_describes_the_locked_ensemble(client, app, tmp_path):
    install_grade_model(app, real_grade_service(tmp_path))
    body = client.get("/api/v1/model/info").json()
    described = body["who_grade"]
    assert described["model_loaded"] is True
    assert described["roi_context_factor"] == 1.75
    assert described["epoch"] == 8
    assert described["ensemble_size"] == 3
    assert described["threshold"] == 0.5
    assert "Grade 4" in described["task"] or "grade 4" in described["task"]
    assert client.get("/api/v1/health").json()["who_grade_loaded"] is True


# ── Failure isolation ────────────────────────────────────────────────────────


def test_a_grade_model_that_raises_leaves_everything_else_intact(client, app, tmp_path):
    class Exploding(UnavailableWhoGradeService):
        available = True
        model_loaded = True

        def predict(self, **kwargs):
            raise RuntimeError("device out of memory")

    install_grade_model(app, Exploding())
    result = run_case(client, tmp_path)

    assert result["who_grade"]["status"] == "failed"
    assert_no_grade_is_shown(result["who_grade"])
    assert_everything_else_is_intact(result)
    # The user-facing message must not leak the internal failure or a path.
    assert "device out of memory" not in result["who_grade"]["message"]
    assert "/" not in result["who_grade"]["message"]


def test_nothing_to_score_is_reported_as_not_applicable(client, app, tmp_path):
    class NothingToScore(UnavailableWhoGradeService):
        available = True
        model_loaded = True

        def predict(self, **kwargs):
            raise WhoGradeNotApplicableError(
                "No axial slice reaches 32 tumour voxels, so the locked "
                "slice-selection rule yields nothing to score."
            )

    install_grade_model(app, NothingToScore())
    result = run_case(client, tmp_path)

    assert result["who_grade"]["status"] == "not_applicable"
    assert_no_grade_is_shown(result["who_grade"])
    assert "32 tumour voxels" in result["who_grade"]["message"]
    assert_everything_else_is_intact(result)


def test_a_malformed_grade_payload_is_demoted_to_failed(client, app, tmp_path):
    class Junk(UnavailableWhoGradeService):
        available = True
        model_loaded = True

        def predict(self, **kwargs):
            return {"grade": "4", "confidence": 0.99}

    install_grade_model(app, Junk())
    result = run_case(client, tmp_path)

    assert result["who_grade"]["status"] == "failed"
    assert_no_grade_is_shown(result["who_grade"])
    assert_everything_else_is_intact(result)


def test_a_grade_payload_claiming_completed_without_a_group_is_demoted(client, app, tmp_path):
    """The last line of defence, in the result reader rather than the service."""
    from app.services.result_service import build_who_grade_info

    info = build_who_grade_info(
        {"status": "completed", "probability_grade_4": 0.9, "grade_group": None}
    )
    assert info.status == "failed"
    assert info.grade_group is None
    assert info.probability_grade_4 is None

    info = build_who_grade_info({"status": "completed"})
    assert info.status == "failed"
    assert info.grade_group is None

    info = build_who_grade_info("not a dict")
    assert info.status == "not_available"
    assert info.grade_group is None

    info = build_who_grade_info({"status": "something_else"})
    assert info.status == "failed"


def test_a_failed_segmentation_claims_no_grade(client, app, tmp_path, monkeypatch):
    """When segmentation fails the job fails; nothing claims a grade."""
    install_grade_model(app, real_grade_service(tmp_path))

    def exploding_predict(*args, **kwargs):
        raise RuntimeError("segmentation backend failed")

    monkeypatch.setattr(
        app.state.job_queue._inference_service, "predict", exploding_predict
    )
    files = create_ready_case_files(client, tmp_path / "case", shape=CASE_SHAPE)
    response = client.post("/api/v1/predict", files=files)
    assert response.status_code == 202
    job = wait_for_job(client, response.json()["job_id"], timeout=60.0)
    assert job["status"] == "FAILED"
    assert job["result_id"] is None


# ── Backward compatibility ───────────────────────────────────────────────────


def test_a_legacy_result_without_a_grade_block_still_renders(client, tmp_path):
    """Results stored before this feature existed must still be readable."""
    from app.services.result_service import build_who_grade_info

    info = build_who_grade_info(None)
    assert info.status == "not_available"
    assert info.grade_group is None
    assert info.disclaimer
    assert "no grade model registered" in info.message


def test_the_classification_block_is_unchanged_by_the_grade_feature(client, app, tmp_path):
    """The tumour-type contract is untouched, including its own who_grade note.

    ``classification.who_grade`` is a statement about the TUMOUR-TYPE model's
    dataset (figshare carries no grade labels). It is deliberately still
    there and still says "not_implemented": the new top-level ``who_grade``
    block is a different model's answer, not a change to that one.
    """
    install_grade_model(app, real_grade_service(tmp_path))
    result = run_case(client, tmp_path / "case")

    classification = result["classification"]
    assert classification["who_grade"]["status"] == "not_implemented"
    assert "figshare" in classification["who_grade"]["reason"]
    assert classification["benign_malignant"]["status"] == "not_implemented"
    # ...and the two blocks are genuinely separate objects.
    assert result["who_grade"]["status"] == "completed"
    assert result["who_grade"] is not classification


# ── No fabrication, anywhere ─────────────────────────────────────────────────


def test_no_grade_is_ever_produced_without_a_loaded_model(client, app, tmp_path):
    """Every unavailable state, swept: none of them yields a grade."""
    for service in (
        UnavailableWhoGradeService(),
        UnavailableWhoGradeService("switched off"),
    ):
        install_grade_model(app, service)
        result = run_case(client, tmp_path / f"case-{id(service)}")
        assert result["who_grade"]["status"] == "not_available"
        assert_no_grade_is_shown(result["who_grade"])


def test_the_grade_is_not_derived_from_the_tumour_type_or_the_volume(client, app, tmp_path):
    """Two studies with different tumour sizes, one forced model output.

    If any part of the pipeline were inferring the grade from tumour volume,
    from the BraTS labels or from the tumour-type answer, these two would
    differ. They cannot: the probability is whatever the networks emit, and
    the networks have been pinned to a constant logit.
    """
    install_grade_model(
        app, real_grade_service(tmp_path, biases={seed: 2.0 for seed in SEEDS})
    )
    small = run_case(client, tmp_path / "small", shape=(40, 40, 40))
    large = run_case(client, tmp_path / "large", shape=(64, 64, 64))

    expected = 1 / (1 + np.exp(-2.0))
    assert small["who_grade"]["probability_grade_4"] == pytest.approx(expected, abs=1e-6)
    assert large["who_grade"]["probability_grade_4"] == pytest.approx(expected, abs=1e-6)
    assert (
        small["measurements"]["foreground_voxels"]
        != large["measurements"]["foreground_voxels"]
    )


def test_the_api_never_exposes_a_checkpoint_path_or_full_digest(client, app, tmp_path):
    install_grade_model(app, real_grade_service(tmp_path))
    result = run_case(client, tmp_path / "case")
    rendered = str(result["who_grade"])
    assert ".pth" not in rendered
    assert "/Users/" not in rendered
    assert str(tmp_path) not in rendered
    for value in (result["who_grade"]["provenance"]["checkpoint_ids"] or {}).values():
        assert len(value) == 12
