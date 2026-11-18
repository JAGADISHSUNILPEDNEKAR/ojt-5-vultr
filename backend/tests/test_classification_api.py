"""API-level tests for the classification feature.

The requirement these enforce is failure isolation: classification is
ADDITIVE, so no state of the classifier may ever reduce what a user can see
of their segmentation. Each test below drives a real job through the queue
and then asserts BOTH halves — the classification block says the right thing,
and the segmentation/measurements/evaluation are untouched.

The matrix covered:

    segmentation   classification     asserted
    ------------   ---------------    ---------------------------------------
    success        no classifier      job COMPLETED, status not_available
    success        raises             job COMPLETED, status failed
    success        empty tumour       job COMPLETED, status not_applicable
    success        returns junk       job COMPLETED, status failed
    success        real prediction    job COMPLETED, status completed
    failure        never runs         job FAILED, no classification claimed
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.conftest import create_ready_case_files, wait_for_job


def run_case(client: TestClient, tmp_path, *, include_seg: bool = False, **kwargs) -> dict:
    """Upload four modalities, run a job, return the result body.

    With a ground truth the job goes to /evaluate, which is the endpoint that
    computes Dice/HD95; /predict takes the four modalities only.
    """
    files = create_ready_case_files(client, tmp_path, include_seg=include_seg, **kwargs)
    endpoint = "/api/v1/evaluate" if include_seg else "/api/v1/predict"
    response = client.post(endpoint, files=files)
    assert response.status_code == 202, response.text
    job = wait_for_job(client, response.json()["job_id"])
    assert job["status"] == "COMPLETED", job
    result = client.get(f"/api/v1/results/{job['result_id']}")
    assert result.status_code == 200, result.text
    return result.json()


def install_classifier(app, service) -> None:
    """Swap the classifier on the live queue, as the lifespan would have."""
    app.state.classification_service = service
    app.state.job_queue._classification_service = service


def assert_segmentation_is_intact(result: dict) -> None:
    """Whatever the classifier did, this must still hold."""
    assert result["status"] == "COMPLETED"
    assert result["segmentation"]["available"] is True
    assert result["measurements"]["foreground_voxels"] > 0
    assert result["measurements"]["regions"], "regional measurements disappeared"
    assert "evaluation" in result


def assert_no_prediction_is_shown(classification: dict) -> None:
    """Non-completed statuses must carry no label and no confidence at all."""
    assert classification["prediction"] is None
    assert classification["message"], "a non-completed status must explain itself"
    # Nothing anywhere in the block may look like a confidence.
    assert "confidence" not in str(classification.get("prediction"))


# ── Default server: no classifier registered ─────────────────────────────────


def test_result_reports_not_available_when_no_classifier_is_registered(client, tmp_path):
    result = run_case(client, tmp_path)
    classification = result["classification"]

    assert classification["status"] == "not_available"
    assert_no_prediction_is_shown(classification)
    assert_segmentation_is_intact(result)


def test_unsupported_tasks_are_stated_explicitly_on_every_result(client, tmp_path):
    """A missing grade field would read as 'unknown grade'. It must not be missing."""
    classification = run_case(client, tmp_path)["classification"]

    for task in ("who_grade", "benign_malignant"):
        assert classification[task]["status"] == "not_implemented"
        assert "NOT IMPLEMENTED" in classification[task]["reason"]
    assert "no WHO grade" in classification["who_grade"]["reason"]


def test_result_body_never_contains_a_stage_or_malignancy_claim(client, tmp_path):
    body = str(run_case(client, tmp_path)).lower()
    for forbidden in ("stage 1", "stage 2", "stage 3", "stage 4", "grade 5"):
        assert forbidden not in body


def test_disclaimer_is_present_and_says_it_is_not_a_diagnosis(client, tmp_path):
    classification = run_case(client, tmp_path)["classification"]
    disclaimer = classification["disclaimer"].lower()
    assert "not a diagnosis" in disclaimer
    assert "qualified medical professional" in disclaimer


def test_dedicated_classification_endpoint_returns_200_with_a_status(client, tmp_path):
    files = create_ready_case_files(client, tmp_path)
    job_id = client.post("/api/v1/predict", files=files).json()["job_id"]
    job = wait_for_job(client, job_id)

    response = client.get(f"/api/v1/results/{job['result_id']}/classification")
    assert response.status_code == 200, "an absent classification is a status, not a 404"
    assert response.json()["status"] == "not_available"


def test_classification_endpoint_404s_only_for_an_unknown_result(client):
    response = client.get("/api/v1/results/00000000-0000-0000-0000-000000000000/classification")
    assert response.status_code == 404
    assert response.json()["error"] == "RESULT_NOT_FOUND"


def test_report_carries_the_same_classification_block(client, tmp_path):
    files = create_ready_case_files(client, tmp_path)
    job_id = client.post("/api/v1/predict", files=files).json()["job_id"]
    job = wait_for_job(client, job_id)

    report = client.get(f"/api/v1/results/{job['result_id']}/report").json()
    assert report["classification"]["status"] == "not_available"
    assert report["classification"]["who_grade"]["status"] == "not_implemented"


def test_health_reports_the_classifier_as_not_loaded(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok", "no classifier must not degrade health"
    assert body["classifier_loaded"] is False


def test_model_info_describes_the_classifier_task_and_its_absence(client):
    classification = client.get("/api/v1/model/info").json()["classification"]
    assert classification["model_loaded"] is False
    assert classification["who_grade"] == "not_implemented"
    assert classification["benign_malignant"] == "not_implemented"
    assert "meningioma" in classification["task"]


# ── Classifier present but failing ───────────────────────────────────────────


class RaisingClassifier:
    """A loaded classifier that blows up on every case."""

    available = True
    model_loaded = True
    model_version = "raising-v1"

    def classify(self, *, case_dir, segmentation_path, case_id):
        raise RuntimeError("tensor exploded at /srv/secret/path/checkpoint.pth")

    def describe(self):
        return {"model_loaded": True}


class EmptyRegionClassifier:
    available = True
    model_loaded = True
    model_version = "empty-v1"

    def classify(self, *, case_dir, segmentation_path, case_id):
        from app.inference.classification.service import NoTumourRegionError

        raise NoTumourRegionError("The segmentation for this case contains no tumour voxels.")

    def describe(self):
        return {"model_loaded": True}


class JunkClassifier:
    """Returns a payload that claims success but carries nothing usable."""

    available = True
    model_loaded = True
    model_version = "junk-v1"

    def classify(self, *, case_dir, segmentation_path, case_id):
        return {"status": "completed"}

    def describe(self):
        return {"model_loaded": True}


def test_a_raising_classifier_does_not_fail_the_job(app, client, tmp_path):
    install_classifier(app, RaisingClassifier())
    result = run_case(client, tmp_path)

    assert result["classification"]["status"] == "failed"
    assert_no_prediction_is_shown(result["classification"])
    assert_segmentation_is_intact(result)


def test_a_classifier_failure_never_leaks_a_path_or_a_traceback(app, client, tmp_path):
    install_classifier(app, RaisingClassifier())
    message = run_case(client, tmp_path)["classification"]["message"]

    assert "/srv/secret" not in message
    assert "Traceback" not in message and "RuntimeError" not in message
    assert "unaffected" in message


def test_an_empty_tumour_region_is_not_applicable_not_failed(app, client, tmp_path):
    install_classifier(app, EmptyRegionClassifier())
    result = run_case(client, tmp_path)

    assert result["classification"]["status"] == "not_applicable"
    assert_no_prediction_is_shown(result["classification"])
    assert_segmentation_is_intact(result)


def test_a_success_claim_without_a_prediction_is_demoted_to_failed(app, client, tmp_path):
    """The UI must never receive status=completed with nothing to render."""
    install_classifier(app, JunkClassifier())
    result = run_case(client, tmp_path)

    assert result["classification"]["status"] == "failed"
    assert_no_prediction_is_shown(result["classification"])
    assert_segmentation_is_intact(result)


# ── Classifier present and succeeding ────────────────────────────────────────


class StubClassifier:
    """Returns a well-formed payload, as the real service does."""

    available = True
    model_loaded = True
    model_version = "stub-v1"

    def classify(self, *, case_dir, segmentation_path, case_id):
        from app.inference.classification.config import TASKS_NOT_IMPLEMENTED

        # Proves the ROI really was derived from this job's own artefacts.
        assert segmentation_path.is_file(), "classifier was handed no segmentation"
        assert (case_dir / "t1ce.nii.gz").is_file(), "classifier was handed no t1ce"
        return {
            "status": "completed",
            "prediction": {
                "class_key": "glioma",
                "label": "Glioma",
                "confidence": 0.8123,
                "description": "Intra-axial tumour of glial origin.",
                "probabilities": [
                    {"class_key": "meningioma", "label": "Meningioma", "probability": 0.1},
                    {"class_key": "glioma", "label": "Glioma", "probability": 0.8123},
                    {"class_key": "pituitary", "label": "Pituitary tumour", "probability": 0.0877},
                ],
            },
            "provenance": {
                "model_version": "stub-v1",
                "checkpoint_id": "abc123def456",
                "source_modality": "t1ce",
                "slices_used": 5,
                "roi_source": "segmentation produced by this job's 3D U-Net inference",
                "held_out_test_macro_f1": 0.9,
            },
            "who_grade": {"status": "not_implemented", "reason": TASKS_NOT_IMPLEMENTED["who_grade"]},
            "benign_malignant": {
                "status": "not_implemented",
                "reason": TASKS_NOT_IMPLEMENTED["benign_malignant"],
            },
            "warnings": ["domain gap"],
        }

    def describe(self):
        return {"model_loaded": True, "model_version": "stub-v1"}


def test_a_successful_classification_is_reported_with_its_distribution(app, client, tmp_path):
    install_classifier(app, StubClassifier())
    classification = run_case(client, tmp_path)["classification"]

    assert classification["status"] == "completed"
    prediction = classification["prediction"]
    assert prediction["label"] == "Glioma"
    assert prediction["confidence"] == pytest.approx(0.8123)
    assert len(prediction["probabilities"]) == 3
    assert sum(p["probability"] for p in prediction["probabilities"]) == pytest.approx(1.0, abs=1e-3)


def test_a_successful_classification_still_denies_grade_and_malignancy(app, client, tmp_path):
    install_classifier(app, StubClassifier())
    classification = run_case(client, tmp_path)["classification"]

    assert classification["status"] == "completed"
    assert classification["who_grade"]["status"] == "not_implemented"
    assert classification["benign_malignant"]["status"] == "not_implemented"


def test_classification_provenance_records_the_modality_and_roi_source(app, client, tmp_path):
    install_classifier(app, StubClassifier())
    provenance = run_case(client, tmp_path)["classification"]["provenance"]

    assert provenance["source_modality"] == "t1ce"
    assert provenance["slices_used"] == 5
    assert "this job" in provenance["roi_source"]


def test_classification_never_alters_the_segmentation_result(app, client, tmp_path):
    """Run the same case with and without a classifier; segmentation must match."""
    without = run_case(client, tmp_path / "a")
    install_classifier(app, StubClassifier())
    with_classifier = run_case(client, tmp_path / "b")

    assert without["classification"]["status"] == "not_available"
    assert with_classifier["classification"]["status"] == "completed"
    assert without["measurements"] == with_classifier["measurements"]
    assert without["segmentation"] == with_classifier["segmentation"]
    assert without["inference_source"] == with_classifier["inference_source"]


def test_evaluation_still_runs_alongside_a_successful_classification(app, client, tmp_path):
    install_classifier(app, StubClassifier())
    result = run_case(client, tmp_path, include_seg=True)

    assert result["classification"]["status"] == "completed"
    assert result["evaluation"]["available"] is True
    assert result["evaluation"]["mean_dice"] is not None


# ── Segmentation failure ─────────────────────────────────────────────────────


class FailingInference:
    inference_source = "pytorch"
    synthetic = False
    model_loaded = True
    available = True
    model_version = "failing-v1"

    def predict(self, case_dir, output_dir, case_id, *, has_ground_truth=False):
        raise RuntimeError("segmentation blew up")


def test_a_failed_segmentation_produces_no_result_and_no_classification_claim(
    app, client, tmp_path
):
    """Classification depends on the segmentation ROI, so it must not run."""
    app.state.job_queue._inference_service = FailingInference()
    install_classifier(app, StubClassifier())

    files = create_ready_case_files(client, tmp_path)
    job_id = client.post("/api/v1/predict", files=files).json()["job_id"]
    job = wait_for_job(client, job_id)

    assert job["status"] == "FAILED"
    assert job["error_code"] == "INFERENCE_FAILED"
    assert job["result_id"] is None, "a failed job must not expose a result"


# ── Configuration robustness ─────────────────────────────────────────────────


def test_a_missing_classifier_checkpoint_does_not_prevent_startup(tmp_path, monkeypatch):
    """Additive means additive: no classifier file must not take the server down.

    MODEL_PATH is fatal when absent because segmentation IS the product.
    CLASSIFIER_MODEL_PATH must not be, or a deployment that forgot to ship the
    classifier would lose segmentation too.
    """
    from app.core.config import get_settings
    from app.inference.classification.factory import build_classification_service

    monkeypatch.setenv("INFERENCE_BACKEND", "mock")
    monkeypatch.setenv("CLASSIFIER_ENABLED", "true")
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", str(tmp_path / "nope" / "classifier.pth"))
    get_settings.cache_clear()
    try:
        settings = get_settings()  # must not raise
        service = build_classification_service(settings)
    finally:
        get_settings.cache_clear()

    assert service.available is False
    assert service.model_loaded is False
    assert "not present" in service.reason
    assert str(tmp_path) not in service.reason, "the client-facing reason leaked a path"


def test_an_unloadable_classifier_checkpoint_does_not_prevent_startup(tmp_path, monkeypatch):
    from app.core.config import get_settings
    from app.inference.classification.factory import build_classification_service

    junk = tmp_path / "classifier.pth"
    junk.write_bytes(b"this is not a torch checkpoint")

    monkeypatch.setenv("INFERENCE_BACKEND", "mock")
    # conftest's autouse fixture disables the classifier; this test is about an
    # enabled classifier whose checkpoint cannot load, so it enables it (Item 20G).
    monkeypatch.setenv("CLASSIFIER_ENABLED", "true")
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", str(junk))
    get_settings.cache_clear()
    try:
        service = build_classification_service(get_settings())
    finally:
        get_settings.cache_clear()

    assert service.available is False
    assert "could not be loaded" in service.reason
    assert str(tmp_path) not in service.reason


def test_disabling_the_classifier_yields_the_unavailable_service(monkeypatch):
    from app.core.config import get_settings
    from app.inference.classification.factory import build_classification_service

    monkeypatch.setenv("INFERENCE_BACKEND", "mock")
    monkeypatch.setenv("CLASSIFIER_ENABLED", "false")
    get_settings.cache_clear()
    try:
        service = build_classification_service(get_settings())
    finally:
        get_settings.cache_clear()

    assert service.available is False
    assert "switched off" in service.reason
