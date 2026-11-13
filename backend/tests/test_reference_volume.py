"""Item 15 — reference-sequence viewing.

The reference volume is a stored NIfTI the reader can look at. It is not a
modality, not a model input, and not a measurement. These tests cover upload,
geometry, and the inference boundary.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.constants import ALL_MODALITIES, REQUIRED_MODALITIES, VIEWER_ARTIFACTS
from app.services.reference_volume import (
    REFERENCE_SEQUENCE_DISCLAIMER,
    reference_geometry,
)
from app.validation.input_domain import DOMAIN_MODALITIES
from app.validation.nifti import VolumeInfo, orientation_from_affine
from tests.conftest import (
    TEST_PASSWORD,
    authenticate,
    create_ready_case_files,
    file_tuple,
    wait_for_job,
    write_nifti,
)

VOLUME_KEYS = {
    "reference_id",
    "reference_type",
    "reference_label",
    "original_filename",
    "size_bytes",
    "content_sha256",
    "shape",
    "spacing",
    "geometry_compatible",
    "geometry_detail",
    "created_at",
    "updated_at",
}


def _ready(client: TestClient, tmp_path: Path, name: str = "study") -> str:
    directory = tmp_path / name
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, directory).items():
        response = client.post(
            f"/api/v1/cases/{case_id}/files/{modality}",
            files={"file": payload},
        )
        assert response.status_code == 200, response.text
    completed = client.post(f"/api/v1/cases/{case_id}/complete")
    assert completed.status_code == 200, completed.text
    assert completed.json()["status"] == "READY"
    return case_id


def _upload(
    client: TestClient,
    case_id: str,
    path: Path,
    reference_type: str = "adc",
    filename: str | None = None,
):
    return client.post(
        f"/api/v1/cases/{case_id}/reference-volume",
        data={"reference_type": reference_type},
        files={"file": file_tuple(path, filename)},
    )


def _input_hashes(case_id: str) -> dict[str, str]:
    from app.core.config import get_settings

    directory = Path(get_settings().upload_dir) / "cases" / case_id / "input"
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def _volume(affine: np.ndarray | None = None) -> VolumeInfo:
    matrix = np.eye(4, dtype=np.float64) if affine is None else affine
    return VolumeInfo(
        shape=(8, 8, 8),
        affine=matrix.tolist(),
        spacing=(1.0, 1.0, 1.0),
        orientation=orientation_from_affine(matrix),
    )


def test_geometry_comparison_does_not_treat_shape_as_registration() -> None:
    primary = _volume()
    primaries = {name: primary for name in REQUIRED_MODALITIES}

    compatible, detail = reference_geometry(primary, primaries)
    assert compatible is True
    assert "not a registration" in detail
    assert "calibration" in detail

    different_shape = VolumeInfo(
        shape=(4, 8, 8),
        affine=primary.affine,
        spacing=primary.spacing,
        orientation=primary.orientation,
    )
    ok, detail = reference_geometry(different_shape, primaries)
    assert ok is False
    assert "shape" in detail
    assert "resample" in detail

    shifted = np.eye(4, dtype=np.float64)
    shifted[0, 3] = 40.0
    different_affine = VolumeInfo(
        shape=primary.shape,
        affine=shifted.tolist(),
        spacing=primary.spacing,
        orientation=orientation_from_affine(shifted),
    )
    ok, detail = reference_geometry(different_affine, primaries)
    assert ok is False
    assert "affine" in detail
    assert "not anatomical registration" in detail

    different_spacing = VolumeInfo(
        shape=primary.shape,
        affine=primary.affine,
        spacing=(2.0, 2.0, 2.0),
        orientation=primary.orientation,
    )
    ok, detail = reference_geometry(different_spacing, primaries)
    assert ok is False
    assert "spacing" in detail

    ok, detail = reference_geometry(primary, {})
    assert ok is False
    assert "missing primary MRI geometry" in detail


def test_upload_stores_type_provenance_and_original_bytes(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    source = write_nifti(tmp_path / "derived" / "parametric-map.nii.gz")
    original = source.read_bytes()
    before = _input_hashes(case_id)

    response = _upload(client, case_id, source, "adc", filename="../../parametric-map.nii.gz")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["disclaimer"] == REFERENCE_SEQUENCE_DISCLAIMER
    assert body["present"] is True
    volume = body["volume"]
    assert set(volume) == VOLUME_KEYS
    assert volume["reference_type"] == "adc"
    assert volume["reference_label"] == "ADC"
    assert volume["original_filename"] == "parametric-map.nii.gz"
    assert volume["geometry_compatible"] is True
    assert volume["content_sha256"] == hashlib.sha256(original).hexdigest()
    assert "path" not in volume
    assert str(tmp_path) not in response.text

    from app.core.config import get_settings

    stored = (
        Path(get_settings().upload_dir) / "cases" / case_id / "reference" / "volume.nii.gz"
    )
    assert stored.is_file()
    assert stored.read_bytes() == original
    assert _input_hashes(case_id) == before
    assert not (Path(get_settings().upload_dir) / "parametric-map.nii.gz").exists()

    case = client.get(f"/api/v1/cases/{case_id}")
    assert case.status_code == 200
    case_body = case.json()
    assert case_body["status"] == "READY"
    assert case_body["modalities_present"] == ["flair", "t1", "t1ce", "t2"]
    assert "adc" not in case_body["modalities_present"]
    assert set(case_body["validation"]["modalities"]) == set(ALL_MODALITIES)

    fetched = client.get(f"/api/v1/cases/{case_id}/reference-volume")
    assert fetched.json()["volume"]["content_sha256"] == volume["content_sha256"]
    downloaded = client.get(f"/api/v1/cases/{case_id}/reference-volume/file")
    assert downloaded.status_code == 200
    assert downloaded.content == original
    assert "reference-adc.nii.gz" in downloaded.headers["content-disposition"]
    assert str(stored) not in downloaded.headers["content-disposition"]

    artifact = client.get(f"/api/v1/cases/{case_id}/artifacts/adc")
    assert artifact.status_code == 400
    assert artifact.json()["error"] == "INVALID_ARTIFACT"


def test_replace_changes_type_without_touching_primary_files(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready(client, tmp_path)
    first = write_nifti(tmp_path / "adc.nii.gz")
    second = write_nifti(tmp_path / "rcbv.nii.gz", data=np.ones((8, 8, 8), dtype=np.float32))
    before = _input_hashes(case_id)
    assert _upload(client, case_id, first, "adc").status_code == 200
    replaced = _upload(client, case_id, second, "rcbv", filename="rcbv-map.nii.gz")
    assert replaced.status_code == 200, replaced.text
    body = replaced.json()["volume"]
    assert body["reference_type"] == "rcbv"
    assert body["reference_label"] == "rCBV"
    assert body["original_filename"] == "rcbv-map.nii.gz"
    assert body["content_sha256"] == hashlib.sha256(second.read_bytes()).hexdigest()
    assert _input_hashes(case_id) == before

    listed = client.get(f"/api/v1/cases/{case_id}/reference-volume").json()
    assert listed["present"] is True
    assert listed["volume"]["reference_id"] == body["reference_id"]


def test_rejects_unsupported_files_and_types(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    source = write_nifti(tmp_path / "map.nii.gz")

    malformed = tmp_path / "broken.nii.gz"
    malformed.write_bytes(b"this is not a nifti")
    rejected = _upload(client, case_id, malformed, "adc")
    assert rejected.status_code == 422
    assert rejected.json()["error"] == "INVALID_NIFTI"
    assert client.get(f"/api/v1/cases/{case_id}/reference-volume").json()["present"] is False

    dicom = _upload(client, case_id, source, "adc", filename="series.dcm")
    assert dicom.status_code == 422
    assert dicom.json()["error"] == "INVALID_EXTENSION"
    assert "DICOM" in dicom.json()["detail"]

    wrong_type = _upload(client, case_id, source, "t1ce")
    assert wrong_type.status_code == 422
    assert wrong_type.json()["error"] == "INVALID_REFERENCE_TYPE"

    missing = client.post(
        f"/api/v1/cases/{case_id}/reference-volume",
        files={"file": file_tuple(source)},
    )
    assert missing.status_code == 422

    data = np.zeros((8, 8, 8, 3), dtype=np.float32)
    data[1, 1, 1, 0] = 1.0
    series = tmp_path / "dsc.nii.gz"
    import nibabel as nib

    nib.save(nib.Nifti1Image(data, np.eye(4)), str(series))
    four_d = _upload(client, case_id, series, "mrs_map")
    assert four_d.status_code == 422
    assert four_d.json()["error"] == "INVALID_DIMENSION"
    assert "MRS spectra" in four_d.json()["detail"]
    assert client.get(f"/api/v1/cases/{case_id}/reference-volume").json()["present"] is False

    truncated = tmp_path / "truncated.nii.gz"
    truncated.write_bytes(source.read_bytes()[:32])
    invalid = _upload(client, case_id, truncated, "adc")
    assert invalid.status_code == 422
    assert invalid.json()["error"] == "INVALID_NIFTI"
    flat = tmp_path / "flat.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((8, 8), dtype=np.float32), np.eye(4)), str(flat))
    not_a_volume = _upload(client, case_id, flat, "adc")
    assert not_a_volume.status_code == 422
    assert not_a_volume.json()["error"] == "INVALID_DIMENSION"
    assert _input_hashes(case_id)


def test_incompatible_geometry_is_stored_and_not_resampled(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = _ready(client, tmp_path)
    calls: list[str] = []

    def refuse(*_args, **_kwargs):
        calls.append("resample")
        raise AssertionError("reference upload resampled a volume")

    import nibabel.processing as processing
    import scipy.ndimage as ndimage

    monkeypatch.setattr(processing, "resample_from_to", refuse, raising=False)
    monkeypatch.setattr(processing, "resample_to_output", refuse, raising=False)
    monkeypatch.setattr(ndimage, "zoom", refuse, raising=False)
    monkeypatch.setattr(ndimage, "affine_transform", refuse, raising=False)

    shifted = np.eye(4, dtype=np.float64)
    shifted[0, 3] = 30.0
    affine_path = write_nifti(tmp_path / "affine.nii.gz", affine=shifted)
    affine_bytes = affine_path.read_bytes()
    affine_response = _upload(client, case_id, affine_path, "adc")
    assert affine_response.status_code == 200, affine_response.text
    affine_body = affine_response.json()["volume"]
    assert affine_body["geometry_compatible"] is False
    assert "not anatomical registration" in affine_body["geometry_detail"]
    assert "resample" in affine_body["geometry_detail"]

    from app.core.config import get_settings

    stored = Path(get_settings().upload_dir) / "cases" / case_id / "reference" / "volume.nii.gz"
    assert stored.read_bytes() == affine_bytes
    reloaded = __import__("nibabel").load(str(stored))
    assert tuple(int(v) for v in reloaded.shape[:3]) == (8, 8, 8)

    spacing_path = write_nifti(tmp_path / "spacing.nii.gz", zooms=(2.0, 2.0, 2.0))
    spacing_response = _upload(client, case_id, spacing_path, "rcbv")
    assert spacing_response.status_code == 200, spacing_response.text
    assert spacing_response.json()["volume"]["geometry_compatible"] is False
    assert "spacing" in spacing_response.json()["volume"]["geometry_detail"]

    shape_path = write_nifti(tmp_path / "shape.nii.gz", shape=(6, 7, 8))
    shape_bytes = shape_path.read_bytes()
    shape_response = _upload(client, case_id, shape_path, "mrs_map", filename="metabolite.nii.gz")
    assert shape_response.status_code == 200, shape_response.text
    shape_body = shape_response.json()["volume"]
    assert shape_body["reference_type"] == "mrs_map"
    assert shape_body["reference_label"] == "MRS map"
    assert shape_body["geometry_compatible"] is False
    assert "shape" in shape_body["geometry_detail"]
    assert stored.read_bytes() == shape_bytes
    assert calls == []

    case = client.get(f"/api/v1/cases/{case_id}").json()
    assert case["status"] == "READY"
    assert case["modalities_present"] == ["flair", "t1", "t1ce", "t2"]


def test_reference_is_isolated_from_other_cases_and_accounts(
    client: TestClient, app, tmp_path: Path
) -> None:
    case_id = _ready(client, tmp_path, "owned")
    other_case = _ready(client, tmp_path, "other-study")
    source = write_nifti(tmp_path / "owned-adc.nii.gz")
    uploaded = _upload(client, case_id, source, "adc")
    assert uploaded.status_code == 200, uploaded.text
    digest = uploaded.json()["volume"]["content_sha256"]

    absent = client.get(f"/api/v1/cases/{other_case}/reference-volume")
    assert absent.status_code == 200
    assert absent.json()["present"] is False
    assert client.get(f"/api/v1/cases/{other_case}/reference-volume/file").status_code == 404
    removed = client.delete(f"/api/v1/cases/{other_case}/reference-volume")
    assert removed.status_code == 404
    assert (
        client.get(f"/api/v1/cases/{case_id}/reference-volume").json()["volume"]["content_sha256"]
        == digest
    )

    with TestClient(app) as other_user:
        authenticate(other_user, email="other-reader@example.com")
        assert other_user.get(f"/api/v1/cases/{case_id}/reference-volume").status_code == 404
        assert other_user.get(f"/api/v1/cases/{case_id}/reference-volume/file").status_code == 404
        denied = _upload(other_user, case_id, source, "rcbv")
        assert denied.status_code == 404
        assert other_user.delete(f"/api/v1/cases/{case_id}/reference-volume").status_code == 404

    assert (
        client.get(f"/api/v1/cases/{case_id}/reference-volume").json()["volume"]["reference_type"]
        == "adc"
    )


def test_delete_removes_only_the_reference_volume(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    source = write_nifti(tmp_path / "adc.nii.gz")
    assert _upload(client, case_id, source, "adc").status_code == 200
    measurement = client.post(
        f"/api/v1/cases/{case_id}/measurements",
        json={
            "tool": "distance",
            "plane": "axial",
            "slice_index": 3,
            "modality": "t1",
            "x1": 0.1,
            "y1": 0.2,
            "x2": 0.4,
            "y2": 0.5,
            "millimetres": 12.5,
            "label": "primary MRI",
        },
    )
    assert measurement.status_code == 201, measurement.text
    rejected = client.post(
        f"/api/v1/cases/{case_id}/measurements",
        json={
            "tool": "distance",
            "plane": "axial",
            "slice_index": 3,
            "modality": "adc",
            "x1": 0.1,
            "y1": 0.2,
            "x2": 0.4,
            "y2": 0.5,
            "millimetres": 1.0,
        },
    )
    assert rejected.status_code == 422

    started = client.post(f"/api/v1/cases/{case_id}/predict")
    assert started.status_code == 202, started.text
    job_id = started.json()["job_id"]
    assert wait_for_job(client, job_id)["status"] == "COMPLETED"
    hashes = _input_hashes(case_id)
    measurements = client.get(f"/api/v1/cases/{case_id}/measurements").json()

    from app.core.config import get_settings
    from app.db.models import ResultRecord
    from app.db.session import SessionLocal

    with SessionLocal() as session:
        result = session.query(ResultRecord).filter_by(case_id=case_id).one()
        result_snapshot = (
            result.result_id,
            result.measurements_json,
            result.metadata_json,
            result.segmentation_path,
        )
        segmentation = (
            Path(get_settings().upload_dir) / "cases" / case_id / result.segmentation_path
        )
        segmentation_hash = hashlib.sha256(segmentation.read_bytes()).hexdigest()

    assert client.delete(f"/api/v1/cases/{case_id}/reference-volume").status_code == 204
    assert client.get(f"/api/v1/cases/{case_id}/reference-volume").json()["present"] is False
    assert client.get(f"/api/v1/cases/{case_id}/reference-volume/file").status_code == 404
    reference_dir = Path(get_settings().upload_dir) / "cases" / case_id / "reference"
    assert not any(reference_dir.glob("volume.nii*"))
    assert _input_hashes(case_id) == hashes
    assert client.get(f"/api/v1/cases/{case_id}/measurements").json() == measurements
    assert hashlib.sha256(segmentation.read_bytes()).hexdigest() == segmentation_hash
    with SessionLocal() as session:
        again = session.query(ResultRecord).filter_by(case_id=case_id).one()
        assert (
            again.result_id,
            again.measurements_json,
            again.metadata_json,
            again.segmentation_path,
        ) == result_snapshot
    assert client.delete(f"/api/v1/cases/{case_id}/reference-volume").status_code == 404


def test_reference_survives_an_application_restart(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready(client, tmp_path)
    source = write_nifti(tmp_path / "adc.nii.gz")
    uploaded = _upload(client, case_id, source, "adc")
    assert uploaded.status_code == 200, uploaded.text
    digest = uploaded.json()["volume"]["content_sha256"]

    from app.main import create_app

    with TestClient(create_app()) as restarted:
        login = restarted.post(
            "/api/v1/auth/login",
            json={"email": "researcher@example.com", "password": TEST_PASSWORD},
        )
        assert login.status_code == 200, login.text
        restarted.headers["X-CSRF-Token"] = login.json()["csrf_token"]
        body = restarted.get(f"/api/v1/cases/{case_id}/reference-volume")
        assert body.status_code == 200, body.text
        assert body.json()["volume"]["content_sha256"] == digest
        downloaded = restarted.get(f"/api/v1/cases/{case_id}/reference-volume/file")
        assert downloaded.status_code == 200
        assert hashlib.sha256(downloaded.content).hexdigest() == digest


def _boom(calls: list[str], name: str):
    def inner(*_args, **_kwargs):
        calls.append(name)
        raise AssertionError(f"{name} ran during a reference-volume change")

    return inner


def test_reference_changes_do_not_call_inference(
    client: TestClient, app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = _ready(client, tmp_path)
    source = write_nifti(tmp_path / "adc.nii.gz")
    other = write_nifti(tmp_path / "rcbv.nii.gz", data=np.full((8, 8, 8), 3, dtype=np.float32))
    started = client.post(f"/api/v1/cases/{case_id}/predict")
    assert started.status_code == 202, started.text
    assert wait_for_job(client, started.json()["job_id"])["status"] == "COMPLETED"

    from app.db.models import ResultRecord
    from app.db.session import SessionLocal

    with SessionLocal() as session:
        result = session.query(ResultRecord).filter_by(case_id=case_id).one()
        snapshot = (result.measurements_json, result.metadata_json)

    calls: list[str] = []
    queue = app.state.job_queue
    from app.inference.classification.base import ClassificationService
    from app.inference.classification.service import TumourTypeClassificationService
    from app.inference.classification.unavailable import UnavailableClassificationService
    from app.inference.grade.service import WhoGradeService
    from app.inference.grade.unavailable import UnavailableWhoGradeService
    from app.inference.pytorch_service import RealBraTSInferenceService
    from app.validation import input_domain

    monkeypatch.setattr(queue._inference_service, "predict", _boom(calls, "segmentation"))
    monkeypatch.setattr(queue, "_classify_case", _boom(calls, "classification"))
    monkeypatch.setattr(queue, "_grade_case", _boom(calls, "grade"))
    monkeypatch.setattr(input_domain, "assess", _boom(calls, "input_similarity"))
    monkeypatch.setattr(RealBraTSInferenceService, "predict", _boom(calls, "real_segmentation"))
    monkeypatch.setattr(WhoGradeService, "predict", _boom(calls, "real_grade"))
    monkeypatch.setattr(UnavailableWhoGradeService, "predict", _boom(calls, "unavailable_grade"))
    monkeypatch.setattr(ClassificationService, "classify", _boom(calls, "real_type"))
    monkeypatch.setattr(TumourTypeClassificationService, "classify", _boom(calls, "tumour_type"))
    monkeypatch.setattr(
        UnavailableClassificationService, "classify", _boom(calls, "unavailable_type")
    )

    assert _upload(client, case_id, source, "adc").status_code == 200
    assert _upload(client, case_id, other, "rcbv").status_code == 200
    assert client.delete(f"/api/v1/cases/{case_id}/reference-volume").status_code == 204
    assert calls == []

    with SessionLocal() as session:
        result = session.query(ResultRecord).filter_by(case_id=case_id).one()
        assert (result.measurements_json, result.metadata_json) == snapshot


def test_inference_receives_only_the_four_modalities(
    client: TestClient, app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = _ready(client, tmp_path)
    source = write_nifti(tmp_path / "adc.nii.gz", data=np.full((8, 8, 8), 9, dtype=np.float32))
    uploaded = _upload(client, case_id, source, "adc", filename="not-a-modality.nii.gz")
    assert uploaded.status_code == 200, uploaded.text
    reference_sha = uploaded.json()["volume"]["content_sha256"]

    from app.inference.brats.config import BratsPreprocessingConfig
    from app.inference.brats.preprocessing import load_and_preprocess_case
    from app.inference.classification.service import TumourTypeClassificationService
    from app.inference.grade.service import WhoGradeService
    from app.inference.pytorch_service import RealBraTSInferenceService
    from app.validation import input_domain

    recorded: dict[str, object] = {}
    queue = app.state.job_queue
    original_predict = queue._inference_service.predict
    original_grade = queue._grade_case
    original_classify = queue._classify_case
    original_assess = input_domain.assess

    def spy_predict(case_dir, output_dir, case_id, **kwargs):
        directory = Path(case_dir)
        recorded["predict_dir"] = directory
        recorded["predict_names"] = sorted(path.name for path in directory.iterdir() if path.is_file())
        return original_predict(case_dir, output_dir, case_id, **kwargs)

    def spy_grade(**kwargs):
        recorded["grade_dir"] = Path(kwargs["case_dir"])
        return original_grade(**kwargs)

    def spy_classify(**kwargs):
        recorded["classify_dir"] = Path(kwargs["case_dir"])
        return original_classify(**kwargs)

    def spy_assess(volumes):
        recorded["similarity_keys"] = sorted(volumes)
        return original_assess(volumes)

    monkeypatch.setattr(queue._inference_service, "predict", spy_predict)
    monkeypatch.setattr(queue, "_grade_case", spy_grade)
    monkeypatch.setattr(queue, "_classify_case", spy_classify)
    monkeypatch.setattr(input_domain, "assess", spy_assess)

    started = client.post(f"/api/v1/cases/{case_id}/predict")
    assert started.status_code == 202, started.text
    assert wait_for_job(client, started.json()["job_id"])["status"] == "COMPLETED"

    predict_dir = recorded["predict_dir"]
    assert isinstance(predict_dir, Path)
    assert predict_dir.name == "input"
    assert recorded["predict_names"] == ["flair.nii.gz", "t1.nii.gz", "t1ce.nii.gz", "t2.nii.gz"]
    assert recorded["grade_dir"] == predict_dir
    assert recorded["classify_dir"] == predict_dir
    assert recorded["similarity_keys"] == sorted(DOMAIN_MODALITIES)
    assert set(recorded["similarity_keys"]) == set(REQUIRED_MODALITIES)

    resolved = RealBraTSInferenceService._resolve_modalities(None, predict_dir, case_id)
    assert list(resolved) == ["t1", "t1ce", "t2", "flair"]
    reference_path = predict_dir.parent / "reference" / "volume.nii.gz"
    assert reference_path.is_file()
    preprocessed = load_and_preprocess_case(
        {**resolved, "adc": reference_path},
        BratsPreprocessingConfig(),
    )
    assert preprocessed.image.shape[0] == 4
    assert preprocessed.image.shape[0] != 5

    modality = TumourTypeClassificationService._resolve_modality(None, predict_dir, case_id)
    assert modality.name.startswith("t1ce")
    assert modality.parent == predict_dir

    from app.db.models import ResultRecord
    from app.db.session import SessionLocal

    with SessionLocal() as session:
        result = session.query(ResultRecord).filter_by(case_id=case_id).one()
        segmentation = predict_dir.parent / result.segmentation_path
        metadata = result.metadata_json or ""
        measurements = result.measurements_json or ""
    assert reference_sha not in metadata
    assert "not-a-modality" not in metadata
    assert "reference_volume" not in metadata
    assert reference_sha not in measurements

    grade_inputs = WhoGradeService._resolve_inputs(None, predict_dir, segmentation, case_id)
    assert set(grade_inputs) == {"segmentation", "t1c", "flair", "t2", "t1"}
    for path in grade_inputs.values():
        assert "reference" not in Path(path).parts


def test_reference_volume_is_not_part_of_the_modality_contract() -> None:
    assert REQUIRED_MODALITIES == ("t1", "t1ce", "t2", "flair")
    assert ALL_MODALITIES == ("t1", "t1ce", "t2", "flair", "seg")
    assert set(VIEWER_ARTIFACTS) == {"t1", "t1ce", "t2", "flair", "segmentation"}
    assert DOMAIN_MODALITIES == ("t1", "t1ce", "t2", "flair")
    from app.inference.brats.preprocessing import MODALITY_ORDER

    assert MODALITY_ORDER == ("t1", "t1ce", "t2", "flair")
    assert REFERENCE_SEQUENCE_DISCLAIMER == (
        "This is a reference sequence, shown for viewing only. It is not part of the "
        "four-modality input contract: no model received it, no measurement is derived "
        "from it, and the input-similarity check does not cover it. Parametric maps such "
        "as ADC and rCBV depend on acquisition and post-processing parameters that this "
        "application does not read and cannot verify. Interpret it in your own reading "
        "environment."
    )


def test_inference_modules_do_not_reference_the_reference_volume() -> None:
    root = Path(__file__).resolve().parents[1] / "app"
    paths = [
        root / "inference" / "pytorch_service.py",
        root / "inference" / "mock.py",
        root / "inference" / "grade" / "service.py",
        root / "inference" / "classification" / "service.py",
        root / "inference" / "brats" / "preprocessing.py",
        root / "validation" / "input_domain.py",
        root / "services" / "job_queue.py",
        root / "services" / "measurement_service.py",
        root / "services" / "export_service.py",
        root / "services" / "report_pdf.py",
        root / "services" / "tumor_board_service.py",
    ]
    for path in paths:
        source = path.read_text()
        assert "reference_volume" not in source, path.name
        assert "REFERENCE_SEQUENCE_DISCLAIMER" not in source, path.name
        assert "mrs_map" not in source, path.name


def test_reference_upload_requires_a_ready_study(client: TestClient, tmp_path: Path) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    source = write_nifti(tmp_path / "early.nii.gz")
    response = _upload(client, case_id, source, "adc")
    assert response.status_code == 409
    assert response.json()["error"] == "INVALID_CASE_STATE"
    assert client.get(f"/api/v1/cases/{case_id}/reference-volume").status_code == 200
    assert client.get(f"/api/v1/cases/{case_id}/reference-volume").json()["present"] is False
