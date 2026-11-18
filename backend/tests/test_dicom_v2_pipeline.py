"""clinical-dicom-v2 (Item 20): the registered path, exercised with a fake toolchain.

The fake engine writes correctly shaped SRI24-grid outputs without running Greedy
or HD-BET, so every pipeline branch, refusal and contract check is covered
quickly. The real tools are exercised separately on non-patient template data
(``backend/scripts/validate_preprocessing_template.py``). Synthetic objects
only.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from app.dicom import eligibility
from app.dicom.contract import (
    PREPROCESSING_TIMEOUT,
    REGISTRATION_FAILURE,
    REGISTRATION_QUALITY_FAILURE,
    SKULL_STRIPPING_FAILURE,
)
from app.dicom.objects import parse_dicom
from app.dicom.pipeline import STAGE_ORDER_V2, inference_eligible, preprocess
from app.dicom.preprocess_engine import (
    ATLAS_SHAPE,
    PINNED_ATLAS_SHA256,
    PINNED_HDBET_SHA256,
    Outcome,
    PreprocessingEngine,
)
from tests.dicom_factory import four_modality_study, series_bytes

ATLAS_AFFINE = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 239.0], [0, 0, 1.0, 0], [0, 0, 0, 1]])


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ellipsoid(radii) -> np.ndarray:
    zz, yy, xx = np.ogrid[: ATLAS_SHAPE[0], : ATLAS_SHAPE[1], : ATLAS_SHAPE[2]]
    c = np.array(ATLAS_SHAPE) / 2
    return ((zz - c[0]) / radii[0]) ** 2 + ((yy - c[1]) / radii[1]) ** 2 + ((xx - c[2]) / radii[2]) ** 2 <= 1


HEAD = _ellipsoid((80, 95, 65))
BRAIN = _ellipsoid((60, 75, 55))  # ~1,037 ml: inside the proposed plausibility bounds


class _Toolchain:
    def __init__(self, atlas: Path):
        self.atlas = atlas
        self.device = "cpu"


class FakeEngine:
    """Shape-faithful stand-in for PreprocessingEngine. Behaviour is set per test."""

    check_mask = staticmethod(PreprocessingEngine.check_mask)

    def __init__(self, tmp: Path, *, register=None, skull=None, mask=None, output_shape=ATLAS_SHAPE):
        atlas = tmp / "atlas.nii.gz"
        nib.save(nib.Nifti1Image((HEAD * 300).astype(np.int16), ATLAS_AFFINE), str(atlas))
        self.toolchain = _Toolchain(atlas)
        self._register, self._skull, self._mask, self._shape = register, skull, mask, output_shape
        self.calls = []

    def register(self, native, work):
        self.calls.append("register")
        if self._register is not None:
            return self._register
        reg = work / "registration"
        reg.mkdir()
        rng = np.random.default_rng(0)
        out, mats = {}, {}
        for i, slot in enumerate(("t1", "t1ce", "t2", "flair")):
            data = np.where(HEAD, rng.normal(400 + 60 * i, 80, ATLAS_SHAPE), 0).astype(np.int16)
            if self._shape != ATLAS_SHAPE:
                data = data[:-1]
            path = reg / f"{slot}_sri24.nii.gz"
            nib.save(nib.Nifti1Image(data, ATLAS_AFFINE), str(path))
            out[slot] = {"path": str(path), "sha256": _sha(path), "shape": list(data.shape)}
            mpath = reg / f"{slot}.mat"
            np.savetxt(mpath, np.eye(4))
            mats[slot] = {"path": str(mpath), "sha256": _sha(mpath), "matrix": np.eye(4).tolist()}
        return Outcome(True, result={
            "ok": True, "versions": {"picsl-greedy": "1.4.0.3", "SimpleITK": "2.5.7", "nibabel": "5.5.0", "numpy": "2.5.5"},
            "atlas_sha256": PINNED_ATLAS_SHA256, "matrix_frame": "RAS", "transform_direction": "fixed_to_moving",
            "matrices": mats, "outputs": out, "metrics": {"nmi_t1ce_vs_atlas": 1.2}, "seconds": 0.1,
        }, checks={"nmi_t1ce_vs_atlas": 1.2})

    def skull_strip(self, t1ce, work):
        self.calls.append("skull_strip")
        if self._skull is not None:
            return self._skull
        ss = work / "skull_strip"
        ss.mkdir()
        mask = (BRAIN if self._mask is None else self._mask).astype(np.uint8)
        path = ss / "brain_mask.nii.gz"
        nib.save(nib.Nifti1Image(mask, ATLAS_AFFINE), str(path))
        return Outcome(True, result={
            "ok": True, "versions": {"hd-bet": "2.0.1", "nnunetv2": "2.8.1", "torch": "2.15.0"},
            "weights_sha256": dict(PINNED_HDBET_SHA256), "device": "cpu",
            "mask": {"path": str(path), "sha256": _sha(path), "voxels": int(mask.sum())},
        })


def _parsed(files):
    return [parse_dicom(blob) for _n, blob in files]


def _run(tmp_path, **engine_kwargs):
    engine = FakeEngine(tmp_path, **engine_kwargs)
    doc = preprocess(_parsed(four_modality_study()), engine=engine, work_dir=tmp_path / "attempt_0")
    return doc, engine


def _stage(doc, name):
    return next(s for s in doc["stages"] if s["name"] == name)


# -- the complete path ---------------------------------------------------------------------------

def test_v2_stage_order_matches_the_eligibility_contract():
    assert eligibility.MANDATORY_STAGES_V2 == STAGE_ORDER_V2
    assert eligibility.STAGES_BY_PROFILE["clinical-dicom-v2"] == STAGE_ORDER_V2


def test_complete_v2_run_reaches_the_contract_and_is_eligible(tmp_path):
    doc, engine = _run(tmp_path)
    assert engine.calls == ["register", "skull_strip"]
    assert doc["profile"] == "clinical-dicom-v2" and doc["pipeline_order"] == list(STAGE_ORDER_V2)
    assert doc["status"] == "preprocessed" and doc["reason_code"] is None
    assert doc["eligibility_problems"] == [] and doc["inference_eligible"] is True
    assert [s["name"] for s in doc["stages"]] == list(STAGE_ORDER_V2)
    assert all(s["status"] == "passed" for s in doc["stages"])
    mask = BRAIN
    for slot in ("t1", "t1ce", "t2", "flair"):
        img = nib.load(doc["model_inputs"][slot]["path"])
        data = np.asanyarray(img.dataobj)
        assert data.shape == ATLAS_SHAPE and img.get_data_dtype() == np.int16
        assert np.allclose(img.affine, ATLAS_AFFINE)
        assert not data[~mask].any() and data[mask].any()
        assert doc["model_inputs"][slot]["sha256"] == _sha(img.get_filename())


def test_v2_records_registration_and_mask_provenance(tmp_path):
    doc, _ = _run(tmp_path)
    reg = _stage(doc, "sri24_registration")
    assert reg["parameters"]["atlas_sha256"] == PINNED_ATLAS_SHA256
    assert reg["parameters"]["transform_direction"] == "fixed_to_moving" and reg["parameters"]["matrix_frame"] == "RAS"
    assert reg["software"]["picsl-greedy"] == "1.4.0.3" and len(reg["transform_sha256"]) == 64
    assert reg["geometry"] == {"orientation": "LPS", "shape": [240, 240, 155], "spacing_mm": [1.0, 1.0, 1.0],
                               "reference_space": "SRI24"}
    ss = _stage(doc, "skull_stripping")
    assert ss["software"]["hd-bet"] == "2.0.1" and len(ss["mask_sha256"]) == 64
    assert ss["parameters"]["qa"]["brain_volume_ml"] > 800
    assert "PROPOSED" in ss["parameters"]["qa_bounds_status"]
    orient = _stage(doc, "orientation_lps")
    assert orient["parameters"]["resampling"].startswith("none")
    for name in ("instance_validation", "series_integrity", "modality_identification", "volume_assembly"):
        stage = _stage(doc, name)
        assert stage["software"] and stage["parameters"] and stage["provenance"]["outputs_sha256"]


def test_v1_is_unchanged_without_an_engine(tmp_path):
    doc = preprocess(_parsed(four_modality_study()))
    assert doc["profile"] == "clinical-dicom-v1" and doc["status"] == "refused"
    assert doc["reason_code"] == "missing_required_training_contract_parameter"
    assert all("provenance" not in s and "geometry" not in s for s in doc["stages"])


def test_v2_needs_an_empty_work_directory(tmp_path):
    engine = FakeEngine(tmp_path)
    with pytest.raises(ValueError):
        preprocess(_parsed(four_modality_study()), engine=engine)
    (tmp_path / "attempt_0").mkdir()
    (tmp_path / "attempt_0" / "stale.nii.gz").write_bytes(b"x")
    with pytest.raises(RuntimeError):
        preprocess(_parsed(four_modality_study()), engine=engine, work_dir=tmp_path / "attempt_0")


# -- refusals: every failure is specific and never eligible ----------------------------------------

@pytest.mark.parametrize("code", [REGISTRATION_FAILURE, REGISTRATION_QUALITY_FAILURE, PREPROCESSING_TIMEOUT])
def test_registration_failures_refuse_with_their_reason(tmp_path, code):
    doc, engine = _run(tmp_path, register=Outcome(False, code, "synthetic failure"))
    assert engine.calls == ["register"]  # skull stripping never runs after a failed registration
    assert doc["status"] == "refused" and doc["reason_code"] == code
    assert _stage(doc, "sri24_registration")["status"] == "failed"
    assert _stage(doc, "skull_stripping")["status"] == "not_run"
    assert doc["inference_eligible"] is False and "stage_not_passed:sri24_registration" in doc["eligibility_problems"]


def test_skull_strip_failure_refuses(tmp_path):
    doc, _ = _run(tmp_path, skull=Outcome(False, SKULL_STRIPPING_FAILURE, "synthetic failure"))
    assert doc["reason_code"] == SKULL_STRIPPING_FAILURE and doc["inference_eligible"] is False
    assert "model_inputs" not in doc


@pytest.mark.parametrize("mask, detail", [
    (np.zeros(ATLAS_SHAPE, bool), "empty"),
    (_ellipsoid((20, 20, 20)), "outside the proposed plausibility bounds"),
    (np.roll(_ellipsoid((60, 75, 55)), 70, axis=0), "edge"),  # plausible volume, but reaches the grid edge
    (np.ones(ATLAS_SHAPE, bool), "outside the proposed plausibility bounds"),
])
def test_implausible_masks_refuse(tmp_path, mask, detail):
    doc, _ = _run(tmp_path, mask=mask)
    assert doc["reason_code"] == SKULL_STRIPPING_FAILURE and doc["inference_eligible"] is False
    assert detail in _stage(doc, "skull_stripping")["detail"]


def test_registered_output_off_the_atlas_grid_refuses(tmp_path):
    doc, _ = _run(tmp_path, output_shape=(239, 240, 155))
    assert doc["reason_code"] == "invalid_orientation" and doc["inference_eligible"] is False


def test_values_outside_int16_refuse_before_registration(tmp_path):
    files = four_modality_study()
    study = parse_dicom(files[0][1]).study_instance_uid
    frame = parse_dicom(files[0][1]).frame_of_reference_uid
    files = [f for f in files if f[0] != "t2.dcm"] + [
        ("t2.dcm", b) for b in series_bytes(study_uid=study, frame_uid=frame, description="AX T2", echo_time=100.0,
                                            repetition_time=4000.0, fill=40000)]
    engine = FakeEngine(tmp_path)
    doc = preprocess(_parsed(files), engine=engine, work_dir=tmp_path / "attempt_0")
    assert doc["reason_code"] == "non_finite_pixel_values" and engine.calls == []


def test_missing_modality_refuses_before_any_tool_runs(tmp_path):
    engine = FakeEngine(tmp_path)
    files = [f for f in four_modality_study() if f[0] != "flair.dcm"]
    doc = preprocess(_parsed(files), engine=engine, work_dir=tmp_path / "attempt_0")
    assert doc["profile"] == "clinical-dicom-v2" and engine.calls == []
    assert doc["inference_eligible"] is False and doc["reason_code"] in {"ambiguous_modality", "missing_required_modality"}


# -- the v2 eligibility contract on the produced document -------------------------------------------

@pytest.mark.parametrize("mutate, reason", [
    (lambda d: _stage(d, "sri24_registration")["software"].update({"picsl-greedy": "unknown"}),
     "software_version_missing_or_invalid:sri24_registration"),
    (lambda d: _stage(d, "skull_stripping").update(mask_sha256=None), "mask_checksum_missing:skull_stripping"),
    (lambda d: _stage(d, "sri24_registration")["parameters"].pop("matrix_frame"), "matrix_frame_missing:sri24_registration"),
    (lambda d: d.update(profile="clinical-dicom-v9"), "profile_unknown"),
    (lambda d: d.update(profile="clinical-dicom-v1"), "pipeline_order_mismatch"),
    (lambda d: d["stages"].pop(5), "stage_missing:sri24_registration"),
])
def test_tampered_v2_documents_are_refused(tmp_path, mutate, reason):
    doc, _ = _run(tmp_path)
    tampered = copy.deepcopy(doc)
    mutate(tampered)
    assert reason in eligibility.problems(tampered)
    assert inference_eligible(tampered) is False


# -- runner protocol: only the marked result line counts ----------------------------------------------

def _fake_runner(tmp_path, body: str) -> Path:
    script = tmp_path / "fake_runner.py"
    script.write_text("import os, sys\n" + body)
    return script


def test_result_line_survives_late_tool_output(tmp_path):
    """Regression: Greedy flushes C stdio after the runner's result; that text must not hide the result."""
    import sys

    from app.dicom.preprocess_engine import RESULT_MARKER, _run

    body = (
        "print('Level 2 Final RAS Transform:')\n"
        f"print({RESULT_MARKER!r} + '{{\"ok\": true, \"value\": 7}}')\n"
        "print('Limiting the number of threads to 4')\n"
    )
    outcome = _run(Path(sys.executable), _fake_runner(tmp_path, body), {}, 30, 1, REGISTRATION_FAILURE)
    assert outcome.ok and outcome.result == {"ok": True, "value": 7}


@pytest.mark.parametrize("body", [
    "print('{\"ok\": true}')\n",                       # JSON without the marker is not a result
    "print('nothing useful')\n",
    "sys.exit(0)\n",
])
def test_unmarked_output_is_no_result(tmp_path, body):
    import sys

    from app.dicom.preprocess_engine import _run

    outcome = _run(Path(sys.executable), _fake_runner(tmp_path, body), {}, 30, 1, REGISTRATION_FAILURE)
    assert not outcome.ok and outcome.reason_code == REGISTRATION_FAILURE and "no result" in outcome.detail


def test_disk_check_accepts_a_work_folder_that_does_not_exist_yet(tmp_path):
    engine = PreprocessingEngine.__new__(PreprocessingEngine)
    assert engine.disk_ok(tmp_path / "not" / "yet" / "created") in (True, False)


# -- §7.14 fill and error-detail hygiene ---------------------------------------------------------------

def test_v2_disclaimer_states_what_ran_and_keeps_the_fixed_sentences(tmp_path):
    from app.dicom.contract import DISCLAIMER_PREFIX, DISCLAIMER_REST

    doc, _ = _run(tmp_path)
    text = doc["disclaimer"]
    assert text.startswith(DISCLAIMER_PREFIX) and text.endswith(DISCLAIMER_REST)
    assert "was not run" not in text and "not in this repository" not in text
    assert "SRI24 registration was rigid" in text and "one HD-BET brain mask" in text
    assert "proposed engineering defaults" in text
    for forbidden in ("validated", "anonymi", "clinical-grade", "ready"):
        assert forbidden not in text.replace(DISCLAIMER_REST, "").lower()


def test_v2_disclaimer_after_a_failure_says_so(tmp_path):
    doc, _ = _run(tmp_path, register=Outcome(False, REGISTRATION_FAILURE, "synthetic failure"))
    text = doc["disclaimer"]
    assert "SRI24 registration did not complete" in text and "skull stripping did not complete" in text
    assert "missing steps are not a successful conversion" in text and "provenance is incomplete" in text


def test_runner_error_text_does_not_reach_the_record(tmp_path):
    import sys

    from app.dicom.preprocess_engine import RESULT_MARKER, _run

    body = (f"print({RESULT_MARKER!r} + '{{\"ok\": false, \"error\": \"FileNotFoundError: /srv/secret/case/t1.nii.gz\"}}')\n"
            "sys.exit(2)\n")
    outcome = _run(Path(sys.executable), _fake_runner(tmp_path, body), {}, 30, 1, REGISTRATION_FAILURE)
    assert not outcome.ok and "FileNotFoundError" in outcome.detail and "/srv" not in outcome.detail


# -- model parity: v2 model inputs meet the inference preprocessor's own contract (no model is run) ---

def test_v2_model_inputs_pass_the_inference_preprocessor_unchanged(tmp_path):
    from app.inference.brats.config import MODALITY_ORDER, BratsPreprocessingConfig
    from app.inference.brats.preprocessing import load_and_preprocess_case

    doc, _ = _run(tmp_path)
    paths = {slot: Path(doc["model_inputs"][slot]["path"]) for slot in MODALITY_ORDER}
    config = BratsPreprocessingConfig()
    case = load_and_preprocess_case(paths, config)
    assert tuple(MODALITY_ORDER) == ("t1", "t1ce", "t2", "flair")
    assert case.original_shape == (240, 240, 155) and case.spacing == (1.0, 1.0, 1.0)
    assert nib.aff2axcodes(case.affine) == config.canonical_orientation
    assert case.image.shape[0] == 4 and case.image.dtype == np.float32
    for i, slot in enumerate(MODALITY_ORDER):      # channel i is modality i, z-scored on its own foreground
        source = np.asanyarray(nib.load(str(paths[slot])).dataobj).astype(np.float32)
        fg = source != 0
        expected = (source[fg] - source[fg].mean()) / source[fg].std()
        full = np.zeros(case.original_shape, np.float32)
        full[case.crop_bbox] = case.image[i]
        assert np.allclose(full[fg], expected, atol=1e-3)
    assert case.crop_bbox is not None              # zero background lets the 4-voxel union crop engage
