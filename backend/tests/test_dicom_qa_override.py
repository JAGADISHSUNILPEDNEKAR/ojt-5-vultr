"""ED-16: the operator override of the PROPOSED T1ce-to-atlas NMI floor.

Unset keeps 1.20; a set value is bounded, applied on both sides of the floor, recorded in the
registration stage and carried into the research-demo handoff label. Synthetic inputs only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.dicom.contract import REGISTRATION_QUALITY_FAILURE
from app.dicom.pipeline import _qa_override
from app.dicom.preprocess_engine import (
    ATLAS_SHAPE,
    PINNED_ATLAS_SHA256,
    PINNED_TOOL_VERSIONS,
    QA_BOUNDS,
    PreprocessingEngine,
    Toolchain,
)


def _toolchain(override=None) -> Toolchain:
    p = Path("/nonexistent")
    return Toolchain(p, p, p, p, nmi_t1ce_min_override=override)


def _result(nmi_atlas: float, nmi_mod: float = 1.2) -> dict:
    eye = np.eye(4).tolist()
    return {
        "atlas_sha256": PINNED_ATLAS_SHA256,
        "versions": {"picsl-greedy": PINNED_TOOL_VERSIONS["picsl-greedy"]},
        "matrix_frame": "RAS", "transform_direction": "fixed_to_moving",
        "matrices": {m: {"matrix": eye} for m in ("t1", "t1ce", "t2", "flair")},
        "outputs": {m: {"shape": list(ATLAS_SHAPE)} for m in ("t1", "t1ce", "t2", "flair")},
        "metrics": {"nmi_t1ce_vs_atlas": nmi_atlas, **{f"nmi_{m}_vs_t1ce": nmi_mod for m in ("t1", "t2", "flair")}},
    }


def test_default_floor_is_unchanged():
    assert QA_BOUNDS["nmi_t1ce_vs_atlas_min"] == 1.20
    assert get_settings().dicom_qa_nmi_t1ce_min is None
    engine = PreprocessingEngine(_toolchain())
    assert engine.toolchain.nmi_t1ce_floor() == 1.20
    out = engine._check_registration(_result(1.10))
    assert not out.ok and out.reason_code == REGISTRATION_QUALITY_FAILURE
    assert _qa_override(engine) == {}


def test_override_applies_on_both_sides_and_keeps_modality_floor():
    engine = PreprocessingEngine(_toolchain(1.08))
    assert engine._check_registration(_result(1.09)).ok
    assert engine._check_registration(_result(1.09)).checks["nmi_t1ce_vs_atlas_floor"] == 1.08
    below = engine._check_registration(_result(1.075))
    assert not below.ok and below.reason_code == REGISTRATION_QUALITY_FAILURE
    weak_modality = engine._check_registration(_result(1.09, nmi_mod=1.05))
    assert not weak_modality.ok          # the 1.10 modality floor is not touched by the override


def test_override_is_recorded():
    rec = _qa_override(PreprocessingEngine(_toolchain(1.08)))["qa_override"]
    assert rec["nmi_t1ce_vs_atlas_min"] == 1.08 and rec["default"] == 1.20
    assert "not approved" in rec["status"]


@pytest.mark.parametrize("value", ["1.0", "1.049", "0", "abc"])
def test_override_bounds_are_enforced(monkeypatch, value):
    monkeypatch.setenv("DICOM_QA_NMI_T1CE_MIN", value)
    with pytest.raises(ValidationError):
        Settings()


def test_settings_reach_the_toolchain(monkeypatch):
    for key, val in {"DICOM_REGISTRATION_PYTHON": "/x", "DICOM_SKULLSTRIP_PYTHON": "/x",
                     "DICOM_SRI24_ATLAS_PATH": "/x", "DICOM_HDBET_PARAMS_DIR": "/x",
                     "DICOM_QA_NMI_T1CE_MIN": "1.08"}.items():
        monkeypatch.setenv(key, val)
    tc = Toolchain.from_settings(Settings())
    assert tc.nmi_t1ce_min_override == 1.08 and tc.nmi_t1ce_floor() == 1.08


def test_override_reaches_the_handoff_label(client, monkeypatch, tmp_path):
    from app.dicom.contract import RESEARCH_DEMO_NOTE
    from tests.dicom_factory import four_modality_study
    from tests.test_dicom_api import _upload
    from tests.test_dicom_v2_service import _use_fake

    monkeypatch.setenv("ENABLE_DICOM_INFERENCE", "true")
    get_settings.cache_clear()
    engine = _use_fake(monkeypatch, tmp_path)
    engine.toolchain.nmi_t1ce_min_override = 1.08
    try:
        body = _upload(client, four_modality_study())
    finally:
        get_settings.cache_clear()
    assert body["handoff"]["ok"] is True
    assert body["handoff"]["qa_override"]["nmi_t1ce_vs_atlas_min"] == 1.08
    assert body["handoff"]["note"].startswith(RESEARCH_DEMO_NOTE) and "operator override" in body["handoff"]["note"]
    assert "operator override" in json.dumps(body["handoff"])
