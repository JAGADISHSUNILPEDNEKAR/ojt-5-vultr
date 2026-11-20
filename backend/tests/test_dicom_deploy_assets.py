"""The deployment image's DICOM toolchain stays in step with the app (ED-15/16).

docker/fetch_dicom_assets.py hard-codes the asset pins (it runs before the app is copied in);
they must equal the engine's. Every DICOM_* variable the Dockerfile sets must be a real setting,
and the image must not switch inference on by itself.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from app.core.config import Settings
from app.dicom.preprocess_engine import PINNED_ATLAS_SHA256, PINNED_HDBET_SHA256, PINNED_TOOL_VERSIONS, Toolchain

REPO = Path(__file__).resolve().parents[2]


def _fetcher():
    spec = importlib.util.spec_from_file_location("fetch_dicom_assets", REPO / "docker" / "fetch_dicom_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fetcher_pins_equal_engine_pins():
    fetcher = _fetcher()
    assert fetcher.ATLAS_SHA256 == PINNED_ATLAS_SHA256
    assert fetcher.HDBET_SHA256 == PINNED_HDBET_SHA256


def test_dockerfile_pins_the_engine_tool_versions():
    text = (REPO / "Dockerfile").read_text()
    assert f"picsl_greedy=={PINNED_TOOL_VERSIONS['picsl-greedy']}" in text
    assert f"hd-bet=={PINNED_TOOL_VERSIONS['hd-bet']}" in text


def test_dockerfile_dicom_variables_are_settings_and_inference_stays_off():
    text = (REPO / "Dockerfile").read_text()
    env_lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    names = set(re.findall(r"\b(DICOM_[A-Z0-9_]+)=", "\n".join(env_lines)))
    assert names, "the Dockerfile sets no DICOM_* variables"
    fields = {name.upper() for name in Settings.model_fields}
    assert names <= fields, names - fields
    assert "ENABLE_DICOM_INFERENCE" not in "\n".join(env_lines)
    assert "DICOM_INFERENCE_ENABLED" not in names
    assert "DICOM_QA_NMI_T1CE_MIN" not in names


def test_cuda_is_an_accepted_skull_strip_device(tmp_path):
    exe = Path("/bin/sh")
    for device, ok in (("cuda", True), ("mps", True), ("cpu", True), ("tpu", False)):
        problems = Toolchain(exe, exe, tmp_path / "a", tmp_path / "p", device=device).problems()
        assert any("skull-strip device" in p for p in problems) is (not ok), (device, problems)
