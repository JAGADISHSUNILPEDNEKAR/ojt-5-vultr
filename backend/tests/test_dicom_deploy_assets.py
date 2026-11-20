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


# -- Gradio Space path: app.py installs the toolchain at startup (the Dockerfile is not built there) --

def _space():
    spec = importlib.util.spec_from_file_location("space_dicom_toolchain", REPO / "docker" / "space_dicom_toolchain.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_space_installer_pins_equal_the_dockerfile():
    space = _space()
    text = (REPO / "Dockerfile").read_text()
    for package in (*space.REGISTRATION_PACKAGES, *space.SKULLSTRIP_PACKAGES):
        assert package in text, package
    assert space.SKULLSTRIP_TORCH_INDEX in text


def test_space_environment_is_settings_only_and_keeps_inference_off(tmp_path):
    space = _space()
    env = {"DICOM_SKULLSTRIP_DEVICE": "cuda"}
    space.configure_environment(env, tmp_path)
    fields = {name.upper() for name in Settings.model_fields}
    assert set(env) <= fields
    assert env["DICOM_SKULLSTRIP_DEVICE"] == "cuda"  # a Space variable wins
    assert "ENABLE_DICOM_INFERENCE" not in env and "DICOM_INFERENCE_ENABLED" not in env
    assert "DICOM_QA_NMI_T1CE_MIN" not in env
    settings = Settings(**{k.lower(): v for k, v in env.items()})
    toolchain = Toolchain.from_settings(settings)
    assert toolchain is not None and toolchain.problems()  # nothing installed: fail-closed


class _Done:
    def __init__(self, code):
        self.returncode = code


def test_space_build_failure_leaves_no_assets(tmp_path):
    space = _space()
    calls = []

    def run(cmd, timeout):
        calls.append(cmd)
        if cmd[1:3] == ["-m", "venv"]:
            Path(cmd[3]).mkdir(parents=True)
        return _Done(1 if "hd-bet==2.0.1" in cmd else 0)

    assert space.build(tmp_path, python="python3", run=run, fetch=lambda dest: 0) is False
    assert not (tmp_path / "assets").exists()
    assert not (tmp_path / "ss").exists()


def test_space_asset_mismatch_leaves_no_assets(tmp_path):
    space = _space()

    def run(cmd, timeout):
        if cmd[1:3] == ["-m", "venv"]:
            Path(cmd[3]).mkdir(parents=True)
        return _Done(0)

    def fetch(dest):
        Path(dest).mkdir(parents=True)
        return 1

    assert space.build(tmp_path, python="python3", run=run, fetch=fetch) is False
    assert not (tmp_path / "assets").exists()
    assert not (tmp_path / ".assets-partial").exists()


def test_space_build_success_moves_assets_into_place_and_is_idempotent(tmp_path):
    space = _space()
    calls = []

    def run(cmd, timeout):
        calls.append(cmd)
        if cmd[1:3] == ["-m", "venv"]:
            Path(cmd[3]).mkdir(parents=True)
        return _Done(0)

    def fetch(dest):
        Path(dest).mkdir(parents=True)
        (Path(dest) / "atlastImage.nii.gz").write_bytes(b"x")
        return 0

    assert space.build(tmp_path, python="python3", run=run, fetch=fetch) is True
    assert (tmp_path / "assets" / "atlastImage.nii.gz").is_file()
    count = len(calls)
    assert space.build(tmp_path, python="python3", run=run, fetch=fetch) is True
    assert len(calls) == count


def test_space_setup_can_be_switched_off(tmp_path):
    space = _space()
    env = {"DICOM_TOOLCHAIN_SETUP": "off", "DICOM_TOOLCHAIN_ROOT": str(tmp_path)}
    assert space.start(env) is None
    assert "DICOM_REGISTRATION_PYTHON" not in env


def test_app_py_starts_the_space_toolchain_before_importing_the_backend():
    text = (REPO / "app.py").read_text()
    assert text.index("space_dicom_toolchain.py") < text.index("from app.main import app")
