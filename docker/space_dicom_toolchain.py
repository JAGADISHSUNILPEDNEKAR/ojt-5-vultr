"""Install the clinical-dicom-v2 toolchain when the app runs as a Gradio Hugging Face Space.

A Gradio Space (README ``sdk: gradio``) starts ``app.py`` and never builds the
Dockerfile, so the Dockerfile's DICOM block does not run there. ``app.py`` calls
``start(os.environ)`` before importing the backend. That:

1. sets the DICOM_* tool paths (setdefault, so Space variables still win), and
2. builds the two tool interpreters and downloads the pinned assets in a
   background thread, so the API is up immediately.

Fail-closed: the assets folder is moved into place only after both interpreters
installed and every SHA-256 pin verified. Until then (or if any step fails) the
backend's toolchain check reports problems and studies run clinical-dicom-v1,
which refuses at registration. Nothing here switches inference on: that is
still the ENABLE_DICOM_INFERENCE Space variable.

Set DICOM_TOOLCHAIN_SETUP=off to skip this entirely. Standard library only.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

# Kept equal to the Dockerfile's DICOM block (asserted by backend/tests/test_dicom_deploy_assets.py).
REGISTRATION_PACKAGES = ("picsl_greedy==1.4.0.3", "SimpleITK", "nibabel", "numpy")
SKULLSTRIP_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
SKULLSTRIP_PACKAGES = ("hd-bet==2.0.1", "nnunetv2==2.8.1")
DEFAULT_ROOT = "/tmp/dicom-toolchain"
STEP_TIMEOUT_S = 1800
DONE_MARKER = ".installed"

_started = False


def layout(root: Path) -> dict[str, Path]:
    return {
        "registration": root / "reg",
        "skullstrip": root / "ss",
        "assets": root / "assets",
        "assets_partial": root / ".assets-partial",
    }


def configure_environment(environ, root: Path) -> None:
    """Point the backend at the toolchain paths. Existing values are kept."""
    paths = layout(root)
    environ.setdefault("DICOM_REGISTRATION_PYTHON", str(paths["registration"] / "bin" / "python"))
    environ.setdefault("DICOM_SKULLSTRIP_PYTHON", str(paths["skullstrip"] / "bin" / "python"))
    environ.setdefault("DICOM_SRI24_ATLAS_PATH", str(paths["assets"] / "atlastImage.nii.gz"))
    environ.setdefault("DICOM_HDBET_PARAMS_DIR", str(paths["assets"] / "hdbet" / "release_2.0.0"))
    environ.setdefault("DICOM_SKULLSTRIP_DEVICE", "cpu")
    environ.setdefault("DICOM_TOOL_THREADS", "2")


def _log(message: str) -> None:
    print(f"[dicom-toolchain] {message}", flush=True)


def _venv(target: Path, installs: list[list[str]], python: str, run) -> bool:
    if (target / DONE_MARKER).is_file():
        return True
    shutil.rmtree(target, ignore_errors=True)
    steps = [[python, "-m", "venv", str(target)]]
    steps += [[str(target / "bin" / "python"), "-m", "pip", "install", "--no-cache-dir", *args] for args in installs]
    for step in steps:
        result = run(step, timeout=STEP_TIMEOUT_S)
        if result.returncode != 0:
            _log(f"failed ({result.returncode}): {' '.join(step[-3:])}")
            shutil.rmtree(target, ignore_errors=True)
            return False
    (target / DONE_MARKER).write_text("ok\n")
    return True


def _fetcher():
    spec = importlib.util.spec_from_file_location("fetch_dicom_assets", Path(__file__).with_name("fetch_dicom_assets.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(root: Path, python: str = sys.executable, run=None, fetch=None) -> bool:
    """Build both interpreters, then download and verify the assets. True when ready."""
    run = run or (lambda cmd, timeout: subprocess.run(cmd, timeout=timeout, stdout=subprocess.DEVNULL))
    fetch = fetch or (lambda dest: _fetcher().main(str(dest)))
    paths = layout(root)
    root.mkdir(parents=True, exist_ok=True)
    if paths["assets"].is_dir():
        _log("already installed")
        return True
    _log("installing the registration interpreter")
    if not _venv(paths["registration"], [list(REGISTRATION_PACKAGES)], python, run):
        return False
    _log("installing the skull-strip interpreter")
    if not _venv(paths["skullstrip"], [["torch", "--index-url", SKULLSTRIP_TORCH_INDEX], list(SKULLSTRIP_PACKAGES)],
                 python, run):
        return False
    _log("downloading and verifying the atlas and HD-BET weights")
    shutil.rmtree(paths["assets_partial"], ignore_errors=True)
    if fetch(paths["assets_partial"]) != 0:
        shutil.rmtree(paths["assets_partial"], ignore_errors=True)
        _log("asset verification failed; DICOM stays on clinical-dicom-v1")
        return False
    os.rename(paths["assets_partial"], paths["assets"])
    _log("ready: new DICOM studies run clinical-dicom-v2")
    return True


def start(environ=os.environ) -> threading.Thread | None:
    """Configure paths and start the background build once per process."""
    global _started
    if _started or str(environ.get("DICOM_TOOLCHAIN_SETUP", "on")).strip().lower() in {"0", "off", "false", "no"}:
        return None
    _started = True
    root = Path(environ.get("DICOM_TOOLCHAIN_ROOT", DEFAULT_ROOT))
    configure_environment(environ, root)

    def _target():
        try:
            build(root)
        except Exception as err:  # never take the API down
            _log(f"setup error: {type(err).__name__}: {err}")

    thread = threading.Thread(target=_target, name="dicom-toolchain-setup", daemon=True)
    thread.start()
    return thread
