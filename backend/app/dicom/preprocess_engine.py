"""The external preprocessing toolchain for ``clinical-dicom-v2`` (Item 20).

SRI24 registration (Greedy) and skull stripping (HD-BET) run in **isolated
subprocesses** under separately configured interpreters
(``tools/register_runner.py``, ``tools/skullstrip_runner.py``). The application
never imports them, so a tool crash, hang or out-of-memory kill becomes a
specific refusal instead of a server failure.

The toolchain is **pinned, not trusted**:

- the SRI24 atlas must hash to ``PINNED_ATLAS_SHA256`` (the CaPTk file
  identified in 20B);
- each HD-BET release file must hash to ``PINNED_HDBET_SHA256``;
- both interpreters must exist and be executable.

Any mismatch means the toolchain is *not configured*. The profile then stays
``clinical-dicom-v1``, which refuses every study exactly as before.

Quality checks: every numeric bound below is an **engineering safety default,
PROPOSED and not approved** (Item 20 Gate F). The bounds were chosen from the
20C-2 measurements and the template validation in
``docs/dicom_item20_master_execution_log.md``, not from any hold-out data. They
refuse clearly broken outputs; passing them is not a validation result.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import logging

import numpy as np

from app.dicom.contract import (
    PREPROCESSING_RESOURCE_FAILURE,
    PREPROCESSING_TIMEOUT,
    REGISTRATION_FAILURE,
    REGISTRATION_QUALITY_FAILURE,
    SKULL_STRIPPING_FAILURE,
)

TOOLS_DIR = Path(__file__).resolve().parent / "tools"
REGISTER_RUNNER = TOOLS_DIR / "register_runner.py"
SKULLSTRIP_RUNNER = TOOLS_DIR / "skullstrip_runner.py"

# The CaPTk SRI24 atlas the training data was produced on (20B, blob 124c8f7f).
PINNED_ATLAS_SHA256 = "423fcd9a077586d2a31d2834dd1d4aedd40ae1bda10ffbfeb8c059705a550e10"
ATLAS_SHAPE = (240, 240, 155)
# HD-BET 2.0.1 release_2.0.0 parameter files (CC BY 4.0 weights, pre-staged; never downloaded at run time).
PINNED_HDBET_SHA256 = {
    "plans.json": "c4994d570255573277d57dfd2789a4c5c25dfe6c4c050625f1d186adbbcf8811",
    "dataset.json": "aad907d0ec0abbd49da7eabacf640a768efd83e8e96e8b60322a2739b7de766a",
    "dataset_fingerprint.json": "4c94453a38206fe773cfb0a0223dbab39a495ae3bb9b8c485784ec86650825d7",
    "fold_all/checkpoint_final.pth": "d31dc59b4c5fe0028070901870c44c0b526f48c507ce50804941344356df7b52",
}
PINNED_TOOL_VERSIONS = {"picsl-greedy": "1.4.0.3", "hd-bet": "2.0.1"}

logger = logging.getLogger(__name__)

# --- PROPOSED engineering safety bounds (not validation thresholds) ---------------------------
QA_BOUNDS = {
    "rotation_orthonormality_tolerance": 1e-3,
    # NMI floors from template validation (ED-11): success 1.589-1.592 (atlas) and 1.352-1.548
    # (modality); a 180-degree misregistration 1.073; a noise T1ce 1.005 / 1.002-1.010. Synthetic
    # subjects inflate success NMI, so these floors are uncalibrated on real scans.
    "nmi_t1ce_vs_atlas_min": 1.20,
    "nmi_modality_vs_t1ce_min": 1.10,
    "brain_volume_ml_min": 800.0,
    "brain_volume_ml_max": 2200.0,
    "mask_largest_component_fraction_min": 0.98,
    "mask_inside_head_fraction_min": 0.99,
    "min_free_disk_bytes": 2 * 1024**3,
}


@dataclass
class Outcome:
    ok: bool
    reason_code: str | None = None
    detail: str = ""
    result: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Toolchain:
    registration_python: Path
    skullstrip_python: Path
    atlas: Path
    hdbet_params: Path
    threads: int = 4
    device: str = "cpu"
    timeout_s: int = 1800
    # ED-16: operator override of QA_BOUNDS["nmi_t1ce_vs_atlas_min"]; None keeps the proposed default.
    nmi_t1ce_min_override: float | None = None

    @classmethod
    def from_settings(cls, settings) -> "Toolchain | None":
        values = (
            getattr(settings, "dicom_registration_python", None),
            getattr(settings, "dicom_skullstrip_python", None),
            getattr(settings, "dicom_sri24_atlas_path", None),
            getattr(settings, "dicom_hdbet_params_dir", None),
        )
        if not all(values):
            return None
        return cls(
            registration_python=Path(values[0]).expanduser(),
            skullstrip_python=Path(values[1]).expanduser(),
            atlas=Path(values[2]).expanduser(),
            hdbet_params=Path(values[3]).expanduser(),
            threads=int(getattr(settings, "dicom_tool_threads", 4) or 4),
            device=str(getattr(settings, "dicom_skullstrip_device", "cpu") or "cpu"),
            timeout_s=int(getattr(settings, "dicom_preprocess_timeout_s", 1800) or 1800),
            nmi_t1ce_min_override=getattr(settings, "dicom_qa_nmi_t1ce_min", None),
        )

    def nmi_t1ce_floor(self) -> float:
        """The T1ce-to-atlas NMI floor in force: the operator override (ED-16) or the proposed default."""
        override = self.nmi_t1ce_min_override
        return float(override) if isinstance(override, (int, float)) and not isinstance(override, bool) \
            else QA_BOUNDS["nmi_t1ce_vs_atlas_min"]

    def problems(self) -> list[str]:
        """Why this toolchain cannot be used. Empty means every pin verified."""
        out = []
        for name, python in (("registration", self.registration_python), ("skull-strip", self.skullstrip_python)):
            if not python.is_file() or not os.access(python, os.X_OK):
                out.append(f"{name} interpreter is not an executable file")
        if not self.atlas.is_file() or sha256_file(self.atlas) != PINNED_ATLAS_SHA256:
            out.append("the SRI24 atlas is missing or differs from its pinned SHA-256")
        for rel, expected in PINNED_HDBET_SHA256.items():
            path = self.hdbet_params / rel
            if not path.is_file() or sha256_file(path) != expected:
                out.append(f"HD-BET parameter file {rel} is missing or differs from its pin")
        if self.device not in {"cpu", "mps", "cuda"}:
            out.append("the skull-strip device must be 'cpu', 'mps' or 'cuda'")
        if self.threads < 1 or self.timeout_s < 60:
            out.append("threads must be >= 1 and the timeout >= 60 s")
        return out


# Must match RESULT_MARKER in app/dicom/tools/*_runner.py.
RESULT_MARKER = "ITEM20_RESULT "


def _run(python: Path, script: Path, request: dict, timeout_s: int, threads: int, failure_code: str) -> Outcome:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/tmp"),
        "OMP_NUM_THREADS": str(threads),
        "PYTHONDONTWRITEBYTECODE": "1",
        "nnUNet_compile": "F",
    }
    # Output goes to files, not pipes, and the runner leads its own process group.
    # A crashed runner can leave worker processes (nnU-Net spawns some) that inherit
    # a pipe and keep it open forever, so waiting on pipes hung the job until its
    # timeout (found on CPU HD-BET, 2026-11-20). Waiting on the runner itself and
    # then killing its whole group returns as soon as the runner is gone.
    import tempfile

    with tempfile.TemporaryFile("w+") as stdin, tempfile.TemporaryFile("w+") as out, \
            tempfile.TemporaryFile("w+") as err:
        stdin.write(json.dumps(request))
        stdin.flush()
        stdin.seek(0)
        try:
            child = subprocess.Popen([str(python), "-I", str(script)], stdin=stdin, stdout=out, stderr=err,
                                     env=env, text=True, start_new_session=True)
        except OSError as exc:
            return Outcome(False, failure_code, f"{script.name} could not be started: {type(exc).__name__}")
        timed_out = False
        try:
            child.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _kill_group(child.pid)
            child.wait()
        if timed_out:
            return Outcome(False, PREPROCESSING_TIMEOUT, f"{script.name} exceeded {timeout_s} s and was stopped")
        out.seek(0)
        proc = subprocess.CompletedProcess(child.args, child.returncode, out.read(), "")
    if proc.returncode < 0:
        sig = -proc.returncode
        code = PREPROCESSING_RESOURCE_FAILURE if sig == signal.SIGKILL else failure_code
        return Outcome(False, code, f"{script.name} was terminated by signal {sig}")
    # Only a line carrying the runner's marker is a result; any other stdout text is ignored.
    results = [line[len(RESULT_MARKER):] for line in proc.stdout.splitlines() if line.startswith(RESULT_MARKER)]
    try:
        payload = json.loads(results[-1]) if results else None
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return Outcome(False, failure_code, f"{script.name} produced no result (exit {proc.returncode})")
    if proc.returncode != 0 or payload.get("ok") is not True:
        # The runner's message can carry server paths; it is logged, and only its type reaches the record.
        error = str(payload.get("error", "unknown"))
        logger.warning("dicom_tool_failed", extra={"script": script.name, "error": error[:500]})
        return Outcome(False, failure_code, f"{script.name} failed ({error.split(':', 1)[0][:60]})")
    return Outcome(True, result=payload)


def _kill_group(pgid: int) -> None:
    """SIGKILL every process left in a runner's process group; a missing group is fine."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _orthonormal(matrix: np.ndarray, tolerance: float) -> bool:
    rot = matrix[:3, :3]
    return (
        matrix.shape == (4, 4)
        and bool(np.all(np.isfinite(matrix)))
        and np.allclose(matrix[3], [0, 0, 0, 1])
        and np.allclose(rot.T @ rot, np.eye(3), atol=tolerance)
        and float(np.linalg.det(rot)) > 0
    )


def rotation_degrees(matrix: np.ndarray) -> float:
    cos = np.clip((np.trace(matrix[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


class PreprocessingEngine:
    """Registration and skull stripping for one study, each in its own subprocess."""

    def __init__(self, toolchain: Toolchain):
        self.toolchain = toolchain

    def disk_ok(self, work: Path) -> bool:
        # The work folder may not exist yet; measure the volume it will be created on.
        probe = Path(work)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return shutil.disk_usage(probe).free >= QA_BOUNDS["min_free_disk_bytes"]

    def register(self, native: dict[str, Path], work: Path) -> Outcome:
        if not self.disk_ok(work):
            return Outcome(False, PREPROCESSING_RESOURCE_FAILURE, "not enough free disk space for registration")
        reg_dir = work / "registration"
        reg_dir.mkdir(parents=True, exist_ok=False)
        outcome = _run(
            self.toolchain.registration_python, REGISTER_RUNNER,
            {"atlas": str(self.toolchain.atlas), "inputs": {k: str(v) for k, v in native.items()},
             "work_dir": str(reg_dir), "threads": self.toolchain.threads},
            self.toolchain.timeout_s, self.toolchain.threads, REGISTRATION_FAILURE,
        )
        if not outcome.ok:
            return outcome
        return self._check_registration(outcome.result)

    def _check_registration(self, result: dict) -> Outcome:
        checks: dict = {}
        tol = QA_BOUNDS["rotation_orthonormality_tolerance"]
        if result.get("atlas_sha256") != PINNED_ATLAS_SHA256:
            return Outcome(False, REGISTRATION_FAILURE, "the runner used an atlas other than the pinned one", result)
        if result.get("versions", {}).get("picsl-greedy") != PINNED_TOOL_VERSIONS["picsl-greedy"]:
            return Outcome(False, REGISTRATION_FAILURE, "the registration tool version differs from its pin", result)
        if result.get("matrix_frame") != "RAS" or result.get("transform_direction") != "fixed_to_moving":
            return Outcome(False, REGISTRATION_FAILURE, "the transform convention was not declared as RAS fixed-to-moving", result)
        for name, info in (result.get("matrices") or {}).items():
            matrix = np.asarray(info.get("matrix"), dtype=np.float64)
            proper = matrix.shape == (4, 4) and _orthonormal(matrix, tol)
            checks[f"rigid_{name}"] = proper
            if not proper:
                return Outcome(False, REGISTRATION_FAILURE, f"the {name} transform is not a proper rigid transform", result, checks)
            checks[f"rotation_deg_{name}"] = round(rotation_degrees(matrix), 3)
        if set(result.get("matrices") or {}) != {"t1", "t1ce", "t2", "flair"}:
            return Outcome(False, REGISTRATION_FAILURE, "registration did not return all four transforms", result, checks)
        for name, info in (result.get("outputs") or {}).items():
            if tuple(info.get("shape", ())) != ATLAS_SHAPE:
                return Outcome(False, REGISTRATION_FAILURE, f"the registered {name} is not on the SRI24 grid", result, checks)
        metrics = result.get("metrics") or {}
        nmi = metrics.get("nmi_t1ce_vs_atlas")
        checks["nmi_t1ce_vs_atlas"] = nmi
        floor = self.toolchain.nmi_t1ce_floor() if hasattr(self.toolchain, "nmi_t1ce_floor") \
            else QA_BOUNDS["nmi_t1ce_vs_atlas_min"]
        checks["nmi_t1ce_vs_atlas_floor"] = floor
        if not isinstance(nmi, (int, float)) or not np.isfinite(nmi) or nmi < floor:
            return Outcome(False, REGISTRATION_QUALITY_FAILURE,
                           "T1ce-to-atlas similarity after registration is below the proposed safety bound", result, checks)
        for m in ("t1", "t2", "flair"):
            value = metrics.get(f"nmi_{m}_vs_t1ce")
            checks[f"nmi_{m}_vs_t1ce"] = value
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value < QA_BOUNDS["nmi_modality_vs_t1ce_min"]:
                return Outcome(False, REGISTRATION_QUALITY_FAILURE,
                               f"{m}-to-T1ce similarity after registration is below the proposed safety bound", result, checks)
        return Outcome(True, result=result, checks=checks)

    def skull_strip(self, t1ce_atlas: Path, work: Path) -> Outcome:
        if not self.disk_ok(work):
            return Outcome(False, PREPROCESSING_RESOURCE_FAILURE, "not enough free disk space for skull stripping")
        ss_dir = work / "skull_strip"
        ss_dir.mkdir(parents=True, exist_ok=False)
        outcome = _run(
            self.toolchain.skullstrip_python, SKULLSTRIP_RUNNER,
            {"image": str(t1ce_atlas), "params_dir": str(self.toolchain.hdbet_params),
             "out_mask": str(ss_dir / "brain_mask.nii.gz"), "work_dir": str(ss_dir), "device": self.toolchain.device},
            self.toolchain.timeout_s, self.toolchain.threads, SKULL_STRIPPING_FAILURE,
        )
        if not outcome.ok:
            return outcome
        result = outcome.result
        if result.get("weights_sha256") != PINNED_HDBET_SHA256:
            return Outcome(False, SKULL_STRIPPING_FAILURE, "the runner used weights other than the pinned ones", result)
        if result.get("versions", {}).get("hd-bet") != PINNED_TOOL_VERSIONS["hd-bet"]:
            return Outcome(False, SKULL_STRIPPING_FAILURE, "the skull-strip tool version differs from its pin", result)
        return Outcome(True, result=result)

    @staticmethod
    def check_mask(mask: np.ndarray, t1ce: np.ndarray) -> Outcome:
        """Plausibility of a binary brain mask on the 1 mm SRI24 grid (1 voxel = 1 mm^3)."""
        from scipy import ndimage

        checks: dict = {}
        if mask.shape != ATLAS_SHAPE or t1ce.shape != ATLAS_SHAPE:
            return Outcome(False, SKULL_STRIPPING_FAILURE, "the brain mask is not on the SRI24 grid", checks=checks)
        binary = mask > 0
        volume_ml = float(binary.sum()) / 1000.0
        checks["brain_volume_ml"] = round(volume_ml, 1)
        if volume_ml == 0:
            return Outcome(False, SKULL_STRIPPING_FAILURE, "the brain mask is empty", checks=checks)
        if not QA_BOUNDS["brain_volume_ml_min"] <= volume_ml <= QA_BOUNDS["brain_volume_ml_max"]:
            return Outcome(False, SKULL_STRIPPING_FAILURE,
                           "the brain-mask volume is outside the proposed plausibility bounds", checks=checks)
        edge = np.zeros_like(binary)
        edge[[0, -1], :, :] = edge[:, [0, -1], :] = edge[:, :, [0, -1]] = True
        checks["touches_grid_edge"] = bool((binary & edge).any())
        if checks["touches_grid_edge"]:
            return Outcome(False, SKULL_STRIPPING_FAILURE, "the brain mask reaches the edge of the grid", checks=checks)
        labels, n = ndimage.label(binary)
        largest = int(np.bincount(labels.ravel())[1:].max()) if n else 0
        checks["components"] = int(n)
        checks["largest_component_fraction"] = round(largest / float(binary.sum()), 4)
        if checks["largest_component_fraction"] < QA_BOUNDS["mask_largest_component_fraction_min"]:
            return Outcome(False, SKULL_STRIPPING_FAILURE, "the brain mask is fragmented", checks=checks)
        inside = float((binary & (t1ce > 0)).sum()) / float(binary.sum())
        checks["inside_head_fraction"] = round(inside, 4)
        if inside < QA_BOUNDS["mask_inside_head_fraction_min"]:
            return Outcome(False, SKULL_STRIPPING_FAILURE, "the brain mask extends outside the registered head", checks=checks)
        return Outcome(True, checks=checks)
