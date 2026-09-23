"""Result provenance: what is recorded for every inference, and how it is judged.

Recording (`collect_provenance`) answers "which exact MRI inputs and which
exact model produced this segmentation?" — SHA-256 of the four stored input
volumes and of the written segmentation, alongside the case/job identity. The
model identity (`inference_source`, `model_version`, `checkpoint_id`) is
already written by the inference service itself.

Assessment (`assess_provenance`) is the single authority on whether a stored
result may be presented as a real model prediction. It never infers
provenance from the mere existence of a segmentation file: a result is
`verified_real` only when its metadata positively says so and is internally
consistent, `synthetic` only when it positively says so, and `invalid` in
every other case (missing, malformed, unknown, or contradictory metadata).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from app.core.constants import ALLOWED_NIFTI_EXTENSIONS, REQUIRED_MODALITIES

ProvenanceStatus = Literal["verified_real", "synthetic", "invalid"]

REAL_SOURCE = "pytorch"
SYNTHETIC_SOURCE = "mock"
KNOWN_SOURCES = frozenset({REAL_SOURCE, SYNTHETIC_SOURCE})

_CHUNK = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_file(input_dir: Path, modality: str) -> Path:
    for extension in ALLOWED_NIFTI_EXTENSIONS:
        candidate = input_dir / f"{modality}{extension}"
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"Input modality '{modality}' is missing; provenance cannot be recorded.")


def collect_provenance(
    *,
    case_id: str,
    job_id: str,
    input_dir: Path,
    segmentation_path: Path,
) -> dict[str, Any]:
    """Hashes and identity to merge into a result's metadata at job time."""
    return {
        "case_id": case_id,
        "job_id": job_id,
        "input_sha256": {
            modality: sha256_file(_input_file(input_dir, modality))
            for modality in REQUIRED_MODALITIES
        },
        "segmentation_sha256": sha256_file(segmentation_path),
    }


def assess_provenance(
    metadata: dict[str, Any],
    *,
    record_case_id: str,
    record_job_id: str,
    segmentation_available: bool,
) -> tuple[ProvenanceStatus, list[str]]:
    """Classify a stored result. Returns (status, human-readable issues)."""
    issues: list[str] = []

    source = metadata.get("inference_source")
    synthetic = metadata.get("synthetic")

    if not isinstance(source, str) or not source:
        issues.append("inference_source is missing.")
    elif source not in KNOWN_SOURCES:
        issues.append(f"inference_source {source!r} is not a recognised backend.")

    if not isinstance(synthetic, bool):
        issues.append("synthetic flag is missing or not a boolean.")

    if not segmentation_available:
        issues.append("The segmentation artifact for this result does not exist.")

    if not metadata.get("segmentation_sha256"):
        issues.append(
            "No segmentation integrity hash was recorded (legacy result); the "
            "segmentation file cannot be tied to this job."
        )
    if not isinstance(metadata.get("input_sha256"), dict):
        issues.append("Input MRI hashes were not recorded.")

    recorded_case = metadata.get("case_id")
    recorded_job = metadata.get("job_id")
    if recorded_case is not None and recorded_case != record_case_id:
        issues.append("Recorded case_id does not match the result record.")
    if recorded_job is not None and recorded_job != record_job_id:
        issues.append("Recorded job_id does not match the result record.")

    if source == REAL_SOURCE:
        if synthetic is True:
            issues.append("inference_source is pytorch but the result is marked synthetic.")
        if not metadata.get("model_version"):
            issues.append("model_version is missing for a real inference result.")
        if not metadata.get("checkpoint_id"):
            issues.append("checkpoint_id is missing for a real inference result.")
        if metadata.get("checkpoint_is_synthetic_fixture"):
            issues.append(
                "The checkpoint is a randomly initialised synthetic fixture, "
                "not the trained model."
            )
    elif source == SYNTHETIC_SOURCE and synthetic is False:
        issues.append("inference_source is mock but the result is not marked synthetic.")

    if issues:
        return "invalid", issues
    if source == REAL_SOURCE and synthetic is False:
        return "verified_real", []
    return "synthetic", []
