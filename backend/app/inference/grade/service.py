"""WHO CNS grade-group inference against the three frozen Phase 24 ResNet-18s.

This is a THIRD pipeline, independent of both the 3D U-Net and the tumour-type
classifier. It imports nothing from ``app/inference/brats/`` and nothing from
``app/inference/classification/``, so neither of those validated services can
be destabilised by anything here, and a WHO-grade failure can never take a
segmentation down with it.

What it consumes
----------------
The study the user uploaded and the segmentation this job's 3D U-Net produced
from it::

    case input/t1ce.nii.gz  ─┐
    case input/flair.nii.gz  ├─► canonical RAS
    case input/t2.nii.gz    ─┤
    case input/t1.nii.gz    ─┘   (loaded for cache parity; never an input)
                                      │
    THIS job's segmentation.nii.gz ───┤ whole-tumour mask = (segmentation > 0)
                                      ▼
                     one 1.75x tumour box per study, 128x128
                                      │
                     up to 20 axial slices, >= 32 tumour voxels
                                      ▼
                   [T1c, FLAIR, T2, mask], training-fitted standardisation
                                      │
                     3 frozen ResNet-18s, sigmoid per slice
                                      ▼
            mean over slices per model -> mean over models -> threshold 0.5
                                      ▼
                  WHO CNS Grade 4   or   WHO CNS Grade 2-3

There is no path through this module that produces a grade without reading
the patient's own T1c, FLAIR and T2 voxels and the segmentation of their own
study. There is no mock, no demo mask, no bundled fixture and no fallback
probability: when the model cannot run, the caller gets a status and a
message, never a number.

What it refuses to do
---------------------
Infer a grade from tumour volume, from the tumour-type classifier's answer,
from the BraTS compartment labels, or from anything other than its own
forward pass. The grade-defining findings under WHO CNS 2021 — necrosis and
microvascular proliferation — are close to what the BraTS necrotic and
enhancing labels mark, which is exactly why the mask reaching the network is
binary: ``(segmentation > 0)`` is identical whether a tumour is labelled
``{1}``, ``{2}`` or ``{1, 2, 4}``.
"""

from __future__ import annotations

import gc
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.core.constants import ALLOWED_NIFTI_EXTENSIONS
from app.inference.grade.checkpoint import (
    GradeCheckpointError,
    GradeCheckpointInfo,
    load_grade_checkpoint,
    sha256_file,
)
from app.inference.grade.config import (
    ARCHITECTURE_DESCRIPTION,
    CACHE_CHANNELS,
    CHANNEL_STATISTICS,
    CHANNEL_STATISTICS_SHA256,
    CHANNEL_TO_CASE_MODALITY,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_VERSION,
    DISCLAIMER,
    EXPERIMENT,
    GRADE_CONFIG,
    GRADE_GROUP_2_3,
    GRADE_GROUP_4,
    GRADE_GROUP_DESCRIPTION,
    GRADE_GROUP_DISPLAY,
    GRADE_2_3_SEPARATION,
    GRADING_EDITION,
    HELD_OUT_TEST_METRICS,
    LIMITATIONS,
    MODEL_INPUT_CHANNELS,
    PHASE,
    PREPROCESSING_DESCRIPTION,
    PREPROCESSING_VERSION,
    ROI_SOURCE_DESCRIPTION,
    TASK_DESCRIPTION,
    WHO_GRADE_MODEL_VERSION,
    GradeConfig,
    grade_compat_fingerprint,
    verify_channel_statistics,
)
from app.inference.grade.preprocessing import (
    GradePreprocessError,
    NoGradableTumourError,
    apply_channel_statistics,
    build_case_stack,
    model_input_from_stack,
)

logger = logging.getLogger(__name__)


class WhoGradeError(RuntimeError):
    """This study could not be graded. Never fails the segmentation job."""


class WhoGradeNotApplicableError(WhoGradeError):
    """There is no tumour region the locked pipeline can score."""


def resolve_device(preference: str) -> torch.device:
    """Resolve the configured preference. CPU is never reported as GPU."""
    normalized = (preference or "auto").strip().lower()
    if normalized in {"auto", ""}:
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise GradeCheckpointError(
            f"WHO_GRADE_DEVICE={preference!r} requests CUDA but torch reports "
            "no CUDA device on this host."
        )
    if normalized.startswith("mps") and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise GradeCheckpointError(
            f"WHO_GRADE_DEVICE={preference!r} requests Apple MPS but torch "
            "reports no MPS device on this host."
        )
    return torch.device(normalized)


class WhoGradeService:
    """The locked three-model WHO CNS grade ensemble, loaded once per process."""

    grade_source = "pytorch"
    synthetic = False

    def __init__(
        self,
        checkpoints: dict[int, Path],
        *,
        device_preference: str = "auto",
        config: GradeConfig | None = None,
        expected_sha256: dict[int, str] | None = None,
    ) -> None:
        """``expected_sha256`` overrides the locked digests for the test suite
        only. The factory never sets it; a test asserts that."""
        self.config = config or GRADE_CONFIG
        self.checkpoints = {int(seed): Path(p) for seed, p in checkpoints.items()}
        self.device_preference = device_preference
        self._expected_sha256 = expected_sha256

        self._device: torch.device | None = None
        self._models: list[tuple[int, torch.nn.Module]] = []
        self._infos: dict[int, GradeCheckpointInfo] = {}
        self._statistics_digest: str | None = None
        self._load_seconds: float | None = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Verify the assets and load all three models once, at startup.

        Nothing is lazy. A checkpoint that is missing, altered or not the lock
        must be visible at boot in ``/health`` and ``/model/info``, not on the
        first upload hours later.
        """
        started = time.perf_counter()

        # Fail closed before anything else: without the training-cohort
        # statistics the frozen weights would see a different input scale, and
        # there is deliberately no way to derive a substitute here.
        self._statistics_digest = verify_channel_statistics()

        seeds = tuple(self.config.ensemble.seeds)
        missing = [seed for seed in seeds if seed not in self.checkpoints]
        if missing:
            raise GradeCheckpointError(
                f"the locked ensemble needs all {len(seeds)} seeds {list(seeds)}; "
                f"no checkpoint is configured for {missing}. A partial ensemble "
                "is a different model and will not be served."
            )

        device = resolve_device(self.device_preference)
        loaded: list[tuple[int, torch.nn.Module]] = []
        infos: dict[int, GradeCheckpointInfo] = {}
        for seed in seeds:
            model, info = load_grade_checkpoint(
                self.checkpoints[seed],
                seed,
                self.config.model,
                device=device,
                expected_sha256=(self._expected_sha256 or {}).get(seed),
            )
            loaded.append((seed, model))
            infos[seed] = info

        self._device = device
        self._models = loaded
        self._infos = infos
        self._load_seconds = time.perf_counter() - started

        logger.info(
            "who_grade_models_loaded",
            extra={
                "model_version": WHO_GRADE_MODEL_VERSION,
                "ensemble_size": len(loaded),
                "seeds": list(seeds),
                "roi_context_factor": self.config.roi.context_factor,
                "epoch": self.config.ensemble.epoch,
                "threshold": self.config.ensemble.threshold,
                "channel_statistics_sha256": self._statistics_digest,
                "checkpoint_sha256": {s: i.sha256 for s, i in infos.items()},
                "device": str(device),
                "load_seconds": round(self._load_seconds, 3),
            },
        )

    @property
    def available(self) -> bool:
        return len(self._models) == len(self.config.ensemble.seeds) and bool(self._models)

    @property
    def model_loaded(self) -> bool:
        return self.available

    @property
    def model_version(self) -> str:
        return WHO_GRADE_MODEL_VERSION

    @property
    def device(self) -> torch.device | None:
        return self._device

    @property
    def ensemble_size(self) -> int:
        return len(self._models)

    def describe(self) -> dict[str, Any]:
        """Provenance for GET /model/info. Only measured values.

        Checkpoint identity is reported as the 12-char prefix, matching the
        existing ``checkpoint_id`` convention. The full digests are in the
        startup log, where they are an audit record rather than something a
        public client needs.
        """
        described: dict[str, Any] = {
            "grade_source": self.grade_source,
            "model_loaded": self.model_loaded,
            "model_version": WHO_GRADE_MODEL_VERSION,
            "task": TASK_DESCRIPTION,
            "grade_groups": [
                GRADE_GROUP_DISPLAY[GRADE_GROUP_4],
                GRADE_GROUP_DISPLAY[GRADE_GROUP_2_3],
            ],
            "architecture": ARCHITECTURE_DESCRIPTION,
            "preprocessing": PREPROCESSING_DESCRIPTION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "input_channels": list(MODEL_INPUT_CHANNELS),
            "input_shape": [
                self.config.model.in_channels,
                self.config.roi.input_size,
                self.config.roi.input_size,
            ],
            "roi_context_factor": self.config.roi.context_factor,
            "max_slices": self.config.roi.max_slices,
            "min_tumour_pixels_per_slice": self.config.roi.min_tumour_pixels_per_slice,
            "epoch": self.config.ensemble.epoch,
            "ensemble_size": self.ensemble_size,
            "seeds": list(self.config.ensemble.seeds),
            "threshold": self.config.ensemble.threshold,
            "slice_aggregation": self.config.ensemble.slice_aggregation,
            "ensemble_aggregation": self.config.ensemble.ensemble_aggregation,
            "checkpoint_ids": {
                str(seed): info.sha256_12 for seed, info in sorted(self._infos.items())
            },
            "channel_statistics_id": CHANNEL_STATISTICS_SHA256[:12],
            "channel_statistics_fitted_on": (
                f"{CHANNEL_STATISTICS['n_train_patients']} training patients"
            ),
            "dataset_version": DATASET_VERSION,
            "dataset_doi": DATASET_DOI,
            "dataset_license": DATASET_LICENSE,
            "grading_edition": GRADING_EDITION,
            "phase": PHASE,
            "experiment": EXPERIMENT,
            "held_out_test_metrics": dict(HELD_OUT_TEST_METRICS),
            "grade_2_3_separation": dict(GRADE_2_3_SEPARATION),
            "limitations": list(LIMITATIONS),
            "device": str(self._device) if self._device else None,
            "parameters": (
                sum(info.parameters for info in self._infos.values()) or None
            ),
            "service_compat_fingerprint": grade_compat_fingerprint(self.config),
        }
        if self._load_seconds is not None:
            described["model_load_seconds"] = round(self._load_seconds, 3)
        return described

    # ── Inference ────────────────────────────────────────────────────────────

    def predict(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
    ) -> dict[str, Any]:
        """Grade one segmented study.

        Raises ``WhoGradeNotApplicableError`` when the segmentation holds no
        region the locked slice rule can use, and ``WhoGradeError`` for any
        other failure. The caller treats both as non-fatal: the segmentation,
        measurements, tumour type and viewer stay fully available.
        """
        if not self.available or self._device is None:
            raise WhoGradeError(
                "predict() was called before the WHO-grade checkpoints were "
                "loaded. Call load() during application startup."
            )

        started = time.perf_counter()
        paths = self._resolve_inputs(case_dir, segmentation_path, case_id)

        try:
            stacked, info = build_case_stack(paths, self.config.roi)
            model_input, kept = model_input_from_stack(stacked)
        except NoGradableTumourError as exc:
            raise WhoGradeNotApplicableError(str(exc)) from exc
        except GradePreprocessError as exc:
            raise WhoGradeError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            raise WhoGradeError(
                f"The study could not be prepared for WHO-grade inference: {exc}"
            ) from exc

        del stacked
        standardised = apply_channel_statistics(model_input, CHANNEL_STATISTICS)
        n_slices = int(standardised.shape[0])
        scored_slices = [int(info["slice_indices"][position]) for position in kept]
        dropped = len(info["slice_indices"]) - n_slices

        per_model: list[dict[str, Any]] = []
        probabilities: list[float] = []
        per_slice_by_seed: dict[int, np.ndarray] = {}
        for seed, model in self._models:
            slice_probabilities = self._score_slices(model, standardised)
            # Pre-registration section 11: the patient probability is the
            # arithmetic mean of the sigmoid outputs over that patient's valid
            # slices. Nothing is rounded, trimmed or weighted first.
            patient_probability = float(np.mean(slice_probabilities))
            per_slice_by_seed[seed] = slice_probabilities
            probabilities.append(patient_probability)
            per_model.append(
                {
                    "seed": int(seed),
                    "probability_grade_4": patient_probability,
                    "checkpoint_id": self._infos[seed].sha256_12,
                }
            )

        self._release_device_memory()

        # Pre-registration section 10: the primary model is the arithmetic
        # mean of the three seeds' patient PROBABILITIES. Not logits, not a
        # majority vote, and nothing is rounded before averaging.
        ensemble_probability = float(np.mean(np.asarray(probabilities, dtype=np.float64)))
        if not np.isfinite(ensemble_probability):
            raise WhoGradeError(
                "The WHO-grade ensemble produced a non-finite probability for "
                "this study."
            )

        threshold = float(self.config.ensemble.threshold)
        grade_group = GRADE_GROUP_4 if ensemble_probability >= threshold else GRADE_GROUP_2_3
        elapsed = time.perf_counter() - started

        warnings: list[str] = []
        if n_slices < self.config.roi.max_slices:
            warnings.append(
                f"{n_slices} axial slice(s) met the locked selection rule for "
                f"this study; the model aggregates up to "
                f"{self.config.roi.max_slices}. Fewer slices means the patient "
                "probability is averaged over less evidence."
            )
        if dropped:
            warnings.append(
                f"{dropped} selected slice(s) lost their tumour region when "
                "resampled to the model's input size and were excluded."
            )

        payload: dict[str, Any] = {
            "status": "completed",
            "classification": GRADE_GROUP_DISPLAY[grade_group],
            "grade_group": grade_group,
            "description": GRADE_GROUP_DESCRIPTION[grade_group],
            "probability_grade_4": ensemble_probability,
            "probability_grade_2_3": 1.0 - ensemble_probability,
            "threshold": threshold,
            "provenance": self._provenance(
                info=info,
                n_slices=n_slices,
                scored_slices=scored_slices,
                dropped=dropped,
                per_model=per_model,
                elapsed=elapsed,
            ),
            "disclaimer": DISCLAIMER,
            "limitations": list(LIMITATIONS),
            "warnings": warnings,
            # The per-slice figure is the ensemble mean for that slice: the
            # same three models averaged the same way, one slice at a time.
            # It is a diagnostic, not a second prediction.
            "per_slice": [
                {
                    "slice_index": index,
                    "probability_grade_4": float(
                        np.mean(
                            [per_slice_by_seed[seed][position] for seed, _ in self._models]
                        )
                    ),
                }
                for position, index in enumerate(scored_slices)
            ],
        }

        logger.info(
            "who_grade_completed",
            extra={
                "case_id": case_id,
                "model_version": WHO_GRADE_MODEL_VERSION,
                "grade_group": grade_group,
                "probability_grade_4": round(ensemble_probability, 6),
                "threshold": threshold,
                "roi_context_factor": self.config.roi.context_factor,
                "epoch": self.config.ensemble.epoch,
                "ensemble_size": self.ensemble_size,
                "valid_slices": n_slices,
                "dropped_slices": dropped,
                "channel_statistics_sha256": self._statistics_digest,
                "checkpoint_sha256": {
                    s: i.sha256 for s, i in sorted(self._infos.items())
                },
                "device": str(self._device),
                "seconds": round(elapsed, 3),
                "status": "completed",
            },
        )
        if self._device is None or self._device.type == "cpu":
            gc.collect()
        return payload

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _score_slices(self, model: torch.nn.Module, batch: np.ndarray) -> np.ndarray:
        """Sigmoid probabilities for every slice, in order, without gradients.

        ``eval()`` and ``no_grad()`` are set here rather than left to the
        caller: a forgotten ``eval()`` would let batch-norm update its running
        statistics from the uploaded study, which changes the frozen model.
        """
        model.eval()
        out: list[np.ndarray] = []
        size = int(self.config.ensemble.batch_size)
        with torch.no_grad():
            for start in range(0, batch.shape[0], size):
                chunk = torch.from_numpy(
                    np.ascontiguousarray(batch[start : start + size], dtype=np.float32)
                ).to(self._device)
                logits = model(chunk).reshape(-1)
                out.append(torch.sigmoid(logits).detach().cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def _resolve_inputs(
        self, case_dir: Path, segmentation_path: Path, case_id: str
    ) -> dict[str, Path]:
        """The five NIfTI files this study is graded from.

        The segmentation is the artifact THIS job wrote, handed in by the
        caller — it is never searched for, so a stale or another case's
        segmentation cannot be picked up by a glob.
        """
        segmentation = Path(segmentation_path)
        if not segmentation.is_file():
            raise WhoGradeError(
                "The segmentation produced for this study is not available, so "
                "no WHO grade can be computed."
            )
        paths: dict[str, Path] = {"segmentation": segmentation}
        case_dir = Path(case_dir)
        for channel in CACHE_CHANNELS:
            if channel == "mask":
                continue
            modality = CHANNEL_TO_CASE_MODALITY[channel]
            found = next(
                (
                    candidate
                    for extension in ALLOWED_NIFTI_EXTENSIONS
                    if (candidate := case_dir / f"{modality}{extension}").is_file()
                ),
                None,
            )
            if found is None:
                raise WhoGradeError(
                    f"The WHO-grade model reads the {modality.upper()} modality, "
                    f"which is not present for this study. Case: {case_id}"
                )
            paths[channel] = found
        return paths

    def _provenance(
        self,
        *,
        info: dict,
        n_slices: int,
        scored_slices: list[int],
        dropped: int,
        per_model: list[dict],
        elapsed: float,
    ) -> dict[str, Any]:
        return {
            "model_version": WHO_GRADE_MODEL_VERSION,
            "phase": PHASE,
            "experiment": EXPERIMENT,
            "architecture": ARCHITECTURE_DESCRIPTION,
            "task": TASK_DESCRIPTION,
            "grading_edition": GRADING_EDITION,
            "dataset_version": DATASET_VERSION,
            "dataset_doi": DATASET_DOI,
            "dataset_license": DATASET_LICENSE,
            "preprocessing": PREPROCESSING_DESCRIPTION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "input_channels": list(MODEL_INPUT_CHANNELS),
            "roi_context_factor": self.config.roi.context_factor,
            "roi_size": self.config.roi.input_size,
            "min_tumour_pixels_per_slice": self.config.roi.min_tumour_pixels_per_slice,
            "max_slices": self.config.roi.max_slices,
            "valid_slices": n_slices,
            "selected_slices": scored_slices,
            "dropped_slices": dropped,
            "tumour_voxels": info["tumour_voxels"],
            "roi_box": info["box"],
            "epoch": self.config.ensemble.epoch,
            "ensemble_size": self.ensemble_size,
            "seeds": [entry["seed"] for entry in per_model],
            "per_model": per_model,
            "slice_aggregation": self.config.ensemble.slice_aggregation,
            "ensemble_aggregation": self.config.ensemble.ensemble_aggregation,
            "threshold": self.config.ensemble.threshold,
            "checkpoint_ids": {
                str(seed): inf.sha256_12 for seed, inf in sorted(self._infos.items())
            },
            "channel_statistics_id": CHANNEL_STATISTICS_SHA256[:12],
            "channel_statistics_source": (
                f"fitted on {CHANNEL_STATISTICS['n_train_patients']} training "
                "patients; never recomputed from validation, test or uploaded data"
            ),
            "mask_source": ROI_SOURCE_DESCRIPTION,
            "compat_fingerprint": grade_compat_fingerprint(self.config),
            "held_out_test_metrics": dict(HELD_OUT_TEST_METRICS),
            "grade_2_3_separation": dict(GRADE_2_3_SEPARATION),
            "inference_seconds": round(elapsed, 3),
            "inference_timestamp": datetime.now(timezone.utc).isoformat(),
            "device": str(self._device) if self._device else None,
        }

    def _release_device_memory(self) -> None:
        if self._device is not None and self._device.type == "cuda":
            torch.cuda.empty_cache()
        elif self._device is not None and self._device.type == "mps":
            if hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()


__all__ = [
    "WhoGradeService",
    "WhoGradeError",
    "WhoGradeNotApplicableError",
    "resolve_device",
    "sha256_file",
]
