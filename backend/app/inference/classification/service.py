"""Real tumour-type classification against the trained ResNet-18.

This service is deliberately INDEPENDENT of the segmentation service. It
implements its own protocol (``ClassificationService``), loads its own
checkpoint, and is constructed by its own factory. Nothing in
``app/inference/brats/`` is imported, modified, or re-used, so the trained 3D
U-Net cannot be destabilised by anything here.

What it consumes, and why
-------------------------
The classifier was trained on 2D T1ce slices cropped to the tumour ROI. A
BraTS case is a 3D, four-modality volume, so this service adapts:

    case's t1ce volume  ──┐
                          ├─► axial slices at the largest tumour cross-sections
    THIS job's           ─┘        │
    segmentation mask              ▼
                          ROI crop (identical geometry to training)
                                   │
                                   ▼
                          ResNet-18, per slice
                                   │
                                   ▼
                       mean probability over slices
                                   │
                                   ▼
                       tumour type + confidence

The ROI comes from the segmentation produced for THIS job, so every
prediction is traceable to the uploaded MRI. There is no path through this
module that produces a label without reading the patient's own t1ce voxels.

Domain note recorded on every result
------------------------------------
The training data is non-skull-stripped clinical MRI at 0.49 mm in-plane; a
BraTS case is skull-stripped at 1.0 mm. Cropping to the tumour ROI removes
the skull from both domains, which is what makes the transfer tenable, but
the gap is real and is reported in ``warnings`` rather than hidden.
"""

from __future__ import annotations

import gc
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch

from app.core.constants import ALLOWED_NIFTI_EXTENSIONS
from app.inference.classification.checkpoint import (
    ClassifierCheckpointError,
    ClassifierCheckpointInfo,
    load_classifier_checkpoint,
)
from app.inference.classification.config import (
    ARCHITECTURE_DESCRIPTION,
    CLASS_DESCRIPTIONS,
    CLASS_DISPLAY_NAMES,
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
    PREPROCESSING_DESCRIPTION,
    PREPROCESSING_VERSION,
    SOURCE_MODALITY,
    TASKS_NOT_IMPLEMENTED,
    ClassificationConfig,
    classifier_compat_fingerprint,
)
from app.inference.classification.model import build_classifier, count_parameters
from app.inference.classification.preprocessing import RoiError, build_roi_input

logger = logging.getLogger(__name__)

DOMAIN_SHIFT_WARNING = (
    "The classifier was trained on non-skull-stripped clinical T1ce slices "
    "(0.49 mm in-plane); this case is skull-stripped BraTS-format data at "
    "1.0 mm. Cropping to the tumour ROI removes the skull from both, but the "
    "acquisition domains still differ and the confidence should be read with "
    "that in mind."
)

BRATS_DOMAIN_WARNING = (
    "BraTS cases are gliomas by construction. A non-glioma prediction on "
    "BraTS-format input is more likely to reflect the acquisition-domain gap "
    "than a genuine meningioma or pituitary tumour."
)


class ClassificationError(RuntimeError):
    """This case could not be classified. Never fails the segmentation job."""


class NoTumourRegionError(ClassificationError):
    """The segmentation holds no tumour region, so there is nothing to classify."""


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
        raise ClassifierCheckpointError(
            f"CLASSIFIER_DEVICE={preference!r} requests CUDA but torch reports no "
            f"CUDA device on this host."
        )
    return torch.device(normalized)


def axial_slice_axis(affine: np.ndarray) -> int:
    """Index of the axis that stacks axial slices, read from the affine.

    The application never reorients uploads, so the axial axis cannot be
    assumed to be 2. ``aff2axcodes`` names each axis; the one labelled S or I
    is the superior-inferior axis, and slices perpendicular to it are axial.
    """
    codes = nib.orientations.aff2axcodes(affine)
    for index, code in enumerate(codes):
        if code in ("S", "I"):
            return index
    raise ClassificationError(
        f"Could not identify the axial axis from orientation {codes}."
    )


class TumourTypeClassificationService:
    """Trained ResNet-18 tumour-type classification for a segmented case."""

    classifier_source = "pytorch"
    synthetic = False

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        device_preference: str = "auto",
        model_version: str | None = None,
        strict_fingerprint: bool = True,
        allow_synthetic_fixture: bool = False,
        config: ClassificationConfig | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device_preference = device_preference
        self.config = config or CLASSIFICATION_CONFIG
        self.strict_fingerprint = strict_fingerprint
        # Test-suite escape hatch only; the factory never sets it. See
        # load_classifier_checkpoint.
        self.allow_synthetic_fixture = allow_synthetic_fixture
        self._configured_model_version = model_version

        self._device: torch.device | None = None
        self._model: torch.nn.Module | None = None
        self._info: ClassifierCheckpointInfo | None = None
        self._parameter_count: int | None = None
        self._load_seconds: float | None = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Build the network and load the checkpoint once, at startup."""
        started = time.perf_counter()
        device = resolve_device(self.device_preference)
        model = build_classifier(self.config.model)
        info = load_classifier_checkpoint(
            self.checkpoint_path,
            model,
            self.config,
            device=device,
            strict_fingerprint=self.strict_fingerprint,
            allow_synthetic_fixture=self.allow_synthetic_fixture,
        )
        model.to(device)
        model.eval()

        self._device = device
        self._model = model
        self._info = info
        self._parameter_count = count_parameters(model)
        self._load_seconds = time.perf_counter() - started

        logger.info(
            "classifier_model_loaded",
            extra={
                "classifier_source": self.classifier_source,
                "device": str(device),
                "checkpoint_id": info.sha256_12,
                "parameters": self._parameter_count,
                "model_version": self.model_version,
                "load_seconds": round(self._load_seconds, 3),
            },
        )

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> torch.device | None:
        return self._device

    @property
    def checkpoint_id(self) -> str | None:
        return self._info.sha256_12 if self._info else None

    @property
    def model_version(self) -> str | None:
        if self._configured_model_version:
            return self._configured_model_version
        if self._info is None:
            return None
        return self._info.model_version or f"tumour-type-{self._info.sha256_12}"

    def describe(self) -> dict[str, Any]:
        """Provenance for GET /model/info. Contains only measured values."""
        info = self._info
        described: dict[str, Any] = {
            "classifier_source": self.classifier_source,
            "model_loaded": self.model_loaded,
            "model_version": self.model_version,
            "checkpoint_id": self.checkpoint_id,
            "architecture": ARCHITECTURE_DESCRIPTION,
            "task": "tumour type (3-way): meningioma / glioma / pituitary",
            "class_keys": list(CLASS_KEYS),
            "class_labels": [CLASS_DISPLAY_NAMES[k] for k in CLASS_KEYS],
            "who_grade": "not_implemented",
            "benign_malignant": "not_implemented",
            "source_modality": SOURCE_MODALITY,
            "input_shape": [self.config.model.in_channels, self.config.roi.input_size,
                            self.config.roi.input_size],
            "preprocessing": PREPROCESSING_DESCRIPTION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "top_k_slices": self.config.inference.top_k_slices,
            "device": str(self._device) if self._device else None,
            "parameters": self._parameter_count,
            "service_compat_fingerprint": classifier_compat_fingerprint(self.config),
        }
        if self._load_seconds is not None:
            described["model_load_seconds"] = round(self._load_seconds, 3)
        if info is not None:
            described["checkpoint"] = {
                "format": info.format,
                "size_bytes": info.size_bytes,
                "epoch": info.epoch,
                "saved_at": info.saved_at,
                "compat_fingerprint": info.compat_fingerprint,
                "fingerprint_verified": info.fingerprint_verified,
                "dataset_version": info.dataset_version,
                "dataset_doi": info.dataset_doi,
                "dataset_license": info.dataset_license,
                "label_mapping_version": info.label_mapping_version,
                "best_val_macro_f1": info.best_val_macro_f1,
            }
            described["validation_metrics"] = info.val_metrics
            described["held_out_test_metrics"] = info.test_metrics
            described["held_out_test_metrics_by_patient"] = info.test_metrics_by_patient
        return described

    # ── Inference ────────────────────────────────────────────────────────────

    def classify(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
    ) -> dict[str, Any]:
        """Classify one segmented case.

        Raises ``NoTumourRegionError`` when the segmentation is empty and
        ``ClassificationError`` for any other failure. The caller treats both
        as non-fatal: segmentation results stay fully available.
        """
        if self._model is None or self._device is None:
            raise ClassificationError(
                "classify() was called before the classifier checkpoint was "
                "loaded. Call load() during application startup."
            )

        started = time.perf_counter()
        modality_path = self._resolve_modality(case_dir, case_id)

        image_volume, image_affine = self._load_canonical(modality_path, "t1ce")
        seg_volume, _ = self._load_canonical(Path(segmentation_path), "segmentation")

        if image_volume.shape != seg_volume.shape:
            raise ClassificationError(
                f"The t1ce volume {image_volume.shape} and the segmentation "
                f"{seg_volume.shape} do not share a shape, so no ROI can be "
                f"located."
            )

        tumour_mask = seg_volume > 0
        if not tumour_mask.any():
            raise NoTumourRegionError(
                "The segmentation for this case contains no tumour voxels, so "
                "there is no region to classify."
            )

        axis = axial_slice_axis(image_affine)
        inputs, slice_indices, per_slice_pixels = self._build_slice_inputs(
            image_volume, tumour_mask, axis
        )
        if not inputs:
            raise NoTumourRegionError(
                f"No axial slice holds at least "
                f"{self.config.inference.min_tumour_pixels_per_slice} tumour "
                f"voxels, so no reliable ROI could be cropped."
            )

        batch = torch.from_numpy(np.stack(inputs)).to(self._device)
        with torch.no_grad():
            logits = self._model(batch)
            per_slice_probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()

        del batch
        self._release_device_memory()

        mean_probabilities = per_slice_probabilities.mean(axis=0)
        # Guard against a degenerate distribution rather than reporting a
        # confidence derived from something that is not a distribution.
        total = float(mean_probabilities.sum())
        if not np.isfinite(total) or total <= 0:
            raise ClassificationError(
                "The classifier produced a non-finite probability distribution "
                "for this case."
            )
        mean_probabilities = mean_probabilities / total

        best_index = int(np.argmax(mean_probabilities))
        best_key = CLASS_KEYS[best_index]
        elapsed = time.perf_counter() - started

        warnings = [DOMAIN_SHIFT_WARNING, BRATS_DOMAIN_WARNING]
        if len(inputs) < self.config.inference.top_k_slices:
            warnings.append(
                f"Only {len(inputs)} eligible slice(s) were available; the "
                f"configured aggregation uses up to "
                f"{self.config.inference.top_k_slices}."
            )

        result: dict[str, Any] = {
            "status": "completed",
            "prediction": {
                "class_key": best_key,
                "label": CLASS_DISPLAY_NAMES[best_key],
                "confidence": float(mean_probabilities[best_index]),
                "description": CLASS_DESCRIPTIONS[best_key],
                "probabilities": [
                    {
                        "class_key": key,
                        "label": CLASS_DISPLAY_NAMES[key],
                        "probability": float(mean_probabilities[index]),
                    }
                    for index, key in enumerate(CLASS_KEYS)
                ],
            },
            "provenance": self._provenance(
                slice_indices=slice_indices,
                elapsed=elapsed,
            ),
            # Stated on EVERY result, including successful ones. A client must
            # never be able to read the absence of a grade field as "grade
            # unknown" when the truth is "this dataset has no grade labels".
            "who_grade": {
                "status": "not_implemented",
                "reason": TASKS_NOT_IMPLEMENTED["who_grade"],
            },
            "benign_malignant": {
                "status": "not_implemented",
                "reason": TASKS_NOT_IMPLEMENTED["benign_malignant"],
            },
            "warnings": warnings,
            "per_slice": [
                {
                    "slice_index": int(slice_index),
                    "tumour_pixels": int(pixels),
                    "probabilities": {
                        key: float(per_slice_probabilities[position][index])
                        for index, key in enumerate(CLASS_KEYS)
                    },
                }
                for position, (slice_index, pixels) in enumerate(
                    zip(slice_indices, per_slice_pixels)
                )
            ],
        }

        logger.info(
            "classification_completed",
            extra={
                "case_id": case_id,
                "class_key": best_key,
                "confidence": round(float(mean_probabilities[best_index]), 4),
                "slices_used": len(inputs),
                "seconds": round(elapsed, 3),
            },
        )
        if self._device is None or self._device.type == "cpu":
            gc.collect()
        return result

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _resolve_modality(self, case_dir: Path, case_id: str) -> Path:
        for extension in ALLOWED_NIFTI_EXTENSIONS:
            candidate = Path(case_dir) / f"{SOURCE_MODALITY}{extension}"
            if candidate.is_file():
                return candidate
        raise ClassificationError(
            f"The classifier reads the {SOURCE_MODALITY.upper()} modality, which "
            f"is not present in the case directory. Case: {case_id}"
        )

    def _load_canonical(self, path: Path, what: str) -> tuple[np.ndarray, np.ndarray]:
        """Load a NIfTI into closest-canonical (RAS) orientation.

        Reorienting here — and only here — lets the classifier assume a fixed
        anatomical convention without the application reorienting anything it
        stores or exports. The segmentation artefact on disk is untouched.
        """
        try:
            image = nib.as_closest_canonical(nib.load(str(path)))
            data = np.asanyarray(image.dataobj)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            raise ClassificationError(
                f"The {what} volume could not be read for classification: {exc}"
            ) from exc
        if data.ndim != 3:
            raise ClassificationError(
                f"The {what} volume is {data.ndim}D; classification needs a 3D volume."
            )
        return data, image.affine

    def _build_slice_inputs(
        self,
        image_volume: np.ndarray,
        tumour_mask: np.ndarray,
        axis: int,
    ) -> tuple[list[np.ndarray], list[int], list[int]]:
        """Top-K axial slices by tumour area, as network inputs.

        Slices are chosen by tumour cross-sectional area because that is
        where the tumour is best characterised; a slice clipping the very
        edge of the lesion carries almost no type information.
        """
        inference_config = self.config.inference
        areas = tumour_mask.sum(axis=tuple(i for i in range(3) if i != axis))
        eligible = np.flatnonzero(areas >= inference_config.min_tumour_pixels_per_slice)
        if eligible.size == 0:
            return [], [], []

        ordered = eligible[np.argsort(areas[eligible])[::-1]]
        chosen = ordered[: inference_config.top_k_slices]

        inputs: list[np.ndarray] = []
        used: list[int] = []
        pixels: list[int] = []
        for index in chosen:
            image_slice = np.take(image_volume, int(index), axis=axis)
            mask_slice = np.take(tumour_mask, int(index), axis=axis)
            # Canonical RAS leaves the in-plane axes as (R, A). Transposing and
            # flipping puts anterior at the top and right on the left, the
            # conventional neuro-radiological display the training slices use.
            image_2d = np.ascontiguousarray(np.flipud(image_slice.T).astype(np.float32))
            mask_2d = np.ascontiguousarray(np.flipud(mask_slice.T).astype(np.uint8))
            try:
                inputs.append(build_roi_input(image_2d, mask_2d, self.config.roi))
            except RoiError:
                continue
            used.append(int(index))
            pixels.append(int(areas[index]))
        return inputs, used, pixels

    def _provenance(self, *, slice_indices: list[int], elapsed: float) -> dict[str, Any]:
        info = self._info
        return {
            "model_version": self.model_version,
            "checkpoint_id": self.checkpoint_id,
            "dataset_version": info.dataset_version if info else None,
            "dataset_doi": info.dataset_doi if info else None,
            "dataset_license": info.dataset_license if info else None,
            "preprocessing_version": info.preprocessing_version if info else PREPROCESSING_VERSION,
            "label_mapping_version": info.label_mapping_version if info else None,
            "architecture": ARCHITECTURE_DESCRIPTION,
            "source_modality": SOURCE_MODALITY,
            "slices_used": len(slice_indices),
            "slice_indices": slice_indices,
            "roi_source": "segmentation produced by this job's 3D U-Net inference",
            "inference_seconds": round(elapsed, 3),
            "inference_timestamp": datetime.now(timezone.utc).isoformat(),
            "device": str(self._device) if self._device else None,
            "synthetic_fixture": bool(info.synthetic_fixture) if info else False,
            # PATIENT level, deliberately. The product classifies a case by
            # aggregating several slices, so the patient-level figure is the
            # one that describes what this pipeline does; quoting the
            # slice-level number here would let a secondary metric stand in
            # for the primary one on screen. The slice figure is carried
            # alongside, named, for anyone who wants it.
            "held_out_test_macro_f1": (
                info.test_metrics_by_patient.get("macro_f1")
                if info and isinstance(info.test_metrics_by_patient, dict)
                else None
            ),
            "held_out_test_macro_f1_level": (
                "patient"
                if info and isinstance(info.test_metrics_by_patient, dict)
                else None
            ),
            "held_out_test_macro_f1_slice_level": (
                info.test_metrics.get("macro_f1")
                if info and isinstance(info.test_metrics, dict)
                else None
            ),
        }

    def _release_device_memory(self) -> None:
        if self._device is not None and self._device.type == "cuda":
            torch.cuda.empty_cache()
        elif self._device is not None and self._device.type == "mps":
            if hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
