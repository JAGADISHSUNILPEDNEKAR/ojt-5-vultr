"""Reader-corrected segmentations.

A radiologist will not sign off on a contour they cannot change, so this accepts
a corrected mask. Four rules keep a correction from ever being mistaken for model
output:

* **The model's mask is never overwritten.** A correction is written beside it,
  and both stay readable. They are different claims.
* **A correction must be the same geometry as the mask it corrects.** Different
  shape, affine or spacing means it is a mask of something else, and it is
  refused rather than resampled — this application resamples nothing, anywhere.
* **It records what it was corrected from.** The base mask's SHA-256 is stored, so
  a correction cannot be silently re-attributed to a different run of the case.
* **No prediction is recomputed from it.** The grade and the tumour type were
  produced from the model's own mask; re-running them on a human-corrected mask
  would be a different inference that never happened. Measurements *are*
  recomputed, and reported beside the originals rather than replacing them.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
from sqlalchemy.orm import Session

from app.core.constants import AFFINE_ATOL, AFFINE_RTOL, BRATS_SEG_LABELS, ErrorCode
from app.core.errors import AppError
from app.db.models import ResultRecord, SegmentationCorrectionRecord
from app.schemas.results import MeasurementsInfo
from app.services.measurement_service import MeasurementService
from app.services.provenance import sha256_file

logger = logging.getLogger(__name__)

CORRECTION_FILENAME = "segmentation_corrected.nii.gz"

# Stated on every corrected result. The client renders it rather than its own
# wording, so the two cannot drift.
CORRECTION_NOTE = (
    "This segmentation was corrected by a reader. The model's own output is kept "
    "unchanged beside it and both remain available. Volumes below are recomputed "
    "from the corrected mask; the WHO grade and the tumour type on this result "
    "are NOT recomputed — they were produced from the model's mask, and running "
    "them on a corrected mask would be a different inference that has not been "
    "performed."
)


class CorrectionService:
    """Stores and reads reader corrections, scoped to one account's results."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        self.session = session
        self.owner_id = owner_id

    def validate_against_base(
        self, corrected_path: Path, base_path: Path
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load both masks, refusing a correction that is not the same geometry.

        Returns ``(base_voxels, corrected_voxels)``.
        """
        try:
            base_image = nib.load(str(base_path))
            corrected_image = nib.load(str(corrected_path))
        except Exception as error:  # noqa: BLE001 - any unreadable file is one error
            raise AppError(
                ErrorCode.INVALID_NIFTI,
                "The uploaded correction could not be read as a NIfTI volume.",
                status_code=400,
            ) from error

        if corrected_image.ndim != 3:
            raise AppError(
                ErrorCode.INVALID_DIMENSION,
                "A corrected segmentation must be a 3D volume.",
                status_code=400,
            )

        if tuple(corrected_image.shape) != tuple(base_image.shape):
            raise AppError(
                ErrorCode.SHAPE_MISMATCH,
                "The correction's shape "
                f"{tuple(int(v) for v in corrected_image.shape)} does not match the "
                f"segmentation it corrects {tuple(int(v) for v in base_image.shape)}. "
                "A correction must be on the same grid; this application resamples "
                "nothing.",
                status_code=400,
            )

        if not np.allclose(
            corrected_image.affine, base_image.affine, rtol=AFFINE_RTOL, atol=AFFINE_ATOL
        ):
            raise AppError(
                ErrorCode.AFFINE_MISMATCH,
                "The correction's affine does not match the segmentation it "
                "corrects, so the two are not in the same space.",
                status_code=400,
            )

        corrected = np.asanyarray(corrected_image.dataobj)
        present = set(np.unique(corrected).astype(int).tolist())
        unexpected = sorted(present - BRATS_SEG_LABELS)
        if unexpected:
            raise AppError(
                ErrorCode.INVALID_SEGMENTATION_LABEL,
                f"The correction contains labels {unexpected} outside the BraTS set "
                f"{sorted(BRATS_SEG_LABELS)}.",
                status_code=400,
            )

        return np.asanyarray(base_image.dataobj), corrected

    def diff(self, base: np.ndarray, corrected: np.ndarray) -> dict[str, int]:
        """How the correction differs from the mask it was made from.

        Three distinct kinds of edit, because "voxels changed" alone would not
        distinguish adding tumour from relabelling one sub-region as another.
        """
        base_fg = base > 0
        corrected_fg = corrected > 0
        return {
            "voxels_added": int(np.count_nonzero(corrected_fg & ~base_fg)),
            "voxels_removed": int(np.count_nonzero(base_fg & ~corrected_fg)),
            "voxels_relabelled": int(
                np.count_nonzero(base_fg & corrected_fg & (base != corrected))
            ),
        }

    def measurements_for(
        self, corrected: np.ndarray, base_image_path: Path
    ) -> MeasurementsInfo:
        """Volumes and extents of the corrected mask, on the same geometry."""
        image = nib.load(str(base_image_path))
        spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
        return MeasurementService().compute_measurements(
            segmentation=corrected,
            spacing=spacing,
            is_synthetic=False,
            description="Recomputed from a reader-corrected segmentation.",
            affine=image.affine,
        )

    def record_correction(
        self,
        *,
        result: ResultRecord,
        stored_relpath: str,
        corrected_path: Path,
        base_sha256: str | None,
        diff: dict[str, int],
        measurements: MeasurementsInfo,
        note: str | None,
    ) -> SegmentationCorrectionRecord:
        """Store or replace the correction for this result."""
        record = result.correction
        if record is None:
            record = SegmentationCorrectionRecord(
                result_id=result.result_id, user_id=self.owner_id
            )
            self.session.add(record)

        record.stored_relpath = stored_relpath
        record.sha256 = sha256_file(corrected_path)
        record.base_segmentation_sha256 = base_sha256
        record.voxels_added = diff["voxels_added"]
        record.voxels_removed = diff["voxels_removed"]
        record.voxels_relabelled = diff["voxels_relabelled"]
        record.note = note
        record.measurements_json = measurements.model_dump_json()
        self.session.flush()
        logger.info(
            "segmentation_corrected",
            extra={"result_id": result.result_id, **diff},
        )
        return record

    @staticmethod
    def stored_measurements(
        record: SegmentationCorrectionRecord,
    ) -> MeasurementsInfo | None:
        """The corrected mask's measurements, or None if unreadable."""
        if not record.measurements_json:
            return None
        try:
            return MeasurementsInfo.model_validate(json.loads(record.measurements_json))
        except Exception:  # noqa: BLE001 - a malformed record yields no numbers
            logger.warning(
                "correction_measurements_unparsable",
                extra={"result_id": record.result_id},
            )
            return None
