"""Input-similarity after preprocessing, never on raw DICOM pixels.

The check itself is ``app.validation.input_domain.assess``. Its statuses are
unchanged. ``not_available`` is not a pass. ``below_reference`` stays a
caution and does not, by itself, refuse a NIfTI job. On this path the check
is not invoked unless the preprocessing contract has already passed, so a
refused study records ``not_run`` rather than a reused raw-pixel score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.dicom.contract import (
    ADVISORY_SIMILARITY_STATUSES,
    INPUT_SIMILARITY_FAILED,
    MODALITY_ORDER,
)
from app.validation.input_domain import assess


@dataclass
class PreparedInputs:
    """The four model-input volumes, after geometry, and only those volumes."""

    volumes: dict[str, np.ndarray]
    checksums: dict[str, str]
    source: str = "preprocessed_model_inputs"

    def __post_init__(self) -> None:
        if self.source != "preprocessed_model_inputs":
            raise ValueError("input similarity refuses pixels that are not preprocessed model inputs")
        if tuple(self.volumes) != MODALITY_ORDER and set(self.volumes) != set(MODALITY_ORDER):
            raise ValueError("input similarity requires the four model inputs")
        for name in MODALITY_ORDER:
            if name not in self.checksums:
                raise ValueError("each model input needs the checksum of the array that will be scored")


def similarity_not_run(detail: str) -> dict:
    return {
        "status": "not_run",
        "mean_bulk_fraction": None,
        "per_modality_bulk_fraction": {},
        "input_checksums": {},
        "source": None,
        "treated_as_pass": False,
        "detail": detail,
        "reason_code": None,
    }


def run_similarity(prepared: PreparedInputs) -> dict:
    """Score ``prepared`` volumes. A dict of raw pixels is not accepted."""
    if not isinstance(prepared, PreparedInputs):
        raise TypeError("input similarity accepts PreparedInputs, not raw DICOM pixels")
    assessment = assess({name: prepared.volumes[name] for name in MODALITY_ORDER})
    payload = assessment.as_dict()
    payload["input_checksums"] = {name: prepared.checksums[name] for name in MODALITY_ORDER}
    payload["source"] = prepared.source
    payload["treated_as_pass"] = False
    if payload["status"] == "not_available":
        payload["reason_code"] = INPUT_SIMILARITY_FAILED
    elif payload["status"] not in ADVISORY_SIMILARITY_STATUSES:
        payload["reason_code"] = INPUT_SIMILARITY_FAILED
    else:
        payload["reason_code"] = None
    return payload


def similarity_allows_inference(result: dict) -> bool:
    """Advisory statuses are recorded. They are not relabelled as a pass.

    ``not_run`` and ``not_available`` do not allow inference. ``below_reference``
    does, because that is the existing check's decision: a caution, not a refusal.
    """
    if result.get("treated_as_pass") is True:
        return False
    if result.get("source") != "preprocessed_model_inputs":
        return False
    if result.get("status") not in ADVISORY_SIMILARITY_STATUSES:
        return False
    checksums = result.get("input_checksums") or {}
    return set(checksums) == set(MODALITY_ORDER)
