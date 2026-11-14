"""Input similarity scores prepared model inputs and nothing else."""

from __future__ import annotations

import numpy as np
import pytest

from app.dicom.similarity import PreparedInputs, run_similarity, similarity_allows_inference


def _volumes() -> dict[str, np.ndarray]:
    values = np.zeros((4, 4, 4), dtype=np.float32)
    values[1:3, 1:3, 1:3] = 40
    return {name: values.copy() for name in ("t1", "t1ce", "t2", "flair")}


def test_raw_pixels_are_rejected() -> None:
    with pytest.raises(TypeError):
        run_similarity(_volumes())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreparedInputs(volumes=_volumes(), checksums={"t1": "a"}, source="dicom_pixels")


def test_prepared_inputs_are_scored_without_becoming_a_pass() -> None:
    prepared = PreparedInputs(
        volumes=_volumes(),
        checksums={"t1": "a", "t1ce": "b", "t2": "c", "flair": "d"},
    )
    result = run_similarity(prepared)
    assert result["source"] == "preprocessed_model_inputs"
    assert result["treated_as_pass"] is False
    assert result["input_checksums"]["flair"] == "d"
    assert result["status"] in {
        "below_reference",
        "within_reference",
        "above_reference",
        "not_available",
    }
    if result["status"] == "not_available":
        assert similarity_allows_inference(result) is False
        assert result["reason_code"] == "failed_input_similarity_check"


def test_advisory_status_is_not_relabelled() -> None:
    caution = {
        "status": "below_reference",
        "source": "preprocessed_model_inputs",
        "treated_as_pass": False,
        "input_checksums": {"t1": "a", "t1ce": "b", "t2": "c", "flair": "d"},
    }
    assert similarity_allows_inference(caution) is True
    caution["treated_as_pass"] = True
    assert similarity_allows_inference(caution) is False
    assert similarity_allows_inference({"status": "not_run", "source": None, "treated_as_pass": False}) is False
    assert (
        similarity_allows_inference(
            {
                "status": "not_available",
                "source": "preprocessed_model_inputs",
                "treated_as_pass": False,
                "input_checksums": {"t1": "a", "t1ce": "b", "t2": "c", "flair": "d"},
            }
        )
        is False
    )
