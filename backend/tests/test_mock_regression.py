"""Regression test verifying bitwise equality for MockInferenceService.

Validates that the memory-optimized slice-by-slice synthetic mask generator
produces outputs 100% bitwise identical to the original np.mgrid implementation
using np.array_equal(), across small, medium, and full BraTS (240, 240, 155) shapes.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.core.constants import (
    INTERNAL_ED,
    INTERNAL_ET,
    INTERNAL_NCR,
)
from app.inference.mock import MockInferenceService


def _reference_generate_synthetic_mask(shape: tuple[int, ...]) -> np.ndarray:
    """The original unoptimized 3D mgrid implementation preserved as test oracle."""
    mask = np.zeros(shape, dtype=np.int16)
    center = np.array([s / 2.0 for s in shape])

    radii_ed = np.array([s * 0.20 for s in shape])
    radii_ncr = np.array([s * 0.12 for s in shape])
    radii_et = np.array([s * 0.06 for s in shape])

    coords = np.mgrid[tuple(slice(0, s) for s in shape)]
    dist_sq = sum(
        ((coords[i] - center[i]) / max(radii_ed[i], 1e-6)) ** 2
        for i in range(len(shape))
    )
    mask[dist_sq <= 1.0] = INTERNAL_ED

    dist_ncr = sum(
        ((coords[i] - center[i]) / max(radii_ncr[i], 1e-6)) ** 2
        for i in range(len(shape))
    )
    mask[dist_ncr <= 1.0] = INTERNAL_NCR

    dist_et = sum(
        ((coords[i] - center[i]) / max(radii_et[i], 1e-6)) ** 2
        for i in range(len(shape))
    )
    mask[dist_et <= 1.0] = INTERNAL_ET

    return mask


@pytest.mark.parametrize(
    "shape",
    [
        (30, 30, 20),
        (64, 64, 48),
        (240, 240, 155),  # Standard BraTS volume shape
    ],
)
def test_mock_mask_generation_is_bitwise_identical_to_reference(
    shape: tuple[int, ...],
) -> None:
    """The optimized slice-by-slice mask generator must produce identical arrays."""
    service = MockInferenceService()
    new_mask = service._generate_synthetic_mask(shape)
    old_mask = _reference_generate_synthetic_mask(shape)

    assert np.array_equal(
        new_mask, old_mask
    ), f"Mask mismatch between reference and optimized generator for shape {shape}!"
