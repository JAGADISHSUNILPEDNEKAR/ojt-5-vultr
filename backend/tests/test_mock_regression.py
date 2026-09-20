"""Regression coverage for the deterministic, non-clinical mock mask."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.constants import (
    INTERNAL_ED,
    INTERNAL_ET,
    INTERNAL_NCR,
)
from app.inference.mock import MockInferenceService


def _legacy_concentric_mask(shape: tuple[int, ...]) -> np.ndarray:
    """Former mock geometry, retained only to prevent a rings regression."""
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


@pytest.mark.parametrize("shape", [(30, 30, 20), (64, 64, 48), (240, 240, 155)])
def test_mock_mask_is_deterministic_multiregion_and_not_concentric(
    shape: tuple[int, ...],
) -> None:
    """The mock remains repeatable but can no longer recreate the ring shells."""
    service = MockInferenceService()
    source = np.ones(shape, dtype=np.float32)

    first = service._generate_synthetic_mask(shape, source)
    second = service._generate_synthetic_mask(shape, source)

    assert np.array_equal(first, second)
    assert set(np.unique(first)) == {0, INTERNAL_NCR, INTERNAL_ED, INTERNAL_ET}
    assert not np.array_equal(first, _legacy_concentric_mask(shape))

    # The foreground cross-section changes along z; it is an actual 3D volume,
    # not a stationary 2D overlay copied into every plane.
    foreground_per_slice = [np.count_nonzero(first[:, :, z]) for z in range(shape[2])]
    assert len(set(foreground_per_slice)) > 3


def test_mock_mask_is_clipped_to_reference_foreground() -> None:
    """Mock voxels do not extend into a reference image's zero background."""
    shape = (64, 64, 48)
    source = np.zeros(shape, dtype=np.float32)
    source[8:56, 7:59, 5:44] = 100.0

    mask = MockInferenceService()._generate_synthetic_mask(shape, source)

    assert np.all(mask[source == 0] == 0)
    assert np.count_nonzero(mask) > 0
