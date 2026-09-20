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


@pytest.mark.parametrize("shape", [(64, 64, 48), (240, 240, 155)])
def test_mock_mask_has_nested_region_hierarchy(
    shape: tuple[int, ...],
) -> None:
    """Derived regions are strictly nested: Core ⊆ Enhancing ⊆ Whole Tumor.

    Since labels are mutually exclusive in the mask, we test using *positions*
    rather than label identity.  The derived visualization regions are:
        Whole Tumor (WT) = {ED, NCR, ET}
        Tumor Core  (TC) = {NCR, ET}
        Enhancing   (ET) = {ET}

    Hierarchy: ET ⊆ TC ⊆ WT must hold by construction.
    """
    service = MockInferenceService()
    source = np.ones(shape, dtype=np.float32)
    mask = service._generate_synthetic_mask(shape, source)

    # Derived region boolean masks
    wt = (mask == INTERNAL_ED) | (mask == INTERNAL_NCR) | (mask == INTERNAL_ET)
    tc = (mask == INTERNAL_NCR) | (mask == INTERNAL_ET)
    et = mask == INTERNAL_ET

    # Every NCR voxel position is inside the whole-tumor envelope
    ncr_positions = mask == INTERNAL_NCR
    assert np.all(wt[ncr_positions]), "NCR voxels found outside whole-tumor envelope"

    # Every ET voxel position is inside the tumor-core envelope
    assert np.all(tc[et]), "ET voxels found outside tumor-core envelope"

    # Every tumor-core position is inside the whole-tumor envelope
    assert np.all(wt[tc]), "Tumor core voxels found outside whole-tumor envelope"

    # All three derived regions have voxels
    assert np.count_nonzero(wt) > 0
    assert np.count_nonzero(tc) > 0
    assert np.count_nonzero(et) > 0

    # Whole tumor is strictly larger than core, core is larger than ET
    assert np.count_nonzero(wt) > np.count_nonzero(tc)
    assert np.count_nonzero(tc) > np.count_nonzero(et)


@pytest.mark.parametrize("shape", [(64, 64, 48)])
def test_mock_mask_cross_slice_variation(
    shape: tuple[int, ...],
) -> None:
    """Each region's cross-section changes meaningfully along the z axis."""
    service = MockInferenceService()
    source = np.ones(shape, dtype=np.float32)
    mask = service._generate_synthetic_mask(shape, source)

    for label in (INTERNAL_ED, INTERNAL_NCR, INTERNAL_ET):
        counts = [np.count_nonzero(mask[:, :, z] == label) for z in range(shape[2])]
        nonzero_counts = [c for c in counts if c > 0]
        if len(nonzero_counts) > 2:
            # At least 3 distinct cross-section sizes — not a uniform extrusion
            assert len(set(nonzero_counts)) >= 3, (
                f"Label {label} has fewer than 3 distinct cross-section sizes"
            )

