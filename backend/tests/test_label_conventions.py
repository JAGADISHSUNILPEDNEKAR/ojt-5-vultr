"""The three BraTS label numberings, and the lines between them.

BraTS 2021 numbers enhancing tumour 4; BraTS 2023 — which is what BraTS-Africa
(BraTS-SSA) ships — numbers it 3; BraTS 2024 post-treatment numbers it 3 and
puts a resection cavity at 4, so 4 is tumour in one release and a surgical void
in another. All three are accepted on upload, exactly one is used internally,
and a mask that cannot be placed in any is refused rather than guessed at.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.core.constants import (
    LABEL_CONVENTION_2021,
    LABEL_CONVENTION_2023,
    LABEL_CONVENTION_2024,
    canonical_brats_mask,
    detect_label_convention,
)
from app.core.errors import AppError
from app.validation.nifti import inspect_nifti
from tests.conftest import write_nifti


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ([0, 1, 2, 4], LABEL_CONVENTION_2021),
        ([0, 4], LABEL_CONVENTION_2021),
        ([0, 1, 2, 3], LABEL_CONVENTION_2023),
        ([0, 3], LABEL_CONVENTION_2023),
        # Shared between the conventions, which agree on these labels.
        ([0, 1, 2], LABEL_CONVENTION_2021),
        ([0], LABEL_CONVENTION_2021),
        # 3 and 4 together: only the 2024 post-treatment release uses both,
        # where 3 is enhancing tumour and 4 the resection cavity.
        ([0, 1, 2, 3, 4], LABEL_CONVENTION_2024),
        ([0, 3, 4], LABEL_CONVENTION_2024),
        # A number outside every release places in none of them.
        ([0, 1, 7], None),
        ([0, -1], None),
        ([0, 3, 4, 5], None),
    ],
)
def test_detect_label_convention(labels: list[int], expected: str | None) -> None:
    assert detect_label_convention(labels) == expected


def test_canonical_mask_rewrites_only_the_2023_enhancing_label() -> None:
    mask = np.array([0, 1, 2, 3], dtype=np.int16)

    out, convention = canonical_brats_mask(mask)

    assert convention == LABEL_CONVENTION_2023
    assert out.tolist() == [0, 1, 2, 4]
    assert mask.tolist() == [0, 1, 2, 3], "the caller's array must not be touched"


def test_canonical_mask_leaves_a_2021_mask_alone() -> None:
    mask = np.array([0, 1, 2, 4], dtype=np.int16)

    out, convention = canonical_brats_mask(mask)

    assert convention == LABEL_CONVENTION_2021
    assert out.tolist() == [0, 1, 2, 4]


def test_canonical_mask_reads_a_2024_mask_as_et_3_and_cavity_4() -> None:
    """The cavity goes to background, and must not swallow the ET it neighbours."""
    mask = np.array([0, 1, 2, 3, 4], dtype=np.int16)

    out, convention = canonical_brats_mask(mask)

    assert convention == LABEL_CONVENTION_2024
    assert out.tolist() == [0, 1, 2, 4, 0]
    assert mask.tolist() == [0, 1, 2, 3, 4], "the caller's array must not be touched"


def test_canonical_mask_invents_no_mapping_for_an_unrecognised_set() -> None:
    mask = np.array([0, 3, 7], dtype=np.int16)

    out, convention = canonical_brats_mask(mask)

    assert convention is None
    assert out.tolist() == [0, 3, 7]


def _seg(path: Path, labels: list[int]) -> Path:
    volume = np.zeros((4, 4, 4), dtype=np.int16)
    flat = volume.reshape(-1)
    for index, label in enumerate(labels):
        flat[index] = label
    return write_nifti(path, data=volume)


def test_inspect_reports_the_convention_of_a_2023_segmentation(tmp_path: Path) -> None:
    info = inspect_nifti(_seg(tmp_path / "seg.nii.gz", [1, 2, 3]), is_segmentation=True)

    assert info.label_convention == LABEL_CONVENTION_2023
    assert info.unique_labels == [0, 1, 2, 3]
    assert any("BraTS 2023" in warning for warning in info.warnings)


def test_inspect_does_not_warn_about_a_canonical_segmentation(tmp_path: Path) -> None:
    info = inspect_nifti(_seg(tmp_path / "seg.nii.gz", [1, 2, 4]), is_segmentation=True)

    assert info.label_convention == LABEL_CONVENTION_2021
    assert not any("BraTS 2023" in warning for warning in info.warnings)


def test_inspect_reports_the_convention_of_a_2024_segmentation(tmp_path: Path) -> None:
    """A mask carrying 3 and 4 is the post-treatment release, not a refusal."""
    info = inspect_nifti(_seg(tmp_path / "seg.nii.gz", [1, 2, 3, 4]), is_segmentation=True)

    assert info.label_convention == LABEL_CONVENTION_2024
    assert info.unique_labels == [0, 1, 2, 3, 4]
    assert any("resection cavity" in warning for warning in info.warnings)


def test_inspect_refuses_a_label_outside_every_release(tmp_path: Path) -> None:
    with pytest.raises(AppError) as raised:
        inspect_nifti(_seg(tmp_path / "seg.nii.gz", [1, 2, 3, 4, 5]), is_segmentation=True)

    assert raised.value.error == "INVALID_SEGMENTATION_LABEL"
    assert "[5]" in raised.value.detail


def test_a_modality_volume_is_never_given_a_convention(tmp_path: Path) -> None:
    info = inspect_nifti(write_nifti(tmp_path / "t1.nii.gz"), is_segmentation=False)

    assert info.label_convention is None
    assert info.unique_labels is None
