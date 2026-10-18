"""The legacy training recipe, held fixed across arms (draft §III-A; RRD MR-10).

Values are those the legacy run actually used, transcribed from the Kaggle
export's `config.json` (SHA-256 `LEGACY_CONFIG_SHA256`; checked by
`tests/test_train_model.py` when PAPER_RESULTS_ROOT is set). The notebook's
dataclass defaults differ (200 epochs, early-stopping patience 50) and are not
the recipe.

Two legacy settings are deliberately absent, because protocol decisions replace
them: the epoch count (30 in the legacy run; `epoch_budget`, D2, UNRESOLVED) and
early stopping (patience 10; replaced by S6, the final epoch for every arm).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

LEGACY_CONFIG_SHA256 = "00bb8dcd491a8588e21bde671a9b3518870ae04078f73f9b78e989d1422f88c3"
LEGACY_CHECKPOINT_SHA256 = "bba425f88b6312df2a003fc9b620f4efa016cd923b273ae7fcb2fba32b4f9fbf"  # models/best_model.pth, epoch 28
LEGACY_PARAMETER_COUNT = 18_774_756


@dataclass(frozen=True)
class ModelConfig:
    """Notebook §2.2 `ModelConfig`; every field enters the compatibility fingerprint."""

    in_channels: int = 4  # T1, T1ce, T2, FLAIR
    num_classes: int = 4  # background, NCR, ED, ET
    num_stages: int = 5
    base_channels: int = 32
    max_channels: int = 320
    norm: str = "instance"
    activation: str = "leaky_relu"
    negative_slope: float = 0.01
    downsample_mode: str = "strided_conv"
    upsample_mode: str = "transposed_conv"


@dataclass(frozen=True)
class PreprocessingConfig:
    """Notebook §8.2 `PreprocessingConfig`, with the values measured in the legacy run."""

    normalize_mode: str = "foreground_zscore_per_case"
    background_value: float = 0.0
    crop_to_foreground: bool = True
    crop_margin_voxels: int = 4
    canonical_orientation: tuple = ("L", "P", "S")
    orientation_uniform_across_dataset: bool = True
    sagittal_axis_index: int = 0


@dataclass(frozen=True)
class PatchRecipe:
    selected_size: tuple = (128, 128, 128)
    sliding_window_overlap: float = 0.5
    foreground_oversample_fraction: float = 0.66


@dataclass(frozen=True)
class AugmentationRecipe:
    """The baseline augmentation every arm keeps (notebook §10; legacy config.json)."""

    allowed_flip_axes: tuple = ("sagittal",)
    rotation_deg_range: tuple = (-15.0, 15.0)
    scale_range: tuple = (0.9, 1.1)
    intensity_shift_std: float = 0.10
    gamma_range: tuple = (0.7, 1.5)
    gaussian_noise_std: float = 0.05
    flip_probability: float = 0.5
    rotation_probability: float = 0.2
    scale_probability: float = 0.2
    intensity_shift_probability: float = 0.15
    gamma_probability: float = 0.15
    gaussian_noise_probability: float = 0.15


@dataclass(frozen=True)
class OptimRecipe:
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    lr_schedule: str = "polynomial"
    poly_lr_exponent: float = 0.9
    batch_size: int = 1
    grad_accum_steps: int = 4
    amp: bool = True
    grad_clip_norm: float = 12.0
    num_workers: int = 2


MODEL = ModelConfig()
PREPROCESSING = PreprocessingConfig()
PATCH = PatchRecipe()
AUGMENTATION = AugmentationRecipe()
OPTIM = OptimRecipe()


def compat_fingerprint(model: ModelConfig = MODEL, patch_selected_size: tuple = PATCH.selected_size,
                       preprocessing: PreprocessingConfig = PREPROCESSING) -> str:
    """Notebook §15.4 `checkpoint_compat_fingerprint`, byte-for-byte.

    Hashes what decides whether a checkpoint's weights fit: architecture, patch
    size and preprocessing convention. Training hyperparameters are excluded.
    """
    compat_subset = {
        "model": asdict(model),
        "patch_selected_size": patch_selected_size,
        "preprocessing": asdict(preprocessing),
    }
    return hashlib.sha256(json.dumps(compat_subset, sort_keys=True, default=str).encode()).hexdigest()[:12]


def as_dict() -> dict:
    """The full recipe, for run configurations and their hashes."""
    return {"model": asdict(MODEL), "preprocessing": asdict(PREPROCESSING), "patch": asdict(PATCH),
            "augmentation": asdict(AUGMENTATION), "optim": asdict(OPTIM),
            "source": {"legacy_config_sha256": LEGACY_CONFIG_SHA256}}
