"""Frozen training→inference contract for the tumour-type classifier.

This module is the single source of truth shared by BOTH sides of the
boundary: the offline training pipeline under ``training/classification/``
imports it directly (it is not transcribed, unlike the BraTS config, so the
two cannot drift), and the production service imports it to rebuild the exact
same network and preprocessing.

Anything that would silently invalidate a trained checkpoint lives here and is
hashed into ``classifier_compat_fingerprint``: the label mapping, the network
shape, and the ROI preprocessing geometry. Training hyperparameters
(optimiser, epochs, learning rate) are deliberately excluded — they may differ
between runs without invalidating the weights.

Dataset provenance
------------------
Cheng, Jun (2017). "brain tumor dataset". figshare. Dataset.
https://doi.org/10.6084/m9.figshare.1512427.v8 — CC BY 4.0.
3064 T1-weighted contrast-enhanced (T1ce) slices from 233 patients,
512x512 @ 0.49x0.49 mm, 6 mm slice thickness, 1 mm gap, acquired at Nanfang
Hospital (Guangzhou) and General Hospital, Tianjin Medical University,
2005-09 to 2010-10.

The dataset carries EXACTLY ONE label per image (``cjdata.label``): the tumour
type. It contains no WHO grade and no benign/malignant annotation, so this
module defines no grade and no malignancy mapping — see
``docs/Classification_Feature.md`` ("Tasks not implemented").
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# ── Label semantics (figshare README, cjdata.label) ──────────────────────────
# Fixed by the dataset, not a design choice. The network is trained on the
# contiguous indices; every exported prediction is reported by name.
DATASET_LABELS: dict[int, str] = {1: "meningioma", 2: "glioma", 3: "pituitary"}

# Model output index → canonical class key. Ordering is part of the contract:
# it is hashed into the fingerprint, so a checkpoint trained under a different
# ordering is refused rather than silently mislabelled.
CLASS_KEYS: tuple[str, ...] = ("meningioma", "glioma", "pituitary")
DATASET_LABEL_TO_INDEX: dict[int, int] = {1: 0, 2: 1, 3: 2}
INDEX_TO_DATASET_LABEL: dict[int, int] = {0: 1, 1: 2, 2: 3}

# Clinical display names. The UI renders these verbatim; it never invents a
# term the dataset does not support and never says "stage" or "cancer".
CLASS_DISPLAY_NAMES: dict[str, str] = {
    "meningioma": "Meningioma",
    "glioma": "Glioma",
    "pituitary": "Pituitary tumour",
}

# What each label means, for the report and the UI tooltip. Wording is
# descriptive of tumour origin — it makes no grade or malignancy claim,
# because the dataset supports neither.
CLASS_DESCRIPTIONS: dict[str, str] = {
    "meningioma": (
        "Extra-axial tumour arising from the meninges. The dataset provides no "
        "WHO grade, so no grade is predicted."
    ),
    "glioma": (
        "Intra-axial tumour of glial origin. The dataset does not distinguish "
        "low-grade from high-grade glioma, so no grade is predicted."
    ),
    "pituitary": (
        "Tumour of the pituitary region (sella turcica). The dataset provides "
        "no WHO grade, so no grade is predicted."
    ),
}

# The single MRI modality the classifier was trained on. The BraTS case
# carries four; only this one is fed to the classifier, and the service
# records which it used on every result.
SOURCE_MODALITY = "t1ce"


@dataclass(frozen=True)
class ClassifierRoiConfig:
    """ROI-crop geometry — identical at training and inference time.

    The classifier never sees a whole slice. Both sides crop to the tumour's
    bounding box expanded by ``context_factor`` and resample to
    ``input_size``. That is what makes a model trained on non-skull-stripped
    clinical slices applicable to a skull-stripped BraTS volume at all: the
    skull is outside the crop in both domains.

    ``context_factor`` is greater than 1 on purpose. Tumour type among these
    three classes is strongly cued by LOCATION (pituitary tumours are sellar,
    meningiomas extra-axial, gliomas intra-axial), so a crop tight to the
    tumour would discard the discriminative signal. The value below was
    selected empirically on the validation split — see
    ``training/classification/sweep_context.py``.
    """

    input_size: int = 128
    # Tumour bbox is squared, then scaled by this factor, then clamped to the
    # image. 1.0 would be a tight crop; larger admits surrounding anatomy.
    # 2.8 was selected on VALIDATION macro F1 over {1.4, 2.0, 2.8}
    # (0.9282 / 0.9381 / 0.9597). More context won, which is what the location
    # hypothesis predicts. No held-out test number was computed for any sweep
    # run, so the test split stayed untouched by this choice.
    context_factor: float = 2.8
    # Floor on the pre-resize crop side, in source pixels. Stops a tiny tumour
    # from being blown up from a handful of pixels into pure interpolation.
    min_crop_pixels: int = 32
    # Channel 0 is the normalised image, channel 1 the binary tumour mask.
    # The mask channel carries tumour shape, which is a real cue (meningiomas
    # are typically round/lobulated with a broad dural base).
    in_channels: int = 2
    # Robust intensity normalisation, applied to the crop only. Percentile
    # clipping then min-max to [0, 1] is domain-agnostic: it does not assume
    # the figshare uint16 clinical scale or the BraTS intensity range.
    clip_percentile_low: float = 0.5
    clip_percentile_high: float = 99.5


@dataclass(frozen=True)
class ClassifierModelConfig:
    """Network shape. Mirrored exactly by ``model.build_classifier``."""

    architecture: str = "resnet18"
    num_classes: int = 3
    in_channels: int = 2
    # ImageNet initialisation is used at TRAINING time only (233 patients is
    # far too few to train a ResNet from scratch). The production service
    # always builds the network with random weights and then loads the trained
    # state_dict over them, so inference never needs a torchvision download.
    pretrained_init: str = "imagenet-resnet18"
    dropout: float = 0.3


@dataclass(frozen=True)
class ClassifierInferenceConfig:
    """How a 3D BraTS case is reduced to classifier inputs.

    The training data is 2D, so inference must produce 2D inputs from the
    uploaded volume. It takes the axial slices with the largest tumour
    cross-section and averages the per-slice probabilities. Slice selection is
    driven by the segmentation mask produced for THIS case, so the
    classification is traceable to the uploaded MRI.
    """

    # Number of top-area axial slices aggregated per case.
    top_k_slices: int = 5
    # A slice is eligible only if it holds at least this many tumour voxels;
    # below that the ROI is mostly interpolation noise.
    min_tumour_pixels_per_slice: int = 30
    # Per-slice probabilities are averaged (not voted) so confidence reflects
    # agreement across slices rather than a hard majority.
    aggregation: str = "mean_probability"


@dataclass(frozen=True)
class ClassificationConfig:
    """The complete frozen contract."""

    roi: ClassifierRoiConfig = field(default_factory=ClassifierRoiConfig)
    model: ClassifierModelConfig = field(default_factory=ClassifierModelConfig)
    inference: ClassifierInferenceConfig = field(
        default_factory=ClassifierInferenceConfig
    )


CLASSIFICATION_CONFIG = ClassificationConfig()

# ── Versioning (production checkpoint requirements) ──────────────────────────
DATASET_VERSION = "figshare-1512427-v8"
DATASET_DOI = "10.6084/m9.figshare.1512427.v8"
DATASET_LICENSE = "CC BY 4.0"
PREPROCESSING_VERSION = "roi-t1ce-2ch-v1"
LABEL_MAPPING_VERSION = "cheng2015-3class-v1"


def classifier_compat_fingerprint(config: ClassificationConfig) -> str:
    """12-char SHA-256 over everything that would invalidate a checkpoint.

    Serialisation is pinned (``sort_keys=True``, ``default=str``) so the digest
    computed by the training script and the one computed by the service are
    byte-for-byte comparable.
    """
    compat_subset = {
        "class_keys": list(CLASS_KEYS),
        "label_mapping_version": LABEL_MAPPING_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "model": asdict(config.model),
        "roi": asdict(config.roi),
    }
    serialized = json.dumps(compat_subset, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()[:12]


EXPECTED_COMPAT_FINGERPRINT = classifier_compat_fingerprint(CLASSIFICATION_CONFIG)

ARCHITECTURE_DESCRIPTION = (
    "ResNet-18 (torchvision) adapted to a 2-channel input [normalised T1ce "
    "ROI crop, binary tumour mask] with a 3-way classification head and "
    "dropout 0.3. ImageNet initialisation at training time; the served "
    "checkpoint carries the fine-tuned weights."
)

PREPROCESSING_DESCRIPTION = (
    "Tumour-ROI crop: the tumour mask's bounding box is squared, scaled by "
    "2.8x for anatomical context, clamped to the image, cropped, and resampled "
    "to 128x128 (bilinear for the image, nearest for the mask). Intensities "
    "are clipped to the 0.5-99.5 percentile range of the crop and min-max "
    "scaled to [0, 1]. Identical at training and inference time."
)

#: Why THIS classifier produces neither task.
#:
#: Both strings are scoped to the tumour-type model on purpose. They used to
#: end "or displayed", which was a claim about the whole page rather than about
#: this model, and the page outgrew it: the WHO CNS grade panel below predicts
#: and displays a grade group from a separate model trained on UCSF-PDGM, and
#: derives a malignancy statement from it. Leaving the absolute wording in
#: place would have printed a flat contradiction a few hundred pixels above
#: both. What remains true, and is all these strings now claim, is that the
#: figshare dataset carries neither label and this classifier predicts neither.
TASKS_NOT_IMPLEMENTED = {
    "who_grade": (
        "NOT IMPLEMENTED BY THIS CLASSIFIER — the figshare dataset (DOI "
        f"{DATASET_DOI}) carries no WHO grade annotation, so the tumour-type "
        "model predicts no grade and infers none from tumour volume. The WHO "
        "CNS grade shown below this panel comes from a separate model trained "
        "on a different dataset."
    ),
    "benign_malignant": (
        "NOT IMPLEMENTED BY THIS CLASSIFIER — the figshare dataset carries no "
        "benign/malignant annotation, so no malignancy is predicted from "
        "tumour type. The benign/malignant line below this panel is not a "
        "prediction either: it is a WHO CNS 2021 definition applied to the "
        "predicted grade group."
    ),
}
