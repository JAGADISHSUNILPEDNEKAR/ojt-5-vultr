"""Test-time augmentation passes for H3's TTA disagreement and TC-volume signals (tta_transforms, tta_passes; DD-12 Set A).

The register's transforms, fixed and never drawn at random:
{identity, sagittal flip} x {none, gamma 0.8, gamma 1.25, shift +0.1}, eight passes, the identity first.
- Each intensity transform acts with the same value on all four channels of the cropped, z-scored input. Gamma acts on each
  channel's own min-max rescaling, exactly as the training augmentation does (`ml.train.data.augment_gamma`), with a fixed
  gamma in place of a drawn one.
- The flip is along the sagittal axis only, the one the training augmentation flips. It is inverted by flipping the softmax
  back, in the cropped space, before the argmax and the connected-component filter.
- Every pass then goes through predict_case's own post-processing (`inference.labels_from_probabilities`), so the identity
  pass equals `predict_case` exactly. Segmentation metrics come from the identity pass only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.eval.inference import labels_from_probabilities, make_gaussian_weight_kernel, sliding_window_infer
from ml.train import recipe

SAGITTAL_IMAGE_AXIS = 1 + recipe.PREPROCESSING.sagittal_axis_index  # image arrays are (channels, D, H, W)
INTENSITY_TRANSFORMS = (("none", None), ("gamma", 0.8), ("gamma", 1.25), ("shift", 0.1))
GAMMA_EPS = 1e-7  # augment_gamma's own guard against a constant channel


@dataclass(frozen=True)
class TTAPass:
    flip: bool
    kind: str
    value: float | None

    @property
    def pass_id(self) -> str:
        return f"{'flip' if self.flip else 'id'}_{self.kind}{'' if self.value is None else self.value}"


PASSES = tuple(TTAPass(flip, kind, value) for flip in (False, True) for kind, value in INTENSITY_TRANSFORMS)
IDENTITY = PASSES[0]
# Q4's budget rule may fix 4 passes instead of 8: the H3 specification's P = 4, {identity, sagittal flip} x {none, gamma 0.8} (Set A)
PASSES_4 = tuple(TTAPass(flip, kind, value) for flip in (False, True) for kind, value in (("none", None), ("gamma", 0.8)))
REGISTERED_PASS_SETS = {8: PASSES, 4: PASSES_4}


def fixed_gamma(channel: np.ndarray, gamma: float) -> np.ndarray:
    """augment_gamma with a fixed gamma: rescale the channel to [0, 1] by its own min and max, raise, map back."""
    c_min, c_max = channel.min(), channel.max()
    span = max(c_max - c_min, GAMMA_EPS)
    unit = np.clip((channel - c_min) / span, 0, 1)
    return np.power(unit, gamma) * span + c_min


def transform_image(image: np.ndarray, tta_pass: TTAPass) -> np.ndarray:
    """The pass's input: a new array; the caller's image is never changed."""
    if tta_pass not in PASSES:
        raise ValueError(f"not a registered TTA pass: {tta_pass}")
    out = np.array(image, dtype=np.float32, copy=True)
    if tta_pass.kind == "gamma":
        for c in range(out.shape[0]):
            out[c] = fixed_gamma(out[c], tta_pass.value)
    elif tta_pass.kind == "shift":
        out = out + np.float32(tta_pass.value)
    if tta_pass.flip:
        out = np.ascontiguousarray(np.flip(out, axis=SAGITTAL_IMAGE_AXIS))
    return out


def predict_pass(preprocessed: dict, model, tta_pass: TTAPass, *, device, patch_size=recipe.PATCH.selected_size,
                 overlap: float = recipe.PATCH.sliding_window_overlap, return_probs: bool = False):
    """One pass: transform, infer, flip the softmax back if the pass flipped, then predict_case's post-processing."""
    prob_map = sliding_window_infer(transform_image(preprocessed["image"], tta_pass), model, device=device, patch_size=patch_size,
                                    overlap=overlap, weight_kernel_fn=make_gaussian_weight_kernel)
    if tta_pass.flip:
        prob_map = np.ascontiguousarray(np.flip(prob_map, axis=SAGITTAL_IMAGE_AXIS))
    return labels_from_probabilities(prob_map, preprocessed, return_probs=return_probs)


def predict_passes(preprocessed: dict, model, *, device, passes=PASSES, patch_size=recipe.PATCH.selected_size,
                   overlap: float = recipe.PATCH.sliding_window_overlap) -> tuple[dict, np.ndarray]:
    """Every pass's raw labels on the original grid, keyed by pass_id, and the identity pass's softmax (for entropy).
    The identity pass must come first, so the metrics' prediction is computed before any augmented pass."""
    passes = tuple(passes)
    if not passes or passes[0] != IDENTITY or len(set(passes)) != len(passes) or not set(passes) <= set(PASSES):
        raise ValueError("passes must be distinct registered passes, the identity first")
    labels, identity_probs = {}, None
    for p in passes:
        if p == IDENTITY:
            labels[p.pass_id], identity_probs = predict_pass(preprocessed, model, p, device=device, patch_size=patch_size,
                                                             overlap=overlap, return_probs=True)
        else:
            labels[p.pass_id] = predict_pass(preprocessed, model, p, device=device, patch_size=patch_size, overlap=overlap)
    return labels, identity_probs
