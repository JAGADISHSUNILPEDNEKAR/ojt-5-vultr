"""Case-level inference, ported verbatim from the training notebook (§16.1, §19.1–19.2, §20.1, §21.1).

The production pipeline, identity pass only: fp32; Gaussian-weighted sliding
window (128³ patches, overlap 0.5, σ = 0.125 × patch); argmax; connected-component
filter removing components under 50 voxels per internal label; internal label 3 →
BraTS 4; restoration from the foreground crop to the original grid. Nothing here
reads files: `ml.eval.evaluate` reads cases through the access guard.
"""

from __future__ import annotations

import contextlib
import itertools

import numpy as np
import torch
from scipy import ndimage as ndi

from ml.train import recipe

CC_MIN_VOXELS = 50
GAUSSIAN_SIGMA_SCALE = 0.125
RAW_LABELS = (0, 1, 2, 4)


@contextlib.contextmanager
def deterministic_inference():
    """Deterministic cuDNN (no autotuning) for the duration of an evaluation; the previous settings are restored on exit.

    Yields the flags in force, for the evaluation manifest. Inference is otherwise unchanged.
    """
    previous = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        yield {"cudnn_deterministic": True, "cudnn_benchmark": False}
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous


def make_uniform_weight_kernel(patch_size):
    return np.ones(patch_size, dtype=np.float32)


def make_gaussian_weight_kernel(patch_size, sigma_scale: float = GAUSSIAN_SIGMA_SCALE) -> np.ndarray:
    """Gaussian kernel peaked at the patch center, decaying toward edges (σ = sigma_scale × patch_dim)."""
    kernel = np.ones(patch_size, dtype=np.float32)
    for axis, dim in enumerate(patch_size):
        sigma = sigma_scale * dim
        center = (dim - 1) / 2.0
        coords = np.arange(dim, dtype=np.float32)
        gauss_1d = np.exp(-0.5 * ((coords - center) / sigma) ** 2)
        shape = [1] * len(patch_size)
        shape[axis] = dim
        kernel *= gauss_1d.reshape(shape)
    # Clip near-zero edges to a small floor so weight_map never hits exactly 0.
    kernel = np.clip(kernel, a_min=1e-4, a_max=None)
    return kernel.astype(np.float32)


def _compute_axis_starts(dim_size, patch_size, stride):
    if dim_size <= patch_size:
        return [0]
    starts = list(range(0, dim_size - patch_size + 1, stride))
    if starts[-1] != dim_size - patch_size:
        starts.append(dim_size - patch_size)  # flush the final tile to the far edge -- no coverage gap
    return starts


def iter_sliding_window_coords(spatial_shape, patch_size, overlap):
    stride = tuple(max(1, int(round(p * (1 - overlap)))) for p in patch_size)
    axis_starts = [_compute_axis_starts(d, p, s) for d, p, s in zip(spatial_shape, patch_size, stride)]
    for starts in itertools.product(*axis_starts):
        yield tuple(slice(s, s + p) for s, p in zip(starts, patch_size))


def pad_image_end_only(image: np.ndarray, min_size):
    """Pads only at the END of each spatial axis, so a plain crop restores the original geometry."""
    pads = [(0, max(m - dim, 0)) for dim, m in zip(image.shape[1:], min_size)]
    if all(p == (0, 0) for p in pads):
        return image
    return np.pad(image, [(0, 0)] + pads, mode="constant", constant_values=0.0)


def sliding_window_infer(image: np.ndarray, model, *, device, patch_size=recipe.PATCH.selected_size,
                         overlap: float = recipe.PATCH.sliding_window_overlap, num_classes: int = recipe.MODEL.num_classes,
                         weight_kernel_fn=make_uniform_weight_kernel) -> np.ndarray:
    """image: (C_in, D, H, W), already preprocessed. Returns prob_map (num_classes, D, H, W)
    at the ORIGINAL (unpadded) shape -- caller argmaxes."""
    original_shape = image.shape[1:]
    padded_image = pad_image_end_only(image, patch_size)
    padded_shape = padded_image.shape[1:]
    weight_kernel = weight_kernel_fn(patch_size)
    prob_map = np.zeros((num_classes, *padded_shape), dtype=np.float32)
    weight_map = np.zeros(padded_shape, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for coords in iter_sliding_window_coords(padded_shape, patch_size, overlap):
            patch_t = torch.from_numpy(padded_image[(slice(None),) + coords]).float().unsqueeze(0).to(device)
            probs = torch.softmax(model(patch_t), dim=1).squeeze(0).cpu().numpy()
            prob_map[(slice(None),) + coords] += probs * weight_kernel
            weight_map[coords] += weight_kernel

    assert (weight_map > 0).all(), "Sliding-window tiling left a zero-coverage voxel -- stride/edge bug."
    prob_map /= np.clip(weight_map, 1e-8, None)
    crop = tuple(slice(0, d) for d in original_shape)
    return prob_map[(slice(None),) + crop]


def connected_component_filter(pred_internal: np.ndarray, min_voxels: int = CC_MIN_VOXELS) -> np.ndarray:
    """Remove connected components smaller than `min_voxels`, independently for classes 1, 2 and 3."""
    cleaned = pred_internal.copy()
    for class_id in (1, 2, 3):
        binary_mask = pred_internal == class_id
        if not binary_mask.any():
            continue
        labeled_array, num_features = ndi.label(binary_mask)
        if num_features == 0:
            continue
        component_sizes = np.bincount(labeled_array.ravel())
        remove_mask = (labeled_array != 0) & (component_sizes[labeled_array] < min_voxels)
        cleaned[remove_mask] = 0
    return cleaned


def restore_prediction_to_original_space(pred_cropped: np.ndarray, original_shape: tuple, crop_bbox) -> np.ndarray:
    """Embed a cropped prediction back into the original volume; background fills the uncropped region."""
    if crop_bbox is None:
        return pred_cropped
    full = np.zeros(original_shape, dtype=pred_cropped.dtype)
    full[crop_bbox] = pred_cropped
    return full


def restore_probabilities_to_original_space(prob_map: np.ndarray, original_shape: tuple, crop_bbox) -> np.ndarray:
    """Embed a cropped (classes, D, H, W) probability map in the original grid; outside the crop, background has probability 1."""
    if crop_bbox is None:
        return prob_map
    full = np.zeros((prob_map.shape[0], *original_shape), dtype=prob_map.dtype)
    full[0] = 1.0
    full[(slice(None),) + tuple(crop_bbox)] = prob_map
    return full


def predict_case(preprocessed: dict, model, *, device, patch_size=recipe.PATCH.selected_size,
                 overlap: float = recipe.PATCH.sliding_window_overlap, return_probs: bool = False):
    """Raw BraTS labels {0, 1, 2, 4} on the original grid, from `ml.train.data.preprocess` output.

    With `return_probs`, also the Gaussian-weighted softmax over internal classes {0, 1, 2, 3}, before argmax and before the
    connected-component filter, on the original grid (for detectors computed in-session). The labels are the same either way.
    """
    prob_map = sliding_window_infer(preprocessed["image"], model, device=device, patch_size=patch_size, overlap=overlap,
                                    weight_kernel_fn=make_gaussian_weight_kernel)
    return labels_from_probabilities(prob_map, preprocessed, return_probs=return_probs)


def labels_from_probabilities(prob_map: np.ndarray, preprocessed: dict, *, return_probs: bool = False):
    """predict_case's post-processing of a cropped softmax map: argmax, the CC filter, internal 3 -> raw 4, and restoration to
    the original grid (with the probabilities too, if asked). Shared by the identity pass and every TTA pass."""
    pred_internal = connected_component_filter(np.argmax(prob_map, axis=0).astype(np.uint8))
    pred_raw = pred_internal.copy()
    pred_raw[pred_internal == 3] = 4
    if not set(np.unique(pred_raw).tolist()) <= set(RAW_LABELS):
        raise AssertionError("prediction holds labels outside {0, 1, 2, 4} after the 3 -> 4 mapping")
    labels = restore_prediction_to_original_space(pred_raw, preprocessed["original_shape"], preprocessed["crop_bbox"])
    if not return_probs:
        return labels
    return labels, restore_probabilities_to_original_space(prob_map, preprocessed["original_shape"], preprocessed["crop_bbox"])
