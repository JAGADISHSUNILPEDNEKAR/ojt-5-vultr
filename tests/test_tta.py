"""TTA passes (tta_transforms): the registered passes, exact transforms, the softmax flipped back, and the identity pass equal to
predict_case. Synthetic arrays and stub models only."""
import numpy as np
import pytest
import torch

from ml.eval import inference, tta
from ml.train import data as d

PATCH = (16, 16, 16)


class T1AboveZeroIsEnhancing(torch.nn.Module):
    """Voxelwise stub (so exactly flip-equivariant): ET where T1 > 0.3, background elsewhere."""
    def forward(self, x):
        et = (x[:, :1] > 0.3).float()
        zeros = torch.zeros_like(et)
        return torch.cat([10 * (1 - et), zeros, zeros, 10 * et], dim=1)


def _preprocessed(rng=None):
    rng = rng or np.random.default_rng(0)
    image = rng.normal(0, 1, size=(4, 20, 18, 17)).astype(np.float32)
    image[0, :8] += 2.0  # asymmetric along the sagittal axis, so a missing inverse flip would show
    return {"image": image, "original_shape": (24, 22, 21), "crop_bbox": (slice(2, 22), slice(2, 20), slice(2, 19))}


def test_the_passes_are_the_registered_eight_with_the_identity_first():
    assert len(tta.PASSES) == 8 and tta.PASSES[0] == tta.IDENTITY == tta.TTAPass(False, "none", None)
    assert len({p.pass_id for p in tta.PASSES}) == 8
    assert {(p.kind, p.value) for p in tta.PASSES} == {("none", None), ("gamma", 0.8), ("gamma", 1.25), ("shift", 0.1)}
    assert sum(p.flip for p in tta.PASSES) == 4 and tta.SAGITTAL_IMAGE_AXIS == 1


def test_the_transforms_are_exact_and_leave_the_input_unchanged():
    pre = _preprocessed(); image = pre["image"].copy()
    shifted = tta.transform_image(pre["image"], tta.TTAPass(False, "shift", 0.1))
    assert np.allclose(shifted, image + np.float32(0.1)) and np.array_equal(pre["image"], image)
    g = tta.transform_image(pre["image"], tta.TTAPass(False, "gamma", 0.8))
    class Draws08:  # augment_gamma with its draw pinned to 0.8
        def uniform(self, *a, **k):
            return 0.8
    for c in range(4):
        assert np.allclose(g[c], d.augment_gamma(image[c], (0.7, 1.5), Draws08()))
    flipped = tta.transform_image(pre["image"], tta.TTAPass(True, "none", None))
    assert np.array_equal(flipped, image[:, ::-1, :, :])
    with pytest.raises(ValueError):
        tta.transform_image(image, tta.TTAPass(False, "gamma", 0.9))


def test_the_identity_pass_equals_predict_case_exactly():
    pre = _preprocessed()
    model = T1AboveZeroIsEnhancing()
    labels, probs = inference.predict_case(pre, model, device="cpu", patch_size=PATCH, return_probs=True)
    pass_labels, pass_probs = tta.predict_pass(pre, model, tta.IDENTITY, device="cpu", patch_size=PATCH, return_probs=True)
    assert np.array_equal(labels, pass_labels) and np.array_equal(probs, pass_probs)


def test_the_softmax_is_flipped_back_so_an_equivariant_model_agrees_with_itself():
    pre = _preprocessed()
    model = T1AboveZeroIsEnhancing()
    identity = tta.predict_pass(pre, model, tta.IDENTITY, device="cpu", patch_size=PATCH)
    flipped = tta.predict_pass(pre, model, tta.TTAPass(True, "none", None), device="cpu", patch_size=PATCH)
    assert (identity == 4).sum() > 0 and np.array_equal(identity, flipped)


def test_predict_passes_returns_every_pass_and_the_identity_softmax():
    pre = _preprocessed()
    labels, probs = tta.predict_passes(pre, T1AboveZeroIsEnhancing(), device="cpu", patch_size=PATCH)
    assert list(labels) == [p.pass_id for p in tta.PASSES] and probs.shape == (4, *pre["original_shape"])
    with pytest.raises(ValueError):
        tta.predict_passes(pre, T1AboveZeroIsEnhancing(), device="cpu", patch_size=PATCH, passes=tta.PASSES[1:])
    with pytest.raises(ValueError):
        tta.predict_passes(pre, T1AboveZeroIsEnhancing(), device="cpu", patch_size=PATCH, passes=(tta.IDENTITY, tta.IDENTITY))
