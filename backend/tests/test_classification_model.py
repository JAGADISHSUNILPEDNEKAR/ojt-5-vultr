"""Model, preprocessing and checkpoint tests for the tumour-type classifier.

These are the tests that stop a silently-wrong prediction. The failure modes
they cover are the ones that produce a confident, plausible, WRONG label
rather than a crash:

* a checkpoint whose class ordering differs from the service's — every
  prediction would be mislabelled, with no error anywhere
* a checkpoint trained under different ROI geometry — the network runs fine
  and means nothing
* a randomly-initialised fixture reaching the production loader
* preprocessing that silently differs between training and inference
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from app.inference.classification.checkpoint import (  # noqa: E402
    CHECKPOINT_FORMAT,
    ClassifierCheckpointError,
    load_classifier_checkpoint,
)
from app.inference.classification.config import (  # noqa: E402
    CLASS_DISPLAY_NAMES,
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
    DATASET_LABELS,
    DATASET_LABEL_TO_INDEX,
    INDEX_TO_DATASET_LABEL,
    TASKS_NOT_IMPLEMENTED,
    ClassificationConfig,
    ClassifierRoiConfig,
    classifier_compat_fingerprint,
)
from app.inference.classification.model import (  # noqa: E402
    build_classifier,
    count_parameters,
    load_imagenet_weights,
)
from app.inference.classification.preprocessing import (  # noqa: E402
    RoiError,
    build_roi_input,
    normalise_intensity,
    square_context_box,
    tumour_bounding_box,
)

CPU = torch.device("cpu")


def make_slice(side: int = 512, tumour: tuple[int, int, int, int] = (200, 260, 210, 270)):
    """A synthetic slice with a bright square lesion and a known bounding box."""
    rng = np.random.default_rng(0)
    image = rng.integers(100, 400, size=(side, side)).astype(np.float32)
    mask = np.zeros((side, side), dtype=np.uint8)
    r0, r1, c0, c1 = tumour
    image[r0:r1, c0:c1] += 2000.0
    mask[r0:r1, c0:c1] = 1
    return image, mask


# ── Label mapping ────────────────────────────────────────────────────────────


def test_label_mapping_is_a_bijection_over_the_three_dataset_labels():
    assert set(DATASET_LABELS) == {1, 2, 3}
    assert tuple(DATASET_LABELS[INDEX_TO_DATASET_LABEL[i]] for i in range(3)) == CLASS_KEYS
    for raw, index in DATASET_LABEL_TO_INDEX.items():
        assert INDEX_TO_DATASET_LABEL[index] == raw
    assert set(CLASS_DISPLAY_NAMES) == set(CLASS_KEYS)


def test_no_grade_or_malignancy_term_exists_anywhere_in_the_label_space():
    """The dataset has neither label; the vocabulary must not imply otherwise."""
    forbidden = ("grade", "stage", "benign", "malignant", "cancer")
    vocabulary = " ".join(
        [*CLASS_KEYS, *CLASS_DISPLAY_NAMES.values()]
    ).lower()
    for term in forbidden:
        assert term not in vocabulary, f"{term!r} leaked into the class vocabulary"
    assert "NOT IMPLEMENTED" in TASKS_NOT_IMPLEMENTED["who_grade"]
    assert "NOT IMPLEMENTED" in TASKS_NOT_IMPLEMENTED["benign_malignant"]


# ── ROI preprocessing ────────────────────────────────────────────────────────


def test_roi_input_has_the_shape_and_range_the_network_expects():
    image, mask = make_slice()
    sample = build_roi_input(image, mask, CLASSIFICATION_CONFIG.roi)

    size = CLASSIFICATION_CONFIG.roi.input_size
    assert sample.shape == (CLASSIFICATION_CONFIG.roi.in_channels, size, size)
    assert sample.dtype == np.float32
    assert 0.0 <= sample[0].min() and sample[0].max() <= 1.0
    assert set(np.unique(sample[1])).issubset({0.0, 1.0}), "mask channel must stay binary"
    assert sample[1].any(), "the tumour must survive into the mask channel"


def test_an_empty_mask_raises_rather_than_producing_an_arbitrary_crop():
    image, _ = make_slice()
    with pytest.raises(RoiError, match="empty"):
        build_roi_input(image, np.zeros_like(image, dtype=np.uint8), CLASSIFICATION_CONFIG.roi)


def test_mismatched_image_and_mask_shapes_are_refused():
    image, mask = make_slice()
    with pytest.raises(RoiError, match="does not match"):
        build_roi_input(image, mask[:256, :256], CLASSIFICATION_CONFIG.roi)


def test_bounding_box_is_exact_and_returns_none_when_empty():
    _, mask = make_slice(tumour=(200, 260, 210, 270))
    assert tumour_bounding_box(mask) == (200, 260, 210, 270)
    assert tumour_bounding_box(np.zeros((16, 16), dtype=np.uint8)) is None


def test_context_box_is_square_centred_and_scaled_by_the_context_factor():
    _, mask = make_slice(tumour=(200, 240, 200, 240))  # 40x40 lesion
    roi = ClassifierRoiConfig(context_factor=2.0)
    r0, r1, c0, c1 = square_context_box((200, 240, 200, 240), mask.shape, roi)

    assert (r1 - r0) == (c1 - c0), "crop must be square"
    assert (r1 - r0) == pytest.approx(80, abs=1), "40px lesion x2.0 context = 80px"
    assert (r0 + r1) / 2 == pytest.approx(220, abs=1), "crop must stay centred on the lesion"


def test_context_box_never_leaves_the_image_at_a_border():
    shape = (512, 512)
    roi = ClassifierRoiConfig(context_factor=3.0)
    for bbox in ((0, 30, 0, 30), (482, 512, 482, 512), (0, 20, 490, 512)):
        r0, r1, c0, c1 = square_context_box(bbox, shape, roi)
        assert 0 <= r0 < r1 <= shape[0]
        assert 0 <= c0 < c1 <= shape[1]


def test_context_box_respects_the_minimum_crop_floor():
    roi = ClassifierRoiConfig(context_factor=1.0, min_crop_pixels=64)
    r0, r1, _, _ = square_context_box((250, 254, 250, 254), (512, 512), roi)
    assert (r1 - r0) >= 64, "a 4px lesion must not be blown up from 4 source pixels"


def test_normalisation_is_scale_invariant_across_acquisition_domains():
    """The same anatomy at a different intensity scale must normalise alike.

    This is precisely the figshare-vs-BraTS difference, so it is asserted
    rather than assumed.
    """
    image, mask = make_slice()
    clinical = build_roi_input(image, mask, CLASSIFICATION_CONFIG.roi)
    rescaled = build_roi_input(image * 17.0 + 500.0, mask, CLASSIFICATION_CONFIG.roi)
    assert np.allclose(clinical[0], rescaled[0], atol=1e-5)


def test_normalisation_of_a_constant_patch_is_zeros_not_a_division_by_zero():
    flat = np.full((32, 32), 7.0, dtype=np.float32)
    out = normalise_intensity(flat, CLASSIFICATION_CONFIG.roi)
    assert np.all(out == 0.0)
    assert np.isfinite(out).all()


def test_normalisation_tolerates_nan_without_propagating_it():
    patch = np.full((32, 32), 5.0, dtype=np.float32)
    patch[0, 0] = np.nan
    patch[1, 1] = 50.0
    out = normalise_intensity(patch, CLASSIFICATION_CONFIG.roi)
    assert np.isfinite(out).all()


# ── Network ──────────────────────────────────────────────────────────────────


def test_network_accepts_the_contract_input_and_emits_one_logit_per_class():
    model = build_classifier(CLASSIFICATION_CONFIG.model).eval()
    size = CLASSIFICATION_CONFIG.roi.input_size
    batch = torch.zeros(3, CLASSIFICATION_CONFIG.model.in_channels, size, size)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (3, len(CLASS_KEYS))
    assert torch.isfinite(logits).all()


def test_probabilities_are_a_distribution():
    model = build_classifier(CLASSIFICATION_CONFIG.model).eval()
    size = CLASSIFICATION_CONFIG.roi.input_size
    with torch.no_grad():
        probabilities = torch.softmax(
            model(torch.randn(4, 2, size, size)).float(), dim=1
        )
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(4), atol=1e-5)
    assert (probabilities >= 0).all() and (probabilities <= 1).all()


def test_a_wrong_channel_count_is_a_hard_error_not_a_silent_broadcast():
    model = build_classifier(CLASSIFICATION_CONFIG.model).eval()
    size = CLASSIFICATION_CONFIG.roi.input_size
    with pytest.raises(RuntimeError):
        model(torch.zeros(1, 3, size, size))


def test_an_unsupported_architecture_is_refused():
    from dataclasses import replace

    with pytest.raises(ValueError, match="resnet18"):
        build_classifier(replace(CLASSIFICATION_CONFIG.model, architecture="resnet50"))


def test_parameter_count_matches_a_two_channel_three_class_resnet18():
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    # Stock ResNet-18 is 11.69M with a 1000-way head and a 3-channel stem.
    # Ours: -0.51M on the head, -3.1k on the stem.
    assert 11_100_000 < count_parameters(model) < 11_250_000


def test_imagenet_transfer_copies_the_trunk_and_adapts_the_stem():
    """Transfer must be verifiable, not a silent strict=False no-op."""
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    # Only float tensors are randomised: num_batches_tracked is int64 and
    # randn_like refuses it, exactly as it would on a real state_dict.
    source = {
        k: (torch.randn_like(v) if v.is_floating_point() else v.clone())
        for k, v in model.state_dict().items()
    }
    # Shape the source like real ImageNet weights: 3-channel stem, 1000 classes.
    source["conv1.weight"] = torch.randn(64, 3, 7, 7)
    source["fc.weight"] = torch.randn(1000, 512)
    source["fc.bias"] = torch.randn(1000)

    before_fc = model.fc.weight.detach().clone()
    info = load_imagenet_weights(model, source)

    assert info["copied"] > 50, "the trunk was not actually transferred"
    assert info["skipped"] == 2, "only fc.weight and fc.bias may be skipped"
    assert model.conv1.weight.shape == (64, CLASSIFICATION_CONFIG.model.in_channels, 7, 7)
    assert torch.equal(model.fc.weight, before_fc), "the head must keep its random init"
    assert torch.allclose(model.layer4[1].conv2.weight, source["layer4.1.conv2.weight"])


# ── Checkpoint loading ───────────────────────────────────────────────────────


def valid_payload(**overrides):
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_state_dict": model.state_dict(),
        "compat_fingerprint": classifier_compat_fingerprint(CLASSIFICATION_CONFIG),
        "class_keys": list(CLASS_KEYS),
        "model_version": "test-v1",
        "dataset_version": "figshare-1512427-v8",
        "epoch": 12,
        "best_val_macro_f1": 0.93,
        "test_metrics": {"macro_f1": 0.91},
    }
    payload.update(overrides)
    return payload


def save(tmp_path: Path, payload) -> Path:
    path = tmp_path / "classifier.pth"
    torch.save(payload, path)
    return path


def test_a_valid_checkpoint_loads_and_reports_its_own_provenance(tmp_path):
    path = save(tmp_path, valid_payload())
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    info = load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)

    assert info.fingerprint_verified is True
    assert info.class_keys == CLASS_KEYS
    assert info.model_version == "test-v1"
    assert info.epoch == 12
    assert info.synthetic_fixture is False
    assert len(info.sha256_12) == 12


def test_a_missing_checkpoint_names_the_path_and_the_way_out(tmp_path):
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="not found"):
        load_classifier_checkpoint(
            tmp_path / "absent.pth", model, CLASSIFICATION_CONFIG, device=CPU
        )


def test_a_reordered_class_list_is_refused(tmp_path):
    """The failure this prevents is EVERY prediction being mislabelled."""
    path = save(tmp_path, valid_payload(class_keys=["glioma", "meningioma", "pituitary"]))
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="class ordering"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)


def test_a_bare_state_dict_is_refused_because_it_carries_no_label_mapping(tmp_path):
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    path = tmp_path / "bare.pth"
    torch.save(model.state_dict(), path)
    with pytest.raises(ClassifierCheckpointError, match="model_state_dict"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)


def test_an_unknown_format_tag_is_refused(tmp_path):
    path = save(tmp_path, valid_payload(format="some-other-format-v9"))
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="declares format"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)


def test_a_fingerprint_mismatch_is_fatal_by_default(tmp_path):
    path = save(tmp_path, valid_payload(compat_fingerprint="deadbeef1234"))
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="fingerprint"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)


def test_a_fingerprint_mismatch_can_be_downgraded_but_is_recorded_as_unverified(tmp_path):
    path = save(tmp_path, valid_payload(compat_fingerprint="deadbeef1234"))
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    info = load_classifier_checkpoint(
        path, model, CLASSIFICATION_CONFIG, device=CPU, strict_fingerprint=False
    )
    assert info.fingerprint_verified is False


def test_the_fingerprint_changes_when_the_roi_geometry_changes():
    """Preprocessing drift must invalidate a checkpoint, not pass silently."""
    from dataclasses import replace

    baseline = classifier_compat_fingerprint(CLASSIFICATION_CONFIG)
    for changed in (
        ClassificationConfig(roi=replace(CLASSIFICATION_CONFIG.roi, context_factor=2.5)),
        ClassificationConfig(roi=replace(CLASSIFICATION_CONFIG.roi, input_size=224)),
        ClassificationConfig(model=replace(CLASSIFICATION_CONFIG.model, dropout=0.5)),
    ):
        assert classifier_compat_fingerprint(changed) != baseline


def test_the_fingerprint_is_stable_for_an_unchanged_config():
    assert classifier_compat_fingerprint(CLASSIFICATION_CONFIG) == (
        classifier_compat_fingerprint(ClassificationConfig())
    )


def test_incompatible_weights_are_refused_rather_than_partially_loaded(tmp_path):
    state = build_classifier(CLASSIFICATION_CONFIG.model).state_dict()
    del state["fc.weight"]
    path = save(tmp_path, valid_payload(model_state_dict=state))
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="do not fit"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)


def test_a_synthetic_fixture_is_refused_on_the_production_path(tmp_path):
    """A fake 94%-confident label is indistinguishable from a real one."""
    path = save(tmp_path, valid_payload(synthetic_fixture=True))
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="synthetic fixture"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)


def test_a_synthetic_fixture_loads_only_when_explicitly_allowed(tmp_path):
    path = save(tmp_path, valid_payload(synthetic_fixture=True))
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    info = load_classifier_checkpoint(
        path, model, CLASSIFICATION_CONFIG, device=CPU, allow_synthetic_fixture=True
    )
    assert info.synthetic_fixture is True
