"""Tests for the Phase 23 WHO-grade ResNet-18 pipeline.

Scope, stated plainly so the gaps are not mistaken for passes
-------------------------------------------------------------
This file covers ``training/grade/cnn_data.py``, ``training/grade/cnn_model.py``
and the evaluation machinery in ``training/grade/resnet18.py``: four-channel
input construction, modality ordering, binary-mask generation, slice selection,
patient-level aggregation and prediction, deterministic validation
preprocessing, the conv1 adaptation arithmetic, checkpoint round-tripping,
probability output, the metric set, patient-level bootstrap intervals, the
checkpoint-selection rule, the escalation rule, and test-split isolation.

Everything runs on a synthetic ROI cache built in ``tmp_path``. Nothing needs
the UCSF-PDGM package, the external SSD, a trained checkpoint or a network
download: the network is built with ``pretrained=False`` and the conv1 rule is
checked against a fabricated stem, so the arithmetic is pinned without a 45 MB
download.

It does **not** check that the CNN is *good*. It checks that what it reports is
what it computed, that the network cannot be handed a grade-defining
compartment annotation, and that nothing it touches reaches the frozen test
split.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
DOCS_DIR = REPO_ROOT / "docs"

torch = pytest.importorskip("torch", reason="Phase 23 needs PyTorch")
pytest.importorskip("torchvision", reason="Phase 23 needs torchvision")


def _load_grade_module(name: str):
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(
        f"grade.{name}", TRAINING_DIR / "grade" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(f"grade.{name}", module)
    spec.loader.exec_module(module)
    return module


cnn_model = _load_grade_module("cnn_model")

# Imported through the package path, not a second file load: ``cnn_data`` and
# ``resnet18`` import ``training.grade.features``, and a duplicate copy under
# another module name would define a second, non-identical
# TestSplitAccessError — so pytest.raises would miss the one actually raised.
from training.grade import cnn_data, features, resnet18  # noqa: E402

CACHE_CHANNELS = cnn_data.CACHE_CHANNELS
SIZE = 16


# --------------------------------------------------------------------------
# A synthetic ROI cache, shaped exactly like the Phase 21B one
# --------------------------------------------------------------------------


def _study_array(n_slices: int, *, grade: int, seed: int) -> np.ndarray:
    """Five channels, ``[t1c, flair, t2, mask, t1]``, float16 in [0, 1].

    Grade-4 studies get brighter T1c inside the mask, so a network trained on
    this toy cache has something learnable — but the *test* assertions never
    depend on accuracy, only on plumbing.
    """
    rng = np.random.default_rng(seed)
    stack = rng.random((n_slices, len(CACHE_CHANNELS), SIZE, SIZE), dtype=np.float32)
    mask = np.zeros((n_slices, SIZE, SIZE), dtype=np.float32)
    mask[:, 4:12, 4:12] = 1.0
    stack[:, 3] = mask
    if grade == 1:
        stack[:, 0] = np.clip(stack[:, 0] + 0.4 * mask, 0.0, 1.0)
    return stack.astype(np.float16)


def _build_cache(root: Path, *, n_train: int = 8, n_val: int = 6) -> dict:
    """Write a manifest plus a matching cache. Includes a test split on disk.

    The ``test/`` directory and the test manifest rows exist on purpose: the
    isolation tests need something that *could* be read, so that "no test data
    was used" is a demonstrated property rather than an absent opportunity.
    """
    cache = root / "preprocessed"
    rows = []
    plan = [("train", n_train), ("val", n_val), ("test", 4)]
    counter = 0
    for split, count in plan:
        (cache / split).mkdir(parents=True, exist_ok=True)
        for position in range(count):
            counter += 1
            grade = 1 if position % 3 else 0
            study = f"UCSF-PDGM-{counter:04d}"
            patient = f"UCSF-PDGM-P{counter:04d}"
            n_slices = 3 if position else 2
            np.save(
                cache / split / f"{study}.npy",
                _study_array(n_slices, grade=grade, seed=counter),
            )
            rows.append(
                {
                    "patient_id": patient,
                    "study_id": study,
                    "original_who_grade": 4 if grade else 2,
                    "binary_grade": grade,
                    "t1_path": "",
                    "t1c_path": "",
                    "t2_path": "",
                    "flair_path": "",
                    "segmentation_path": "",
                    "dataset_split": split,
                    "segmentation_exposure_status": (
                        "exposed" if grade and position % 2 else "unexposed"
                    ),
                }
            )
            # One follow-up study per split, which must never be selected.
            if position == 0:
                np.save(
                    cache / split / f"{study}_FU007d.npy",
                    _study_array(2, grade=grade, seed=counter + 500),
                )
                rows.append({**rows[-1], "study_id": f"{study}_FU007d"})

    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {"manifest": manifest, "cache": cache, "rows": rows}


@pytest.fixture
def cache(tmp_path: Path) -> dict:
    return _build_cache(tmp_path)


@pytest.fixture
def loaded(cache: dict) -> dict:
    records = cnn_data.load_patient_index(cache["manifest"], cache["cache"])
    train = [r for r in records if r["dataset_split"] == "train"]
    val = [r for r in records if r["dataset_split"] == "val"]
    stacks = {
        **cnn_data.load_split(train)["stacks"],
        **cnn_data.load_split(val)["stacks"],
    }
    statistics = cnn_data.channel_statistics(stacks, train)
    return {
        "records": records,
        "train_records": train,
        "val_records": val,
        "stacks": stacks,
        "statistics": statistics,
        "train_table": cnn_data.build_slice_table(train, stacks),
        "val_table": cnn_data.build_slice_table(val, stacks),
    }


# --------------------------------------------------------------------------
# Four-channel construction and modality ordering
# --------------------------------------------------------------------------


def test_model_input_is_exactly_four_channels_in_the_specified_order():
    assert cnn_data.MODEL_INPUT_CHANNELS == ("t1c", "flair", "t2", "mask")
    assert cnn_data.N_MODEL_CHANNELS == 4
    # The model input is a prefix of the cache, so no gather can reorder it.
    assert CACHE_CHANNELS[:4] == cnn_data.MODEL_INPUT_CHANNELS


def test_load_model_input_drops_t1_and_keeps_the_first_four_channels(cache: dict):
    path = cache["cache"] / "train" / "UCSF-PDGM-0001.npy"
    raw = np.load(path).astype(np.float32)
    stack = cnn_data.load_model_input(path)
    assert stack.shape[1] == 4
    for channel in (0, 1, 2):
        assert np.allclose(stack[:, channel], raw[:, channel], atol=1e-3)
    # Channel 4 of the cache (T1) is not present anywhere in the model input.
    assert not any(
        np.allclose(stack[:, channel], raw[:, 4], atol=1e-3) for channel in range(4)
    )


def test_no_modality_is_duplicated_into_the_fourth_slot(cache: dict):
    """The fourth channel is the mask, not a copy of an MRI channel."""
    stack = cnn_data.load_model_input(cache["cache"] / "train" / "UCSF-PDGM-0001.npy")
    for channel in (0, 1, 2):
        assert not np.allclose(stack[:, 3], stack[:, channel], atol=1e-3)


# --------------------------------------------------------------------------
# Binary mask generation — the non-circularity guarantee
# --------------------------------------------------------------------------


def test_mask_channel_is_binary_after_loading(cache: dict):
    stack = cnn_data.load_model_input(cache["cache"] / "train" / "UCSF-PDGM-0002.npy")
    assert set(np.unique(stack[:, 3]).tolist()) <= {0.0, 1.0}


def test_a_multi_label_mask_is_refused_as_a_model_input():
    """Compartment labels must never reach the network.

    ``{0, 1, 2, 4}`` is the raw UCSF-PDGM segmentation label set — necrosis,
    oedema, enhancing tumour. Those labels *are* the WHO CNS 2021 grade-4
    criteria, and feeding them in would reproduce the circularity Phase 22
    documented in its §11.3.
    """
    stack = np.zeros((2, 4, 8, 8), dtype=np.float32)
    stack[:, 3, 0, 0] = 1.0
    stack[:, 3, 0, 1] = 2.0
    stack[:, 3, 0, 2] = 4.0
    with pytest.raises(cnn_data.CacheError, match="mask channel is not binary"):
        cnn_data.assert_no_compartment_channels(stack)


def test_a_fifth_channel_is_refused_as_a_model_input():
    with pytest.raises(cnn_data.CacheError, match="must be"):
        cnn_data.assert_no_compartment_channels(np.zeros((2, 5, 8, 8), np.float32))


def test_mask_is_rebinarised_rather_than_trusted(tmp_path: Path):
    """A float16 round-trip must not leave 0.999 in a channel used as a label."""
    stack = np.zeros((1, len(CACHE_CHANNELS), 8, 8), dtype=np.float32)
    stack[0, 3, 0, 0] = 0.9999
    stack[0, 3, 0, 1] = 0.4  # below the 0.5 cut, and representable in float16
    path = tmp_path / "x.npy"
    np.save(path, stack.astype(np.float16))
    loaded = cnn_data.load_model_input(path)
    assert loaded[0, 3, 0, 0] == 1.0
    assert loaded[0, 3, 0, 1] == 0.0


def test_the_cache_channel_order_is_asserted_against_the_manifest(cache: dict):
    (cache["cache"] / "cache_manifest.json").write_text(
        json.dumps({"channels": {"order": ["flair", "t1c", "t2", "mask", "t1"]}, "studies": []})
    )
    with pytest.raises(cnn_data.CacheError, match="channel order"):
        cnn_data.load_patient_index(cache["manifest"], cache["cache"])


# --------------------------------------------------------------------------
# Slice selection
# --------------------------------------------------------------------------


def test_usable_slice_mask_rejects_a_slice_whose_mask_vanished():
    stack = np.zeros((3, 4, 8, 8), dtype=np.float32)
    stack[0, 3, 1, 1] = 1.0
    stack[2, 3, 2, 2] = 1.0
    keep = cnn_data.usable_slice_mask(stack)
    assert keep.tolist() == [True, False, True]


def test_dropped_slices_are_reported_rather_than_silently_removed(tmp_path: Path):
    stack = _study_array(3, grade=1, seed=1).astype(np.float32)
    stack[1, 3] = 0.0
    path = tmp_path / "train" / "UCSF-PDGM-0001.npy"
    path.parent.mkdir(parents=True)
    np.save(path, stack.astype(np.float16))
    record = {
        "patient_id": "P1",
        "study_id": "UCSF-PDGM-0001",
        "dataset_split": "train",
        "binary_grade": 1,
        "cache_path": path,
    }
    result = cnn_data.load_split([record])
    assert result["dropped_slices"][0]["dropped_slices"] == 1
    assert record["n_slices"] == 2


def test_slice_selection_thresholds_are_the_phase_21b_values():
    """Not re-tuned for this phase: the cache is frozen."""
    preprocess = _load_grade_module("preprocess")
    assert preprocess.MIN_TUMOUR_PIXELS == 32
    # The Phase 23 guard is a resampling sanity check, not a second threshold.
    assert cnn_data.MIN_MASK_PIXELS_AFTER_RESAMPLE == 1


def test_every_slice_of_a_patient_stays_in_that_patients_split(loaded: dict):
    train_patients = {row["patient_id"] for row in loaded["train_table"]}
    val_patients = {row["patient_id"] for row in loaded["val_table"]}
    assert not train_patients & val_patients


def test_slice_table_carries_the_patient_label_on_every_slice(loaded: dict):
    by_patient = {r["patient_id"]: r["binary_grade"] for r in loaded["records"]}
    for row in loaded["train_table"] + loaded["val_table"]:
        assert row["label"] == by_patient[row["patient_id"]]


def test_follow_up_studies_are_never_selected(cache: dict):
    records = cnn_data.load_patient_index(cache["manifest"], cache["cache"])
    assert records
    assert all("_FU" not in r["study_id"] for r in records)


# --------------------------------------------------------------------------
# Normalisation — one train-fitted statistic, fitted on train
# --------------------------------------------------------------------------


def test_channel_statistics_refuse_to_be_fitted_on_validation(loaded: dict):
    with pytest.raises(cnn_data.CacheError, match="fitted on train alone"):
        cnn_data.channel_statistics(loaded["stacks"], loaded["val_records"])


def test_channel_statistics_cover_only_the_mri_channels(loaded: dict):
    statistics = loaded["statistics"]
    assert statistics["channels"] == ["t1c", "flair", "t2"]
    assert len(statistics["mean"]) == 3
    assert statistics["mask_channel"]["standardised"] is False


def test_standardisation_leaves_the_mask_channel_binary(loaded: dict):
    stack = loaded["stacks"]["UCSF-PDGM-P0001"].astype(np.float32)
    out = cnn_data.apply_channel_statistics(stack, loaded["statistics"])
    assert set(np.unique(out[:, 3]).tolist()) <= {0.0, 1.0}


def test_standardisation_actually_standardises_the_mri_channels(loaded: dict):
    stacks, records = loaded["stacks"], loaded["train_records"]
    statistics = loaded["statistics"]
    pooled = np.concatenate(
        [
            cnn_data.apply_channel_statistics(
                stacks[r["patient_id"]].astype(np.float32), statistics
            )
            for r in records
        ]
    )
    for channel in (0, 1, 2):
        assert pooled[:, channel].mean() == pytest.approx(0.0, abs=1e-3)
        assert pooled[:, channel].std() == pytest.approx(1.0, abs=1e-2)


# --------------------------------------------------------------------------
# Deterministic validation preprocessing
# --------------------------------------------------------------------------


def test_validation_batches_are_bit_identical_across_calls(loaded: dict):
    indices = list(range(min(6, len(loaded["val_table"]))))
    first = resnet18.make_batch(
        loaded["val_table"], loaded["stacks"], indices, loaded["statistics"],
        augment=False, epoch=0,
    )
    second = resnet18.make_batch(
        loaded["val_table"], loaded["stacks"], indices, loaded["statistics"],
        augment=False, epoch=7,
    )
    assert np.array_equal(first, second)


def test_augmentation_changes_training_batches_but_is_reproducible(loaded: dict):
    indices = list(range(min(6, len(loaded["train_table"]))))
    plain = resnet18.make_batch(
        loaded["train_table"], loaded["stacks"], indices, loaded["statistics"],
        augment=False, epoch=1,
    )
    first = resnet18.make_batch(
        loaded["train_table"], loaded["stacks"], indices, loaded["statistics"],
        augment=True, epoch=1,
    )
    again = resnet18.make_batch(
        loaded["train_table"], loaded["stacks"], indices, loaded["statistics"],
        augment=True, epoch=1,
    )
    other_epoch = resnet18.make_batch(
        loaded["train_table"], loaded["stacks"], indices, loaded["statistics"],
        augment=True, epoch=2,
    )
    assert not np.array_equal(plain, first)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other_epoch)


def test_augmentation_keeps_the_mask_binary_and_never_flips(loaded: dict):
    stack = loaded["stacks"]["UCSF-PDGM-P0001"].astype(np.float32)
    rng = np.random.default_rng(3)
    for _ in range(10):
        parameters = cnn_data.sample_augmentation(rng)
        assert abs(parameters["rotation_degrees"]) <= cnn_data.ROTATION_DEGREES
        assert cnn_data.SCALE_RANGE[0] <= parameters["scale"] <= cnn_data.SCALE_RANGE[1]
        out = cnn_data.apply_augmentation(stack[0], parameters)
        assert out.shape == stack[0].shape
        assert set(np.unique(out[3]).tolist()) <= {0.0, 1.0}
    contract = cnn_data.augmentation_contract()
    assert "left_right_flip" in contract["excluded"]
    assert contract["applied_to"].startswith("train only")


def test_batched_augmentation_agrees_with_the_per_sample_reference(loaded: dict):
    """Training calls the batched path; the rule is defined by the single one."""
    stack = loaded["stacks"]["UCSF-PDGM-P0001"].astype(np.float32)
    batch = np.stack([stack[0], stack[1], stack[0]])
    rng = np.random.default_rng(11)
    parameters = [cnn_data.sample_augmentation(rng) for _ in range(3)]
    batched = cnn_data.apply_augmentation_batch(batch, parameters)
    for position, transform in enumerate(parameters):
        single = cnn_data.apply_augmentation(batch[position], transform)
        assert np.allclose(batched[position], single, atol=1e-6)


def test_batched_augmentation_refuses_a_transform_count_mismatch():
    with pytest.raises(cnn_data.CacheError, match="transforms for"):
        cnn_data.apply_augmentation_batch(np.zeros((2, 4, 8, 8), np.float32), [{}])


def test_an_identity_augmentation_is_a_near_no_op(loaded: dict):
    stack = loaded["stacks"]["UCSF-PDGM-P0001"].astype(np.float32)
    identity = {
        "rotation_degrees": 0.0,
        "translate_rows": 0.0,
        "translate_cols": 0.0,
        "scale": 1.0,
        "intensity_gain": 1.0,
        "intensity_offset": 0.0,
    }
    out = cnn_data.apply_augmentation(stack[0], identity)
    assert np.allclose(out, stack[0], atol=1e-5)


# --------------------------------------------------------------------------
# conv1 adaptation
# --------------------------------------------------------------------------


def test_conv1_adaptation_follows_the_pre_registered_rule():
    """Pinned arithmetic: RGB copied, mask = mean(RGB), everything x 3/4."""
    weight = torch.arange(2 * 3 * 3 * 3, dtype=torch.float32).reshape(2, 3, 3, 3)
    adapted = cnn_model.adapt_conv1_weight(weight, 4)
    assert tuple(adapted.shape) == (2, 4, 3, 3)
    assert torch.allclose(adapted[:, :3], weight * 0.75)
    assert torch.allclose(adapted[:, 3], weight.mean(dim=1) * 0.75)


def test_conv1_adaptation_does_not_mutate_the_pretrained_weight():
    weight = torch.ones(2, 3, 3, 3)
    cnn_model.adapt_conv1_weight(weight, 4)
    assert torch.allclose(weight, torch.ones(2, 3, 3, 3))


def test_conv1_adaptation_preserves_total_weight_magnitude():
    """Why the 3/4 factor exists: bn1's pretrained statistics stay usable."""
    weight = torch.rand(8, 3, 7, 7)
    adapted = cnn_model.adapt_conv1_weight(weight, 4)
    assert float(adapted.sum()) == pytest.approx(float(weight.sum()), rel=1e-5)


def test_conv1_adaptation_refuses_to_discard_a_modality():
    with pytest.raises(cnn_model.ModelError, match="discard an MRI modality"):
        cnn_model.adapt_conv1_weight(torch.ones(2, 3, 3, 3), 2)


def test_three_channels_is_an_identity_copy():
    weight = torch.rand(4, 3, 3, 3)
    assert torch.allclose(cnn_model.adapt_conv1_weight(weight, 3), weight)


# --------------------------------------------------------------------------
# The network and its checkpoint
# --------------------------------------------------------------------------


def test_network_takes_four_channels_and_emits_one_logit():
    model = cnn_model.build_resnet18(pretrained=False)
    assert model.conv1.in_channels == 4
    assert model.fc.out_features == 1
    out = model(torch.zeros(2, 4, 32, 32))
    assert tuple(out.shape) == (2, 1)


def test_parameter_count_is_about_eleven_million():
    model = cnn_model.build_resnet18(pretrained=False)
    description = cnn_model.describe_model(
        model, pretrained=False, trainable_scope="all"
    )
    assert 10_000_000 < description["parameters_total"] < 13_000_000
    assert description["parameters_trainable"] == description["parameters_total"]


def test_frozen_scope_trains_only_the_declared_modules():
    model = cnn_model.build_resnet18(
        pretrained=False, trainable_scope="conv1_bn1_layer4_fc"
    )
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all(
        n.startswith(("conv1.", "bn1.", "layer4.", "fc.")) for n in trainable
    )
    assert any(n.startswith("conv1.") for n in trainable)
    assert not any(n.startswith("layer1.") for n in trainable)
    description = cnn_model.describe_model(
        model, pretrained=False, trainable_scope="conv1_bn1_layer4_fc"
    )
    assert description["parameters_frozen"] > 0


def test_describe_model_records_that_imagenet_was_not_used():
    model = cnn_model.build_resnet18(pretrained=False)
    description = cnn_model.describe_model(
        model, pretrained=False, trainable_scope="all"
    )
    assert description["imagenet_initialised"] is False
    assert "NOT used" in description["initialisation"]


def test_checkpoint_round_trips_with_identical_probabilities(tmp_path: Path):
    model = cnn_model.build_resnet18(pretrained=False)
    contract = cnn_model.save_checkpoint(
        model, tmp_path / "best.pth", {"selected_epoch": 4, "trainable_scope": "all"}
    )
    assert contract["input_channel_order"] == ["t1c", "flair", "t2", "mask"]
    assert "has_enhancing" in contract["not_an_input"]

    reloaded, reloaded_contract = cnn_model.load_checkpoint(tmp_path / "best.pth")
    assert reloaded_contract["selected_epoch"] == 4
    batch = torch.rand(3, 4, 32, 32)
    before = cnn_model.predict_probabilities(model, [batch])
    after = cnn_model.predict_probabilities(reloaded, [batch])
    assert np.allclose(before, after, atol=1e-6)


def test_checkpoint_with_a_wrong_channel_order_is_refused(tmp_path: Path):
    model = cnn_model.build_resnet18(pretrained=False)
    path = tmp_path / "bad.pth"
    cnn_model.save_checkpoint(model, path, {})
    record = torch.load(path, map_location="cpu", weights_only=False)
    record["contract"]["input_channel_order"] = ["flair", "t1c", "t2", "mask"]
    torch.save(record, path)
    with pytest.raises(cnn_model.ModelError, match="not the specified"):
        cnn_model.load_checkpoint(path)


def test_probabilities_are_in_the_unit_interval_and_one_per_row():
    model = cnn_model.build_resnet18(pretrained=False)
    probabilities = cnn_model.predict_probabilities(
        model, [torch.rand(5, 4, 32, 32), torch.rand(3, 4, 32, 32)]
    )
    assert probabilities.shape == (8,)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_prediction_leaves_the_model_in_eval_mode():
    """A forgotten eval() would let batch-norm learn from validation data."""
    model = cnn_model.build_resnet18(pretrained=False)
    model.train()
    cnn_model.predict_probabilities(model, [torch.rand(2, 4, 32, 32)])
    assert not model.training


# --------------------------------------------------------------------------
# Patient aggregation and patient-level prediction
# --------------------------------------------------------------------------


def test_mean_aggregation_is_the_pre_registered_primary():
    assert cnn_data.PRIMARY_AGGREGATION == "mean"
    assert resnet18.THRESHOLD == 0.5


def test_aggregation_averages_slices_into_one_probability_per_patient():
    table = [
        {"patient_id": "A", "label": 1, "slice_position": 0},
        {"patient_id": "A", "label": 1, "slice_position": 1},
        {"patient_id": "B", "label": 0, "slice_position": 0},
    ]
    result = cnn_data.aggregate_to_patients(table, np.array([0.8, 0.6, 0.2]))
    assert result["patient_ids"] == ["A", "B"]
    assert result["probability"].tolist() == pytest.approx([0.7, 0.2])
    assert result["label"].tolist() == [1, 0]
    assert result["n_slices"].tolist() == [2, 1]


def test_alternative_aggregations_exist_but_mean_is_what_is_reported():
    table = [
        {"patient_id": "A", "label": 1, "slice_position": 0},
        {"patient_id": "A", "label": 1, "slice_position": 1},
        {"patient_id": "A", "label": 1, "slice_position": 2},
    ]
    probabilities = np.array([0.1, 0.2, 0.9])
    assert cnn_data.aggregate_to_patients(table, probabilities, method="mean")[
        "probability"
    ][0] == pytest.approx(0.4)
    assert cnn_data.aggregate_to_patients(table, probabilities, method="median")[
        "probability"
    ][0] == pytest.approx(0.2)
    assert cnn_data.aggregate_to_patients(table, probabilities, method="max")[
        "probability"
    ][0] == pytest.approx(0.9)


def test_aggregation_refuses_a_length_mismatch():
    table = [{"patient_id": "A", "label": 1, "slice_position": 0}]
    with pytest.raises(cnn_data.CacheError, match="probabilities for"):
        cnn_data.aggregate_to_patients(table, np.array([0.5, 0.5]))


def test_aggregation_refuses_an_unknown_method():
    with pytest.raises(cnn_data.CacheError, match="unknown aggregation"):
        cnn_data.aggregate_to_patients([], np.array([]), method="softmax")


def test_patient_level_prediction_runs_end_to_end(loaded: dict):
    model = cnn_model.build_resnet18(pretrained=False)
    probabilities = resnet18._predict_slices(
        model,
        loaded["val_table"],
        loaded["stacks"],
        loaded["statistics"],
        device=torch.device("cpu"),
        batch_size=4,
    )
    assert probabilities.shape == (len(loaded["val_table"]),)
    scores = resnet18._patient_scores(loaded["val_table"], probabilities)
    assert len(scores["patient_ids"]) == len(loaded["val_records"])
    assert set(scores["prediction"].tolist()) <= {0, 1}
    assert 0.0 <= scores["balanced_accuracy"] <= 1.0
    assert int(scores["n_slices"].sum()) == len(loaded["val_table"])


def test_patient_level_prediction_is_deterministic(loaded: dict):
    model = cnn_model.build_resnet18(pretrained=False)
    kwargs = dict(
        stacks=loaded["stacks"],
        statistics=loaded["statistics"],
        device=torch.device("cpu"),
    )
    first = resnet18._predict_slices(
        model, loaded["val_table"], batch_size=4, **kwargs
    )
    second = resnet18._predict_slices(
        model, loaded["val_table"], batch_size=7, **kwargs
    )
    assert np.allclose(first, second, atol=1e-6)


def test_positive_weight_is_negatives_over_positives():
    table = [{"label": 1}] * 8 + [{"label": 0}] * 2
    assert cnn_data.positive_weight(table) == pytest.approx(0.25)


# --------------------------------------------------------------------------
# Metrics, intervals and the rules
# --------------------------------------------------------------------------


def test_metric_set_is_patient_level_and_complete():
    labels = np.array([1] * 79 + [0] * 20)
    probabilities = np.concatenate(
        [np.linspace(0.55, 0.99, 79), np.linspace(0.01, 0.45, 20)]
    )
    report = resnet18.binary_report(
        labels,
        (probabilities >= 0.5).astype(int),
        probabilities,
        split="val",
        model="resnet18_4channel",
        threshold=0.5,
    )
    assert report["n_patients"] == 99
    for name in (
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "npv",
        "balanced_accuracy",
        "f1",
        "roc_auc",
        "pr_auc",
    ):
        assert name in report["metrics"]
    assert report["primary_metric"] == "balanced_accuracy"
    assert report["metrics"]["balanced_accuracy"]["point"] == pytest.approx(1.0)


def test_bootstrap_resamples_patients_not_slices():
    labels = np.array([1] * 60 + [0] * 20)
    probabilities = np.concatenate(
        [np.linspace(0.5, 0.95, 60), np.linspace(0.05, 0.6, 20)]
    )
    interval = resnet18.binary_report(
        labels,
        (probabilities >= 0.5).astype(int),
        probabilities,
        split="val",
        model="resnet18_4channel",
        threshold=0.5,
    )["metrics"]["balanced_accuracy"]
    assert interval["resampling_unit"] == "patient"
    assert interval["samples"] == 2000
    assert interval["seed"] == 20240517
    assert interval["lower"] <= interval["point"] <= interval["upper"]


def test_bootstrap_is_reproducible_from_its_seed():
    labels = np.array([1] * 30 + [0] * 10)
    probabilities = np.concatenate(
        [np.linspace(0.4, 0.99, 30), np.linspace(0.01, 0.6, 10)]
    )
    predictions = (probabilities >= 0.5).astype(int)
    args = (labels, predictions, probabilities, "roc_auc")
    first = resnet18.ci_half_width(
        __import__("training.grade.metrics", fromlist=["x"]).bootstrap_interval(*args)
    )
    second = resnet18.ci_half_width(
        __import__("training.grade.metrics", fromlist=["x"]).bootstrap_interval(*args)
    )
    assert first == second


def test_checkpoint_selection_prefers_the_simpler_model_on_a_tie():
    runs = [
        {"configuration": {"name": "frozen_trunk"}, "best_epoch": 5,
         "best_balanced_accuracy": 0.900},
        {"configuration": {"name": "full_lr1e-4"}, "best_epoch": 9,
         "best_balanced_accuracy": 0.905},
        {"configuration": {"name": "full_lr3e-4"}, "best_epoch": 3,
         "best_balanced_accuracy": 0.907},
    ]
    selection = resnet18.select_checkpoint(runs)
    assert selection["leader_by_raw_score"] == "full_lr3e-4"
    assert selection["selected_configuration"] == "frozen_trunk"
    assert selection["simpler_model_preferred_over_leader"] is True
    assert selection["selected_epoch"] == 5


def test_checkpoint_selection_takes_a_clear_winner():
    runs = [
        {"configuration": {"name": "frozen_trunk"}, "best_epoch": 5,
         "best_balanced_accuracy": 0.80},
        {"configuration": {"name": "full_lr1e-4"}, "best_epoch": 9,
         "best_balanced_accuracy": 0.95},
        {"configuration": {"name": "full_lr3e-4"}, "best_epoch": 3,
         "best_balanced_accuracy": 0.90},
    ]
    selection = resnet18.select_checkpoint(runs)
    assert selection["selected_configuration"] == "full_lr1e-4"
    assert selection["simpler_model_preferred_over_leader"] is False
    assert selection["decided_using"].startswith("validation only")


def test_escalation_rule_says_no_when_the_margin_is_inside_the_bar():
    reference = {
        "balanced_accuracy": 0.930,
        "roc_auc": 0.940,
        "ci_half_width_balanced_accuracy": 0.040,
    }
    cnn = {"metrics": {"balanced_accuracy": {"point": 0.950},
                       "roc_auc": {"point": 0.960}}}
    decision = resnet18.escalation_decision(reference, cnn)
    assert decision["difference"] == pytest.approx(0.020)
    assert decision["criterion_satisfied"] is False
    assert "does NOT clear" in decision["conclusion"]
    assert decision["test_split_used"] is False


def test_escalation_rule_says_yes_only_beyond_the_bar():
    reference = {
        "balanced_accuracy": 0.930,
        "roc_auc": 0.940,
        "ci_half_width_balanced_accuracy": 0.040,
    }
    cnn = {"metrics": {"balanced_accuracy": {"point": 0.990},
                       "roc_auc": {"point": 0.995}}}
    decision = resnet18.escalation_decision(reference, cnn)
    assert decision["criterion_satisfied"] is True
    assert decision["reference_is_non_circular"] is True


def test_escalation_compares_against_the_non_circular_baseline():
    """A guard against the 0.987 figure creeping back in as the bar."""
    assert resnet18.REFERENCE["feature_subset"] == "compartment_free"
    subset = features.FEATURE_SUBSETS["compartment_free"]
    assert "has_enhancing" not in subset
    assert "has_necrosis" not in subset
    assert len(subset) == 13


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def test_temperature_is_fitted_on_train_and_recorded_as_such():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    # Over-confident probabilities: a temperature above 1 should soften them.
    probabilities = np.where(labels == 1, 0.98, 0.02)
    probabilities = np.clip(probabilities + rng.normal(0, 0.2, 200), 0.01, 0.99)
    fitted = resnet18.fit_temperature(probabilities, labels)
    assert fitted["validation_used_to_fit"] is False
    assert fitted["test_used_to_fit"] is False
    assert fitted["train_nll_after"] <= fitted["train_nll_before"] + 1e-9
    assert 0.05 <= fitted["temperature"] <= 20.0


def test_temperature_of_one_is_the_identity():
    probabilities = np.array([0.1, 0.5, 0.9])
    assert np.allclose(resnet18.apply_temperature(probabilities, 1.0), probabilities)


def test_brier_score_matches_its_definition():
    assert resnet18.brier_score([1, 0], [0.75, 0.25]) == pytest.approx(0.0625)


def test_calibration_report_labels_the_headline_as_uncalibrated():
    rng = np.random.default_rng(1)
    val = {
        "label": np.array([1] * 60 + [0] * 20),
        "probability": np.clip(
            np.concatenate([rng.normal(0.8, 0.1, 60), rng.normal(0.2, 0.1, 20)]),
            0.01,
            0.99,
        ),
    }
    train = {
        "label": np.array([1] * 100 + [0] * 40),
        "probability": np.clip(
            np.concatenate([rng.normal(0.8, 0.1, 100), rng.normal(0.2, 0.1, 40)]),
            0.01,
            0.99,
        ),
    }
    report = resnet18.calibration_report(val, train)
    assert report["headline_probabilities_are"] == "uncalibrated"
    assert report["unit"] == "patient"
    assert 0.0 <= report["uncalibrated"]["ece"] <= 1.0
    assert 0.0 <= report["uncalibrated"]["brier"] <= 1.0
    assert "secondary" in report["calibrated_secondary"]["status"]


# --------------------------------------------------------------------------
# Exposure and failure analysis
# --------------------------------------------------------------------------


def test_exposure_stratum_without_two_classes_is_marked_inestimable():
    records = [
        {"patient_id": "A", "segmentation_exposure_status": "exposed"},
        {"patient_id": "B", "segmentation_exposure_status": "exposed"},
        {"patient_id": "C", "segmentation_exposure_status": "unexposed"},
        {"patient_id": "D", "segmentation_exposure_status": "unexposed"},
    ]
    scores = {
        "patient_ids": ["A", "B", "C", "D"],
        "label": np.array([1, 1, 1, 0]),
        "prediction": np.array([1, 1, 1, 0]),
        "probability": np.array([0.9, 0.8, 0.7, 0.2]),
    }
    breakdown = resnet18.exposure_breakdown(records, scores)
    assert breakdown["strata"]["exposed"]["estimable"] is False
    assert breakdown["strata"]["exposed"]["balanced_accuracy"] is None
    assert breakdown["strata"]["unexposed"]["estimable"] is True
    assert "perfectly collinear" in breakdown["interpretation_limit"]


def test_failure_analysis_records_every_required_field(loaded: dict):
    records = loaded["val_records"]
    stacks = loaded["stacks"]
    patients = sorted(r["patient_id"] for r in records)
    labels = np.array(
        [next(r["binary_grade"] for r in records if r["patient_id"] == p) for p in patients]
    )
    scores = {
        "patient_ids": patients,
        "label": labels,
        "prediction": 1 - labels,  # force every patient to be an error
        "probability": np.full(len(patients), 0.52),
        "n_slices": np.array([stacks[p].shape[0] for p in patients]),
    }
    analysis = resnet18.failure_analysis(records, scores, stacks)
    assert analysis["n_misclassified"] == len(patients)
    for row in analysis["misclassified"]:
        for field in (
            "patient_id",
            "true_original_who_grade",
            "predicted_binary_grade",
            "probability",
            "number_of_slices",
            "mean_mask_fraction_of_roi",
            "exposure_status",
        ):
            assert field in row
    assert analysis["patterns"]["borderline_probability"][
        "n_misclassified_that_are_borderline"
    ] == len(patients)
    assert "after the checkpoint was frozen" in analysis["protocol_note"]


# --------------------------------------------------------------------------
# Test-set isolation
# --------------------------------------------------------------------------


def test_the_loader_refuses_the_test_split_by_name(cache: dict):
    with pytest.raises(features.TestSplitAccessError):
        cnn_data.load_patient_index(
            cache["manifest"], cache["cache"], splits=("train", "test")
        )


def test_the_loader_refuses_the_test_split_alone(cache: dict):
    with pytest.raises(features.TestSplitAccessError):
        cnn_data.load_patient_index(cache["manifest"], cache["cache"], splits=("test",))


def test_no_test_patient_reaches_the_index_even_though_the_cache_has_one(cache: dict):
    """The opportunity exists on disk; the loader does not take it."""
    assert (cache["cache"] / "test").is_dir()
    assert list((cache["cache"] / "test").glob("*.npy"))
    records = cnn_data.load_patient_index(cache["manifest"], cache["cache"])
    assert {r["dataset_split"] for r in records} == {"train", "val"}
    assert all("test" not in str(r["cache_path"].parent.name) for r in records)


def test_no_test_file_is_opened_during_a_full_load(cache: dict, monkeypatch):
    """Instrumented rather than argued: every np.load path is recorded."""
    opened: list[str] = []
    original = np.load

    def recording_load(path, *args, **kwargs):
        opened.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", recording_load)
    records = cnn_data.load_patient_index(cache["manifest"], cache["cache"])
    cnn_data.load_split(records)
    assert opened
    assert not any("/test/" in path for path in opened)
    assert not any("_FU" in path for path in opened)


def test_the_module_declares_the_test_split_untouched():
    source = (TRAINING_DIR / "grade" / "resnet18.py").read_text(encoding="utf-8")
    assert '"metrics_calculated": False' in source
    assert '"used_for_any_selection": False' in source


# --------------------------------------------------------------------------
# The pre-registration is the contract
# --------------------------------------------------------------------------


def test_pre_registration_exists_and_fixes_the_comparison():
    text = (DOCS_DIR / "grade_resnet18_preregistration.md").read_text(encoding="utf-8")
    assert "compartment_free" in text
    assert "0.930" in text
    assert "Ties go to the simpler model" in text


def test_the_pre_registered_search_space_is_three_configurations():
    assert len(resnet18.CONFIGURATIONS) == 3
    assert [c["name"] for c in resnet18.CONFIGURATIONS] == [
        "frozen_trunk",
        "full_lr1e-4",
        "full_lr3e-4",
    ]
    assert resnet18.SEED == 20240517
    assert resnet18.TRAINING["max_epochs"] == 25


def test_the_frozen_manifest_still_holds_the_expected_split():
    """298 / 99 / 98, from the manifest this phase is pinned to."""
    with (DOCS_DIR / "grade_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if "_FU" not in r["study_id"]]
    counts = {
        split: sum(1 for r in rows if r["dataset_split"] == split)
        for split in ("train", "val", "test")
    }
    assert counts == {"train": 298, "val": 99, "test": 98}


# --------------------------------------------------------------------------
# The generated artefacts, where this host has them
# --------------------------------------------------------------------------


def _artefact(name: str):
    path = DOCS_DIR / name
    if not path.is_file():
        pytest.skip(f"{name} not generated on this host")
    return json.loads(path.read_text(encoding="utf-8"))


def test_generated_config_records_a_four_channel_non_circular_input():
    config = _artefact("grade_resnet18_config.json")
    assert config["input"]["model_input_channels"] == ["t1c", "flair", "t2", "mask"]
    assert config["input"]["compartment_channels_provided"] is None
    assert config["input"]["compartment_presence_flags_provided"] is None
    assert config["input"]["t1_provided_to_model"] is False
    assert config["counts"]["train_patients"] == 298
    assert config["counts"]["val_patients"] == 99
    assert config["test_split"]["loaded"] is False
    assert config["test_split"]["metrics_calculated"] is False
    assert config["research_only"] is True


def test_generated_metrics_are_patient_level_with_intervals():
    metrics = _artefact("grade_resnet18_metrics.json")
    assert metrics["unit"] == "patient"
    assert metrics["split"] == "val"
    assert metrics["confidence_intervals"]["resampling_unit"].startswith("patient")
    report = metrics["resnet18"]
    assert report["n_patients"] == 99
    interval = report["metrics"]["balanced_accuracy"]
    assert interval["lower"] <= interval["point"] <= interval["upper"]
    assert metrics["escalation"]["reference_is_non_circular"] is True
    assert metrics["test_split"]["metrics_calculated"] is False
