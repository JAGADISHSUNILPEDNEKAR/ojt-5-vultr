"""Contract tests for the checkpoint this repository actually ships.

``test_classification_model.py`` proves the *loader* rejects bad checkpoints,
using synthetic files written into ``tmp_path``. It never looks at
``models/classifier.pth``. So a checkpoint could be swapped for one trained
under a different label ordering, or for a randomly-initialised fixture, and
the whole suite would stay green while every prediction in production became
meaningless.

This file closes that gap: it asserts the shipped artefact itself.

It also pins the published evaluation numbers to the checkpoint. The figures
in ``docs/classification_v1_evaluation.json`` and
``docs/classification_v1_model_card.md`` are claims about a specific file; if
the file changes and the documents do not, the documents become wrong in a way
no other test can see.

Skipped, not failed, when the checkpoint is absent — a clone without
``git lfs pull`` is a legitimate state, and the application is designed to
report ``classification.status = "not_available"`` in exactly that case.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from app.inference.classification.checkpoint import (  # noqa: E402
    CHECKPOINT_FORMAT,
    ClassifierCheckpointError,
    file_digest_12,
    load_classifier_checkpoint,
)
from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_VERSION,
    EXPECTED_COMPAT_FINGERPRINT,
    LABEL_MAPPING_VERSION,
    PREPROCESSING_VERSION,
)
from app.inference.classification.model import build_classifier, count_parameters  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO_ROOT / "models" / "classifier.pth"
EVALUATION_JSON = REPO_ROOT / "docs" / "classification_v1_evaluation.json"

# Metadata without which a prediction cannot be traced back to a dataset, a
# label mapping and a preprocessing version. Every one of these is required;
# a checkpoint missing any of them is refused by the loader.
REQUIRED_METADATA = (
    "format",
    "model_state_dict",
    "compat_fingerprint",
    "class_keys",
    "config",
    "model_version",
    "dataset_version",
    "dataset_doi",
    "dataset_license",
    "preprocessing_version",
    "label_mapping_version",
    "epoch",
    "best_val_macro_f1",
    "val_metrics",
    "val_metrics_by_patient",
    "test_metrics",
    "test_metrics_by_patient",
    "training_config",
    "saved_at",
)

released_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.is_file(),
    reason=(
        "models/classifier.pth is not present (run `git lfs pull`). The "
        "application reports classification not_available in this state."
    ),
)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def payload() -> dict:
    """The raw checkpoint, read the way the production loader reads it.

    ``weights_only=True`` is the point of the fixture, not an incidental
    argument: a checkpoint carrying any non-primitive metadata object cannot
    be loaded by the service at all, so the test must fail here rather than
    reading it under permissive unpickling and reporting success.
    """
    return torch.load(CHECKPOINT, map_location=CPU, weights_only=True)


@pytest.fixture(scope="module")
def loaded():
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    info = load_classifier_checkpoint(CHECKPOINT, model, CLASSIFICATION_CONFIG, device=CPU)
    return model, info


# ── The file itself ──────────────────────────────────────────────────────────


@released_checkpoint
def test_the_shipped_checkpoint_loads_through_the_production_loader(loaded):
    """Not `torch.load` — the loader, with every compatibility gate active."""
    model, info = loaded
    assert info.format == CHECKPOINT_FORMAT
    assert info.fingerprint_verified is True
    assert info.sha256_12 == file_digest_12(CHECKPOINT)
    assert info.size_bytes == CHECKPOINT.stat().st_size


@released_checkpoint
@pytest.mark.parametrize("key", REQUIRED_METADATA)
def test_every_required_metadata_field_is_present(payload, key):
    assert key in payload, (
        f"the shipped checkpoint carries no {key!r}; a prediction from it could "
        f"not be traced to a dataset, label mapping or preprocessing version"
    )
    assert payload[key] is not None, f"{key!r} is present but null"


@released_checkpoint
def test_the_shipped_checkpoint_is_not_a_synthetic_fixture(payload, loaded):
    """A fixture's probabilities are indistinguishable from real ones on screen."""
    _, info = loaded
    assert info.synthetic_fixture is False
    assert not payload.get("synthetic_fixture")


@released_checkpoint
def test_the_weights_are_trained_rather_than_randomly_initialised(payload):
    """BatchNorm running statistics are the tell. A freshly built network has
    running_mean == 0 and running_var == 1 everywhere and has tracked zero
    batches; a trained one cannot."""
    state = payload["model_state_dict"]
    running_mean = state["bn1.running_mean"]
    running_var = state["bn1.running_var"]
    batches = int(state["bn1.num_batches_tracked"])

    assert batches > 0, "num_batches_tracked is 0 — this network never saw data"
    assert not torch.allclose(running_mean, torch.zeros_like(running_mean)), (
        "bn1.running_mean is all zeros — these are initialisation values"
    )
    assert not torch.allclose(running_var, torch.ones_like(running_var)), (
        "bn1.running_var is all ones — these are initialisation values"
    )


# ── Versioning and the compatibility contract ────────────────────────────────


@released_checkpoint
def test_versions_match_the_service_contract_exactly(payload):
    assert payload["format"] == CHECKPOINT_FORMAT
    assert tuple(payload["class_keys"]) == CLASS_KEYS
    assert payload["compat_fingerprint"] == EXPECTED_COMPAT_FINGERPRINT
    assert payload["dataset_version"] == DATASET_VERSION
    assert payload["dataset_doi"] == DATASET_DOI
    assert payload["dataset_license"] == DATASET_LICENSE
    assert payload["preprocessing_version"] == PREPROCESSING_VERSION
    assert payload["label_mapping_version"] == LABEL_MAPPING_VERSION


@released_checkpoint
def test_the_stored_config_matches_the_geometry_the_service_builds(payload):
    """The fingerprint already covers this, but a fingerprint match with a
    mismatched stored config would mean the fingerprint stopped hashing
    something it should."""
    stored = payload["config"]
    assert stored["model"] == dict(vars(CLASSIFICATION_CONFIG.model))
    assert stored["roi"] == dict(vars(CLASSIFICATION_CONFIG.roi))
    assert stored["inference"] == dict(vars(CLASSIFICATION_CONFIG.inference))


@released_checkpoint
def test_the_network_is_three_class_two_channel_as_documented(loaded):
    model, _ = loaded
    assert model.fc.out_features == 3 == len(CLASS_KEYS)
    assert model.conv1.in_channels == 2
    # 11.17M is quoted in the model card and the README.
    parameters = count_parameters(model)
    assert parameters == 11_174_915, parameters
    assert 11.0e6 < parameters < 11.3e6


@released_checkpoint
def test_a_prediction_from_the_shipped_weights_is_a_proper_distribution(loaded):
    import numpy as np

    from app.inference.classification.preprocessing import build_roi_input

    model, _ = loaded
    model.eval()
    rng = np.random.default_rng(0)
    image = rng.integers(100, 400, size=(512, 512)).astype(np.float32)
    mask = np.zeros((512, 512), dtype=np.uint8)
    image[200:260, 210:270] += 2000.0
    mask[200:260, 210:270] = 1

    tensor = torch.from_numpy(build_roi_input(image, mask, CLASSIFICATION_CONFIG.roi))
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor.unsqueeze(0)).float(), dim=1)[0]
    assert probabilities.shape == (3,)
    assert torch.isfinite(probabilities).all()
    assert abs(float(probabilities.sum()) - 1.0) < 1e-5
    assert float(probabilities.min()) >= 0.0


# ── The published numbers describe THIS file ─────────────────────────────────


@released_checkpoint
def test_the_checkpoint_records_patient_level_held_out_test_metrics(payload):
    """Patient level is the headline; a checkpoint that only carries slice
    metrics would let a slice number be published as the headline."""
    patient = payload["test_metrics_by_patient"]
    assert patient["split"].endswith("by-patient")
    assert patient["num_samples"] == 48
    assert patient["class_keys"] == list(CLASS_KEYS)
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "macro_roc_auc_ovr"):
        assert 0.0 <= patient[metric] <= 1.0


@released_checkpoint
@pytest.mark.skipif(
    not EVALUATION_JSON.is_file(),
    reason="docs/classification_v1_evaluation.json has not been generated",
)
def test_the_published_evaluation_describes_this_exact_checkpoint(payload):
    """Pins docs to the artefact. If the checkpoint is retrained and the docs
    are not regenerated, this fails rather than letting stale metrics ship."""
    published = json.loads(EVALUATION_JSON.read_text(encoding="utf-8"))
    checkpoint_block = published["checkpoint"]

    assert checkpoint_block["sha256_12"] == file_digest_12(CHECKPOINT), (
        "docs/classification_v1_evaluation.json was generated from a different "
        "checkpoint file. Re-run training/classification/release_evaluation.py."
    )
    assert checkpoint_block["model_version"] == payload["model_version"]
    assert checkpoint_block["compat_fingerprint"] == payload["compat_fingerprint"]
    assert checkpoint_block["fingerprint_verified"] is True
    assert checkpoint_block["synthetic_fixture"] is False

    embedded = payload["test_metrics_by_patient"]
    reproduced = published["test"]["patient_level_all_slices"]
    for metric in (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_roc_auc_ovr",
    ):
        assert abs(reproduced[metric] - embedded[metric]) < 1e-9, (
            f"published {metric} does not reproduce the checkpoint's own value"
        )
    assert reproduced["confusion_matrix"] == embedded["confusion_matrix"]


@released_checkpoint
def test_provenance_quotes_the_patient_level_metric_and_names_the_level():
    """The figure the UI shows next to a prediction must be the PRIMARY
    metric, not the secondary one.

    Patient level is how the product predicts — several slices aggregated into
    one answer — so the slice-level macro F1 (which is lower) standing in for
    it on screen would be a secondary metric displacing the headline. The
    level is stated in its own field so a client never has to infer it.
    """
    from app.inference.classification.service import TumourTypeClassificationService

    service = TumourTypeClassificationService(CHECKPOINT, device_preference="cpu")
    service.load()
    provenance = service._provenance(slice_indices=[1, 2, 3], elapsed=0.5)

    embedded = service._info
    assert provenance["held_out_test_macro_f1_level"] == "patient"
    assert provenance["held_out_test_macro_f1"] == pytest.approx(
        embedded.test_metrics_by_patient["macro_f1"]
    )
    assert provenance["held_out_test_macro_f1_slice_level"] == pytest.approx(
        embedded.test_metrics["macro_f1"]
    )
    # The two really are different numbers, so the distinction is not academic.
    assert provenance["held_out_test_macro_f1"] != provenance[
        "held_out_test_macro_f1_slice_level"
    ]


@released_checkpoint
@pytest.mark.skipif(
    not EVALUATION_JSON.is_file(),
    reason="docs/classification_v1_evaluation.json has not been generated",
)
def test_the_published_evaluation_reports_no_grade_or_malignancy_metric():
    """A grade column appearing in the evaluation artefact would mean someone
    manufactured labels the dataset does not carry."""
    text = EVALUATION_JSON.read_text(encoding="utf-8").lower()
    for forbidden in ("who_grade_accuracy", "grade_f1", "malignan", "benign"):
        assert forbidden not in text, f"{forbidden!r} appears in the evaluation artefact"


# ── Refusal still works against the real file's shape ────────────────────────


@released_checkpoint
def test_a_checkpoint_with_this_geometry_but_reordered_classes_is_refused(payload, tmp_path):
    """The realistic disaster: correct weights, correct fingerprint field,
    permuted class list. Every prediction would be mislabelled silently."""
    tampered = dict(payload)
    tampered["class_keys"] = list(reversed(list(CLASS_KEYS)))
    path = tmp_path / "reordered.pth"
    torch.save(tampered, path)

    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="class ordering"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)


@released_checkpoint
def test_the_real_weights_are_refused_when_flagged_as_a_fixture(payload, tmp_path):
    """The fixture flag is honoured regardless of how real the weights are."""
    flagged = dict(payload)
    flagged["synthetic_fixture"] = True
    path = tmp_path / "flagged.pth"
    torch.save(flagged, path)

    model = build_classifier(CLASSIFICATION_CONFIG.model)
    with pytest.raises(ClassifierCheckpointError, match="synthetic fixture"):
        load_classifier_checkpoint(path, model, CLASSIFICATION_CONFIG, device=CPU)
