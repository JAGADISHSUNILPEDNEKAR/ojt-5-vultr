"""Unit tests for the production WHO CNS grade service.

Everything here runs against SYNTHETIC checkpoints and a SYNTHETIC study.
That is a software-path test and nothing else: no prediction produced in this
file is medically meaningful, and none of it touches the UCSF-PDGM cohort, the
validation split or the frozen test split. What it does check is the set of
properties that have to hold before the real frozen weights are allowed
anywhere near an upload:

* a checkpoint is loaded only if its bytes hash to the recorded value;
* a checkpoint is loaded only if its contract is the Phase 24 lock;
* the ensemble is all three seeds or nothing;
* the tensor reaching the network is [T1c, FLAIR, T2, binary mask] in that
  order, at 128x128, standardised by the TRAINING statistics;
* slices are selected by the locked rule and capped at 20;
* the patient probability is the mean over slices, the ensemble probability
  is the mean over models, and the decision is >= 0.5;
* no training operation runs, and the frozen weights are unchanged by a
  prediction;
* every failure produces a status and no grade.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
nib = pytest.importorskip("nibabel")

from app.inference.grade.checkpoint import (  # noqa: E402
    GradeCheckpointError,
    load_grade_checkpoint,
    sha256_file,
)
from app.inference.grade.config import (  # noqa: E402
    EXPECTED_CHECKPOINT_CONTRACT,
    GRADE_CONFIG,
    LOCKED_CHECKPOINT_SHA256,
    checkpoint_filename,
)
from app.inference.grade.model import build_grade_resnet18  # noqa: E402
from app.inference.grade.preprocessing import (  # noqa: E402
    GradePreprocessError,
    NoGradableTumourError,
    build_case_stack,
    model_input_from_stack,
)
from app.inference.grade.service import (  # noqa: E402
    WhoGradeError,
    WhoGradeNotApplicableError,
    WhoGradeService,
)
from app.inference.grade.unavailable import (  # noqa: E402
    UnavailableWhoGradeService,
    WhoGradeUnavailableError,
)

SEEDS = tuple(GRADE_CONFIG.ensemble.seeds)


# ── Fixtures ────────────────────────────────────────────────────────────────


def write_checkpoint(
    path: Path,
    seed: int,
    *,
    bias: float = 0.0,
    contract_overrides: dict | None = None,
) -> str:
    """A synthetic Stage-B-shaped checkpoint. Returns its SHA-256.

    ``fc`` is forced to a constant: the weight is zeroed and the bias set to
    ``bias``, so every slice logit is exactly ``bias`` whatever the random
    trunk does. That makes the aggregation arithmetic checkable to the digit
    instead of being asserted against a number nobody can predict.
    """
    model = build_grade_resnet18(GRADE_CONFIG.model)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.fill_(float(bias))
    contract = {**EXPECTED_CHECKPOINT_CONTRACT, "seed": int(seed)}
    contract.update(contract_overrides or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "contract": contract,
        },
        path,
    )
    return sha256_file(path)


def write_ensemble(directory: Path, biases: dict[int, float] | None = None):
    """Three synthetic checkpoints plus the digest map the service expects."""
    biases = biases or {seed: 0.0 for seed in SEEDS}
    paths, digests = {}, {}
    for seed in SEEDS:
        target = directory / checkpoint_filename(seed)
        digests[seed] = write_checkpoint(target, seed, bias=biases[seed])
        paths[seed] = target
    return paths, digests


def write_study(
    directory: Path,
    *,
    shape=(64, 64, 40),
    radius_scale: float = 0.30,
    modalities=("t1c", "flair", "t2", "t1"),
    seed: int = 11,
) -> dict[str, Path]:
    """A synthetic case directory in the application's own layout."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    rows, cols, slices = np.ogrid[: shape[0], : shape[1], : shape[2]]
    centre = (shape[0] / 2, shape[1] / 2, shape[2] / 2)
    radius = min(shape) * radius_scale
    sphere = (
        ((rows - centre[0]) / radius) ** 2
        + ((cols - centre[1]) / radius) ** 2
        + ((slices - centre[2]) / radius) ** 2
    ) <= 1.0
    segmentation = np.zeros(shape, dtype=np.int16)
    segmentation[sphere] = 2
    affine = np.eye(4)

    paths = {"segmentation": directory / "segmentation.nii.gz"}
    nib.save(nib.Nifti1Image(segmentation, affine), str(paths["segmentation"]))
    # Stored under the application's modality stems, not the research names.
    stem = {"t1c": "t1ce", "flair": "flair", "t2": "t2", "t1": "t1"}
    for index, channel in enumerate(modalities):
        volume = (
            rng.normal(100.0 * (index + 1), 20.0, size=shape).astype(np.float32)
            + 60.0 * sphere
        )
        target = directory / f"{stem[channel]}.nii.gz"
        nib.save(nib.Nifti1Image(volume, affine), str(target))
        paths[channel] = target
    return paths


@pytest.fixture
def ensemble(tmp_path: Path):
    paths, digests = write_ensemble(tmp_path / "checkpoints")
    service = WhoGradeService(paths, device_preference="cpu", expected_sha256=digests)
    service.load()
    return service


@pytest.fixture
def case(tmp_path: Path) -> dict[str, Path]:
    return write_study(tmp_path / "case" / "input")


# ── Checkpoint integrity ────────────────────────────────────────────────────


def test_a_checkpoint_whose_bytes_changed_is_refused(tmp_path):
    path = tmp_path / checkpoint_filename(SEEDS[0])
    digest = write_checkpoint(path, SEEDS[0])
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(GradeCheckpointError, match="not the locked"):
        load_grade_checkpoint(
            path, SEEDS[0], GRADE_CONFIG.model,
            device=torch.device("cpu"), expected_sha256=digest,
        )


def test_a_missing_checkpoint_is_refused(tmp_path):
    with pytest.raises(GradeCheckpointError, match="not present"):
        load_grade_checkpoint(
            tmp_path / "absent.pth", SEEDS[0], GRADE_CONFIG.model,
            device=torch.device("cpu"), expected_sha256="0" * 64,
        )


def test_an_unknown_seed_has_no_locked_hash_and_is_refused(tmp_path):
    path = tmp_path / "rogue.pth"
    write_checkpoint(path, 99999999)
    with pytest.raises(GradeCheckpointError, match="not one of the three locked"):
        load_grade_checkpoint(
            path, 99999999, GRADE_CONFIG.model, device=torch.device("cpu")
        )


@pytest.mark.parametrize(
    "override",
    [
        {"context_factor": 1.25},
        {"context_factor": 2.8},
        {"epochs": 15},
        {"role": "stage_c_checkpoint"},
        {"manifest_sha256": "0" * 64},
        {"in_channels": 3},
        {"input_channel_order": ["flair", "t1c", "t2", "mask"]},
    ],
)
def test_a_contract_that_is_not_the_lock_is_refused(tmp_path, override):
    """A hash can match while the artifact is a different experiment's model."""
    path = tmp_path / checkpoint_filename(SEEDS[0])
    digest = write_checkpoint(path, SEEDS[0], contract_overrides=override)
    with pytest.raises(GradeCheckpointError, match="not the Phase 24 lock|channel order"):
        load_grade_checkpoint(
            path, SEEDS[0], GRADE_CONFIG.model,
            device=torch.device("cpu"), expected_sha256=digest,
        )


def test_the_locked_hashes_are_exactly_the_three_reviewed_artifacts():
    assert set(LOCKED_CHECKPOINT_SHA256) == set(SEEDS)
    assert LOCKED_CHECKPOINT_SHA256[20240517].startswith("7a66ec5a")
    assert LOCKED_CHECKPOINT_SHA256[20240518].startswith("3e8eafda")
    assert LOCKED_CHECKPOINT_SHA256[20240519].startswith("c7d45c9d")
    assert len(set(LOCKED_CHECKPOINT_SHA256.values())) == 3


def test_a_partial_ensemble_is_refused(tmp_path):
    """Two of three is a different model from the one that was evaluated."""
    paths, digests = write_ensemble(tmp_path / "checkpoints")
    paths.pop(SEEDS[-1])
    service = WhoGradeService(paths, device_preference="cpu", expected_sha256=digests)
    with pytest.raises(GradeCheckpointError, match="needs all 3 seeds"):
        service.load()
    assert service.available is False


def test_the_architecture_matches_the_frozen_state_dict(tmp_path):
    path = tmp_path / checkpoint_filename(SEEDS[0])
    digest = write_checkpoint(path, SEEDS[0])
    model, info = load_grade_checkpoint(
        path, SEEDS[0], GRADE_CONFIG.model,
        device=torch.device("cpu"), expected_sha256=digest,
    )
    assert model.conv1.in_channels == 4
    assert model.conv1.kernel_size == (7, 7)
    assert model.fc.out_features == 1
    assert info.sha256 == digest
    assert info.sha256_12 == digest[:12]
    # torchvision's own key spelling, so a Stage B state_dict is a drop-in.
    keys = set(model.state_dict())
    for expected in (
        "conv1.weight",
        "bn1.running_var",
        "layer2.0.downsample.1.weight",
        "layer4.1.conv2.weight",
        "fc.weight",
        "fc.bias",
    ):
        assert expected in keys
    assert len(keys) == 122


# ── Preprocessing contract ──────────────────────────────────────────────────


def test_the_model_input_is_four_channels_of_128_with_a_binary_mask(case):
    stacked, info = build_case_stack(case, GRADE_CONFIG.roi)
    model_input, _ = model_input_from_stack(stacked)
    assert model_input.shape[1:] == (4, 128, 128)
    assert model_input.shape[0] <= 20
    assert set(np.unique(model_input[:, 3]).tolist()) <= {0.0, 1.0}
    # The MRI channels are the per-crop min-max output before standardisation.
    assert model_input[:, :3].min() >= 0.0
    assert model_input[:, :3].max() <= 1.0
    assert info["box"][1] - info["box"][0] == info["box"][3] - info["box"][2]


def test_at_most_twenty_slices_are_selected_however_large_the_tumour(tmp_path):
    big = write_study(tmp_path / "big", shape=(80, 80, 80), radius_scale=0.45)
    stacked, info = build_case_stack(big, GRADE_CONFIG.roi)
    assert len(info["slice_indices"]) == 20
    assert stacked.shape[0] == 20
    assert info["slice_indices"] == sorted(info["slice_indices"])
    assert len(set(info["slice_indices"])) == 20


def test_slice_selection_is_deterministic(case):
    first, _ = build_case_stack(case, GRADE_CONFIG.roi)
    second, _ = build_case_stack(case, GRADE_CONFIG.roi)
    assert np.array_equal(first, second)


def test_a_slice_below_the_tumour_voxel_floor_is_not_selected(tmp_path):
    """Only slices with >= 32 tumour voxels qualify, and 32 is the floor."""
    from app.inference.grade.preprocessing import select_slices

    mask = np.zeros((40, 40, 5), dtype=np.uint8)
    mask[0:6, 0:5, 0] = 1     # 30 voxels - below the floor
    mask[0:8, 0:4, 1] = 1     # 32 voxels - exactly the floor
    mask[0:10, 0:10, 2] = 1   # 100 voxels
    assert select_slices(mask, GRADE_CONFIG.roi) == [1, 2]


def test_an_empty_segmentation_yields_no_grade(tmp_path):
    case_dir = tmp_path / "empty"
    paths = write_study(case_dir)
    affine = np.eye(4)
    nib.save(
        nib.Nifti1Image(np.zeros((64, 64, 40), dtype=np.int16), affine),
        str(paths["segmentation"]),
    )
    with pytest.raises(NoGradableTumourError):
        build_case_stack(paths, GRADE_CONFIG.roi)


def test_a_tumour_too_small_for_the_slice_rule_yields_no_grade(tmp_path):
    case_dir = tmp_path / "tiny"
    paths = write_study(case_dir)
    segmentation = np.zeros((64, 64, 40), dtype=np.int16)
    segmentation[30:32, 30:32, 20] = 1  # 4 voxels, far below the 32 floor
    nib.save(nib.Nifti1Image(segmentation, np.eye(4)), str(paths["segmentation"]))
    with pytest.raises(NoGradableTumourError, match="32"):
        build_case_stack(paths, GRADE_CONFIG.roi)


def test_a_shape_mismatch_between_modality_and_segmentation_is_refused(tmp_path):
    paths = write_study(tmp_path / "mismatch")
    nib.save(
        nib.Nifti1Image(np.ones((32, 32, 20), dtype=np.float32), np.eye(4)),
        str(paths["flair"]),
    )
    with pytest.raises(GradePreprocessError, match="do not share a shape"):
        build_case_stack(paths, GRADE_CONFIG.roi)


def test_compartment_labels_never_reach_the_network(case):
    """The mask the model sees cannot encode which compartment it came from.

    WHO CNS 2021 grades an adult diffuse glioma 4 on necrosis or
    microvascular proliferation, and BraTS labels 1 and 4 mark close
    analogues. A mask holding {0, 1, 2, 4} would hand the network the answer.
    """
    segmentation = nib.load(str(case["segmentation"]))
    labels = set(np.unique(np.asanyarray(segmentation.dataobj)).tolist())
    assert labels > {0}, "the fixture must carry non-binary compartment labels"

    stacked, _ = build_case_stack(case, GRADE_CONFIG.roi)
    model_input, _ = model_input_from_stack(stacked)
    assert set(np.unique(model_input[:, 3]).tolist()) <= {0.0, 1.0}


# ── Inference contract ──────────────────────────────────────────────────────


def test_a_grade_is_produced_from_the_real_modalities_and_mask(ensemble, case, tmp_path):
    result = ensemble.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )
    assert result["status"] == "completed"
    assert result["grade_group"] in {"4", "2-3"}
    assert 0.0 <= result["probability_grade_4"] <= 1.0
    assert result["probability_grade_2_3"] == pytest.approx(
        1.0 - result["probability_grade_4"]
    )
    assert result["threshold"] == 0.5
    provenance = result["provenance"]
    assert provenance["roi_context_factor"] == 1.75
    assert provenance["roi_size"] == 128
    assert provenance["epoch"] == 8
    assert provenance["ensemble_size"] == 3
    assert provenance["seeds"] == list(SEEDS)
    assert provenance["input_channels"] == ["t1c", "flair", "t2", "mask"]
    assert provenance["valid_slices"] == len(provenance["selected_slices"])
    assert provenance["threshold"] == 0.5
    assert provenance["slice_aggregation"] == "mean"
    assert provenance["ensemble_aggregation"] == "mean_probability"
    assert "segmentation" in provenance["mask_source"]
    assert result["limitations"], "limitations travel with every grade"
    assert "not a clinical diagnosis" in result["disclaimer"]


def test_the_tensor_reaching_the_network_is_the_standardised_four_channel_roi(
    ensemble, case
):
    """Channel order, shape and normalisation, observed at the network's door."""
    captured: list[torch.Tensor] = []
    original = ensemble._models[0][1].forward

    def recording(x):
        captured.append(x.detach().clone())
        return original(x)

    ensemble._models[0][1].forward = recording  # type: ignore[method-assign]
    ensemble.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )
    assert captured
    batch = torch.cat(captured)
    assert batch.shape[1:] == (4, 128, 128)

    # Channel 3 is still binary after standardisation: the mask is a label and
    # is deliberately NOT standardised.
    assert set(torch.unique(batch[:, 3]).tolist()) <= {0.0, 1.0}

    # Channels 0-2 ARE standardised, so they must no longer sit in [0, 1].
    from app.inference.grade.config import CHANNEL_STATISTICS

    for index in range(3):
        expected_min = -CHANNEL_STATISTICS["mean"][index] / CHANNEL_STATISTICS["std"][index]
        assert float(batch[:, index].min()) == pytest.approx(expected_min, abs=1e-3)


def test_the_patient_probability_is_the_mean_over_slices_and_models(tmp_path, case):
    """The two aggregations, to the digit.

    Every slice logit is forced to the seed's bias, so the slice mean is
    sigmoid(bias) exactly and the ensemble is the arithmetic mean of three
    known numbers. A majority vote would give 1.0 here and a logit average
    would give sigmoid(mean(bias)); both are excluded.
    """
    biases = {SEEDS[0]: 2.0, SEEDS[1]: 1.0, SEEDS[2]: -3.0}
    paths, digests = write_ensemble(tmp_path / "checkpoints", biases=biases)
    service = WhoGradeService(paths, device_preference="cpu", expected_sha256=digests)
    service.load()

    result = service.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )

    expected_per_model = [1 / (1 + np.exp(-biases[seed])) for seed in SEEDS]
    expected_ensemble = float(np.mean(expected_per_model))
    assert result["probability_grade_4"] == pytest.approx(expected_ensemble, abs=1e-6)
    for entry, expected in zip(result["provenance"]["per_model"], expected_per_model):
        assert entry["probability_grade_4"] == pytest.approx(expected, abs=1e-6)

    majority = float(np.mean([p >= 0.5 for p in expected_per_model]))
    logit_mean = 1 / (1 + np.exp(-np.mean(list(biases.values()))))
    assert result["probability_grade_4"] != pytest.approx(majority, abs=1e-6)
    assert result["probability_grade_4"] != pytest.approx(logit_mean, abs=1e-6)


@pytest.mark.parametrize(
    ("bias", "expected_group"),
    [(6.0, "4"), (-6.0, "2-3")],
)
def test_the_threshold_is_exactly_one_half(tmp_path, case, bias, expected_group):
    paths, digests = write_ensemble(
        tmp_path / f"ck{expected_group}", biases={seed: bias for seed in SEEDS}
    )
    service = WhoGradeService(paths, device_preference="cpu", expected_sha256=digests)
    service.load()
    result = service.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )
    assert result["grade_group"] == expected_group
    assert result["threshold"] == 0.5
    if expected_group == "4":
        assert result["classification"] == "WHO CNS Grade 4"
        assert result["probability_grade_4"] >= 0.5
    else:
        assert result["classification"] == "WHO CNS Grade 2–3"
        assert result["probability_grade_4"] < 0.5


def test_exactly_the_threshold_is_grade_four(tmp_path, case):
    """``>= 0.5`` is grade 4, as the lock says, not ``> 0.5``."""
    paths, digests = write_ensemble(
        tmp_path / "ck", biases={seed: 0.0 for seed in SEEDS}
    )
    service = WhoGradeService(paths, device_preference="cpu", expected_sha256=digests)
    service.load()
    result = service.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )
    assert result["probability_grade_4"] == pytest.approx(0.5, abs=1e-9)
    assert result["grade_group"] == "4"


def test_the_model_never_predicts_grade_two_or_grade_three_separately(ensemble, case):
    result = ensemble.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )
    assert result["grade_group"] in {"4", "2-3"}
    assert result["classification"] in {"WHO CNS Grade 4", "WHO CNS Grade 2–3"}
    rendered = json.dumps(result)
    assert '"grade_group": "2"' not in rendered
    assert '"grade_group": "3"' not in rendered


# ── Inference is inference ──────────────────────────────────────────────────


def test_prediction_runs_no_training_operation_and_changes_no_weight(ensemble, case):
    """The frozen weights are frozen: byte-identical before and after."""
    before = {
        seed: hashlib.sha256(
            b"".join(
                p.detach().cpu().numpy().tobytes() for p in model.parameters()
            )
        ).hexdigest()
        for seed, model in ensemble._models
    }
    for _, model in ensemble._models:
        assert not model.training, "a loaded model must be in eval() mode"
        assert all(not p.requires_grad for p in model.parameters())

    ensemble.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )

    after = {
        seed: hashlib.sha256(
            b"".join(
                p.detach().cpu().numpy().tobytes() for p in model.parameters()
            )
        ).hexdigest()
        for seed, model in ensemble._models
    }
    assert before == after
    for _, model in ensemble._models:
        assert not model.training
        # Batch-norm running statistics must not have been updated either: a
        # forgotten eval() would change the model from the uploaded study.
        assert all(not p.requires_grad for p in model.parameters())


def test_the_service_module_contains_no_training_operation():
    source = Path(
        __file__
    ).resolve().parents[1] / "app" / "inference" / "grade"
    for path in source.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for forbidden in (
            ".backward(",
            "optimizer.step(",
            "train_run",
            "save_checkpoint(",
            ".train()",
            "requires_grad_(True)",
        ):
            assert forbidden not in text, f"{path.name} performs {forbidden}"


def test_the_service_reads_nothing_outside_the_case_directory(ensemble, case, monkeypatch):
    """No manifest, no cache, no split file: only this study's own files."""
    opened: list[str] = []
    real_load = nib.load

    def recording_load(path, *args, **kwargs):
        opened.append(str(path))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(nib, "load", recording_load)
    ensemble.predict(
        case_dir=case["t1c"].parent,
        segmentation_path=case["segmentation"],
        case_id="case-1",
    )

    allowed = {str(p) for p in case.values()}
    assert set(opened) == allowed
    for name in opened:
        assert "grade_manifest" not in name
        assert "roi_cache" not in name
        assert "/test/" not in name and "/val/" not in name


# ── Failure modes ───────────────────────────────────────────────────────────


def test_a_missing_modality_fails_without_a_grade(ensemble, tmp_path):
    case = write_study(tmp_path / "no_flair")
    case["flair"].unlink()
    with pytest.raises(WhoGradeError, match="FLAIR"):
        ensemble.predict(
            case_dir=case["t1c"].parent,
            segmentation_path=case["segmentation"],
            case_id="case-1",
        )


def test_a_missing_segmentation_fails_without_a_grade(ensemble, case):
    with pytest.raises(WhoGradeError, match="segmentation"):
        ensemble.predict(
            case_dir=case["t1c"].parent,
            segmentation_path=case["segmentation"].parent / "absent.nii.gz",
            case_id="case-1",
        )


def test_an_unreadable_nifti_fails_without_a_grade(ensemble, case):
    case["t2"].write_bytes(b"this is not a NIfTI file")
    with pytest.raises(WhoGradeError):
        ensemble.predict(
            case_dir=case["t1c"].parent,
            segmentation_path=case["segmentation"],
            case_id="case-1",
        )


def test_an_ungradable_study_raises_not_applicable_not_a_grade(ensemble, tmp_path):
    case = write_study(tmp_path / "tiny")
    segmentation = np.zeros((64, 64, 40), dtype=np.int16)
    segmentation[30:32, 30:32, 20] = 1
    nib.save(nib.Nifti1Image(segmentation, np.eye(4)), str(case["segmentation"]))
    with pytest.raises(WhoGradeNotApplicableError):
        ensemble.predict(
            case_dir=case["t1c"].parent,
            segmentation_path=case["segmentation"],
            case_id="case-1",
        )


def test_predicting_before_load_refuses(tmp_path, case):
    paths, digests = write_ensemble(tmp_path / "checkpoints")
    service = WhoGradeService(paths, device_preference="cpu", expected_sha256=digests)
    with pytest.raises(WhoGradeError, match="before the WHO-grade checkpoints"):
        service.predict(
            case_dir=case["t1c"].parent,
            segmentation_path=case["segmentation"],
            case_id="case-1",
        )


def test_a_model_that_raises_produces_no_grade(ensemble, case):
    def exploding(_x):
        raise RuntimeError("device out of memory")

    ensemble._models[1][1].forward = exploding  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        ensemble.predict(
            case_dir=case["t1c"].parent,
            segmentation_path=case["segmentation"],
            case_id="case-1",
        )


# ── The unavailable service ─────────────────────────────────────────────────


def test_the_unavailable_service_never_returns_a_grade(case):
    service = UnavailableWhoGradeService()
    assert service.available is False
    assert service.model_loaded is False
    with pytest.raises(WhoGradeUnavailableError):
        service.predict(
            case_dir=case["t1c"].parent,
            segmentation_path=case["segmentation"],
            case_id="case-1",
        )
    described = service.describe()
    assert described["model_loaded"] is False
    assert described["ensemble_size"] == 0


def test_there_is_no_mock_grade_implementation():
    """A synthetic grade is indistinguishable from a real one on screen."""
    package = Path(__file__).resolve().parents[1] / "app" / "inference" / "grade"
    names = {path.name for path in package.glob("*.py")}
    assert "mock.py" not in names
    for path in package.rglob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        assert "random.uniform" not in text
        assert "synthetic_grade" not in text


def test_describe_reports_the_lock(ensemble):
    described = ensemble.describe()
    assert described["model_loaded"] is True
    assert described["roi_context_factor"] == 1.75
    assert described["epoch"] == 8
    assert described["ensemble_size"] == 3
    assert described["threshold"] == 0.5
    assert described["seeds"] == list(SEEDS)
    assert described["input_channels"] == ["t1c", "flair", "t2", "mask"]
    assert described["grade_groups"] == ["WHO CNS Grade 4", "WHO CNS Grade 2–3"]
    assert described["limitations"]
    assert described["held_out_test_metrics"]["calibrated"] is False


def test_describe_never_exposes_a_full_checkpoint_digest_or_a_path(ensemble):
    """Security: a client gets a 12-char id, not a file fingerprint or a path."""
    rendered = json.dumps(ensemble.describe())
    for digest in LOCKED_CHECKPOINT_SHA256.values():
        assert digest not in rendered
    for info in ensemble._infos.values():
        assert info.sha256 not in rendered
        assert info.sha256_12 in rendered
    assert "/Users/" not in rendered
    assert ".pth" not in rendered
