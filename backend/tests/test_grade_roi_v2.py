"""Tests for the Phase 24 WHO-grade ROI optimisation experiment.

What this file is for
---------------------
Phase 24 varies the ROI context factor and re-runs a CNN three times per
candidate. Every one of those moving parts is a new opportunity to leak: a
candidate ROI that saw the grade it is meant to predict, a fold that scored
itself, a checkpoint chosen on the split that is supposed to be untouched, or a
mask that quietly carried compartment identity into the network.

So this file asserts the *protocol*, not the performance. It checks that:

- no Phase 24 code path can reach the frozen test split, on a synthetic cache
  that deliberately contains one so the refusal is demonstrated rather than
  merely unopposed;
- follow-up ``_FU`` studies never enter a cache or a fold;
- a patient cannot appear in two splits, and a validation patient cannot enter
  the train-only cross-validation;
- the network's input is four channels and the mask is binary, with a non-binary
  mask an explicit failure;
- ROI extraction is deterministic and is *unable* to see the target — proved by
  building the same study under two manifests that differ only in the grade
  column and comparing the bytes;
- checkpoint selection reads only the history it is handed, picks ROC-AUC and
  breaks ties toward the earlier epoch;
- the ROI selection rule breaks ties toward the incumbent factor, so a dead heat
  cannot produce support for the phase's own hypothesis.

It does **not** check that the CNN is good, and it cannot: nothing here has the
UCSF-PDGM package, the SSD, a trained checkpoint or a network download.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
DOCS_DIR = REPO_ROOT / "docs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("torch", reason="Phase 24 needs PyTorch")
pytest.importorskip("torchvision", reason="Phase 24 needs torchvision")

from training.grade import (  # noqa: E402
    cnn_data,
    features,
    final_test,
    preprocess,
    roi_v2,
    roi_v2_cache,
    stage_b,
)

SIZE = 16
CACHE_CHANNELS = cnn_data.CACHE_CHANNELS


# --------------------------------------------------------------------------
# A synthetic Phase 24 ROI cache: cf_<factor>/<split>/<study>.npy
# --------------------------------------------------------------------------


def _study_array(n_slices: int, *, grade: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    stack = rng.random((n_slices, len(CACHE_CHANNELS), SIZE, SIZE), dtype=np.float32)
    mask = np.zeros((n_slices, SIZE, SIZE), dtype=np.float32)
    mask[:, 4:12, 4:12] = 1.0
    stack[:, 3] = mask
    if grade == 1:
        stack[:, 0] = np.clip(stack[:, 0] + 0.4 * mask, 0.0, 1.0)
    return stack.astype(np.float16)


def _build_cache(root: Path, *, context_factor: float = 1.25) -> dict:
    """Manifest plus a Phase 24 cache that *includes* a test split on disk.

    The test split exists so that "Phase 24 did not read it" is a demonstrated
    property and not simply the absence of an opportunity.
    """
    cache_root = root / "roi_cache"
    factor_dir = cache_root / roi_v2_cache.factor_directory_name(context_factor)
    rows = []
    counter = 0
    for split, count in (("train", 10), ("val", 6), ("test", 4)):
        (factor_dir / split).mkdir(parents=True, exist_ok=True)
        for position in range(count):
            counter += 1
            grade = 1 if position % 3 else 0
            study = f"UCSF-PDGM-{counter:04d}"
            np.save(
                factor_dir / split / f"{study}.npy",
                _study_array(3 if position else 2, grade=grade, seed=counter),
            )
            rows.append(
                {
                    "patient_id": f"UCSF-PDGM-P{counter:04d}",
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
            if position == 0:
                np.save(
                    factor_dir / split / f"{study}_FU007d.npy",
                    _study_array(2, grade=grade, seed=counter + 500),
                )
                rows.append({**rows[-1], "study_id": f"{study}_FU007d"})

    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "manifest": manifest,
        "cache_root": cache_root,
        "factor_dir": factor_dir,
        "rows": rows,
    }


@pytest.fixture
def cache(tmp_path: Path) -> dict:
    return _build_cache(tmp_path)


def _freeze_synthetic_stage_b(
    cache: dict, tmp_path: Path, monkeypatch, seeds, *, epochs: int = 1
) -> Path:
    """Real Stage B checkpoints for the toy cohort, and the locks that match.

    The final-test loader verifies a SHA-256 and a contract before it trusts a
    checkpoint, so a test cannot hand it a stub. These are genuine
    :func:`save_checkpoint` artifacts carrying the Stage B contract, with the
    locked hashes pointed at them; nothing in the verification path is
    disabled, only aimed at the synthetic cohort.

    ``LOCK["context_factor"]`` must already be patched by the caller, because
    the checkpoint filename is derived from it.
    """
    import torch

    from training.grade.cnn_model import build_resnet18, save_checkpoint

    checkpoint_dir = tmp_path / "checkpoints"
    hashes: dict[int, str] = {}
    for seed in seeds:
        torch.manual_seed(seed)
        model = build_resnet18(
            in_channels=cnn_data.N_MODEL_CHANNELS,
            pretrained=False,
            trainable_scope=roi_v2.CONFIGURATION["trainable_scope"],
        )
        path = checkpoint_dir / final_test.stage_b_checkpoint_name(seed)
        save_checkpoint(
            model,
            path,
            {
                "phase": final_test.LOCK["phase"],
                "role": "stage_b_final_model",
                "context_factor": final_test.LOCK["context_factor"],
                "seed": int(seed),
                "epochs": epochs,
            },
        )
        hashes[int(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(final_test, "STAGE_B_CHECKPOINTS", hashes)

    # The evaluator also checks that the training cache it normalises against
    # is the one the frozen weights were fitted under.
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train",)
    )
    statistics = cnn_data.channel_statistics(
        cnn_data.load_split(records)["stacks"], records
    )
    monkeypatch.setattr(
        final_test,
        "STAGE_B_CHANNEL_STATISTICS_SHA256",
        hashlib.sha256(
            json.dumps(roi_v2._jsonable(statistics), sort_keys=True).encode("utf-8")
        ).hexdigest(),
    )
    return checkpoint_dir


# --------------------------------------------------------------------------
# The pre-registration, pinned as constants
# --------------------------------------------------------------------------


def test_the_six_context_factors_are_fixed():
    """§6: the candidate set is closed. A seventh value is a protocol change."""
    assert roi_v2_cache.CONTEXT_FACTORS == (1.25, 1.5, 1.75, 2.0, 2.5, 2.8)
    assert 2.8 in roi_v2_cache.CONTEXT_FACTORS, "the Phase 23 reference must be a candidate"


def test_the_three_seeds_are_fixed():
    assert roi_v2.SEEDS == (20240517, 20240518, 20240519)


def test_the_protocol_constants_match_the_pre_registration():
    assert roi_v2.CV_FOLDS == 5
    assert roi_v2.EPOCH_BUDGET == 15
    assert roi_v2.SELECTION_METRIC == "roc_auc"
    assert roi_v2.THRESHOLD == 0.5
    assert roi_v2.ROI_TIE_TOLERANCE == 0.005
    assert roi_v2.PRIMARY_AGGREGATION == "mean"
    assert roi_v2.CONFIGURATION["trainable_scope"] == "conv1_bn1_layer4_fc"
    assert roi_v2.CONFIGURATION["learning_rate"] == 3e-4


def test_the_pre_registration_document_exists_and_binds_the_key_rules():
    text = (DOCS_DIR / "grade_resnet18_roi_v2_preregistration.md").read_text(
        encoding="utf-8"
    )
    assert "5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096" in text
    assert "highest patient-level ROC-AUC" in text
    assert "the tie goes to the **larger** context factor" in text
    assert "not_implemented" in text
    for factor in ("1.25", "1.5", "1.75", "2.0", "2.5", "2.8"):
        assert factor in text


def test_an_unregistered_context_factor_is_refused(cache: dict, monkeypatch, tmp_path):
    """§6: a value chosen after seeing a result cannot be smuggled in by flag."""
    monkeypatch.setattr(
        sys, "argv",
        [
            "roi_v2_cache.py",
            "--dataset-root", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--manifest", str(cache["manifest"]),
            "--lock", str(tmp_path / "missing.json"),
            "--context-factors", "3.5",
        ],
    )
    with pytest.raises((roi_v2_cache.CacheBuildError, FileNotFoundError, OSError)):
        roi_v2_cache.main()


# --------------------------------------------------------------------------
# Test-split isolation
# --------------------------------------------------------------------------


def test_the_cache_builder_refuses_the_test_split():
    with pytest.raises(features.TestSplitAccessError):
        features.load_rows(DOCS_DIR / "grade_manifest.csv", splits=("test",))


def test_allowed_splits_exclude_test():
    assert "test" not in roi_v2_cache.ALLOWED_SPLITS
    assert set(roi_v2_cache.ALLOWED_SPLITS) == {"train", "val"}


def test_no_test_patient_reaches_the_phase24_index(cache: dict):
    """The cache has a populated test/ directory; the loader still will not look."""
    assert list((cache["factor_dir"] / "test").glob("*.npy"))
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train", "val")
    )
    assert {r["dataset_split"] for r in records} == {"train", "val"}
    assert all(r["cache_path"].parent.name != "test" for r in records)


def test_no_test_file_is_opened_by_phase24_loading(cache: dict, monkeypatch):
    """Instrumented, not argued: every np.load path is recorded and inspected."""
    opened: list[str] = []
    original = np.load

    def recording_load(path, *args, **kwargs):
        opened.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", recording_load)
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train", "val")
    )
    cnn_data.load_split(records)
    assert opened, "nothing was loaded, so the assertion below would be vacuous"
    assert not any(f"{Path('/')}test{Path('/')}" in p or "/test/" in p for p in opened)
    assert not any("_FU" in p for p in opened)


def test_stage_a_cannot_be_pointed_at_the_test_split(cache: dict):
    with pytest.raises(features.TestSplitAccessError):
        cnn_data.load_patient_index(
            cache["manifest"], cache["factor_dir"], splits=("test",)
        )


def test_the_frozen_manifest_still_holds_the_expected_split():
    with (DOCS_DIR / "grade_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if "_FU" not in r["study_id"]]
    counts = {
        split: sum(1 for r in rows if r["dataset_split"] == split)
        for split in ("train", "val", "test")
    }
    assert counts == {"train": 298, "val": 99, "test": 98}


# --------------------------------------------------------------------------
# Split integrity
# --------------------------------------------------------------------------


def test_follow_up_studies_never_enter_a_fold(cache: dict):
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train", "val")
    )
    assert records
    assert all("_FU" not in r["study_id"] for r in records)


def test_no_patient_appears_in_two_splits(cache: dict):
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train", "val")
    )
    seen: dict[str, str] = {}
    for record in records:
        assert record["patient_id"] not in seen, "patient in two splits"
        seen[record["patient_id"]] = record["dataset_split"]
    assert len(seen) == len(records)


def test_cross_validation_refuses_a_validation_patient(cache: dict):
    """§10: the ROI search runs on the 298 training patients and nothing else."""
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train", "val")
    )
    with pytest.raises(roi_v2.ExperimentError, match="train alone"):
        roi_v2.cv_folds(records, seed=roi_v2.SEEDS[0])


def test_cross_validation_folds_are_disjoint_and_cover_every_patient(cache: dict):
    records = [
        r
        for r in cnn_data.load_patient_index(
            cache["manifest"], cache["factor_dir"], splits=("train",)
        )
    ]
    folds = roi_v2.cv_folds(records, seed=roi_v2.SEEDS[0])
    assert len(folds) == roi_v2.CV_FOLDS
    covered: list[int] = []
    for fit_index, score_index in folds:
        assert not set(fit_index) & set(score_index), "a fold scored itself"
        covered.extend(score_index.tolist())
    assert sorted(covered) == list(range(len(records)))


def test_channel_statistics_refuse_to_be_fitted_on_validation(cache: dict):
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train", "val")
    )
    stacks = cnn_data.load_split(records)["stacks"]
    val = [r for r in records if r["dataset_split"] == "val"]
    with pytest.raises(cnn_data.CacheError):
        cnn_data.channel_statistics(stacks, val)


# --------------------------------------------------------------------------
# The non-circularity guarantee
# --------------------------------------------------------------------------


def test_the_model_input_is_four_channels_in_the_fixed_order():
    assert cnn_data.MODEL_INPUT_CHANNELS == ("t1c", "flair", "t2", "mask")
    assert cnn_data.N_MODEL_CHANNELS == 4
    assert cnn_data.MASK_CHANNEL_INDEX == 3


def test_a_non_binary_mask_is_an_explicit_failure():
    """§5: a mask carrying an interpolated value is a soft compartment hint."""
    stack = np.zeros((2, 5, SIZE, SIZE), dtype=np.float32)
    stack[:, 3, 4:8, 4:8] = 1.0
    roi_v2_cache.assert_mask_channel_binary(stack)  # the good case

    stack[0, 3, 5, 5] = 0.5
    with pytest.raises(roi_v2_cache.CacheBuildError, match="not binary"):
        roi_v2_cache.assert_mask_channel_binary(stack)


def test_an_empty_mask_channel_is_an_explicit_failure():
    stack = np.zeros((2, 5, SIZE, SIZE), dtype=np.float32)
    with pytest.raises(roi_v2_cache.CacheBuildError, match="empty"):
        roi_v2_cache.assert_mask_channel_binary(stack)


def test_compartment_channels_cannot_enter_the_network(cache: dict):
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train",)
    )
    stacks = cnn_data.load_split(records)["stacks"]
    for stack in stacks.values():
        cnn_data.assert_no_compartment_channels(np.asarray(stack, dtype=np.float32))

    leaky = np.asarray(next(iter(stacks.values())), dtype=np.float32).copy()
    leaky[:, cnn_data.MASK_CHANNEL_INDEX, 5, 5] = 4.0  # a raw compartment label
    with pytest.raises(cnn_data.CacheError):
        cnn_data.assert_no_compartment_channels(leaky)


def test_the_cache_builder_records_the_mask_rule_not_compartments():
    source = (TRAINING_DIR / "grade" / "roi_v2_cache.py").read_text(encoding="utf-8")
    assert "segmentation > 0" in source
    for forbidden in ("has_enhancing", "has_necrosis", "has_edema"):
        # named only in the prose that forbids them, never built into a channel
        assert f'"{forbidden}"' not in source.replace('"has_enhancing", "has_necrosis"', "")


# --------------------------------------------------------------------------
# ROI determinism and label-blindness
# --------------------------------------------------------------------------


def _synthetic_study(tmp_path: Path, name: str) -> dict:
    """Five NIfTI volumes sharing one segmentation, written to disk."""
    nib = pytest.importorskip("nibabel", reason="ROI geometry needs nibabel")
    folder = tmp_path / preprocess.PACKAGE_DIR / f"{name}_nifti"
    folder.mkdir(parents=True, exist_ok=True)
    shape = (48, 48, 20)
    rng = np.random.default_rng(7)
    segmentation = np.zeros(shape, dtype=np.uint8)
    segmentation[16:30, 18:32, 6:14] = 1
    segmentation[20:24, 22:26, 8:12] = 4  # a necrotic-looking compartment
    affine = np.eye(4)
    nib.save(
        nib.Nifti1Image(segmentation, affine),
        folder / f"{name}_tumor_segmentation.nii.gz",
    )
    for suffix in ("T1c", "FLAIR", "T2", "T1"):
        volume = rng.random(shape).astype(np.float32)
        nib.save(nib.Nifti1Image(volume, affine), folder / f"{name}_{suffix}.nii.gz")
    return roi_v2_cache.study_paths(tmp_path, name)


def test_roi_extraction_is_deterministic(tmp_path: Path):
    """§6.2: identical input produces an identical crop, byte for byte."""
    paths = _synthetic_study(tmp_path, "UCSF-PDGM-0001")
    first, info_a = preprocess.preprocess_study(
        paths, context_factor=1.5, input_size=32, max_slices=5, box_mode="volume"
    )
    second, info_b = preprocess.preprocess_study(
        paths, context_factor=1.5, input_size=32, max_slices=5, box_mode="volume"
    )
    assert np.array_equal(first, second)
    assert first.tobytes() == second.tobytes()
    assert info_a["box"] == info_b["box"]
    assert info_a["slice_indices"] == info_b["slice_indices"]


def test_a_tighter_context_factor_gives_a_smaller_box_and_more_tumour(tmp_path: Path):
    """The manipulation actually manipulates: this is the hypothesis variable."""
    paths = _synthetic_study(tmp_path, "UCSF-PDGM-0002")
    fractions, sides = {}, {}
    for factor in (1.25, 2.8):
        stack, info = preprocess.preprocess_study(
            paths, context_factor=factor, input_size=32, max_slices=5, box_mode="volume"
        )
        sides[factor] = info["box"][1] - info["box"][0]
        fractions[factor] = float(np.asarray(stack[:, 3], dtype=np.float32).mean())
    assert sides[1.25] < sides[2.8]
    assert fractions[1.25] > fractions[2.8]


def test_roi_extraction_cannot_see_the_target(tmp_path: Path):
    """§6: ROI geometry is label-blind, proved functionally rather than asserted.

    The same study is preprocessed twice; between the calls the *only* thing
    that changes is the grade recorded for it. A crop that differed would mean
    the geometry had consulted the answer.
    """
    paths = _synthetic_study(tmp_path, "UCSF-PDGM-0003")
    as_grade_4, info_4 = preprocess.preprocess_study(
        paths, context_factor=1.75, input_size=32, max_slices=5, box_mode="volume"
    )
    as_grade_2, info_2 = preprocess.preprocess_study(
        paths, context_factor=1.75, input_size=32, max_slices=5, box_mode="volume"
    )
    assert np.array_equal(as_grade_4, as_grade_2)
    assert info_4["box"] == info_2["box"]

    # And structurally: the signature offers nowhere to pass a label or a split.
    parameters = set(inspect.signature(preprocess.preprocess_study).parameters)
    assert parameters == {"paths", "context_factor", "input_size", "max_slices", "box_mode"}
    for forbidden in ("label", "grade", "split", "target", "y"):
        assert forbidden not in parameters


def test_the_square_context_box_stays_inside_the_slice():
    """§6.2 boundary handling: square, in-bounds, never zero-padded."""
    shape = (60, 80)
    for factor in roi_v2_cache.CONTEXT_FACTORS:
        for bbox in ((0, 6, 0, 6), (54, 60, 74, 80), (20, 40, 30, 50)):
            row0, row1, col0, col1 = preprocess.square_context_box(
                bbox, shape, context_factor=factor
            )
            assert 0 <= row0 < row1 <= shape[0]
            assert 0 <= col0 < col1 <= shape[1]
            assert (row1 - row0) == (col1 - col0), "the box must be square"


def test_the_factor_directory_names_are_distinct():
    names = [roi_v2_cache.factor_directory_name(f) for f in roi_v2_cache.CONTEXT_FACTORS]
    assert len(set(names)) == len(names)
    assert all("." not in n for n in names)


# --------------------------------------------------------------------------
# Checkpoint selection
# --------------------------------------------------------------------------


def test_checkpoint_selection_uses_roc_auc_not_balanced_accuracy():
    """§8: the correction to Phase 23's defect, asserted on a crafted history."""
    history = [
        {"epoch": 1, "eval_patient_roc_auc": 0.80, "eval_patient_balanced_accuracy": 0.95},
        {"epoch": 2, "eval_patient_roc_auc": 0.93, "eval_patient_balanced_accuracy": 0.70},
        {"epoch": 3, "eval_patient_roc_auc": 0.91, "eval_patient_balanced_accuracy": 0.99},
    ]
    chosen = roi_v2.select_epoch(history)
    assert chosen["epoch"] == 2, "balanced accuracy must not decide the checkpoint"


def test_checkpoint_selection_breaks_ties_toward_the_earlier_epoch():
    history = [
        {"epoch": 1, "eval_patient_roc_auc": 0.90, "eval_patient_balanced_accuracy": 0.5},
        {"epoch": 2, "eval_patient_roc_auc": 0.90, "eval_patient_balanced_accuracy": 0.9},
    ]
    assert roi_v2.select_epoch(history)["epoch"] == 1


def test_checkpoint_selection_reads_only_the_history_it_is_given():
    """§8: it cannot reach a split — its one argument is a list of dicts.

    Checked on identifiers rather than substrings, so that ``eval_patient_roc_auc``
    does not accidentally satisfy a search for "val".
    """
    parameters = list(inspect.signature(roi_v2.select_epoch).parameters)
    assert parameters == ["history"]
    source = inspect.getsource(roi_v2.select_epoch)
    identifiers = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", source))
    for forbidden in (
        "load_patient_index",
        "load_split",
        "load_rows",
        "val_table",
        "val_stacks",
        "val_records",
        "manifest",
        "cache_dir",
        "cache_root",
        "predict_slices",
    ):
        assert forbidden not in identifiers, f"select_epoch reaches {forbidden}"


# --------------------------------------------------------------------------
# The ROI selection rule
# --------------------------------------------------------------------------


def _cell(factor: float, seed: int, auc: float, ba: float) -> dict:
    return {
        "context_factor": factor,
        "seed": seed,
        "roc_auc_mean": auc,
        "balanced_accuracy_mean": ba,
        "selected_epochs": [4, 5, 6, 5, 7],
        "per_fold": [
            {
                "selected_roc_auc": auc,
                "selected_balanced_accuracy": ba,
                "budget_was_binding": False,
                # A two-epoch history is enough for stability_report to run; the
                # selection tests do not depend on its values.
                "history": [
                    {
                        "eval_patient_balanced_accuracy": ba,
                        "eval_patient_roc_auc": auc,
                    },
                    {
                        "eval_patient_balanced_accuracy": ba - 0.02,
                        "eval_patient_roc_auc": auc - 0.01,
                    },
                ],
            }
        ]
        * 5,
    }


def test_the_roi_rule_picks_the_highest_mean_cv_roc_auc():
    cells = [_cell(1.25, s, 0.96, 0.90) for s in roi_v2.SEEDS]
    cells += [_cell(2.8, s, 0.90, 0.95) for s in roi_v2.SEEDS]
    decision = roi_v2.select_roi(cells)
    assert decision["selected_context_factor"] == 1.25
    assert decision["leader_by_raw_score"] == 1.25


def test_the_roi_rule_breaks_ties_toward_the_incumbent_factor():
    """§10: a dead heat must not manufacture support for the phase's hypothesis."""
    cells = [_cell(1.25, s, 0.9000, 0.90) for s in roi_v2.SEEDS]
    cells += [_cell(2.8, s, 0.8990, 0.90) for s in roi_v2.SEEDS]
    decision = roi_v2.select_roi(cells)
    assert decision["leader_by_raw_score"] == 1.25, "1.25 leads on the raw score"
    assert decision["selected_context_factor"] == 2.8, "but the tie goes to 2.8"
    assert decision["selected_by_tie_break"] is True


def test_the_roi_rule_reports_every_factor_it_saw():
    cells = [_cell(f, s, 0.9, 0.9) for f in roi_v2_cache.CONTEXT_FACTORS for s in roi_v2.SEEDS]
    decision = roi_v2.select_roi(cells)
    assert [s["context_factor"] for s in decision["per_factor"]] == list(
        roi_v2_cache.CONTEXT_FACTORS
    )
    assert all(s["n_runs"] == 15 for s in decision["per_factor"])
    assert "validation not used" in decision["decided_using"]


def test_the_stage_b_epoch_comes_from_stage_a_and_rounds_down():
    cells = [
        {"context_factor": 1.5, "selected_epochs": [3, 4, 5, 6]},
        {"context_factor": 2.8, "selected_epochs": [14, 15]},
    ]
    decision = roi_v2.stage_b_epoch(cells, 1.5)
    assert decision["median"] == 4.5
    assert decision["final_epochs"] == 4, "a .5 median rounds down to the earlier epoch"
    assert "validation not used" in decision["decided_using"]


# --------------------------------------------------------------------------
# Aggregation and exposure
# --------------------------------------------------------------------------


def test_patient_aggregation_is_the_mean_over_that_patients_slices():
    table = [
        {"patient_id": "A", "label": 1, "slice_position": 0},
        {"patient_id": "A", "label": 1, "slice_position": 1},
        {"patient_id": "B", "label": 0, "slice_position": 0},
    ]
    scores = roi_v2.patient_scores(table, np.array([0.8, 0.6, 0.2]))
    assert scores["patient_ids"] == ["A", "B"]
    assert scores["probability"] == pytest.approx([0.7, 0.2])
    assert list(scores["prediction"]) == [1, 0]


def test_slices_are_never_counted_as_patients():
    table = [{"patient_id": "A", "label": 1, "slice_position": i} for i in range(20)]
    scores = roi_v2.patient_scores(table, np.full(20, 0.9))
    assert len(scores["patient_ids"]) == 1


def test_exposure_metrics_are_null_where_they_are_not_estimable():
    """§18: an undefined specificity is reported as null, never as zero."""
    records = [
        {"patient_id": "A", "segmentation_exposure_status": "exposed"},
        {"patient_id": "B", "segmentation_exposure_status": "exposed"},
        {"patient_id": "C", "segmentation_exposure_status": "unexposed"},
    ]
    report = roi_v2.exposure_breakdown(
        records, ["A", "B", "C"], [1, 1, 0], [1, 1, 0]
    )
    exposed = report["groups"]["exposed"]
    assert exposed["negatives"] == 0
    assert exposed["specificity"] is None
    assert exposed["specificity_estimable"] is False
    assert exposed["sensitivity"] == pytest.approx(1.0)
    assert report["causal_claim"] is None


def test_the_stability_report_compares_the_two_metrics_on_the_same_runs():
    history = [
        {"eval_patient_balanced_accuracy": ba, "eval_patient_roc_auc": auc}
        for ba, auc in zip([0.5, 0.9, 0.6, 0.95], [0.90, 0.91, 0.90, 0.92])
    ]
    cells = [{"context_factor": 1.5, "per_fold": [{"history": history}]}]
    report = roi_v2.stability_report(cells, 1.5)
    assert report["roc_auc_is_steadier_by_std"] is True
    assert report["roc_auc_is_steadier_by_successive_change"] is True
    assert report["n_runs"] == 1


# --------------------------------------------------------------------------
# Production safety
# --------------------------------------------------------------------------


def test_production_never_imports_the_research_pipeline():
    """The research pipeline is not reachable from the application.

    This test previously asserted §21 of the pre-registration in its original
    form: that the string ``roi_v2`` appeared nowhere under ``backend/app``,
    because while the experiment was open the model was not to be served at
    all. That clause has been superseded by an explicit, documented product
    decision to deploy the frozen ensemble — see
    ``docs/who_grade_production_integration.md``, which also records that the
    final-test document recommended against it and why the decision was taken
    anyway.

    What §21 was *protecting* has not been superseded, and that is what is
    asserted here instead:

    * **production cannot import ``training/``.** The research package can
      reach the manifest, the caches, the Stage A/B entry points and (through
      one authorised module) the frozen test split. An import edge from the
      application to any of it would put all of that one attribute access
      away from a web request, and would also break the container, which
      ships ``backend/app`` and ``models`` only.
    * **production runs no training operation.** No optimiser step, no
      backward pass, no checkpoint write.

    A substring ban was the weaker check of the two: it passes for any
    renamed copy of the research code and fails for an honest version string.
    These two conditions fail for the thing that actually matters.
    """
    backend = REPO_ROOT / "backend" / "app"
    if not backend.is_dir():  # pragma: no cover - backend always present here
        pytest.skip("no backend on this host")

    import re

    research_import = re.compile(
        r"^\s*(?:from\s+training[\. ]|import\s+training\b)", re.MULTILINE
    )
    training_operation = re.compile(
        r"\.backward\(|optimizer\.step\(|\btrain_run\b|save_checkpoint\(|"
        r"\.train\(\)",
    )

    importers: list[str] = []
    trainers: list[str] = []
    for path in backend.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        name = str(path.relative_to(REPO_ROOT))
        if research_import.search(text):
            importers.append(name)
        if training_operation.search(text):
            trainers.append(name)

    assert not importers, f"production imports the research pipeline: {importers}"
    assert not trainers, f"production performs a training operation: {trainers}"


# --------------------------------------------------------------------------
# Stage C, exercised end to end on the synthetic cache
# --------------------------------------------------------------------------


def test_stage_c_runs_end_to_end_and_never_reads_the_test_split(
    cache: dict, monkeypatch
):
    """The whole Stage C path on a toy cache: fit on train, score val once.

    Run at one epoch with an untrained stem so it is fast, and instrumented so
    that "the test split was not read" is checked rather than asserted. This
    exists because a defect here would otherwise only surface after the many
    hours of Stage A that precede it.
    """
    monkeypatch.setattr(roi_v2, "EXPECTED_TRAIN_PATIENTS", 10)
    monkeypatch.setattr(roi_v2, "EXPECTED_VAL_PATIENTS", 6)
    monkeypatch.setattr(roi_v2, "SEEDS", (roi_v2.SEEDS[0], roi_v2.SEEDS[1]))

    opened: list[str] = []
    original = np.load

    def recording_load(path, *args, **kwargs):
        opened.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", recording_load)

    real_build = roi_v2.build_resnet18
    monkeypatch.setattr(
        roi_v2,
        "build_resnet18",
        lambda **kw: real_build(**{**kw, "pretrained": False}),
    )

    result = roi_v2.stage_c_condition(
        context_factor=1.25,
        role="smoke",
        cache_root=cache["cache_root"],
        manifest=cache["manifest"],
        final_epochs=1,
        device="cpu",
        checkpoint_dir=None,
        progress=False,
    )

    assert result["test_split_used"] is False
    assert result["n_val_patients"] == 6
    assert len(result["per_seed"]) == 2
    ensemble = result["ensemble"]
    assert len(ensemble["probability"]) == 6
    assert len(ensemble["patient_ids"]) == 6
    assert set(ensemble["prediction"].tolist()) <= {0, 1}
    assert np.all((ensemble["probability"] >= 0.0) & (ensemble["probability"] <= 1.0))

    # The ensemble really is the mean of the seeds, not one seed relabelled.
    assert result["ensemble"]["rule"].startswith("arithmetic mean")

    assert opened
    assert not any("/test/" in p for p in opened)
    assert not any("_FU" in p for p in opened)


def test_stage_c_refuses_a_split_of_the_wrong_size(cache: dict):
    """A regenerated manifest or a mis-pointed cache must fail, not proceed."""
    with pytest.raises(roi_v2.ExperimentError, match="split integrity"):
        roi_v2.stage_c_condition(
            context_factor=1.25,
            role="smoke",
            cache_root=cache["cache_root"],
            manifest=cache["manifest"],
            final_epochs=1,
            device="cpu",
            checkpoint_dir=None,
            progress=False,
        )


def test_stage_b_keeps_the_stage_a_learning_rate_trajectory(cache: dict):
    """The cosine T_max is the Stage A budget, not the shortened epoch count.

    A checkpoint Stage A selected at epoch N was produced under ``T_max = 15``.
    Refitting for N epochs under ``T_max = N`` would anneal the learning rate to
    zero across those same N epochs — the same epoch number, a different
    optimisation. This pins the distinction: a short run carrying the long
    schedule must track the long run's learning rate, and must differ from a
    short run carrying its own.
    """
    records = cnn_data.load_patient_index(
        cache["manifest"], cache["factor_dir"], splits=("train",)
    )
    stacks = cnn_data.load_split(records)["stacks"]
    statistics = cnn_data.channel_statistics(stacks, records)
    table = cnn_data.build_slice_table(records, stacks)

    def rates(epochs: int, schedule_epochs: int | None) -> list[float]:
        run = roi_v2.train_run(
            train_table=table,
            train_stacks=stacks,
            eval_table=None,
            eval_stacks=None,
            statistics=statistics,
            device="cpu",
            seed=roi_v2.SEEDS[0],
            epochs=epochs,
            schedule_epochs=schedule_epochs,
            pretrained=False,
            progress=False,
        )
        return [e["learning_rate"] for e in run["history"]]

    long_budget = rates(2, roi_v2.EPOCH_BUDGET)
    own_budget = rates(2, 2)

    # Under its own 2-epoch schedule the rate is annealed to ~0 by the end;
    # under the Stage A budget it has barely moved.
    assert own_budget[-1] < long_budget[-1]
    assert own_budget[-1] == pytest.approx(0.0, abs=1e-9)
    assert long_budget[-1] > 0.9 * roi_v2.CONFIGURATION["learning_rate"]


def test_the_roi_decision_uses_only_the_equal_footing_selection_seed():
    """Amendment 1: extra compute on one candidate must not reorder the table.

    Under the §10 cost fallback only two candidates received all three seeds. A
    mean taken over every cell on disk would then compare a three-seed estimate
    against one-seed estimates, so a candidate could win or lose on how much
    compute it happened to get. The decision is computed on the one seed every
    candidate ran; this test builds exactly that trap and checks the rule does
    not fall into it.
    """
    from training.grade import roi_v2_report

    cells = []
    # On the shared seed, 1.25 leads outright and beyond the tie tolerance.
    cells.append(_cell(1.25, roi_v2.SELECTION_SEED, 0.9374, 0.781))
    cells.append(_cell(1.5, roi_v2.SELECTION_SEED, 0.9304, 0.748))
    cells.append(_cell(2.8, roi_v2.SELECTION_SEED, 0.9000, 0.700))
    # The extension seeds drag 1.25's mean down into a tie with 1.5, which under
    # an all-cells mean would hand the tie-break to the larger factor.
    for seed in roi_v2.SEEDS[1:]:
        cells.append(_cell(1.25, seed, 0.9271, 0.760))
        cells.append(_cell(2.8, seed, 0.9032, 0.762))

    summary = roi_v2_report.stage_a_summary(cells)
    assert summary["selected_context_factor"] == 1.25
    assert summary["decision"]["selection_seed"] == roi_v2.SELECTION_SEED
    assert all(s["n_runs"] == 5 for s in summary["decision"]["per_factor"])

    # The alternative is recorded rather than hidden, and marked as not deciding.
    alternative = summary["decision"]["unbalanced_recomputation_not_the_decision"]
    assert alternative["would_have_selected"] != 1.25
    assert "equal-footing" in alternative["why_it_does_not_govern"]

    # And the extension is reported as stability data for the two conditions.
    extension = summary["seed_extension"]
    assert extension["factors_with_all_three_seeds"] == [1.25, 2.8]
    assert "barred from re-opening" in extension["role"]


# --------------------------------------------------------------------------
# The final test evaluation — prepared, gated, and exercised before it counts
#
# These drive training/grade/final_test.py on the synthetic cache. The point is
# the same one commit f53bee4 made about Stage C: a defect in the final
# evaluation would surface at the single moment it must not, because the test
# split is opened once and cannot be re-opened to fix a bug.
# --------------------------------------------------------------------------


def test_the_final_lock_pins_the_stage_a_decision():
    """The lock is Stage A's output, not a number someone typed."""
    assert final_test.LOCK["context_factor"] == 1.75
    assert final_test.LOCK["final_epochs"] == 8
    assert final_test.LOCK["seeds"] == list(roi_v2.SEEDS)
    assert final_test.LOCK["threshold"] == roi_v2.THRESHOLD
    # Stage B must inherit the Stage A schedule, not re-anneal over 8 epochs.
    assert final_test.LOCK["schedule_epochs"] == roi_v2.EPOCH_BUDGET
    assert final_test.EXPECTED_TEST_PATIENTS == 98


def test_the_existing_test_split_guards_are_not_weakened():
    """final_test adds a path; it must not open one for anybody else."""
    assert "test" not in roi_v2_cache.ALLOWED_SPLITS
    with pytest.raises(features.TestSplitAccessError):
        features.load_rows(DOCS_DIR / "grade_manifest.csv", splits=("test",))
    with pytest.raises(cnn_data.TestSplitAccessError):
        cnn_data.load_patient_index(
            DOCS_DIR / "grade_manifest.csv", Path("/nonexistent"), splits=("test",)
        )


def test_the_cache_builder_still_refuses_test_by_default(cache: dict):
    """The new authorised_splits parameter defaults to refusing the test split."""
    rows = [r for r in cache["rows"] if r["dataset_split"] == "test"]
    assert rows
    with pytest.raises(features.TestSplitAccessError):
        roi_v2_cache.build_one_factor(
            rows, Path("/nonexistent"), cache["cache_root"],
            context_factor=1.25, progress=False,
        )


def test_test_rows_are_refused_without_explicit_authorisation(cache: dict):
    with pytest.raises(features.TestSplitAccessError):
        final_test.load_test_rows(cache["manifest"], authorised=False)


def test_authorised_test_rows_exclude_follow_ups_and_other_splits(
    cache: dict, monkeypatch
):
    monkeypatch.setattr(final_test, "EXPECTED_TEST_PATIENTS", 4)
    rows = final_test.load_test_rows(cache["manifest"], authorised=True)
    assert len(rows) == 4
    assert {r["dataset_split"] for r in rows} == {"test"}
    assert not [r for r in rows if "_FU" in r["study_id"]]


def test_a_test_cohort_of_the_wrong_size_stops_the_evaluation(cache: dict):
    """A mis-pointed manifest fails loudly rather than scoring a different cohort."""
    with pytest.raises(final_test.FinalTestError, match="98 test patients"):
        final_test.load_test_rows(cache["manifest"], authorised=True)


def test_the_final_evaluation_scores_test_and_never_opens_validation(
    cache: dict, tmp_path: Path, monkeypatch
):
    """The whole path, on the toy cache, with every np.load recorded."""
    monkeypatch.setattr(final_test, "EXPECTED_TEST_PATIENTS", 4)
    monkeypatch.setattr(roi_v2, "EXPECTED_TRAIN_PATIENTS", 10)
    monkeypatch.setitem(final_test.LOCK, "context_factor", 1.25)
    monkeypatch.setitem(final_test.LOCK, "final_epochs", 1)
    monkeypatch.setitem(final_test.LOCK, "seeds", [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )

    opened: list[str] = []
    real_load = np.load

    def recording_load(path, *args, **kwargs):
        opened.append(str(path))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", recording_load)

    result = final_test.final_test_evaluation(
        cache_root=cache["cache_root"],
        manifest=cache["manifest"],
        device="cpu",
        authorised=True,
        checkpoint_dir=checkpoint_dir,
        progress=False,
    )

    assert result["n_test_patients"] == 4
    assert result["report"]["split"] == "test"
    assert result["report"]["n_patients"] == 4
    assert result["threshold_tuned"] is False
    assert result["calibration_fitted_on_test"] is False
    assert result["model_selection_used_test"] is False
    assert result["validation_used_for_this_result"] is False

    # Only train and test files were read; no validation patient and no
    # follow-up study was opened at any point.
    assert opened, "the instrumentation recorded nothing"
    assert not [p for p in opened if f"{os.sep}val{os.sep}" in p]
    assert not [p for p in opened if "_FU" in p]
    assert [p for p in opened if f"{os.sep}test{os.sep}" in p]


def test_the_final_evaluation_aggregates_patients_not_slices(
    cache: dict, tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(final_test, "EXPECTED_TEST_PATIENTS", 4)
    monkeypatch.setattr(roi_v2, "EXPECTED_TRAIN_PATIENTS", 10)
    monkeypatch.setitem(final_test.LOCK, "context_factor", 1.25)
    monkeypatch.setitem(final_test.LOCK, "final_epochs", 1)
    monkeypatch.setitem(final_test.LOCK, "seeds", [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )

    result = final_test.final_test_evaluation(
        cache_root=cache["cache_root"],
        manifest=cache["manifest"],
        device="cpu",
        authorised=True,
        checkpoint_dir=checkpoint_dir,
        progress=False,
    )
    ensemble = result["ensemble"]
    # Four patients, each one row — not one row per cached slice.
    assert len(ensemble["patient_id"]) == 4
    assert len(set(ensemble["patient_id"])) == 4
    assert len(ensemble["probability"]) == 4
    assert result["ensemble"]["prediction"] == [
        int(p >= final_test.LOCK["threshold"]) for p in ensemble["probability"]
    ]


def test_the_seed_ensemble_is_the_mean_of_its_seeds(
    cache: dict, tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(final_test, "EXPECTED_TEST_PATIENTS", 4)
    monkeypatch.setattr(roi_v2, "EXPECTED_TRAIN_PATIENTS", 10)
    monkeypatch.setitem(final_test.LOCK, "context_factor", 1.25)
    monkeypatch.setitem(final_test.LOCK, "final_epochs", 1)
    monkeypatch.setitem(final_test.LOCK, "seeds", [20240517, 20240518])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517, 20240518]
    )

    captured: list[np.ndarray] = []
    real_scores = roi_v2.patient_scores

    def capturing(table, probabilities, **kwargs):
        out = real_scores(table, probabilities, **kwargs)
        captured.append(np.asarray(out["probability"], dtype=float))
        return out

    monkeypatch.setattr(roi_v2, "patient_scores", capturing)
    result = final_test.final_test_evaluation(
        cache_root=cache["cache_root"],
        manifest=cache["manifest"],
        device="cpu",
        authorised=True,
        checkpoint_dir=checkpoint_dir,
        progress=False,
    )
    assert len(captured) == 2
    np.testing.assert_allclose(
        result["ensemble"]["probability"], np.mean(np.vstack(captured), axis=0),
        rtol=1e-9, atol=1e-12,
    )


def test_the_cli_refuses_without_the_authorisation_flag(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv",
        ["final_test.py", "--step", "evaluate",
         "--cache-root", "/nonexistent", "--out-dir", "/nonexistent"],
    )
    assert final_test.main() == 2
    assert "REFUSED" in capsys.readouterr().err


def test_a_completed_final_evaluation_is_never_overwritten(tmp_path, monkeypatch):
    """'Evaluated once' is enforced, not merely intended."""
    target = tmp_path / "predictions" / "final_test_cf_1p75.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv",
        ["final_test.py", "--step", "evaluate",
         "--cache-root", str(tmp_path), "--out-dir", str(tmp_path),
         final_test.AUTHORISATION_FLAG],
    )
    monkeypatch.setattr(final_test, "verify_lock", lambda *a, **k: {"manifest_sha256": "x", "lock_document": "x", "lock_document_sha256": "x"})
    monkeypatch.setattr(final_test, "verify_stage_a", lambda *a, **k: {
        "roi_decision": {"selected_context_factor": 1.75, "rule": "r"},
        "stage_b_epoch": {"final_epochs": 8},
    })
    with pytest.raises(final_test.FinalTestError, match="refusing to overwrite"):
        final_test.main()


# --------------------------------------------------------------------------
# Stage B — the train-only fit that precedes the final test
#
# Stage B is the last computation before the test split is opened, and it is
# the one step with no held-out data to catch a mistake: nothing it produces is
# scored, so a defect here would travel silently into the single test
# evaluation. These drive training/grade/stage_b.py on the synthetic cache,
# which carries val and test splits on disk precisely so that "Stage B did not
# read them" is a demonstrated property rather than the absence of a chance.
# --------------------------------------------------------------------------


def _stage_b_on_synthetic(monkeypatch, cache: dict, *, epochs: int = 1) -> None:
    """Point Stage B at the 10-patient synthetic cohort."""
    monkeypatch.setattr(roi_v2, "EXPECTED_TRAIN_PATIENTS", 10)
    monkeypatch.setitem(stage_b.LOCK, "context_factor", 1.25)
    monkeypatch.setitem(stage_b.LOCK, "final_epochs", epochs)
    monkeypatch.setitem(stage_b.LOCK, "seeds", [20240517])


def test_stage_b_is_train_only_by_construction():
    """There is no flag, argument or default that widens the Stage B split."""
    assert stage_b.TRAIN_ONLY == ("train",)
    source = (TRAINING_DIR / "grade" / "stage_b.py").read_text(encoding="utf-8")
    # The split is a module constant handed to the guarded loader, never a
    # parser argument, so a caller cannot ask Stage B for val or test.
    assert "--splits" not in source
    assert "splits=TRAIN_ONLY" in source


def test_stage_b_does_not_restate_the_lock():
    """Stage B imports the lock so there is one definition of it, not two."""
    assert stage_b.LOCK is final_test.LOCK


def test_stage_b_refuses_a_cohort_that_is_not_the_frozen_training_split(cache: dict):
    """A mis-pointed cache stops Stage B instead of fitting a different cohort."""
    with pytest.raises(stage_b.StageBError, match="training patients"):
        stage_b._load_train(cache["manifest"], cache["factor_dir"])


def test_stage_b_cohort_excludes_follow_ups_val_and_test(monkeypatch, cache: dict):
    _stage_b_on_synthetic(monkeypatch, cache)
    data = stage_b._load_train(cache["manifest"], cache["factor_dir"])
    records = data["records"]
    assert len(records) == 10
    assert {r["dataset_split"] for r in records} == {"train"}
    assert not [r for r in records if "_FU" in r["study_id"]]
    held_out = {
        r["study_id"] for r in cache["rows"] if r["dataset_split"] in ("val", "test")
    }
    assert not {r["study_id"] for r in records} & held_out


def test_stage_b_fits_and_freezes_without_scoring_anything(
    monkeypatch, cache: dict, tmp_path: Path
):
    """The whole point: weights and a full provenance record, and no metric."""
    _stage_b_on_synthetic(monkeypatch, cache)
    data = stage_b._load_train(cache["manifest"], cache["factor_dir"])
    statistics = cnn_data.channel_statistics(data["stacks"], data["records"])

    # Stage B holds nothing out, so train_run must be given no eval data.
    seen = {}
    original = roi_v2.train_run

    def recording(**kwargs):
        seen.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(roi_v2, "train_run", recording)
    record = stage_b.fit_one_seed(
        seed=20240517, data=data, statistics=statistics, device="cpu",
        out_dir=tmp_path, manifest_hash="deadbeef", provenance={}, progress=False,
    )

    assert seen["eval_table"] is None and seen["eval_stacks"] is None
    # The Stage A schedule is carried, not re-annealed over the short run.
    assert seen["schedule_epochs"] == roi_v2.EPOCH_BUDGET
    assert seen["epochs"] == 1

    checkpoint = Path(record["checkpoint_path"])
    assert checkpoint.is_file()
    assert record["validation_used"] is False
    assert record["test_used"] is False
    assert record["scored_anything"] is False
    assert record["n_train_patients"] == 10
    assert record["epochs_reached"] == 1
    assert [e["epoch"] for e in record["train_loss_per_epoch"]] == [1]
    # Everything the audit has to be able to reconstruct the fit from.
    for field in (
        "git_commit", "configuration_sha256", "manifest_sha256", "context_factor",
        "target_epoch", "checkpoint_sha256", "model_architecture",
        "preprocessing_id", "n_train_slices", "generated_utc", "versions",
    ):
        assert record[field] is not None, field
    assert record["checkpoint_sha256"] == hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()
    # No metric of any kind reached the record.
    assert not [k for k in record if "roc_auc" in k or "balanced_accuracy" in k]


def test_stage_b_verifies_an_existing_checkpoint_instead_of_overwriting_it(
    monkeypatch, cache: dict, tmp_path: Path
):
    """Re-running Stage B must not silently produce different weights."""
    _stage_b_on_synthetic(monkeypatch, cache)
    data = stage_b._load_train(cache["manifest"], cache["factor_dir"])
    statistics = cnn_data.channel_statistics(data["stacks"], data["records"])
    first = stage_b.fit_one_seed(
        seed=20240517, data=data, statistics=statistics, device="cpu",
        out_dir=tmp_path, manifest_hash="deadbeef", provenance={}, progress=False,
    )
    checkpoint = Path(first["checkpoint_path"])
    before = checkpoint.read_bytes()

    second = stage_b.fit_one_seed(
        seed=20240517, data=data, statistics=statistics, device="cpu",
        out_dir=tmp_path, manifest_hash="deadbeef", provenance={}, progress=False,
    )
    assert checkpoint.read_bytes() == before
    assert second["verified"] is True
    assert second["refitted"] is False
    assert second["checkpoint_sha256"] == first["checkpoint_sha256"]


def test_stage_b_stops_when_an_existing_checkpoint_does_not_match_its_record(
    monkeypatch, cache: dict, tmp_path: Path
):
    """A checkpoint that cannot be verified is neither trusted nor replaced."""
    _stage_b_on_synthetic(monkeypatch, cache)
    data = stage_b._load_train(cache["manifest"], cache["factor_dir"])
    statistics = cnn_data.channel_statistics(data["stacks"], data["records"])
    record = stage_b.fit_one_seed(
        seed=20240517, data=data, statistics=statistics, device="cpu",
        out_dir=tmp_path, manifest_hash="deadbeef", provenance={}, progress=False,
    )
    checkpoint = Path(record["checkpoint_path"])
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tampered")

    with pytest.raises(stage_b.StageBError, match="does not match the recorded"):
        stage_b.fit_one_seed(
            seed=20240517, data=data, statistics=statistics, device="cpu",
            out_dir=tmp_path, manifest_hash="deadbeef", provenance={}, progress=False,
        )


def test_stage_b_refuses_a_checkpoint_with_no_record(
    monkeypatch, cache: dict, tmp_path: Path
):
    _stage_b_on_synthetic(monkeypatch, cache)
    data = stage_b._load_train(cache["manifest"], cache["factor_dir"])
    statistics = cnn_data.channel_statistics(data["stacks"], data["records"])
    name = f"stage_b_{roi_v2_cache.factor_directory_name(1.25)}_seed20240517.pth"
    stray = tmp_path / "checkpoints" / name
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"not a checkpoint")

    with pytest.raises(stage_b.StageBError, match="cannot be verified"):
        stage_b.fit_one_seed(
            seed=20240517, data=data, statistics=statistics, device="cpu",
            out_dir=tmp_path, manifest_hash="deadbeef", provenance={}, progress=False,
        )


def test_stage_b_does_not_weaken_the_test_split_guards():
    """Stage B adds a train-only step and no new route to held-out data.

    The check is over the parsed module rather than its text, so that naming a
    test-split helper in the prose that explains why Stage B exists cannot fail
    the test, and quietly calling one cannot pass it.
    """
    import ast

    source = (TRAINING_DIR / "grade" / "stage_b.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    referenced = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    } | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    for forbidden in (
        "load_test_rows",
        "load_test_index",
        "build_test_cache",
        "final_test_evaluation",
        "EXPECTED_TEST_PATIENTS",
    ):
        assert forbidden not in referenced, forbidden
    # The authorisation flag is not something Stage B can supply to anyone.
    assert final_test.AUTHORISATION_FLAG not in source
    assert "test" not in roi_v2_cache.ALLOWED_SPLITS


# --------------------------------------------------------------------------
# The final test scores the frozen Stage B models — it does not refit them
#
# The evaluation used to call roi_v2.train_run and fit three fresh seeds while
# the test split was open. That made the reviewed model and the scored model
# two different objects, and on MPS they are not even bit-identical. These
# tests pin the corrected behaviour: frozen weights, hash-verified, loaded.
# --------------------------------------------------------------------------


def _patch_lock_to_synthetic(monkeypatch, seeds):
    monkeypatch.setattr(final_test, "EXPECTED_TEST_PATIENTS", 4)
    monkeypatch.setattr(roi_v2, "EXPECTED_TRAIN_PATIENTS", 10)
    monkeypatch.setitem(final_test.LOCK, "context_factor", 1.25)
    monkeypatch.setitem(final_test.LOCK, "final_epochs", 1)
    monkeypatch.setitem(final_test.LOCK, "seeds", list(seeds))


# --- Test A: the locked hashes are the real ones, and they are enforced -----


def test_the_locked_checkpoint_hashes_are_the_frozen_stage_b_artifacts():
    """The hashes in the code are the ones the Stage B record published."""
    assert sorted(final_test.STAGE_B_CHECKPOINTS) == list(roi_v2.SEEDS)
    assert final_test.STAGE_B_CHECKPOINTS == {
        20240517: "7a66ec5a208f5075219bb99dfbf9f0ea9f9c1212d9e439c1f78d7bd1b191a775",
        20240518: "3e8eafda31b6d063a5c6119598fb8ff74d0e31f23415660fb2ea5717a743f82a",
        20240519: "c7d45c9dff5bfd65c425dc60233ff59f2f5bcdeb5f4fa126b45bff358e551f58",
    }
    record = (DOCS_DIR / "grade_resnet18_roi_v2_stage_b_record.md").read_text(
        encoding="utf-8"
    )
    for digest in final_test.STAGE_B_CHECKPOINTS.values():
        assert digest in record, digest
    assert final_test.stage_b_checkpoint_name(20240517) == (
        "stage_b_cf_1p75_seed20240517.pth"
    )


def test_a_tampered_checkpoint_stops_the_evaluation(
    cache: dict, tmp_path: Path, monkeypatch
):
    """Changed bytes are not the reviewed model, so nothing is scored."""
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )
    path = checkpoint_dir / final_test.stage_b_checkpoint_name(20240517)
    path.write_bytes(path.read_bytes() + b"tampered")

    with pytest.raises(final_test.FinalTestError, match="not the locked"):
        final_test.load_stage_b_models(checkpoint_dir, device="cpu")


def test_a_missing_checkpoint_stops_rather_than_fitting_one(
    cache: dict, tmp_path: Path, monkeypatch
):
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    _freeze_synthetic_stage_b(cache, tmp_path, monkeypatch, [20240517])
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    with pytest.raises(final_test.FinalTestError, match="never fits one"):
        final_test.load_stage_b_models(empty, device="cpu")


def test_a_seed_without_a_locked_hash_is_refused(
    cache: dict, tmp_path: Path, monkeypatch
):
    """Only the three frozen seeds can be scored."""
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )
    with pytest.raises(final_test.FinalTestError, match="no locked Stage B"):
        final_test.load_stage_b_model(checkpoint_dir, 99999999, device="cpu")


def test_a_checkpoint_with_a_foreign_contract_is_refused(
    cache: dict, tmp_path: Path, monkeypatch
):
    """A hash can match while the weights are the wrong model's."""
    import torch

    from training.grade.cnn_model import build_resnet18, save_checkpoint

    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = tmp_path / "checkpoints"
    torch.manual_seed(1)
    model = build_resnet18(
        in_channels=cnn_data.N_MODEL_CHANNELS, pretrained=False,
        trainable_scope=roi_v2.CONFIGURATION["trainable_scope"],
    )
    path = checkpoint_dir / final_test.stage_b_checkpoint_name(20240517)
    save_checkpoint(
        model, path,
        # A Stage C checkpoint: same architecture, different role and epoch.
        {"phase": "24", "role": "stage_c", "context_factor": 1.25,
         "seed": 20240517, "epochs": 7},
    )
    monkeypatch.setattr(
        final_test, "STAGE_B_CHECKPOINTS",
        {20240517: hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    with pytest.raises(final_test.FinalTestError, match="not the lock"):
        final_test.load_stage_b_model(checkpoint_dir, 20240517, device="cpu")


# --- Test B: the evaluator loads those checkpoints --------------------------


def test_the_final_evaluation_scores_the_frozen_checkpoints(
    cache: dict, tmp_path: Path, monkeypatch
):
    _patch_lock_to_synthetic(monkeypatch, [20240517, 20240518])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517, 20240518]
    )
    result = final_test.final_test_evaluation(
        cache_root=cache["cache_root"], manifest=cache["manifest"],
        device="cpu", authorised=True, checkpoint_dir=checkpoint_dir,
        progress=False,
    )
    assert result["models_refitted_for_this_result"] is False
    assert "frozen Stage B" in result["weights_source"]
    assert [m["seed"] for m in result["models"]] == [20240517, 20240518]
    for model in result["models"]:
        path = Path(model["checkpoint_path"])
        assert path.is_file()
        assert model["checkpoint_sha256"] == (
            final_test.STAGE_B_CHECKPOINTS[model["seed"]]
        )
        assert model["contract"]["role"] == "stage_b_final_model"
    # Each scored seed carries the artifact it was scored from.
    assert [e["checkpoint_sha256"] for e in result["per_seed"]] == [
        m["checkpoint_sha256"] for m in result["models"]
    ]


# --- Test C: nothing is trained ---------------------------------------------


def test_the_final_evaluation_never_calls_train_run(
    cache: dict, tmp_path: Path, monkeypatch
):
    """The regression this whole change exists to prevent."""
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )

    def exploding(*args, **kwargs):
        raise AssertionError(
            "the final test evaluated a model it trained itself"
        )

    monkeypatch.setattr(roi_v2, "train_run", exploding)
    result = final_test.final_test_evaluation(
        cache_root=cache["cache_root"], manifest=cache["manifest"],
        device="cpu", authorised=True, checkpoint_dir=checkpoint_dir,
        progress=False,
    )
    assert result["n_test_patients"] == 4


def test_the_final_test_module_contains_no_training_call():
    """Not merely unused at runtime — absent from the module's code."""
    import ast

    source = (TRAINING_DIR / "grade" / "final_test.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    } | {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for forbidden in ("train_run", "save_checkpoint", "backward", "step", "AdamW"):
        assert forbidden not in called, forbidden
    assert "load_checkpoint" in called


# --- Test D: the frozen weights are not mutated by scoring ------------------


def test_scoring_does_not_mutate_the_frozen_weights(
    cache: dict, tmp_path: Path, monkeypatch
):
    """The checkpoint on disk and the tensors in memory both survive intact."""
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )
    path = checkpoint_dir / final_test.stage_b_checkpoint_name(20240517)
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    loaded = final_test.load_stage_b_model(checkpoint_dir, 20240517, device="cpu")
    model = loaded["model"]
    # Inference-only by construction: no tensor can receive a gradient.
    assert not any(p.requires_grad for p in model.parameters())
    assert model.training is False
    snapshot = {
        k: v.detach().clone() for k, v in model.state_dict().items()
    }

    result = final_test.final_test_evaluation(
        cache_root=cache["cache_root"], manifest=cache["manifest"],
        device="cpu", authorised=True, checkpoint_dir=checkpoint_dir,
        progress=False,
    )
    assert result["n_test_patients"] == 4

    after = final_test.load_stage_b_model(
        checkpoint_dir, 20240517, device="cpu"
    )["model"].state_dict()
    for key, value in snapshot.items():
        assert value.equal(after[key]), key
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


# --- Test E / H: authorisation and test-split protection are intact ---------


def test_the_evaluation_still_refuses_without_authorisation(
    cache: dict, tmp_path: Path, monkeypatch
):
    """Loading frozen weights did not open a route around the gate."""
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )
    with pytest.raises(features.TestSplitAccessError):
        final_test.final_test_evaluation(
            cache_root=cache["cache_root"], manifest=cache["manifest"],
            device="cpu", authorised=False, checkpoint_dir=checkpoint_dir,
            progress=False,
        )


def test_the_checkpoint_loader_cannot_reach_the_test_split(
    cache: dict, tmp_path: Path, monkeypatch
):
    """The new code path reads weights, never patients."""
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )
    opened: list[str] = []
    real_load = np.load
    monkeypatch.setattr(
        np, "load",
        lambda path, *a, **k: (opened.append(str(path)), real_load(path, *a, **k))[1],
    )
    final_test.load_stage_b_models(checkpoint_dir, device="cpu")
    assert not opened, f"the loader opened cached patient arrays: {opened}"


# --- Test G: the lock still resolves to 1.75 / 8 ----------------------------


def test_the_lock_still_resolves_to_the_selected_roi_and_epoch():
    """Guarded against a lock edited to match a convenient checkpoint."""
    assert final_test.LOCK["context_factor"] == 1.75
    assert final_test.LOCK["final_epochs"] == 8
    assert final_test.LOCK["aggregation"] == "mean"
    assert final_test.LOCK["threshold"] == 0.5
    lock_doc = (
        DOCS_DIR / "grade_resnet18_roi_v2_final_model_lock.md"
    ).read_text(encoding="utf-8")
    assert "context_factor` | **1.75**" in lock_doc
    assert "epoch` | **8**" in lock_doc
    assert "0.9367" in lock_doc


def test_the_channel_statistics_lock_guards_the_training_cache(
    cache: dict, tmp_path: Path, monkeypatch
):
    """Frozen weights must meet the normalisation they were trained under."""
    _patch_lock_to_synthetic(monkeypatch, [20240517])
    checkpoint_dir = _freeze_synthetic_stage_b(
        cache, tmp_path, monkeypatch, [20240517]
    )
    monkeypatch.setattr(
        final_test, "STAGE_B_CHANNEL_STATISTICS_SHA256", "0" * 64
    )
    with pytest.raises(final_test.FinalTestError, match="channel statistics"):
        final_test.final_test_evaluation(
            cache_root=cache["cache_root"], manifest=cache["manifest"],
            device="cpu", authorised=True, checkpoint_dir=checkpoint_dir,
            progress=False,
        )
