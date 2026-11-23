"""Inference parity and the end-to-end evaluation path (synthetic cases, stub and tiny models only)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ml.eval import evaluate as ev
from ml.eval import inference as inf
from ml.eval import results, runs
from ml.train import data as d
from ml.train.model import UNet3D
from ml.train.recipe import ModelConfig
from tests._synthetic import SYN_LOCKED, SYN_VAL, synthetic_root, syn_locked  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
PATCH = (16, 16, 16)


def _reference():
    spec = importlib.util.spec_from_file_location("notebook_reference", REPO / "backend" / "scripts" / "notebook_reference.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["notebook_reference"] = module
    spec.loader.exec_module(module)
    return module


class BrainIsEnhancing(torch.nn.Module):
    """Stub: every voxel with a non-zero T1 is predicted ET, everything else background."""

    def forward(self, x):
        brain = (x[:, :1] != 0).float()
        zeros = torch.zeros_like(brain)
        return torch.cat([10 * (1 - brain), zeros, zeros, 10 * brain], dim=1)


# -- parity with the independent transcription ---------------------------------------

def test_sliding_window_kernel_cc_filter_and_restore_match_the_reference():
    ref = _reference()
    torch.manual_seed(0)
    model = UNet3D(ModelConfig(base_channels=2, max_channels=4, num_stages=2))
    image = np.random.RandomState(0).randn(4, 20, 23, 18).astype(np.float32)  # not a multiple of the patch
    cfg = ref.make_config(patch_size=PATCH)
    ours = inf.sliding_window_infer(image, model, device="cpu", patch_size=PATCH, weight_kernel_fn=inf.make_gaussian_weight_kernel)
    theirs = ref.sliding_window_infer(image, model, cfg, "cpu", weight_kernel_fn=ref.make_gaussian_weight_kernel)
    assert np.array_equal(ours, theirs)
    assert np.array_equal(inf.make_gaussian_weight_kernel((8, 9, 10)), ref.make_gaussian_weight_kernel((8, 9, 10)))
    labels = np.random.RandomState(1).randint(0, 4, size=(20, 20, 20)).astype(np.uint8)
    assert np.array_equal(inf.connected_component_filter(labels), ref.connected_component_filter(labels))
    bbox = (slice(2, 22), slice(3, 26), slice(1, 19))
    cropped = np.random.RandomState(2).randint(0, 5, size=(20, 23, 18)).astype(np.uint8)
    assert np.array_equal(inf.restore_prediction_to_original_space(cropped, (30, 30, 20), bbox),
                          ref.restore_prediction_to_original_space(cropped, (30, 30, 20), bbox))


def test_predict_case_maps_et_to_4_and_restores_the_original_grid(synthetic_root, syn_locked, tmp_path):
    src = d.GuardedCaseSource(synthetic_root, SYN_VAL, mode="validation", purpose="t", log_path=tmp_path / "log", locked=syn_locked)
    raw = src.load(SYN_VAL[0])
    pred = inf.predict_case(d.preprocess(raw["volumes"], None), BrainIsEnhancing(), device="cpu", patch_size=PATCH)
    assert pred.shape == raw["original_shape"] and set(np.unique(pred)) == {0, 4}
    assert np.array_equal(pred == 4, raw["volumes"]["t1"] != 0)


# -- end to end ----------------------------------------------------------------------

def _spec(**kw):
    base = dict(cohort="synthetic", model_id="M0", seed=0, purpose="development",
                conditions=("clean", "absent__t1", "noise__t1__l1"), checkpoint_sha256="stub")
    return ev.EvaluationSpec(**{**base, **kw})


def test_development_evaluation_end_to_end(synthetic_root, syn_locked, tmp_path):
    log = tmp_path / "access.jsonl"
    src = d.GuardedCaseSource(synthetic_root, SYN_VAL, mode="validation", purpose="development evaluation", log_path=log, locked=syn_locked)
    out = tmp_path / "per_case" / "eval.csv"
    table = ev.evaluate(src, BrainIsEnhancing(), _spec(), out_csv=out, patch_size=PATCH)
    assert len(table) == len(SYN_VAL) * 3 * 3
    clean_wt = table[(table.condition_id == "clean") & (table.region == "WT")]
    absent_wt = table[(table.condition_id == "absent__t1") & (table.region == "WT")]
    # the reference tumour is inside the brain, so "brain = ET" predicts WT = TC = ET = brain:
    assert (clean_wt.dice < 1).all() and (clean_wt.sensitivity == 1).all()
    assert (absent_wt.dice == 0).all() and (absent_wt.dice_tag == "pred_empty_ref_nonempty").all()  # T1 removed
    assert (absent_wt.lesion_n_missed >= 1).all() and (absent_wt.lesion_n_fp == 0).all()
    noise = table[table.condition_id == "noise__t1__l1"]
    assert noise.degradation_seed.notna().all() and table[table.condition_id == "clean"].degradation_seed.isna().all()
    assert set(table.evidence_class) == {"development"} and set(table.hd95_convention) == {results.HD95_ML_EVAL}
    assert set(table.lesion_hd95_convention) == {results.HD95_LESION_BRATS2023}
    reread = pd.read_csv(out)
    errors = results.validate_per_case(reread)
    assert (errors[errors.severity == "error"].n == 0).all()
    manifest = json.loads((out.parent / "eval.csv.manifest.json").read_text())
    assert manifest["evidence_class"] == "development" and manifest["access_decision"]["decision"] == "allowed_disjoint"
    assert manifest["dependencies"]["noise_sigma_x_brain_sd"] == "APPROVED" and manifest["inference"]["cc_min_voxels"] == 50
    assert "BraTS2021" not in json.dumps(manifest) and "BraTS2021" not in log.read_text()


def test_confirmatory_evaluation_and_holdout_access_are_refused(synthetic_root, syn_locked, tmp_path, monkeypatch):
    log = tmp_path / "access.jsonl"
    src = d.GuardedCaseSource(synthetic_root, SYN_VAL, mode="validation", purpose="t", log_path=log, locked=syn_locked)
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked, match="not frozen"):
        ev.evaluate(src, BrainIsEnhancing(), _spec(purpose="confirmatory"), out_csv=tmp_path / "x.csv", patch_size=PATCH)
    blockers = ev.confirmatory_blockers(_spec(purpose="confirmatory"))
    assert blockers == ["the protocol is not frozen"]  # G1-EVAL-A approved every evaluation dependency; the freeze still blocks
    with monkeypatch.context() as m:  # a withdrawn dependency is named
        import dataclasses
        table = dict(ev.protocol.PARAMS_BY_KEY)
        table["regions"] = dataclasses.replace(table["regions"], status=ev.protocol.STATUS_PROPOSED_HERE)
        m.setattr(ev.protocol, "PARAMS_BY_KEY", table)
        assert ev.confirmatory_blockers(_spec(purpose="confirmatory")) == ["regions is PROPOSED", "the protocol is not frozen"]
    with pytest.raises(runs.AccessDenied):  # hold-out cases: refused before anything is read
        d.GuardedCaseSource(tmp_path / "nowhere", SYN_LOCKED[:2], mode="validation", purpose="t", log_path=log, locked=syn_locked)
    with pytest.raises(runs.AccessDenied):  # even a confirmatory source, without a verified freeze
        d.GuardedCaseSource(tmp_path / "nowhere", SYN_LOCKED, mode="confirmatory_evaluation", purpose="t", log_path=log,
                            locked=syn_locked, approval_ref="prereg-frozen-v1")
    assert not (tmp_path / "x.csv").exists()


def test_nothing_is_written_when_the_table_fails_validation(synthetic_root, syn_locked, tmp_path, monkeypatch):
    src = d.GuardedCaseSource(synthetic_root, SYN_VAL[:1], mode="validation", purpose="t", log_path=tmp_path / "log", locked=syn_locked)
    broken = lambda df: pd.DataFrame([("forced failure", "error", 1, "")], columns=["check", "severity", "n", "detail"])
    monkeypatch.setattr(results, "validate_per_case", broken)
    with pytest.raises(ev.EvaluationError, match="forced failure"):
        ev.evaluate(src, BrainIsEnhancing(), _spec(conditions=("clean",)), out_csv=tmp_path / "eval.csv", patch_size=PATCH)
    assert not (tmp_path / "eval.csv").exists()
