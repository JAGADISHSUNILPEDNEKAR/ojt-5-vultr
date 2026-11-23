"""Evaluation batch 1: failed-case policy, deterministic inference, compute logging, probabilities, explicit seed selection.

Synthetic cases and stub or tiny models only. Nothing here reads hold-out data or a real checkpoint.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from ml.eval import evaluate as ev
from ml.eval import inference as inf
from ml.eval import metrics, protocol, results
from ml.train import data as d
from ml.train.model import UNet3D
from ml.train.recipe import ModelConfig
from tests._synthetic import SYN_VAL, synthetic_root, syn_locked  # noqa: F401

PATCH = (16, 16, 16)
CONDS = ("clean", "absent__t1")


class BrainIsEnhancing(torch.nn.Module):
    """Stub: every voxel with a non-zero T1 is predicted ET, everything else background."""

    def forward(self, x):
        brain = (x[:, :1] != 0).float()
        zeros = torch.zeros_like(brain)
        return torch.cat([10 * (1 - brain), zeros, zeros, 10 * brain], dim=1)


class FailFirstCalls(BrainIsEnhancing):
    """Raises on its first `n_fail` forward calls, then behaves like BrainIsEnhancing."""

    def __init__(self, n_fail, exc=RuntimeError):
        super().__init__()
        self.left, self.exc = n_fail, exc

    def forward(self, x):
        if self.left > 0:
            self.left -= 1
            raise self.exc("injected inference failure")
        return super().forward(x)


class AlwaysFails(torch.nn.Module):
    def forward(self, x):
        raise RuntimeError("injected inference failure")


class RecordsCudnn(BrainIsEnhancing):
    def forward(self, x):
        self.seen = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        return super().forward(x)


def _spec(**kw):
    base = dict(cohort="synthetic", model_id="M0", seed=0, purpose="development", conditions=CONDS, checkpoint_sha256="stub")
    return ev.EvaluationSpec(**{**base, **kw})


def _source(root, locked, tmp_path, ids=SYN_VAL, name="log"):
    return d.GuardedCaseSource(root, ids, mode="validation", purpose="t", log_path=tmp_path / name, locked=locked)


def _manifest(csv_path):
    return json.loads(csv_path.with_name(csv_path.name + ".manifest.json").read_text())


def _errors(df):
    issues = results.validate_per_case(df)
    return issues[(issues.severity == "error") & (issues.n > 0)]


# -- failed_case_policy ---------------------------------------------------------------

def test_implemented_policy_is_the_registered_value_and_stays_gated():
    assert ev.FAILED_CASE_POLICY_IMPLEMENTED == protocol.param("failed_case_policy")
    assert ev.MAX_INFERENCE_ATTEMPTS == 2
    assert "failed_case_policy" in ev.EVALUATION_DEPENDENCIES  # the confirmatory gate still needs its approval
    blockers = ev.confirmatory_blockers(_spec(purpose="confirmatory"))
    assert any(b.startswith("failed_case_policy is") for b in blockers) or protocol.review_status("failed_case_policy") == "APPROVED"


def test_one_out_of_memory_is_retried_and_scores_like_no_failure(synthetic_root, syn_locked, tmp_path, monkeypatch):
    # SFR-1 v2: only a C4 out-of-memory error is retried. T5 (recovered retries above 1% of the planned case-conditions) is
    # lifted here because these synthetic runs plan only 6; test_failure_policy.py tests T5 itself.
    from ml.eval import failure_policy
    monkeypatch.setattr(failure_policy, "T5_FRACTION", 1.0)
    clean = ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="a"), BrainIsEnhancing(), _spec(),
                        out_csv=tmp_path / "a.csv", patch_size=PATCH)
    flaky = ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="b"), FailFirstCalls(1, exc=torch.cuda.OutOfMemoryError), _spec(),
                        out_csv=tmp_path / "b.csv", patch_size=PATCH)
    assert (flaky.inference_attempts == 2).sum() == 3 and set(flaky.inference_attempts) == {1, 2}  # one case-condition, 3 regions
    assert not flaky.inference_failed.any() and not clean.inference_failed.any()
    cols = ["case_id", "condition_id", "region", "dice", "dice_tag", "hd95_mm", "hd95_tag"]
    pd.testing.assert_frame_equal(clean[cols].reset_index(drop=True), flaky[cols].reset_index(drop=True))
    policy = _manifest(tmp_path / "b.csv")["failed_case_policy"]
    assert (policy["n_retried"], policy["n_failed"], policy["max_attempts"]) == (1, 0, 2)
    assert policy["n_case_conditions"] == len(SYN_VAL) * len(CONDS)


def test_a_non_memory_error_stops_the_run_and_seals_its_partial_rows(synthetic_root, syn_locked, tmp_path):
    from ml.eval import failure_policy, table_integrity
    out = tmp_path / "fail.csv"
    with pytest.raises(ev.EvaluationStopped) as stopped:
        ev.evaluate(_source(synthetic_root, syn_locked, tmp_path), AlwaysFails(), _spec(), out_csv=out, patch_size=PATCH)
    rec = stopped.value.record
    assert (rec["class"], rec["trigger"], rec["stage"], rec["case_index"], rec["exception_type"]) == ("C6", "T1", "inference", 0, "RuntimeError")
    assert not out.exists()  # never a result
    sealed = tmp_path / "incomplete" / "fail.stopped.csv"
    manifest = json.loads(table_integrity.manifest_path(sealed).read_text())
    assert manifest["status"] == failure_policy.STATUS_STOPPED and manifest["stop"]["class"] == "C6" and manifest["n_rows"] == 0
    with pytest.raises(table_integrity.ResultIntegrityError, match="STOPPED"):
        table_integrity.read_verified_table(sealed)
    assert "BraTS2021" not in json.dumps(manifest)


def test_a_second_out_of_memory_stops_the_run_as_c2(synthetic_root, syn_locked, tmp_path):
    with pytest.raises(ev.EvaluationStopped) as stopped:
        ev.evaluate(_source(synthetic_root, syn_locked, tmp_path), FailFirstCalls(2, exc=torch.cuda.OutOfMemoryError), _spec(),
                    out_csv=tmp_path / "oom.csv", patch_size=PATCH)
    assert (stopped.value.record["class"], stopped.value.record["trigger"]) == ("C2", "T1")


def test_the_retry_receives_identical_inputs(synthetic_root, syn_locked, tmp_path, monkeypatch):
    seen, real = [], inf.predict_case

    def spy(pre, model, **kw):
        seen.append(hashlib.sha256(np.ascontiguousarray(pre["image"]).tobytes()).hexdigest())
        if len(seen) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")  # the only retried class (C4)
        return real(pre, model, **kw)

    from ml.eval import failure_policy
    monkeypatch.setattr(failure_policy, "T5_FRACTION", 1.0)  # one planned case-condition: lift T5 (tested on its own)
    monkeypatch.setattr(ev, "predict_case", spy)
    table = ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, ids=SYN_VAL[:1]), BrainIsEnhancing(),
                        _spec(conditions=("clean",)), out_csv=tmp_path / "s.csv", patch_size=PATCH)
    assert len(seen) == 2 and seen[0] == seen[1]
    assert (table.inference_attempts == 2).all() and not table.inference_failed.any()


def test_interrupts_are_not_treated_as_inference_errors(synthetic_root, syn_locked, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(_source(synthetic_root, syn_locked, tmp_path), FailFirstCalls(1, exc=KeyboardInterrupt), _spec(conditions=("clean",)),
                    out_csv=tmp_path / "k.csv", patch_size=PATCH)
    assert not (tmp_path / "k.csv").exists()


# -- determinism and compute logging -------------------------------------------------

def test_inference_is_deterministic_and_the_previous_settings_are_restored(synthetic_root, syn_locked, tmp_path):
    previous = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    try:
        model = RecordsCudnn()
        out = tmp_path / "det.csv"
        ev.evaluate(_source(synthetic_root, syn_locked, tmp_path), model, _spec(conditions=("clean",)), out_csv=out, patch_size=PATCH)
        assert model.seen == (True, False)
        assert (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) == (False, True)
        assert _manifest(out)["determinism"] == {"cudnn_deterministic": True, "cudnn_benchmark": False}
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous


def test_settings_are_restored_even_when_evaluation_raises(synthetic_root, syn_locked, tmp_path):
    previous = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    try:
        with pytest.raises(KeyboardInterrupt):
            ev.evaluate(_source(synthetic_root, syn_locked, tmp_path), FailFirstCalls(1, exc=KeyboardInterrupt),
                        _spec(conditions=("clean",)), out_csv=tmp_path / "r.csv", patch_size=PATCH)
        assert (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) == (False, True)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous


def test_compute_is_recorded_per_run_on_cpu(synthetic_root, syn_locked, tmp_path):
    out = tmp_path / "c.csv"
    table = ev.evaluate(_source(synthetic_root, syn_locked, tmp_path), BrainIsEnhancing(), _spec(), out_csv=out, patch_size=PATCH)
    compute = _manifest(out)["compute"]
    assert compute["device"] == "cpu" and compute["gpu_model"] is None and compute["peak_gpu_memory_bytes"] is None
    per_case_condition = table.groupby(["case_id", "condition_id"])["inference_seconds"].first()
    assert compute["inference_seconds_total"] == pytest.approx(float(per_case_condition.sum()))


# -- probabilities -------------------------------------------------------------------

def test_probabilities_leave_the_labels_unchanged_and_are_restored_outside_the_crop(synthetic_root, syn_locked, tmp_path):
    raw = _source(synthetic_root, syn_locked, tmp_path, ids=SYN_VAL[:1]).load(SYN_VAL[0])
    volumes = {m: np.pad(v, 6) for m, v in raw["volumes"].items()}  # zero margin: the foreground crop is strictly smaller
    shape = next(iter(volumes.values())).shape
    pre = d.preprocess(volumes, None)
    crop = tuple(pre["crop_bbox"])
    outside = np.ones(shape, dtype=bool)
    outside[crop] = False
    assert outside.any()
    torch.manual_seed(0)
    model = UNet3D(ModelConfig(base_channels=2, max_channels=4, num_stages=2))
    labels = inf.predict_case(pre, model, device="cpu", patch_size=PATCH)
    labels2, probs = inf.predict_case(pre, model, device="cpu", patch_size=PATCH, return_probs=True)
    assert np.array_equal(labels, labels2)
    assert probs.shape == (4, *shape) and probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-5)
    assert (probs[0][outside] == 1).all() and (probs[1:][:, outside] == 0).all() and (labels[outside] == 0).all()
    internal = inf.connected_component_filter(np.argmax(probs[(slice(None),) + crop], axis=0).astype(np.uint8))
    internal[internal == 3] = 4
    assert np.array_equal(internal, labels[crop])


def test_probability_restoration_matches_label_restoration():
    rng = np.random.default_rng(0)
    cropped = rng.dirichlet(np.ones(4), size=(3, 4, 5)).transpose(3, 0, 1, 2).astype(np.float32)
    bbox = (slice(2, 5), slice(1, 5), slice(0, 5))
    full = inf.restore_probabilities_to_original_space(cropped, (7, 6, 5), bbox)
    assert full.shape == (4, 7, 6, 5)
    assert np.array_equal(full[(slice(None),) + bbox], cropped)
    outside = np.ones((7, 6, 5), dtype=bool)
    outside[bbox] = False
    assert (full[0][outside] == 1).all() and (full[1:][:, outside] == 0).all()
    labels = inf.restore_prediction_to_original_space(np.argmax(cropped, axis=0).astype(np.uint8), (7, 6, 5), bbox)
    assert np.array_equal(np.argmax(full, axis=0), labels)
    assert inf.restore_probabilities_to_original_space(cropped, (3, 4, 5), None) is cropped


# -- explicit seed selection ---------------------------------------------------------

def _seeded_table():
    rows = []
    for model, seeds in (("M3", (0, 1, 2)), ("M1", (0,))):
        for s in seeds:
            for case in ("a", "b"):
                rows.append(dict(case_id=case, cohort="c", model_id=model, seed=s, condition_id="clean", region="ET", dice=0.5 + 0.1 * s))
    return pd.DataFrame(rows)


def test_seed_average_default_is_unchanged_and_explicit_seeds_select_exactly():
    df = _seeded_table()
    default = results.seed_average(df)
    m3 = default[default.model_id == "M3"]
    assert m3.dice.round(9).eq(0.6).all() and m3.n_seeds.eq(3).all()
    shared = results.seed_average(df, seeds=[0])
    assert shared.dice.round(9).eq(0.5).all() and shared.n_seeds.eq(1).all() and len(shared) == len(default)


def test_seed_average_refuses_a_group_lacking_a_requested_seed():
    df = _seeded_table()
    with pytest.raises(ValueError, match="lack one of the seeds"):
        results.seed_average(df, seeds=[0, 1])  # M1 has seed 0 only
    with pytest.raises(ValueError, match="at least one seed"):
        results.seed_average(df, seeds=[])
    for bad in ([0.5], [True], ["0"], "0", [0, 1.0]):  # never coerced: 0.5 is not seed 0, True is not seed 1
        with pytest.raises(ValueError, match="integers"):
            results.seed_average(df, seeds=bad)
    with pytest.raises(ValueError, match="non-integer seeds"):
        results.seed_average(df.assign(seed=df.seed + 0.5), seeds=[0])
    assert results.seed_average(df, seeds=np.array([0])).equals(results.seed_average(df, seeds=[0]))


# -- the validator -------------------------------------------------------------------

def _as_scored_failure(table):
    """A table as a scored C4 failure would look, which only a registered widening of C4 could produce (SFR-1 2a)."""
    rows = ev.worst_value_rows(table.to_dict("records"))
    return pd.DataFrame(rows).assign(inference_failed=True, inference_attempts=2, inference_error_type="OutOfMemoryError")


def test_the_validator_checks_the_inference_columns(synthetic_root, syn_locked, tmp_path):
    ok = ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, ids=SYN_VAL[:1]), BrainIsEnhancing(), _spec(conditions=("clean",)),
                     out_csv=tmp_path / "v.csv", patch_size=PATCH)
    t = _as_scored_failure(ok)
    assert _errors(t).empty
    early = t.assign(inference_attempts=1)
    assert "failed inference before the retry" in set(_errors(early).check)
    scored = t.assign(dice_tag=metrics.TAG_OK, dice=0.0)
    assert "failed inference not scored at the worst values" in set(_errors(scored).check)
    partial = t.drop(columns=["inference_attempts"])
    assert "inference columns complete (both or neither)" in set(_errors(partial).check)
    assert _errors(t.drop(columns=results.INFERENCE_COLUMNS)).empty  # older tables are checked as before
