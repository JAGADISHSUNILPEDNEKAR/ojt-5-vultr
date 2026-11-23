"""E2's timing measurement (DD-26). Synthetic validation cases, stub models."""
import json

import pytest
import torch

from ml.eval import e2_timing, tta
from ml.eval import evaluate_group as eg
from tests._synthetic import SYN_VAL, synthetic_root, syn_locked  # noqa: F401
from tests.test_eval_batch1 import PATCH, _source
from tests.test_evaluate_group import CONDS, N, _models, _specs


def test_it_returns_q4s_inputs_and_no_outcome(synthetic_root, syn_locked, tmp_path):
    out = e2_timing.measure(_source(synthetic_root, syn_locked, tmp_path, name="t"), _models(), _specs(), patch_size=PATCH)
    assert out["schema"] == e2_timing.SCHEMA and out["n_cases"] == N and out["n_passes"] == 8
    comp = out["components_s"]
    detect = [c for c in CONDS if c in eg.DETECTION_CONDITIONS]
    assert comp["load"]["n"] == N and comp["degrade_preprocess"]["n"] == N * len(CONDS)
    assert comp["identity_and_metrics"]["n"] == N * len(CONDS) * 3 and comp["detector"]["n"] == N * len(detect)
    assert comp["extra_pass"]["n"] == N * len(detect) * 7
    q = out["q4_inputs"]
    assert q["t_id"] == pytest.approx(comp["degrade_preprocess"]["mean"] + comp["identity_and_metrics"]["mean"] + comp["detector"]["mean"])
    assert q["t_x"] == comp["extra_pass"]["mean"] > 0 and q["t_load"] == comp["load"]["mean"] > 0
    assert out["determinism"]["compared"] == N == out["determinism"]["identical"]
    assert out["orientation"] == {"axcodes_counts": {"RAS": N}, "uniform": True}  # the synthetic cases' identity affine
    text = json.dumps(out)
    assert "SYN-" not in text and "dice" not in text.lower() and "score" not in text.lower()  # E2's blinding rule


def test_the_four_pass_set_and_a_case_limit(synthetic_root, syn_locked, tmp_path):
    out = e2_timing.measure(_source(synthetic_root, syn_locked, tmp_path, name="t4"), _models(), _specs(), patch_size=PATCH,
                            passes=tta.PASSES_4, max_cases=1)
    assert out["n_cases"] == 1 and out["n_passes"] == 4 and out["components_s"]["extra_pass"]["n"] == 2 * 3  # 2 detection conditions


def test_only_a_development_evaluation_of_validation_cases_is_timed(synthetic_root, syn_locked, tmp_path):
    from ml.eval import evaluate as ev
    bad = {s: ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=s, purpose="confirmatory", conditions=CONDS, checkpoint_sha256="x")
           for s in eg.GROUP_SEEDS}
    with pytest.raises(ValueError, match="development evaluation of validation cases"):
        e2_timing.measure(_source(synthetic_root, syn_locked, tmp_path, name="c"), _models(), bad, patch_size=PATCH)
    with pytest.raises(ValueError, match="scored group"):
        e2_timing.measure(_source(synthetic_root, syn_locked, tmp_path, name="g"), {0: _models()[0]}, {0: _specs()[0]}, patch_size=PATCH)
    with pytest.raises(ValueError, match="registered set"):
        e2_timing.measure(_source(synthetic_root, syn_locked, tmp_path, name="p"), _models(), _specs(), patch_size=PATCH, passes=tta.PASSES[:3])


class Drifting(torch.nn.Module):
    """Nondeterministic on purpose: its ET threshold rises with every call, so a repeated pass gives other labels."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        et = (x[:, :1] > -1.0 + 0.4 * self.calls).float()
        zeros = torch.zeros_like(et)
        return torch.cat([10 * (1 - et), zeros, zeros, 10 * et], dim=1)


def test_a_nondeterministic_model_is_reported_as_such(synthetic_root, syn_locked, tmp_path):
    models = {**_models(), 0: Drifting()}
    out = e2_timing.measure(_source(synthetic_root, syn_locked, tmp_path, name="d"), models, _specs(), patch_size=PATCH)
    assert out["determinism"]["compared"] == N and out["determinism"]["identical"] < N


def test_mixed_orientations_are_counted_and_flagged(synthetic_root, syn_locked, tmp_path):
    import numpy as np
    src = _source(synthetic_root, syn_locked, tmp_path, name="o")
    real, first = src.load, src.case_ids[0]

    def load(case_id):
        raw = real(case_id)
        return {**raw, "affine": np.diag([-1.0, -1.0, 1.0, 1.0])} if case_id == first else raw

    src.load = load
    out = e2_timing.measure(src, _models(), _specs(), patch_size=PATCH, max_cases=2)
    assert out["orientation"] == {"axcodes_counts": {"LPS": 1, "RAS": 1}, "uniform": False}
