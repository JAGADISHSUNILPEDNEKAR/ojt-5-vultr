"""The scored group's evaluation in planned runs (DD-15, DD-16). Synthetic cases and stub models only."""
import json

import pandas as pd
import pytest
import torch

from ml.eval import evaluate as ev
from ml.eval import evaluate_group as eg
from ml.eval import h3_signals as h
from ml.eval import table_integrity, tta
from tests._synthetic import SYN_VAL, synthetic_root, syn_locked  # noqa: F401
from tests.test_eval_batch1 import PATCH, AlwaysFails, BrainIsEnhancing, _source

CONDS = ("clean", "absent__t1", "noise__t2__l1")  # absent__t1 is primary; noise level 1 is exploratory (no signals)
N = len(SYN_VAL)


class Threshold(torch.nn.Module):
    """Voxelwise stub: ET where T1 exceeds a seed-specific threshold."""
    def __init__(self, t):
        super().__init__()
        self.t = t

    def forward(self, x):
        et = (x[:, :1] > self.t).float()
        zeros = torch.zeros_like(et)
        return torch.cat([10 * (1 - et), zeros, zeros, 10 * et], dim=1)


def _specs(conds=CONDS):
    return {s: ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=s, purpose="development", conditions=conds,
                                 checkpoint_sha256=f"stub{s}") for s in eg.GROUP_SEEDS}


def _models():
    return {0: Threshold(0.0), 1: Threshold(0.2), 2: BrainIsEnhancing()}


def _chunk(root, locked, tmp_path, rng, models=None, work="w", name="log"):
    return eg.run_group_chunk(_source(root, locked, tmp_path, name=f"{name}_{rng[0]}_{rng[1]}"), models or _models(), _specs(),
                              case_range=rng, work_dir=tmp_path / work, patch_size=PATCH)


def _assemble(root, locked, tmp_path, work="w", out="o"):
    return eg.assemble_group(_source(root, locked, tmp_path, name=f"asm_{work}"), _specs(), work_dir=tmp_path / work,
                             out_dir=tmp_path / out, patch_size=PATCH)


def _strip(df):
    return df.drop(columns=["inference_seconds"]).reset_index(drop=True)


def test_one_run_then_assembly_equals_evaluate_for_each_seed(synthetic_root, syn_locked, tmp_path):
    assert _chunk(synthetic_root, syn_locked, tmp_path, (0, N)) == {"completed": f"00000_{N:05d}", "attempt": 1, "n_cases": N}
    out = _assemble(synthetic_root, syn_locked, tmp_path)
    for s, model in _models().items():
        alone = ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name=f"alone{s}"), model, _specs()[s],
                            out_csv=tmp_path / f"alone{s}.csv", patch_size=PATCH)
        pd.testing.assert_frame_equal(_strip(pd.read_csv(tmp_path / "o" / f"M0_s{s}.csv")), _strip(pd.read_csv(tmp_path / f"alone{s}.csv")))
        assert len(out["tables"][s]) == len(alone)
    det = out["detectors"]
    assert set(det.condition_id) == {"clean", "absent__t1"} and len(det) == N * 2 * len(h.DETECTORS)
    assert h.validate_scores(det) == [] and (det.loc[det.detector == "ensemble_disagreement", "score"] > 0).any()
    manifest = json.loads(table_integrity.manifest_path(tmp_path / "o" / "M0_s0_detectors.csv").read_text())
    assert manifest["checkpoints"] == {"0": "stub0", "1": "stub1", "2": "stub2"} and manifest["passes"] == [p.pass_id for p in tta.PASSES]
    assert "BraTS2021" not in json.dumps(manifest)


def test_runs_over_ranges_assemble_to_the_same_result_as_one_run(synthetic_root, syn_locked, tmp_path):
    _chunk(synthetic_root, syn_locked, tmp_path, (0, N), work="one")
    one = _assemble(synthetic_root, syn_locked, tmp_path, work="one", out="o1")
    _chunk(synthetic_root, syn_locked, tmp_path, (1, N), work="two")
    with pytest.raises(eg.GroupProgressError, match="gap"):
        _assemble(synthetic_root, syn_locked, tmp_path, work="two", out="o2")
    _chunk(synthetic_root, syn_locked, tmp_path, (0, 1), work="two")
    two = _assemble(synthetic_root, syn_locked, tmp_path, work="two", out="o2")
    for s in eg.GROUP_SEEDS:
        pd.testing.assert_frame_equal(_strip(two["tables"][s]), _strip(one["tables"][s]))
    pd.testing.assert_frame_equal(two["detectors"], one["detectors"])
    with pytest.raises(eg.GroupProgressError, match="never repeated"):
        _chunk(synthetic_root, syn_locked, tmp_path, (0, 1), work="two")


def test_a_stopped_run_is_sealed_repeated_once_and_then_refused(synthetic_root, syn_locked, tmp_path):
    failing = {0: Threshold(0.0), 1: Threshold(0.2), 2: AlwaysFails()}
    with pytest.raises(ev.EvaluationStopped) as first:
        _chunk(synthetic_root, syn_locked, tmp_path, (0, N), models=failing)
    assert (first.value.record["class"], first.value.record["attempt"]) == ("C6", 1)
    sealed = json.loads((tmp_path / "w" / "incomplete" / f"00000_{N:05d}.stopped1.json").read_text())
    assert sealed["status"] == "STOPPED" and not (tmp_path / "w" / "runs" / f"00000_{N:05d}.json").exists()
    # C6 holds the evaluation: no repeat and no assembly until an owner act
    with pytest.raises(eg.GroupProgressError, match="C3 or C6"):
        _chunk(synthetic_root, syn_locked, tmp_path, (0, N))
    with pytest.raises(eg.GroupProgressError, match="C3 or C6"):
        _assemble(synthetic_root, syn_locked, tmp_path)


def test_a_c1_stop_may_be_repeated_once_whole(synthetic_root, syn_locked, tmp_path, monkeypatch):
    from ml.augment import degrade
    real = degrade.apply_condition
    monkeypatch.setattr(degrade, "apply_condition", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad volume")))
    for attempt in (1, 2):
        with pytest.raises(ev.EvaluationStopped) as stopped:
            _chunk(synthetic_root, syn_locked, tmp_path, (0, N))
        assert (stopped.value.record["class"], stopped.value.record["stage"], stopped.value.record["attempt"]) == ("C1", "degrade", attempt)
    with pytest.raises(eg.GroupProgressError, match="stopped on its repeat"):
        _chunk(synthetic_root, syn_locked, tmp_path, (0, N))
    monkeypatch.setattr(degrade, "apply_condition", real)
    other = tmp_path / "fresh_work"
    assert eg.run_group_chunk(_source(synthetic_root, syn_locked, tmp_path, name="fresh"), _models(), _specs(), case_range=(0, N),
                              work_dir=other, patch_size=PATCH)["attempt"] == 1


def test_a_tampered_run_record_is_refused(synthetic_root, syn_locked, tmp_path):
    _chunk(synthetic_root, syn_locked, tmp_path, (0, N))
    path = tmp_path / "w" / "runs" / f"00000_{N:05d}.json"
    rec = json.loads(path.read_text())
    rec["cases"][0]["rows"]["0"][0]["dice"] = 0.123
    path.write_text(json.dumps(rec))
    with pytest.raises(eg.GroupProgressError, match="does not verify"):
        _assemble(synthetic_root, syn_locked, tmp_path)


def test_another_evaluation_cannot_use_the_work_folder_and_outputs_are_never_replaced(synthetic_root, syn_locked, tmp_path):
    _chunk(synthetic_root, syn_locked, tmp_path, (0, N))
    other = {s: ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=s, purpose="development", conditions=("clean",),
                                  checkpoint_sha256=f"stub{s}") for s in eg.GROUP_SEEDS}
    with pytest.raises(eg.GroupProgressError, match="another evaluation"):
        eg.run_group_chunk(_source(synthetic_root, syn_locked, tmp_path, name="x"), _models(), other, case_range=(0, N),
                           work_dir=tmp_path / "w", patch_size=PATCH)
    _assemble(synthetic_root, syn_locked, tmp_path)
    with pytest.raises(table_integrity.ResultExistsError):
        _assemble(synthetic_root, syn_locked, tmp_path)


def test_the_group_and_its_ranges_are_checked_before_any_case_is_read(synthetic_root, syn_locked, tmp_path):
    with pytest.raises(ValueError, match="exactly seeds"):
        eg.run_group_chunk(_source(synthetic_root, syn_locked, tmp_path), {0: BrainIsEnhancing()}, _specs(), case_range=(0, 1),
                           work_dir=tmp_path / "w", patch_size=PATCH)
    with pytest.raises(ValueError, match="case_range"):
        _chunk(synthetic_root, syn_locked, tmp_path, (0, N + 1))
    conf = {s: ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=s, purpose="confirmatory", conditions=CONDS,
                                 checkpoint_sha256=f"stub{s}") for s in eg.GROUP_SEEDS}
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked):
        eg.run_group_chunk(_source(synthetic_root, syn_locked, tmp_path, name="c"), _models(), conf, case_range=(0, N),
                           work_dir=tmp_path / "wc", patch_size=PATCH)
    assert not (tmp_path / "wc").exists()
