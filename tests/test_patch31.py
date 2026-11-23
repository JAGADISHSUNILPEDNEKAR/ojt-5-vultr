"""Patch 31: RV-C D14's frozen index matrix and NumPy version, and the H3 specification's 4-pass TTA set (DD-19, DD-20). Synthetic data only."""
import math

import numpy as np
import pandas as pd
import json

import pytest

from ml.eval import h3_signals as h
from ml.eval import hypotheses as hy
from ml.eval import stats, tta
from tests._synthetic import synthetic_root, syn_locked  # noqa: F401
from tests.test_bootstrap_pvalue import _approve


def test_a_p_value_waits_for_the_frozen_matrix_and_a_mismatch_stops_the_analysis(monkeypatch):
    _approve(monkeypatch, freeze=False)
    assert stats.FROZEN_INDEX_MATRICES == {} or 250 not in stats.FROZEN_INDEX_MATRICES
    assert hy.pvalue_blocker("H3", 250, 10_000) == "BLOCKED: the index matrix for n = 250 is not frozen (T-1; RV-C D14)"
    monkeypatch.setattr(stats, "FROZEN_INDEX_MATRICES", {250: "0" * 64})
    assert hy.pvalue_blocker("H3", 250, 10_000) is None
    cube = np.random.default_rng(0).uniform(size=(250, 2, 2))
    with pytest.raises(stats.IndexMatrixMismatch):
        hy.patient_cluster_bootstrap(cube, lambda c: float(c.mean()), n_resamples=50)
    out = hy.patient_cluster_bootstrap(cube[:40], lambda c: float(c.mean()), n_resamples=50)  # an n that is not frozen runs
    assert out["numpy_version"] == np.__version__ and len(out["index_sha256"]) == 64


def test_the_registry_ships_empty_so_nothing_is_frozen_by_code():
    from pathlib import Path
    source = Path(stats.__file__).read_text()
    assert source.count("FROZEN_INDEX_MATRICES: dict[int, str] = {}") == 1 and "FROZEN_INDEX_MATRICES[" not in source.replace("FROZEN_INDEX_MATRICES[n]", "")


def test_the_four_pass_set_is_the_specifications_flip_by_gamma_08():  # H3 specification 3.2: P = 4 is {identity, flip} x {none, gamma 0.8}
    assert tta.PASSES_4 == (tta.IDENTITY, tta.TTAPass(False, "gamma", 0.8), tta.TTAPass(True, "none", None), tta.TTAPass(True, "gamma", 0.8))
    assert set(tta.PASSES_4) <= set(tta.PASSES) and tta.REGISTERED_PASS_SETS == {8: tta.PASSES, 4: tta.PASSES_4}


def test_the_signals_take_the_pass_count():
    assert h.least_confident(4)["tta_volume_variance"] == pytest.approx(math.sqrt(3))
    assert h.least_confident(8)["tta_volume_variance"] == pytest.approx(math.sqrt(7))
    with pytest.raises(ValueError):
        h.least_confident(5)
    one = {f"p{i}": (np.ones((3, 3, 3), np.uint8) if i == 0 else np.zeros((3, 3, 3), np.uint8)) for i in range(4)}
    assert h.tc_volume_cv(one) == pytest.approx(math.sqrt(3))
    case = {"case_id": "SYN-0001", "cohort": "synthetic", "condition_id": "clean"}
    failed = h.case_scores(case, identity_probs=None, identity_labels=None, brain=None, tta_labels={}, seed_labels={},
                           identity_failed=True, tta_failed=False, seeds_failed=False, n_passes=4)
    assert failed["tta_volume_variance"][0] == pytest.approx(math.sqrt(3))
    rows = pd.DataFrame(h.score_rows(case, failed, model_id="M0", seed=0, source_file="$DATA_ROOT/x", source_sha256="0" * 64))
    assert h.validate_scores(rows, n_passes=4) == [] and h.validate_scores(rows) != []  # under 8 passes, sqrt(3) is not the least confident CV


def test_the_four_pass_set_runs_and_an_arbitrary_subset_is_refused(synthetic_root, syn_locked, tmp_path):
    from ml.eval import evaluate_group as eg
    from ml.eval import table_integrity
    from tests.test_evaluate_group import N, PATCH, _models, _source, _specs
    eg.run_group_chunk(_source(synthetic_root, syn_locked, tmp_path, name="p4"), _models(), _specs(), case_range=(0, N),
                       work_dir=tmp_path / "w4", patch_size=PATCH, passes=tta.PASSES_4)
    out = eg.assemble_group(_source(synthetic_root, syn_locked, tmp_path, name="a4"), _specs(), work_dir=tmp_path / "w4",
                            out_dir=tmp_path / "o4", patch_size=PATCH, passes=tta.PASSES_4)
    assert h.validate_scores(out["detectors"], n_passes=4) == []
    manifest = json.loads(table_integrity.manifest_path(tmp_path / "o4" / "M0_s0_detectors.csv").read_text())
    assert manifest["n_passes"] == 4 and manifest["passes"] == [p.pass_id for p in tta.PASSES_4]
    with pytest.raises(ValueError, match="one registered set"):
        eg.run_group_chunk(_source(synthetic_root, syn_locked, tmp_path, name="p3"), _models(), _specs(), case_range=(0, N),
                           work_dir=tmp_path / "w3", patch_size=PATCH, passes=tta.PASSES[:3])
