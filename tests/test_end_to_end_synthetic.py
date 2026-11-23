"""End to end on synthetic data (DD-31): the real runners' outputs feed the confirmatory driver, whose results feed the paper's
tables. Stub models, synthetic-range IDs, development evidence only, so every claim is withheld."""
import json

import pandas as pd
import torch

from ml.eval import confirmatory_analysis as ca
from ml.eval import evaluate as ev
from ml.eval import evaluate_group as eg
from ml.eval import paper_tables as pt
from ml.eval import protocol, table_integrity
from ml.train import data as d
from tests._synthetic import SYN_TRAIN, SYN_VAL, synthetic_root, syn_locked  # noqa: F401
from tests.test_eval_batch1 import PATCH, BrainIsEnhancing
from tests.test_evaluate_group import Threshold

CASES = SYN_TRAIN + SYN_VAL
GRID = (protocol.CLEAN, *protocol.PRIMARY_CONDITIONS)
DG10 = tuple(c.condition_id for c in protocol.SEQUENCE_SUBSET_CONDITIONS)
FAST = 100


def _src(root, locked, tmp_path, name):
    return d.GuardedCaseSource(root, CASES, mode="validation", purpose="t", log_path=tmp_path / f"{name}.log", locked=locked)


def _spec(model_id, seed, conditions=GRID):
    return ev.EvaluationSpec(cohort="synthetic", model_id=model_id, seed=seed, purpose="development", conditions=conditions,
                             checkpoint_sha256=f"stub-{model_id}-{seed}")


def test_runners_then_driver_then_paper_tables(synthetic_root, syn_locked, tmp_path):
    out = tmp_path / "eval"
    # the scored group, M0 seeds 0-2: one run over every case, then assembly (tables, detectors, calibration)
    group = {0: Threshold(0.0), 1: Threshold(0.2), 2: BrainIsEnhancing()}
    specs = {s: _spec("M0", s) for s in eg.GROUP_SEEDS}
    eg.run_group_chunk(_src(synthetic_root, syn_locked, tmp_path, "g"), group, specs, case_range=(0, len(CASES)),
                       work_dir=tmp_path / "work", patch_size=PATCH)
    eg.assemble_group(_src(synthetic_root, syn_locked, tmp_path, "a"), specs, work_dir=tmp_path / "work", out_dir=out, patch_size=PATCH)
    # the other arms through evaluate(), M3 seed 0 with its calibration table
    others = {("M1", 0): Threshold(0.1), ("M3", 0): Threshold(-0.1), ("M3", 1): Threshold(0.05), ("M3", 2): Threshold(0.15)}
    for (arm, seed), model in others.items():
        ev.evaluate(_src(synthetic_root, syn_locked, tmp_path, f"{arm}{seed}"), model, _spec(arm, seed), out_csv=out / f"{arm}_s{seed}.csv",
                    patch_size=PATCH, calibration_csv=out / "M3_s0_calibration.csv" if (arm, seed) == ("M3", 0) else None)
    # DG-10 for M0 seed 0 and M3 seed 0
    for arm, model in (("M0", group[0]), ("M3", others[("M3", 0)])):
        ev.evaluate(_src(synthetic_root, syn_locked, tmp_path, f"dg{arm}"), model, _spec(arm, 0, DG10), out_csv=out / f"{arm}_s0_dg10.csv",
                    patch_size=PATCH)
    index = {"per_case": {"M0": {str(s): [f"M0_s{s}.csv"] for s in eg.GROUP_SEEDS}, "M1": {"0": ["M1_s0.csv"]},
                          "M3": {str(s): [f"M3_s{s}.csv"] for s in (0, 1, 2)}},
             "validity": {"M0": {"0": True, "1": True, "2": True}, "M1": {"0": True}, "M3": {"0": True, "1": True, "2": True}},
             "detectors": "M0_s0_detectors.csv", "calibration": {"M0": "M0_s0_calibration.csv", "M3": "M3_s0_calibration.csv"},
             "dg10": {"M0": ["M0_s0_dg10.csv"], "M3": ["M3_s0_dg10.csv"]}}
    (out / "index.json").write_text(json.dumps(index))

    res = ca.run(out / "index.json", tmp_path / "results.json", n_resamples=FAST)
    assert res["claims"] == ca.NO_CLAIM and res["case_sets"]["full"]["n"] == len(CASES) and "grid" not in res["case_sets"]
    assert {"H1", "H2", "M3_vs_M1", "H3"} <= set(res["tier1"]) and res["tier1"]["M3_vs_M1"]["seeds"] == (0,)
    assert all(set(df["holm_family_size"]) == {69} for df in res["tier2"].values())
    assert set(res["descriptive"]["calibration"]) == {"M0", "M3"} and len(res["descriptive"]["dg10"]) == 2 * len(DG10) * 3
    assert [e["model_id"] for e in res["descriptive"]["et_presence"]] == ["M0", "M1", "M3"]
    assert len(json.loads(table_integrity.manifest_path(tmp_path / "results.json").read_text())["inputs"]) == 7 + 1 + 2 + 2

    rendered = pt.write(tmp_path / "results.json", tmp_path / "paper")
    md = (tmp_path / "paper" / "paper_tables.md").read_text()
    assert set(rendered["tables"]) == {"h1", "h2", "m3_vs_m1", "h3", "tier2", "calibration", "et_presence"}
    assert "BraTS2021_9" not in md and "BraTS2021_9" not in (tmp_path / "results.json").read_text()  # no case ID leaves the per-case tables
    assert len(pd.read_csv(tmp_path / "paper" / "tier2_rows.csv")) == sum(len(df) for df in res["tier2"].values())
