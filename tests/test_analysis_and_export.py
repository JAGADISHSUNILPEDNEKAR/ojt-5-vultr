"""Section analyses and exports on synthetic per-case rows (tests only — never evidence)."""

import json

import numpy as np
import pandas as pd
import pytest

from ml.eval import analysis, detection, export, results
from ml.eval.metrics import TAG_OK, TAG_REF_EMPTY

N = 30


def _rows(model_id, condition_id, dice_by_region, tags=None):
    tags = tags or {}
    return [
        {"case_id": f"c{i:02d}", "cohort": "synthetic", "model_id": model_id, "condition_id": condition_id,
         "region": region, "dice": float(values[i]), "dice_tag": tags.get((region, i), TAG_OK)}
        for region, values in dice_by_region.items() for i in range(N)
    ]


def _grid():
    rng = np.random.default_rng(3)
    clean = {r: rng.uniform(0.8, 0.95, N) for r in ("WT", "TC", "ET")}
    rows = _rows("M0", "clean", clean)
    rows += _rows("M0", "noise__t1ce__l3", {r: v - (0.2 if r == "ET" else 0.0) for r, v in clean.items()})
    rows += _rows("M0", "noise__t1ce__l1", {r: v - 0.01 for r, v in clean.items()})  # exploratory
    return pd.DataFrame(rows)


def test_condition_effects_pairs_and_corrects_primary_only():
    out = analysis.condition_effects(_grid(), model_id="M0", n_resamples=300)
    et = out[(out.region == "ET") & (out.condition_id == "noise__t1ce__l3")].iloc[0]
    assert et.n_paired == N and et.hl_delta == pytest.approx(-0.2)
    wt = out[(out.region == "WT") & (out.condition_id == "noise__t1ce__l3")].iloc[0]
    assert wt.p_note.startswith("undefined") and wt.n_zero_diff == N
    primary = out[out.primary]
    assert (primary.holm_family_size == 3).all() and primary.p_holm_primary.notna().all()
    assert out.loc[~out.primary, "p_holm_primary"].isna().all()
    assert wt.p_holm_primary == pytest.approx(1.0)  # undefined p enters the family as 1, not dropped


def test_arm_comparison_and_non_inferiority():
    base = _grid()
    m3_ok = base[base.condition_id == "clean"].assign(model_id="M3", dice=lambda d: d.dice - 0.005)
    m3_bad = base[base.condition_id == "clean"].assign(model_id="M3", dice=lambda d: d.dice - 0.03)
    ni_ok = analysis.non_inferiority_table(pd.concat([base, m3_ok]), n_resamples=300).set_index("region")
    ni_bad = analysis.non_inferiority_table(pd.concat([base, m3_bad]), n_resamples=300).set_index("region")
    assert ni_ok.loc["ET", "mean_difference_points"] == pytest.approx(-0.5) and ni_ok["non_inferior"].all()
    assert not ni_bad["non_inferior"].any()
    m3_missing_one_et = m3_ok[~((m3_ok.region == "ET") & (m3_ok.case_id == "c29"))]
    cmp = analysis.arm_comparison(pd.concat([base, m3_missing_one_et]), model_a="M3", model_b="M0", n_resamples=300)
    pick = lambda region: cmp[(cmp.condition_id == "clean") & (cmp.region == region)].iloc[0]  # noqa: E731
    assert (pick("ET").n_matched, pick("ET").n_unmatched) == (N - 1, 1)
    assert (pick("WT").n_matched, pick("WT").n_unmatched) == (N, 0)


def test_one_cohort_at_a_time():
    mixed = pd.concat([_grid(), _grid().assign(cohort="other")])
    with pytest.raises(ValueError, match="one cohort"):
        analysis.condition_effects(mixed, model_id="M0")


def test_detection_summary_withholds_auroc_and_ranks_oracle_best():
    rng = np.random.default_rng(5)
    et = rng.uniform(0.6, 0.95, N)
    et[:4] = [0.1, 0.2, 0.3, 0.0]  # 4 failures at 0.5: below the 10-positive rule
    tags = {("ET", 3): TAG_REF_EMPTY}
    per_case = pd.DataFrame(_rows("M0", "clean", {"ET": et, "TC": np.full(N, 0.9)}, tags))
    quality = (et + 0.9) / 2
    scores = pd.concat(
        [
            pd.DataFrame({"case_id": [f"c{i:02d}" for i in range(N)], "model_id": "M0", "condition_id": "clean", "detector": "oracle", "score": 1 - quality}),
            pd.DataFrame({"case_id": [f"c{i:02d}" for i in range(N)], "model_id": "M0", "condition_id": "clean", "detector": "reversed", "score": quality}),
        ]
    )
    # quality above is the ET/TC mean, so ask for it explicitly; the protocol default is "min".
    out = analysis.detection_summary(per_case, scores, case_quality="mean", n_resamples=200).set_index("detector")
    assert out.loc["oracle", "aurc"] < out.loc["reversed", "aurc"]
    assert out.loc["oracle", "aurc"] == pytest.approx(detection.aurc(1 - quality, quality))
    assert out.loc["oracle", "n_pos_0.5"] == 4
    assert out.loc["oracle", "auroc_status_0.5"].startswith("withheld")
    assert out.loc["oracle", "n_unmatched"] == 0


def test_min_case_quality_aligns_risk_with_the_failure_label():
    rng = np.random.default_rng(9)
    et, tc = rng.uniform(0.0, 1.0, N), rng.uniform(0.0, 1.0, N)
    per_case = pd.DataFrame(_rows("M0", "clean", {"ET": et, "TC": tc}))
    scores = pd.DataFrame({"case_id": [f"c{i:02d}" for i in range(N)], "model_id": "M0", "condition_id": "clean",
                           "detector": "d", "score": rng.uniform(0, 1, N)})
    for t in (0.3, 0.5, 0.7):
        failed = detection.failure_table(per_case, t, keys=("case_id",)).set_index("case_id")["failed"]
        risk_min = 1 - np.minimum(et, tc)
        assert np.array_equal(failed.to_numpy(), risk_min > 1 - t)  # exact alignment with min
    out_mean = analysis.detection_summary(per_case, scores, case_quality="mean", n_resamples=50)
    out_min = analysis.detection_summary(per_case, scores, case_quality="min", n_resamples=50)
    assert out_min["aurc"].iloc[0] > out_mean["aurc"].iloc[0]  # min is the harsher quality
    out_default = analysis.detection_summary(per_case, scores, n_resamples=50)
    assert out_default["aurc"].iloc[0] == out_min["aurc"].iloc[0]  # default follows protocol.detection_case_quality
    with pytest.raises(ValueError):
        analysis.detection_summary(per_case, scores, case_quality="median")


def test_markdown_table_and_manifest(tmp_path):
    md = export.markdown_table(pd.DataFrame({"a": [1.23456, float("nan")], "b": ["x|y", "z"]}), ".2f")
    assert md.splitlines()[2] == "| 1.23 | x\\|y |" and "—" in md.splitlines()[3]
    src = tmp_path / "in.csv"
    src.write_text("case_id\nA\n")
    registry = results.InputRegistry(roots={"IN": tmp_path})
    key = registry.add(src, "test input")["file"]
    manifest = export.OutputManifest(tmp_path / "out", registry, {"run": "t"})
    manifest.table(pd.DataFrame({"x": [1]}), "t1", title="T", evidence="E", sources=[key])
    with pytest.raises(KeyError):
        manifest.table(pd.DataFrame({"x": [1]}), "t2", title="T", evidence="E", sources=["$IN/unregistered.csv"])
    payload = json.loads(manifest.write().read_text())
    assert payload["outputs"][0]["sources"][0]["sha256"] == registry.records[key]["sha256"]
    assert {f["path"] for f in payload["outputs"][0]["files"]} == {"tables/t1.csv", "tables/t1.md"}
