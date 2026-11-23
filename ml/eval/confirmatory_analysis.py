"""The confirmatory analysis (DD-24): verified evaluation tables in, the preregistered results out.

It reads only verified pairs named in an input index (`table_integrity.read_verified_table`, so a STOPPED or unverifiable
table is refused), applies SH-1's seed policy to every contrast (`seed_policy`), and computes the prereg's analyses:
- tier 1 (§1, §5 K):
  - H1 on M0, over all of M0's valid seeds;
  - H2, M3 vs M0, over their shared valid seeds;
  - M3 vs M1 "with the same statistics", reported without a decision rule;
  - H3 on the scored model, M0 seed 0;
- tier 2 (§5 K): per condition and region, M0 degraded − clean, M3 − M0 and M3 − M1, each with Holm within its own
  69 primary tests; the exploratory levels sit in the same tables, labelled and uncorrected;
- descriptive: clean non-inferiority tables, the detection summary (t = 0.3, 0.5, 0.7), ET presence (each arm's seed 0,
  Q6), calibration (M0 seed 0 and M3 seed 0, Q5), the seed spread of each arm (§10.6) and the DG-10 subsets (Q6: no tests);
- sensitivity: for a two-arm contrast whose arms have different valid seeds, H2's statistics over all valid seeds,
  labelled, beside the confirmatory version and never in its place.

Before any statistic it checks:
- one cohort;
- one table set per valid seed and none for an invalid seed;
- each patient once per arm, seed, condition and region;
- every arm and seed covering the same patients: all of them for clean and the 23 primary conditions, and one grid subset
  for the exploratory levels.

Claims: a hypothesis carries a claim only when every input is confirmatory evidence, the protocol is frozen and the
patients are the locked hold-out (`runs.LOCKED_TEST_SHA256`). Otherwise every result is labelled "no claim".

Index (JSON; paths relative to its folder):
  {"per_case": {"M0": {"0": [paths], "1": [...], "2": [...]}, "M1": {"0": [...]}, "M3": {...}},
   "detectors": path | null, "calibration": {"M0": path, "M3": path}, "dg10": {"M0": [paths], "M3": [paths]},
   "validity": {"M0": {"0": true, "1": true, "2": true}, ...}}
Nothing here reads images, checkpoints or case lists; patient sets are compared and recorded by their canonical hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml.eval import analysis, calibration_ece, caselists, et_presence, protocol, seed_policy, stats, table_integrity
from ml.eval import hypotheses as hy
from ml.eval.protocol import CLEAN, CONDITIONS_BY_ID
from ml.eval.runs import LOCKED_TEST_SHA256

NO_CLAIM = "no claim: not confirmatory evidence (an input is not confirmatory, the protocol is not frozen, or the patients are not the locked hold-out)"
M3_VS_M1_ROLE = "reported with H2's statistics; no decision rule (prereg §1, RQ2)"


class AnalysisInputError(ValueError):
    """The inputs do not form one complete, consistent table set; nothing is analysed."""


def _plain(x):
    if isinstance(x, pd.DataFrame):
        return [_plain(r) for r in x.to_dict(orient="records")]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    return x


def _paths(base: Path, spec) -> list[Path]:
    items = [spec] if isinstance(spec, str) else list(spec)
    if not items:
        raise AnalysisInputError("an empty path list")
    return [base / p for p in items]


def _read(paths: list[Path]) -> tuple[pd.DataFrame, list[dict]]:
    frames, records = [], []
    for path in paths:
        df, manifest, digest = table_integrity.read_verified_table(path)
        frames.append(df)
        spec = manifest.get("spec", {})
        records.append({"file": path.name, "sha256": digest, "evidence_class": manifest.get("evidence_class"),
                        "register_sha256": (manifest.get("protocol") or {}).get("register_sha256"),
                        "purpose": spec.get("purpose"), "case_list_sha256": manifest.get("case_list_sha256")})
    return pd.concat(frames, ignore_index=True), records


def _grid_rows(df: pd.DataFrame, what: str) -> pd.DataFrame:
    outside = sorted(set(df["condition_id"]) - analysis.GRID_CONDITION_IDS)
    if outside:
        raise AnalysisInputError(f"{what} holds conditions outside the registered grid ({len(outside)}); DG-10 tables are listed under 'dg10'")
    return df


def _case_sets(per_case: pd.DataFrame) -> dict:
    """Check coverage and return the full and grid-subset patient sets (as hashes and counts)."""
    keys = ["model_id", "seed", "condition_id", "region", "case_id"]
    if per_case.duplicated(keys).any():
        raise AnalysisInputError("a patient appears more than once for one arm, seed, condition and region (overlapping chunks?)")
    full, grid = None, None
    for (arm, seed, cond), g in per_case.groupby(["model_id", "seed", "condition_id"], sort=True):
        cases = frozenset(g["case_id"])
        if g.groupby("region")["case_id"].nunique().nunique() != 1 or g["region"].nunique() != 3:
            raise AnalysisInputError(f"{arm} seed {seed}, {cond}: the three regions cover different patients")
        exploratory = cond != CLEAN and not CONDITIONS_BY_ID[cond].primary
        if exploratory:
            grid = cases if grid is None else grid
            if cases != grid:
                raise AnalysisInputError(f"{arm} seed {seed}, {cond}: not the grid subset the other exploratory conditions use")
        else:
            full = cases if full is None else full
            if cases != full:
                raise AnalysisInputError(f"{arm} seed {seed}, {cond}: not the patients every other arm, seed and primary condition use")
    needed = {CLEAN, *protocol.PRIMARY_CONDITIONS}
    for (arm, seed), g in per_case.groupby(["model_id", "seed"], sort=True):
        missing = needed - set(g["condition_id"])
        if missing:
            raise AnalysisInputError(f"{arm} seed {seed} lacks {len(missing)} of clean and the 23 primary conditions")
    if grid is not None and not grid <= full:
        raise AnalysisInputError("the grid subset is not a subset of the analysed patients")
    out = {"full": {"n": len(full), "sha256": caselists.case_list_sha256(sorted(full))}}
    if grid is not None:
        out["grid"] = {"n": len(grid), "sha256": caselists.case_list_sha256(sorted(grid))}
    return out


def load_inputs(index_path) -> dict:
    index_path = Path(index_path)
    idx = json.loads(index_path.read_text())
    base = index_path.parent
    verdicts = {arm: {int(s): v for s, v in seeds.items()} for arm, seeds in idx["validity"].items()}
    valid = seed_policy.valid_seeds(verdicts)
    frames, records = [], []
    for arm, seeds in idx["per_case"].items():
        for s, spec in seeds.items():
            if arm not in valid or int(s) not in valid[arm]:
                raise AnalysisInputError(f"{arm} seed {s} is not valid: its outputs are never analysed (SH-1)")
            df, recs = _read(_paths(base, spec))
            if set(df["model_id"]) != {arm} or set(pd.to_numeric(df["seed"]).astype(int)) != {int(s)}:
                raise AnalysisInputError(f"the tables listed for {arm} seed {s} hold other arms or seeds")
            frames.append(_grid_rows(df, f"{arm} seed {s}"))
            records += [{**r, "role": f"per_case {arm} seed {s}"} for r in recs]
    missing = [f"{arm} seed {s}" for arm, seeds in valid.items() for s in seeds if str(s) not in idx["per_case"].get(arm, {})]
    if missing:
        raise AnalysisInputError(f"valid seeds without tables: {missing}; nothing is analysed")
    per_case = pd.concat(frames, ignore_index=True)
    per_case["seed"] = pd.to_numeric(per_case["seed"]).astype(int)
    if per_case["cohort"].nunique() != 1:
        raise AnalysisInputError("the tables hold more than one cohort; cohorts are analysed separately (§10.1a)")
    sets = _case_sets(per_case)
    detectors = None
    if idx.get("detectors"):
        detectors, recs = _read(_paths(base, idx["detectors"]))
        records += [{**r, "role": "detectors M0 seed 0"} for r in recs]
    dg10 = {}
    for arm, spec in (idx.get("dg10") or {}).items():
        if 0 not in valid.get(arm, ()):
            raise AnalysisInputError(f"DG-10 for {arm} needs {arm} seed 0 to be valid")
        df, recs = _read(_paths(base, spec))
        if set(df["condition_id"]) - {c.condition_id for c in protocol.SEQUENCE_SUBSET_CONDITIONS} or set(df["model_id"]) != {arm} or set(pd.to_numeric(df["seed"]).astype(int)) != {0}:
            raise AnalysisInputError(f"the DG-10 tables of {arm} hold other conditions, arms or seeds")
        dg10[arm] = df
        records += [{**r, "role": f"dg10 {arm} seed 0"} for r in recs]
    calibration = {}
    for arm, spec in (idx.get("calibration") or {}).items():
        if (arm, 0) not in calibration_ece.ARMS or 0 not in valid.get(arm, ()):
            raise AnalysisInputError(f"calibration is registered for {calibration_ece.ARMS} only, each needing its seed 0 valid")
        paths = _paths(base, spec)
        if len(paths) != 1:
            raise AnalysisInputError(f"one calibration table per arm, not {len(paths)}")
        _, recs = _read(paths)
        calibration[arm] = paths[0]
        records += [{**r, "role": f"calibration {arm} seed 0"} for r in recs]
    evidence = {r["evidence_class"] for r in records}
    claims = (evidence == {protocol.EVIDENCE_CONFIRMATORY} and protocol.protocol_is_frozen()
              and sets["full"]["sha256"] == LOCKED_TEST_SHA256)
    return {"per_case": per_case, "valid": valid, "detectors": detectors, "dg10": dg10, "calibration": calibration,
            "records": records, "case_sets": sets, "claims": claims}


def _dg10_summary(dg10: dict) -> list[dict]:
    rows = []
    for arm, df in dg10.items():
        for (cond, region), g in df.groupby(["condition_id", "region"], sort=True):
            x = g["dice"].to_numpy(float)
            q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
            rows.append({"model_id": arm, "seed": 0, "condition_id": cond, "region": region, "n": len(x), "mean": float(x.mean()),
                         "median": float(med), "q1": float(q1), "q3": float(q3), "analysis": "DG-10, exploratory: no tests (Q6)"})
    return rows


def run(index_path, out_path, *, n_resamples: int = stats.DEFAULT_N_RESAMPLES, seed: int = stats.DEFAULT_BOOTSTRAP_SEED) -> dict:
    """Compute every preregistered analysis from the indexed tables; write results JSON with its manifest."""
    out_path = Path(out_path)
    table_integrity.refuse_existing(out_path)
    inp = load_inputs(index_path)
    per_case, valid = inp["per_case"], inp["valid"]
    B = {"n_resamples": n_resamples, "seed": seed}
    res = {"claims": "allowed" if inp["claims"] else NO_CLAIM, "valid_seeds": valid, "case_sets": inp["case_sets"],
           "tier1": {}, "tier2": {}, "descriptive": {}, "sensitivity": {}, "not_estimable": []}

    def not_estimable(what, reason):
        res["not_estimable"].append({"analysis": what, "reason": str(reason)})

    def claim(result: dict) -> dict:
        if not inp["claims"]:
            result = {**result, "claim": NO_CLAIM}
        return result

    if "M0" in valid:
        try:
            m0 = seed_policy.contrast_rows(per_case, valid, "M0")
            res["tier1"]["H1"] = claim({**hy.h1(m0["rows"], model_id="M0", **B), "seeds": m0["seeds"], "label": m0["label"]})
            res["tier2"]["M0_degraded_minus_clean"] = analysis.condition_effects(m0["rows"], model_id="M0", **B)
        except seed_policy.NotEstimable as exc:
            not_estimable("H1 and M0's tier-2 family", exc)
    for new, ref, key in (("M3", "M0", "H2"), ("M3", "M1", "M3_vs_M1")):
        if new not in valid or ref not in valid:
            not_estimable(key, f"{new} or {ref} was not evaluated")
            continue
        try:
            c = seed_policy.contrast_rows(per_case, valid, new, ref)
        except seed_policy.NotEstimable as exc:
            not_estimable(key, exc)
            continue
        h2 = {**hy.h2(c["rows"], model_new=new, model_ref=ref, **B), "seeds": c["seeds"], "label": c["label"]}
        res["tier1"][key] = claim(h2) if key == "H2" else {**h2, "role": M3_VS_M1_ROLE}
        res["tier2"][f"{new}_minus_{ref}"] = analysis.arm_comparison(c["rows"], model_a=new, model_b=ref, **B)
        res["descriptive"][f"non_inferiority_{new}_vs_{ref}"] = analysis.non_inferiority_table(c["rows"], model_new=new, model_ref=ref, **B)
        if set(valid[new]) != set(valid[ref]):
            s = seed_policy.sensitivity_rows(per_case, valid, new, ref)
            res["sensitivity"][key] = {**hy.h2(s["rows"], model_new=new, model_ref=ref, **B), "seeds": s["seeds"], "label": s["label"]}
    if 0 in valid.get("M0", ()) and inp["detectors"] is not None:
        m0s0 = per_case[(per_case["model_id"] == "M0") & (per_case["seed"] == 0)]
        res["tier1"]["H3"] = claim(hy.h3(m0s0, inp["detectors"], model_id="M0", **B))
        res["descriptive"]["detection_summary"] = analysis.detection_summary(m0s0, inp["detectors"], **B)
    else:
        not_estimable("H3", "H3's scored model, M0 seed 0, is not valid, or its detector table is missing")
    res["descriptive"]["et_presence"] = [et_presence.et_presence(per_case, model_id=arm, seed=0)
                                         for arm in sorted(valid) if 0 in valid[arm]]
    res["descriptive"]["calibration"] = {arm: calibration_ece.read_study_ece(path, **B) for arm, path in sorted(inp["calibration"].items())}
    res["descriptive"]["seed_spread"] = {arm: seed_policy.seed_spread(per_case, valid, arm) for arm in sorted(valid) if valid[arm]}
    res["descriptive"]["dg10"] = _dg10_summary(inp["dg10"])

    data = json.dumps(_plain(res), indent=1, sort_keys=True, allow_nan=False).encode()
    manifest = {"analysis": "confirmatory analysis (DD-24)", "claims": res["claims"], "inputs": inp["records"],
                "protocol": {"version": protocol.PROTOCOL_VERSION, "register_sha256": protocol.register_sha256(),
                             "frozen": protocol.protocol_is_frozen()},
                "n_resamples": n_resamples, "seed": seed, "numpy_version": np.__version__, "valid_seeds": _plain(valid),
                "case_sets": inp["case_sets"], "output_sha256": hashlib.sha256(data).hexdigest()}
    table_integrity.write_table_with_manifest(out_path, data, manifest)
    return res
