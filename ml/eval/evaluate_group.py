"""The scored group's evaluation (DD-15, DD-16): M0 seeds 0, 1 and 2, one pass through every case, in planned runs.

Per case and condition:
- every seed runs its identity pass, and its per-case rows are scored from that pass alone, with `evaluate()`'s own helpers;
- on the clean condition, the scored seed's identity softmax is also reduced to per-patient calibration bins (EVAL-1 Q5);
- on the detection subset (clean and the 23 primary conditions), the scored seed also runs the 7 further TTA passes, and H3's
  signals (`h3_signals`) are computed in-session. No prediction, softmax or image outlives its case.

Runs follow systemic_failure_stop_rule (SFR-1 version 2):
- A run is one planned case range, sized to finish within one session.
- `run_group_chunk` evaluates it and commits it only when it completes, as `runs/<start>_<stop>.json`: hash-chained and
  bound to this evaluation's run key.
- Only a C4 out-of-memory error is retried, once. Any other error, a second out-of-memory, or T5 stops the run. Its partial
  record is sealed as `incomplete/<start>_<stop>.stopped<attempt>.json`, never resumed and never merged.
- A stopped range may be repeated once, whole. After a C3 or C6 stop, nothing is repeated or assembled until an owner act
  releases or invalidates it.
- `assemble_group` reads the completed runs, verifies them and checks that they tile every case exactly once. It then writes
  one verified table and manifest per seed, as `evaluate()` writes them, and the detector table with its own manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml.augment import degrade
from ml.eval import calibration_ece, caselists, failure_policy, h3_signals, metrics, protocol, table_integrity, tta
from ml.eval import evaluate as ev
from ml.eval.hypotheses import DETECTION_CONDITIONS
from ml.eval.inference import deterministic_inference
from ml.train import recipe
from ml.train.data import GuardedCaseSource, preprocess

GROUP_SEEDS = (0, 1, 2)  # ensemble_size = 3, the H3 model's seeds (DD-12 Set A)
SCORED_SEED = 0
HOLD_CLASSES = ("C3", "C6")


class GroupProgressError(RuntimeError):
    """The requested run or assembly does not fit this evaluation's record; nothing is evaluated or written."""


def _plain(value):
    """numpy scalars as the Python type evaluate()'s rows would have written (int stays int, bool stays bool)."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"not serialisable in a run record: {type(value).__name__}")


def _canonical(doc) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=_plain).encode()).hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    if path.exists():
        raise GroupProgressError(f"{path.name} exists; records are never replaced")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _run_key(source: GuardedCaseSource, specs: dict, detect, passes) -> str:
    return _canonical({"specs": {str(s): {**ev.asdict(sp), "conditions": list(sp.conditions)} for s, sp in specs.items()},
                       "case_list_sha256": caselists.case_list_sha256(source.case_ids), "detection_conditions": list(detect),
                       "passes": [p.pass_id for p in passes], "register_sha256": protocol.register_sha256()})


def _validate_group(models, specs, passes):
    seeds = tuple(sorted(models))
    if seeds != GROUP_SEEDS or tuple(sorted(specs)) != GROUP_SEEDS:
        raise ValueError(f"the scored group is exactly seeds {GROUP_SEEDS}")
    first = specs[SCORED_SEED]
    for s, sp in specs.items():
        if sp.seed != s or (sp.cohort, sp.model_id, sp.purpose, tuple(sp.conditions)) != (first.cohort, first.model_id, first.purpose, tuple(first.conditions)):
            raise ValueError("every seed's spec must name its own seed and share cohort, model, purpose and conditions")
    if first.model_id != "M0":
        raise ValueError("H3's scored group is M0 (DD-12 Set A)")
    if passes not in tuple(tta.REGISTERED_PASS_SETS.values()):
        raise ValueError("passes must be one registered set: the 8 of tta_transforms, or the H3 specification's 4, identity first")
    return seeds, first


def _stops(work_dir: Path, name: str | None = None) -> list[dict]:
    inc = work_dir / "incomplete"
    pattern = f"{name}.stopped*.json" if name else "*.stopped*.json"
    return [json.loads(p.read_text())["stop"] for p in sorted(inc.glob(pattern))] if inc.exists() else []


def _bind_work_dir(work_dir: Path, run_key: str) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    key_file = work_dir / "run_key.txt"
    if not key_file.exists():
        key_file.write_text(run_key + "\n")
    if key_file.read_text().strip() != run_key:
        raise GroupProgressError("the work folder belongs to another evaluation")


def run_group_chunk(source: GuardedCaseSource, models: dict, specs: dict, *, case_range, work_dir, device: str = "cpu",
                    patch_size=recipe.PATCH.selected_size, overlap: float = recipe.PATCH.sliding_window_overlap,
                    detection_conditions=DETECTION_CONDITIONS, passes=tta.PASSES, subset_manifest=None) -> dict:
    """Evaluate cases[start:stop] of the group as one run; commit it, or seal it and raise EvaluationStopped."""
    passes = tuple(passes)
    seeds, first = _validate_group(models, specs, passes)
    start, stop = (int(case_range[0]), int(case_range[1]))
    if not 0 <= start < stop <= len(source.case_ids):
        raise ValueError(f"case_range must lie within [0, {len(source.case_ids)}]")
    detect = [c for c in first.conditions if c in set(detection_conditions)]
    checks = {s: ev.preflight(source, models[s], specs[s], patch_size=patch_size, overlap=overlap) for s in seeds}
    work_dir = Path(work_dir)
    run_key = _run_key(source, specs, detect, passes)
    _bind_work_dir(work_dir, run_key)
    name = f"{start:05d}_{stop:05d}"
    if any(stop_["class"] in HOLD_CLASSES for stop_ in _stops(work_dir)):
        raise GroupProgressError("a C3 or C6 stop holds this evaluation until an owner act releases or invalidates it")
    if (work_dir / "runs" / f"{name}.json").exists():
        raise GroupProgressError(f"run {name} is complete; a completed run is never repeated")
    earlier = _stops(work_dir, name)
    if len(earlier) >= 2:
        raise GroupProgressError(f"run {name} stopped on its repeat; no further repeat until the owner decides")
    attempt = len(earlier) + 1
    subset_table = ev._subset_table(source, first, subset_manifest)
    (work_dir / "runs").mkdir(exist_ok=True)

    cases, n_retried = [], {s: 0 for s in seeds}
    planned = (stop - start) * len(first.conditions)
    stage, index, condition, determinism = "read", None, None, None
    try:
        with deterministic_inference() as determinism:
            for index in range(start, stop):
                condition = None
                case_id = source.case_ids[index]
                stage = "read"
                raw = source.load(case_id)
                stage = "verify"
                ev.check_subset_case(subset_table, case_id, raw)
                reference = metrics.to_raw_brats(raw["seg_raw"], first.label_convention)
                source_sha = ev._input_sha256(raw["sha256"])
                rows, detectors, calibration = {str(s): [] for s in seeds}, [], []
                seconds_by_seed = {str(s): 0.0 for s in seeds}
                for condition in first.conditions:
                    stage = "degrade"
                    volumes, record = ev.apply_evaluation_condition(raw["volumes"], condition, case_id)
                    stage = "preprocess"
                    pre = preprocess(volumes, None)
                    identity, probs = {}, None
                    for s in seeds:
                        stage = "inference"
                        want_probs = s == SCORED_SEED and (condition in detect or condition == calibration_ece.CONDITION)
                        started = time.perf_counter()
                        out, attempts = failure_policy.run_with_retry(
                            lambda s=s, want_probs=want_probs: tta.predict_pass(pre, models[s], tta.IDENTITY, device=device,
                                                                                 patch_size=patch_size, overlap=overlap,
                                                                                 return_probs=want_probs))
                        seconds = time.perf_counter() - started
                        if want_probs:
                            out, probs = out
                        identity[s] = out
                        n_retried[s] += attempts > 1
                        seconds_by_seed[str(s)] += seconds
                        stage = "validate"
                        rows[str(s)] += ev.case_condition_rows(specs[s], case_id=case_id, condition=condition, pred=out,
                                                               reference=reference, spacing=raw["spacing"], checkpoint=checks[s][0],
                                                               evidence=checks[s][1], source_sha=source_sha, record=record,
                                                               seconds=seconds, attempts=attempts, failed=False, error_type="")
                    if condition == calibration_ece.CONDITION:
                        stage = "validate"
                        calibration += calibration_ece.bin_rows(
                            {"case_id": case_id, "cohort": first.cohort}, first.model_id, SCORED_SEED,
                            calibration_ece.case_bins(probs, reference, h3_signals.brain_mask(volumes)))
                    if condition in detect:
                        tta_labels = {tta.IDENTITY.pass_id: identity[SCORED_SEED]}
                        for p in passes[1:]:
                            stage = "inference"
                            out, attempts = failure_policy.run_with_retry(
                                lambda p=p: tta.predict_pass(pre, models[SCORED_SEED], p, device=device, patch_size=patch_size,
                                                             overlap=overlap))
                            n_retried[SCORED_SEED] += attempts > 1
                            tta_labels[p.pass_id] = out
                        stage = "validate"
                        case = {"case_id": case_id, "cohort": first.cohort, "condition_id": condition}
                        scores = h3_signals.case_scores(case, identity_probs=probs, identity_labels=identity[SCORED_SEED],
                                                        brain=h3_signals.brain_mask(volumes), tta_labels=tta_labels,
                                                        seed_labels={f"s{s}": identity[s] for s in seeds},
                                                        identity_failed=False, tta_failed=False, seeds_failed=False,
                                                        n_passes=len(passes))
                        detectors += h3_signals.score_rows(case, scores, model_id=first.model_id, seed=SCORED_SEED,
                                                           source_file=f"$DATA_ROOT/{case_id}", source_sha256=source_sha)
                    if any(failure_policy.t5_fired(n, planned) for n in n_retried.values()):
                        raise ev._T5(f"recovered out-of-memory retries exceeded 1% of {planned} planned case-conditions")
                cases.append(json.loads(json.dumps({"index": index, "case_id": case_id, "rows": rows, "detectors": detectors,
                                                    "calibration": calibration, "seconds": seconds_by_seed}, default=_plain)))
        body = {"run_key": run_key, "range": [start, stop], "attempt": attempt, "cases": cases,
                "retried": {str(s): n for s, n in n_retried.items()}, "checks": {str(s): list(checks[s]) for s in seeds},
                "determinism": determinism}
        body = json.loads(json.dumps(body, default=_plain))
        _write_atomic(work_dir / "runs" / f"{name}.json", json.dumps({**body, "sha256": _canonical(body)}).encode())
        return {"completed": name, "attempt": attempt, "n_cases": stop - start}
    except BaseException as exc:  # systemic_failure_stop_rule: classify, seal, stop
        counts = {"planned": planned, "cases_done": len(cases), "retried": {str(s): n for s, n in n_retried.items()}}
        if isinstance(exc, ev._T5):
            record = failure_policy.stop_record(exc, stage=stage, trigger="T5", case_index=index, condition_id=condition,
                                                counts=counts, cls="C4")
        else:
            record = failure_policy.stop_record(exc, stage=stage, trigger="T1", case_index=index, condition_id=condition,
                                                counts=counts)
        record.update(range=[start, stop], attempt=attempt)
        try:
            (work_dir / "incomplete").mkdir(exist_ok=True)
            partial = json.loads(json.dumps({"stop": record, "run_key": run_key, "cases": cases}, default=_plain))
            _write_atomic(work_dir / "incomplete" / f"{name}.stopped{attempt}.json",
                          json.dumps({**partial, "status": failure_policy.STATUS_STOPPED, "sha256": _canonical(partial)}).encode())
        except Exception as seal_exc:  # noqa: BLE001 - the stop is reported even if sealing fails
            record["seal_error"] = type(seal_exc).__name__
        if not isinstance(exc, Exception):
            raise
        raise ev.EvaluationStopped(record) from exc


def _read_runs(work_dir: Path, run_key: str, n_cases: int) -> list[dict]:
    runs = []
    for path in sorted((work_dir / "runs").glob("*.json")) if (work_dir / "runs").exists() else []:
        rec = json.loads(path.read_text())
        body = {k: v for k, v in rec.items() if k != "sha256"}
        if rec.get("sha256") != _canonical(body) or rec.get("run_key") != run_key:
            raise GroupProgressError(f"{path.name} does not verify against this evaluation")
        if path.stem != f"{rec['range'][0]:05d}_{rec['range'][1]:05d}":
            raise GroupProgressError(f"{path.name} is not named for its range")
        runs.append(rec)
    runs.sort(key=lambda r: r["range"][0])
    position = 0
    for rec in runs:
        if rec["range"][0] != position:
            raise GroupProgressError(f"the completed runs do not tile the cases: a gap or an overlap at case {position}")
        if [c["index"] for c in rec["cases"]] != list(range(*rec["range"])):
            raise GroupProgressError(f"run {rec['range']} does not hold exactly its cases")
        position = rec["range"][1]
    if position != n_cases:
        raise GroupProgressError(f"the completed runs cover {position} of {n_cases} cases")
    return runs


def assemble_group(source: GuardedCaseSource, specs: dict, *, work_dir, out_dir, device: str = "cpu",
                   patch_size=recipe.PATCH.selected_size, overlap: float = recipe.PATCH.sliding_window_overlap,
                   detection_conditions=DETECTION_CONDITIONS, passes=tta.PASSES) -> dict:
    """Assemble the completed runs into the per-seed tables and the detector table, each a verified pair."""
    passes = tuple(passes)
    first = specs[SCORED_SEED]
    seeds = GROUP_SEEDS
    detect = [c for c in first.conditions if c in set(detection_conditions)]
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    run_key = _run_key(source, specs, detect, passes)
    if not (work_dir / "run_key.txt").exists() or (work_dir / "run_key.txt").read_text().strip() != run_key:
        raise GroupProgressError("the work folder belongs to another evaluation")
    if any(stop_["class"] in HOLD_CLASSES for stop_ in _stops(work_dir)):
        raise GroupProgressError("a C3 or C6 stop holds this evaluation until an owner act releases or invalidates it")
    runs = _read_runs(work_dir, run_key, len(source.case_ids))
    checks = {s: tuple(runs[0]["checks"][str(s)]) for s in seeds}
    if any(tuple(r["checks"][str(s)]) != checks[s] for r in runs for s in seeds) or any(r["determinism"] != runs[0]["determinism"] for r in runs):
        raise GroupProgressError("the runs disagree on a checkpoint, an evidence class or the determinism settings")
    csvs = {s: out_dir / f"{first.model_id}_s{s}.csv" for s in seeds}
    detector_csv = out_dir / f"{first.model_id}_s{SCORED_SEED}_detectors.csv"
    calibration_csv = out_dir / f"{first.model_id}_s{SCORED_SEED}_calibration.csv" if calibration_ece.CONDITION in first.conditions else None
    for path in [*csvs.values(), detector_csv, *([calibration_csv] if calibration_csv else [])]:
        table_integrity.refuse_existing(path)
    cases = [c for r in runs for c in r["cases"]]
    calibration_rows = [row for c in cases for row in c["calibration"]]
    if calibration_csv is not None:  # validated before anything is written
        calibration_ece.require_valid(calibration_rows, len(source.case_ids))
    on_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    tables = {s: ev.finalize([row for c in cases for row in c["rows"][str(s)]], csvs[s], source=source, spec=specs[s],
                             checkpoint=checks[s][0], evidence=checks[s][1], patch_size=patch_size, overlap=overlap,
                             determinism=runs[0]["determinism"], n_retried=sum(r["retried"][str(s)] for r in runs), n_failed=0,
                             device=device, gpu_model=torch.cuda.get_device_name(device) if on_cuda else None, peak_gpu_bytes=None,
                             total_seconds=sum(c["seconds"][str(s)] for c in cases)) for s in seeds}
    det = pd.DataFrame([d for c in cases for d in c["detectors"]], columns=h3_signals.SCORE_COLUMNS)
    errors = h3_signals.validate_scores(det, n_passes=len(passes))
    expected = len(source.case_ids) * len(detect) * len(h3_signals.DETECTORS)
    if len(det) != expected:
        errors.append(f"{len(det)} detector rows, expected {expected}")
    if errors:
        raise ev.EvaluationError("detector validation failed; nothing more written: " + "; ".join(errors))
    data = table_integrity.table_bytes(det)
    manifest = {"spec": {**ev.asdict(first), "conditions": list(first.conditions)}, "detection_conditions": detect,
                "passes": [p.pass_id for p in passes], "group_seeds": list(seeds), "scored_seed": SCORED_SEED,
                "region_combination": h3_signals.REGION_COMBINATION, "regions": list(h3_signals.H3_REGIONS),
                "least_confident": h3_signals.least_confident(len(passes)), "n_passes": len(passes), "run_key": run_key,
                "runs": [{"range": r["range"], "attempt": r["attempt"], "sha256": r["sha256"]} for r in runs],
                "n_cases": len(source.case_ids), "case_list_sha256": caselists.case_list_sha256(source.case_ids),
                "checkpoints": {str(s): checks[s][0] for s in seeds}, "evidence_class": checks[SCORED_SEED][1],
                "status_counts": det["status"].value_counts().to_dict(), "output_sha256": hashlib.sha256(data).hexdigest()}
    table_integrity.write_table_with_manifest(detector_csv, data, manifest)
    calibration = None
    if calibration_csv is not None:
        calibration = calibration_ece.write_bins(calibration_rows, calibration_csv, spec=first, source=source,
                                                 checkpoint=checks[SCORED_SEED][0], evidence=checks[SCORED_SEED][1],
                                                 determinism=runs[0]["determinism"])
    return {"tables": tables, "detectors": det, "calibration": calibration}
