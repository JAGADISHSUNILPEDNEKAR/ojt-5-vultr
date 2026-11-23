"""E2's timing and determinism measurement (EVAL-1 Q4; DD-26): the inputs of `evaluation_budget_rule`, on validation cases.

For the scored group (M0 seeds 0, 1 and 2), per case and condition, it runs the steps `evaluate_group.run_group_chunk` runs,
through the same functions, and times each one:
- load: one case read;
- identity case-condition: degradation, preprocessing, one identity pass and the per-case rows (the metrics), per seed;
- detector maths: H3's signals for the scored seed on a detection condition;
- extra TTA pass: transform, inference and post-processing, per pass.
Determinism: on the clean condition the scored seed's identity pass runs twice, and the label maps are compared by SHA-256.
Orientation: each case's axis codes (from its affine, header metadata only) are counted, so the orientation the models were
trained on is measured, not assumed. Any external cohort must be reoriented to it before inference (DD-30).

Q4's inputs follow the cost model's definitions (decision_briefs/EVAL-1/q1_q9_impact/reconcile_q1q9.py), which charge every
checkpoint its own degradation and preprocessing and every identity case-condition the detector maths, so the projection
errs high:
- t_id = mean(degradation + preprocessing) + mean(identity pass + metrics) + mean(detector maths);
- t_x = mean extra pass;
- t_load = mean load.

It returns timings, counts and determinism flags only: no Dice, HD95, detector score, label map or case ID (E2's blinding
rule). It refuses anything but a development evaluation of validation cases.
"""

from __future__ import annotations

import hashlib
import time

import nibabel as nib
import numpy as np
import torch

from ml.eval import evaluate as ev
from ml.eval import h3_signals, metrics, protocol, tta
from ml.eval.evaluate_group import GROUP_SEEDS, SCORED_SEED
from ml.eval.hypotheses import DETECTION_CONDITIONS
from ml.eval.inference import deterministic_inference
from ml.train import recipe
from ml.train.data import preprocess

SCHEMA = "e2-timing-v1"


def _stats(values) -> dict:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return {"n": 0, "mean": None, "median": None, "max": None}
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)), "max": float(x.max())}


def _labels_sha(labels) -> str:
    return hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()


def measure(source, models: dict, specs: dict, *, device: str = "cpu", passes=tta.PASSES, max_cases: int | None = None,
            patch_size=recipe.PATCH.selected_size, overlap: float = recipe.PATCH.sliding_window_overlap,
            detection_conditions=DETECTION_CONDITIONS) -> dict:
    """Time the scored group's steps on validation cases; return Q4's inputs and their components, with no outcome."""
    passes = tuple(passes)
    if tuple(sorted(models)) != GROUP_SEEDS or tuple(sorted(specs)) != GROUP_SEEDS:
        raise ValueError(f"E2 times the scored group, seeds {GROUP_SEEDS}")
    first = specs[SCORED_SEED]
    if any(sp.purpose != "development" for sp in specs.values()) or source.mode != "validation":
        raise ValueError("E2 measures a development evaluation of validation cases only; no hold-out case is read")
    if passes not in tuple(tta.REGISTERED_PASS_SETS.values()):
        raise ValueError("passes must be one registered set")
    checks = {s: ev.preflight(source, models[s], specs[s], patch_size=patch_size, overlap=overlap) for s in GROUP_SEEDS}
    detect = set(c for c in first.conditions if c in set(detection_conditions))
    case_ids = source.case_ids[:max_cases] if max_cases else source.case_ids
    t = {k: [] for k in ("load", "degrade_preprocess", "identity_and_metrics", "detector", "extra_pass")}
    compared = identical = 0
    orientations: dict[str, int] = {}
    on_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with deterministic_inference() as determinism:
        for case_id in case_ids:
            start = time.perf_counter()
            raw = source.load(case_id)
            t["load"].append(time.perf_counter() - start)
            codes = "".join(nib.orientations.aff2axcodes(raw["affine"]))
            orientations[codes] = orientations.get(codes, 0) + 1
            reference = metrics.to_raw_brats(raw["seg_raw"], first.label_convention)
            source_sha = ev._input_sha256(raw["sha256"])
            for condition in first.conditions:
                start = time.perf_counter()
                volumes, record = ev.apply_evaluation_condition(raw["volumes"], condition, case_id)
                pre = preprocess(volumes, None)
                t["degrade_preprocess"].append(time.perf_counter() - start)
                identity, probs = {}, None
                for s in GROUP_SEEDS:
                    want = s == SCORED_SEED and condition in detect
                    start = time.perf_counter()
                    out = tta.predict_pass(pre, models[s], tta.IDENTITY, device=device, patch_size=patch_size, overlap=overlap,
                                           return_probs=want)
                    if want:
                        out, probs = out
                    ev.case_condition_rows(specs[s], case_id=case_id, condition=condition, pred=out, reference=reference,
                                           spacing=raw["spacing"], checkpoint=checks[s][0], evidence=checks[s][1], source_sha=source_sha,
                                           record=record, seconds=0.0, attempts=1, failed=False, error_type="")
                    t["identity_and_metrics"].append(time.perf_counter() - start)
                    identity[s] = out
                if condition == protocol.CLEAN:
                    again = tta.predict_pass(pre, models[SCORED_SEED], tta.IDENTITY, device=device, patch_size=patch_size, overlap=overlap)
                    compared += 1
                    identical += _labels_sha(again) == _labels_sha(identity[SCORED_SEED])
                if condition in detect:
                    tta_labels = {tta.IDENTITY.pass_id: identity[SCORED_SEED]}
                    for p in passes[1:]:
                        start = time.perf_counter()
                        tta_labels[p.pass_id] = tta.predict_pass(pre, models[SCORED_SEED], p, device=device, patch_size=patch_size,
                                                                 overlap=overlap)
                        t["extra_pass"].append(time.perf_counter() - start)
                    start = time.perf_counter()
                    h3_signals.case_scores({"case_id": case_id, "cohort": first.cohort, "condition_id": condition}, identity_probs=probs,
                                           identity_labels=identity[SCORED_SEED], brain=h3_signals.brain_mask(volumes),
                                           tta_labels=tta_labels, seed_labels={f"s{s}": identity[s] for s in GROUP_SEEDS},
                                           identity_failed=False, tta_failed=False, seeds_failed=False, n_passes=len(passes))
                    t["detector"].append(time.perf_counter() - start)
    comp = {k: _stats(v) for k, v in t.items()}
    t_id = comp["degrade_preprocess"]["mean"] + comp["identity_and_metrics"]["mean"] + (comp["detector"]["mean"] or 0.0)
    return {"schema": SCHEMA, "n_cases": len(case_ids), "conditions": list(first.conditions), "n_passes": len(passes),
            "components_s": comp, "q4_inputs": {"t_id": t_id, "t_x": comp["extra_pass"]["mean"], "t_load": comp["load"]["mean"]},
            "determinism": {"compared": compared, "identical": identical, "settings": determinism},
            "orientation": {"axcodes_counts": dict(sorted(orientations.items())), "uniform": len(orientations) == 1},
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if on_cuda else None,
            "checkpoints": {str(s): checks[s][0] for s in GROUP_SEEDS}, "device": str(device)}
