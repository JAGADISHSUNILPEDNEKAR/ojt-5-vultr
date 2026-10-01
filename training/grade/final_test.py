"""Phase 24 final test evaluation — PREPARED, NOT EXECUTED.

This module is the one-time evaluation of the frozen Phase 24 model on the
98-patient test split. It is written, reviewable and inert: importing it does
nothing, and :func:`main` refuses to run without an explicit authorisation flag
that a human has to type.

What is frozen, and where it came from
--------------------------------------
Every number in :data:`LOCK` arrived from the completed 18-cell Stage A
train-only cross-validation and from the pre-registration. Nothing here is
chosen, searched or tuned:

- ``context_factor = 1.75`` — pre-registration §10, the highest mean
  patient-level ROC-AUC over the 15 fold x seed runs of the complete balanced
  design (0.9367). Selected outright, not by the tie-break.
- ``final_epochs = 8`` — pre-registration §10 Stage B, the median of that
  factor's 15 ROC-AUC-selected epochs, rounded down on a .5 tie.
- ``threshold = 0.5`` and mean-probability patient aggregation —
  pre-registration §11, fixed and never tuned.

Why the test split is reachable from here and nowhere else
----------------------------------------------------------
``features.load_rows``, ``cnn_data.load_patient_index`` and the
``roi_v2_cache`` CLI all refuse the test split, and **none of them is weakened
by this module**. Every other caller still cannot reach it. This file carries
the only authorised path, it is named so that a reader cannot mistake what it
does, and it requires:

1. the ``--i-have-authorised-the-final-test-evaluation`` flag, and
2. a ``--lock-document`` that matches :data:`LOCK` exactly.

It also refuses to overwrite an existing result, because "evaluated once" is a
property of the procedure, not an intention.

What has to happen before this can run
--------------------------------------
Neither prerequisite touches test or validation data:

1. **The cf=1.75 test ROI cache does not exist.** Only train is cached for this
   factor. Step ``cache`` builds it, through ``roi_v2_cache.build_one_factor``
   so the test crops are cut by the same code and geometry as the training
   crops.
2. **No Stage B model exists for cf=1.75.** The checkpoints on disk are for
   1.25 and 2.8. Step ``fit`` trains the three seeds on the 298 training
   patients for 8 epochs, carrying the Stage A cosine schedule
   (``schedule_epochs = 15``) per commit a7185cc so the model stops early on the
   schedule Stage A selected on rather than annealing to zero over 8 epochs.

Step ``evaluate`` is the only step that reads a test patient.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - CLI convenience
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.cnn_data import (  # noqa: E402
    N_MODEL_CHANNELS,
    PRIMARY_AGGREGATION,
    assert_no_compartment_channels,
    build_slice_table,
    channel_statistics,
    load_patient_index,
    load_split,
)
from training.grade.features import (  # noqa: E402
    TestSplitAccessError,
    baseline_study_id,
)
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402
from training.grade.metrics import binary_report  # noqa: E402
from training.grade import roi_v2  # noqa: E402
from training.grade import roi_v2_cache  # noqa: E402
from training.grade.roi_v2_cache import factor_directory_name  # noqa: E402

# --------------------------------------------------------------------------
# The lock
# --------------------------------------------------------------------------

#: Every value here is an output of Stage A or a clause of the
#: pre-registration. None of it may be changed to improve a test result; a
#: change here is a different experiment and needs its own pre-registration.
LOCK = {
    "phase": "24",
    "context_factor": 1.75,
    "final_epochs": 8,
    "seeds": list(roi_v2.SEEDS),
    "threshold": 0.5,
    "aggregation": "mean",
    "schedule_epochs": roi_v2.EPOCH_BUDGET,
    "manifest_sha256": (
        "5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096"
    ),
    "stage_a_cv_roc_auc_mean": 0.9367,
    "selection_rule": (
        "highest mean patient-level ROC-AUC over the 15 fold x seed runs of the "
        "complete 18-cell design (pre-registration §10)"
    ),
    "epoch_rule": (
        "median of the selected ROI's 15 ROC-AUC-selected Stage A epochs, "
        "rounded down on a .5 tie (pre-registration §10 Stage B)"
    ),
}

#: The frozen test cohort. A cohort of any other size stops the evaluation
#: rather than being quietly scored.
EXPECTED_TEST_PATIENTS = 98

AUTHORISATION_FLAG = "--i-have-authorised-the-final-test-evaluation"


class FinalTestError(RuntimeError):
    """The final test evaluation cannot be run as locked."""


# --------------------------------------------------------------------------
# Test-split access — the only authorised path, and it is explicit
# --------------------------------------------------------------------------


def load_test_rows(manifest: pathlib.Path, *, authorised: bool) -> list[dict]:
    """The 98 test baseline rows. Refuses unless explicitly authorised.

    ``features.load_rows`` is deliberately not used and deliberately not
    changed: it raises on a test request and must keep doing so for every other
    caller in the repository. The baseline-study rule is not re-implemented
    either — :func:`features.baseline_study_id` is the same helper
    ``load_rows`` uses, so the one study kept per patient here is the same one
    that would have been kept anywhere else, and the six ``_FU`` follow-up
    studies are excluded by the same logic.
    """
    if not authorised:
        raise TestSplitAccessError(
            "the test split is frozen; the final evaluation must be explicitly "
            f"authorised with {AUTHORISATION_FLAG}"
        )
    import csv

    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [dict(r) for r in csv.DictReader(handle)]

    by_patient: dict[str, list[dict]] = {}
    for row in rows:
        by_patient.setdefault(row["patient_id"], []).append(row)

    selected: list[dict] = []
    for patient_id in sorted(by_patient):
        studies = by_patient[patient_id]
        chosen_id = baseline_study_id([s["study_id"] for s in studies])
        chosen = next(s for s in studies if s["study_id"] == chosen_id)
        if chosen["dataset_split"] != "test":
            continue
        chosen = dict(chosen)
        chosen["original_who_grade"] = int(chosen["original_who_grade"])
        chosen["binary_grade"] = int(chosen["binary_grade"])
        selected.append(chosen)

    if len(selected) != EXPECTED_TEST_PATIENTS:
        raise FinalTestError(
            f"expected {EXPECTED_TEST_PATIENTS} test patients, got {len(selected)}; "
            "the split is not the frozen one and the evaluation stops"
        )
    if any("_FU" in r["study_id"] for r in selected):
        raise FinalTestError("a follow-up study reached the test cohort")
    return selected


def load_test_index(
    manifest: pathlib.Path, factor_dir: pathlib.Path, *, authorised: bool
) -> list[dict]:
    """Cached-ROI records for the test cohort, mirroring ``load_patient_index``."""
    rows = load_test_rows(manifest, authorised=authorised)
    records: list[dict] = []
    # Provenance (tumour volume, box, slice indices) feeds the failure analysis
    # and nothing that produces a metric, so a cache without a manifest is
    # scored rather than refused. The cached arrays themselves are mandatory.
    manifest_path = factor_dir / "cache_manifest.json"
    provenance: dict[str, dict] = {}
    if manifest_path.is_file():
        provenance = {
            e["study_id"]: e
            for e in json.loads(manifest_path.read_text(encoding="utf-8"))["studies"]
        }
    for row in rows:
        path = factor_dir / "test" / f"{row['study_id']}.npy"
        if not path.is_file():
            raise FinalTestError(
                f"no cached test ROI for {row['study_id']}: {path}. "
                "Run the 'cache' step first."
            )
        entry = provenance.get(row["study_id"], {})
        records.append(
            {
                "patient_id": row["patient_id"],
                "study_id": row["study_id"],
                "dataset_split": "test",
                "binary_grade": row["binary_grade"],
                "original_who_grade": row["original_who_grade"],
                "segmentation_exposure_status": row["segmentation_exposure_status"],
                "cache_path": path,
                "tumour_voxels": entry.get("tumour_voxels"),
                "box": entry.get("box"),
                "cached_slice_indices": entry.get("slice_indices"),
            }
        )
    records.sort(key=lambda r: r["patient_id"])
    return records


# --------------------------------------------------------------------------
# Lock verification
# --------------------------------------------------------------------------


def verify_lock(lock_document: pathlib.Path, manifest: pathlib.Path, lock_file: pathlib.Path) -> dict:
    """Confirm the frozen model is the one this run is about to evaluate."""
    manifest_hash = verify_manifest_unchanged(manifest, lock_file)
    if manifest_hash != LOCK["manifest_sha256"]:
        raise FinalTestError(
            f"manifest hash {manifest_hash} is not the locked "
            f"{LOCK['manifest_sha256']}; the evaluation stops (§22)"
        )
    if not lock_document.is_file():
        raise FinalTestError(
            f"the final model lock document is missing: {lock_document}"
        )
    text = lock_document.read_text(encoding="utf-8")
    for needle, what in (
        ("context_factor` | **1.75**", "ROI 1.75"),
        ("epoch` | **8**", "epoch 8"),
        (LOCK["manifest_sha256"], "manifest hash"),
    ):
        if needle not in text:
            raise FinalTestError(
                f"the lock document does not state {what}; refusing to evaluate "
                "against an unverified lock"
            )
    resolved = lock_document.resolve()
    try:
        shown = str(resolved.relative_to(REPO_ROOT))
    except ValueError:  # a lock document kept outside the repository
        shown = str(resolved)
    return {
        "manifest_sha256": manifest_hash,
        "lock_document": shown,
        "lock_document_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def verify_stage_a(out_dir: pathlib.Path) -> dict:
    """Re-derive the locked ROI and epoch from the Stage A cells on disk."""
    cells = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((out_dir / "cv_results").glob("cf_*_seed*.json"))
        if not p.name.startswith("._")
    ]
    expected = len(roi_v2_cache.CONTEXT_FACTORS) * len(roi_v2.SEEDS)
    if len(cells) != expected:
        raise FinalTestError(
            f"the locked ROI was decided on the complete {expected}-cell design; "
            f"{len(cells)} cells are present"
        )
    decision = roi_v2.select_roi(cells)
    if decision["selected_context_factor"] != LOCK["context_factor"]:
        raise FinalTestError(
            f"Stage A on disk selects {decision['selected_context_factor']}, "
            f"not the locked {LOCK['context_factor']}"
        )
    epoch = roi_v2.stage_b_epoch(cells, LOCK["context_factor"])
    if epoch["final_epochs"] != LOCK["final_epochs"]:
        raise FinalTestError(
            f"Stage A on disk gives epoch {epoch['final_epochs']}, "
            f"not the locked {LOCK['final_epochs']}"
        )
    return {"roi_decision": decision, "stage_b_epoch": epoch}


# --------------------------------------------------------------------------
# Step 1 — the test ROI cache (no model, no label, no scoring)
# --------------------------------------------------------------------------


def build_test_cache(
    *,
    dataset_root: pathlib.Path,
    cache_root: pathlib.Path,
    manifest: pathlib.Path,
    authorised: bool,
    progress: bool = True,
) -> dict:
    """Materialise the cf=1.75 test crops with the Stage A geometry, unchanged."""
    rows = load_test_rows(manifest, authorised=authorised)
    return roi_v2_cache.build_one_factor(
        rows,
        dataset_root,
        cache_root,
        context_factor=LOCK["context_factor"],
        progress=progress,
        authorised_splits=("train", "val", "test"),
    )


# --------------------------------------------------------------------------
# Step 2 and 3 — fit on train only, then score the test split once
# --------------------------------------------------------------------------


def final_test_evaluation(
    *,
    cache_root: pathlib.Path,
    manifest: pathlib.Path,
    device,
    authorised: bool,
    checkpoint_dir: pathlib.Path | None = None,
    progress: bool = True,
) -> dict:
    """Fit the three locked seeds on the 298 training patients, score the 98 once.

    The fit and the single scoring pass are one event, as in Stage C: there is
    no point between them at which a test result could be seen and a choice
    revisited, because the ROI, the epoch, the aggregation and the threshold all
    arrived from Stage A and the pre-registration before this function ran.
    """
    factor_dir = cache_root / factor_directory_name(LOCK["context_factor"])
    train_records = load_patient_index(manifest, factor_dir, splits=("train",))
    test_records = load_test_index(manifest, factor_dir, authorised=authorised)

    if len(train_records) != roi_v2.EXPECTED_TRAIN_PATIENTS:
        raise FinalTestError(
            f"{len(train_records)} training patients, expected "
            f"{roi_v2.EXPECTED_TRAIN_PATIENTS}"
        )
    overlap = {r["patient_id"] for r in train_records} & {
        r["patient_id"] for r in test_records
    }
    if overlap:
        raise FinalTestError(f"{len(overlap)} patients appear in both splits")

    train_loaded = load_split(train_records)
    test_loaded = load_split(test_records)
    train_stacks, test_stacks = train_loaded["stacks"], test_loaded["stacks"]
    for stack in list(train_stacks.values())[:5] + list(test_stacks.values())[:5]:
        assert_no_compartment_channels(np.asarray(stack, dtype=np.float32))

    # Fitted on the 298 training patients only. The test split contributes
    # nothing to the normalisation it is scored under.
    statistics = channel_statistics(train_stacks, train_records)
    train_table = build_slice_table(train_records, train_stacks)
    test_table = build_slice_table(test_records, test_stacks)

    per_seed, probability_stack = [], []
    for seed in LOCK["seeds"]:
        if progress:
            print(
                f" final test cf={LOCK['context_factor']} seed={seed}: fitting "
                f"{len(train_records)} patients for {LOCK['final_epochs']} epochs",
                flush=True,
            )
        run = roi_v2.train_run(
            train_table=train_table,
            train_stacks=train_stacks,
            eval_table=None,
            eval_stacks=None,
            statistics=statistics,
            device=device,
            seed=seed,
            epochs=LOCK["final_epochs"],
            schedule_epochs=LOCK["schedule_epochs"],
            progress=progress,
            tag=f"final cf={LOCK['context_factor']} s={seed} ",
        )
        probabilities = roi_v2.predict_slices(
            run["model"], test_table, test_stacks, statistics,
            device=device, batch_size=roi_v2.TRAINING["batch_size"],
        )
        scores = roi_v2.patient_scores(test_table, probabilities)
        probability_stack.append(scores["probability"])
        per_seed.append(
            {
                "seed": int(seed),
                "balanced_accuracy": scores["balanced_accuracy"],
                "roc_auc": scores["roc_auc"],
                "history": run["history"],
            }
        )
        if checkpoint_dir is not None:
            from training.grade.cnn_model import save_checkpoint

            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            save_checkpoint(
                run["model"],
                checkpoint_dir / f"final_{factor_directory_name(LOCK['context_factor'])}_seed{seed}.pth",
                {
                    "phase": LOCK["phase"],
                    "role": "final_test",
                    "context_factor": LOCK["context_factor"],
                    "seed": int(seed),
                    "epochs": LOCK["final_epochs"],
                },
            )
        del run

    # Pre-registration §10: the primary model is the arithmetic mean of the
    # three seeds' patient probabilities.
    ensemble = np.mean(np.vstack(probability_stack), axis=0)
    labels = np.asarray([r["binary_grade"] for r in test_records], dtype=int)
    prediction = (ensemble >= LOCK["threshold"]).astype(int)

    report = binary_report(
        labels, prediction, ensemble,
        split="test", model=f"phase24_resnet18_cf{LOCK['context_factor']}_ensemble",
        threshold=LOCK["threshold"],
    )
    ba = np.asarray([e["balanced_accuracy"] for e in per_seed], dtype=np.float64)
    auc = np.asarray([e["roc_auc"] for e in per_seed], dtype=np.float64)
    return {
        "lock": dict(LOCK),
        "evaluated_on": f"test ({len(test_records)} patients), once",
        "n_test_patients": len(test_records),
        "report": report,
        "per_seed": [{k: v for k, v in e.items() if k != "history"} for e in per_seed],
        "per_seed_history": [e["history"] for e in per_seed],
        "seed_spread": {
            "balanced_accuracy_mean": float(ba.mean()),
            "balanced_accuracy_std": float(ba.std(ddof=0)),
            "roc_auc_mean": float(auc.mean()),
            "roc_auc_std": float(auc.std(ddof=0)),
        },
        "ensemble": {
            "patient_id": [r["patient_id"] for r in test_records],
            "label": labels.tolist(),
            "probability": ensemble.tolist(),
            "prediction": prediction.tolist(),
        },
        "threshold_tuned": False,
        "calibration_fitted_on_test": False,
        "model_selection_used_test": False,
        "validation_used_for_this_result": False,
        "train_dropped_slices": train_loaded["dropped_slices"],
        "test_dropped_slices": test_loaded["dropped_slices"],
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step", required=True, choices=("cache", "evaluate"))
    parser.add_argument("--dataset-root", type=pathlib.Path)
    parser.add_argument("--cache-root", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument(
        "--lock-document",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/grade_resnet18_roi_v2_final_model_lock.md",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        AUTHORISATION_FLAG,
        dest="authorised",
        action="store_true",
        help="required; the test split is frozen and this is the one-time opening",
    )
    args = parser.parse_args()

    if not args.authorised:
        print(
            "REFUSED: the Phase 24 test split is frozen.\n"
            f"The final evaluation runs only with {AUTHORISATION_FLAG}, and only "
            "after the final model lock document has been approved.",
            file=sys.stderr,
        )
        return 2

    provenance = verify_lock(args.lock_document, args.manifest, args.lock)
    stage_a = verify_stage_a(args.out_dir)
    device = roi_v2._device(args.device)

    print(f"phase            : {LOCK['phase']} FINAL TEST EVALUATION")
    print(f"manifest hash    : {provenance['manifest_sha256']}")
    print(f"lock document    : {provenance['lock_document']}")
    print(f"context factor   : {LOCK['context_factor']}")
    print(f"final epochs     : {LOCK['final_epochs']}")
    print(f"seeds            : {LOCK['seeds']}")
    print(f"device           : {device}", flush=True)

    if args.step == "cache":
        if args.dataset_root is None:
            raise FinalTestError("--dataset-root is required for the cache step")
        manifest = build_test_cache(
            dataset_root=args.dataset_root,
            cache_root=args.cache_root,
            manifest=args.manifest,
            authorised=args.authorised,
        )
        print(f"cached splits    : {manifest['splits_written']}")
        print(f"studies written  : {manifest['counts']['studies_written']}")
        return 0

    target = args.out_dir / "predictions" / "final_test_cf_1p75.json"
    if target.exists():
        raise FinalTestError(
            f"{target} already exists. The test split is evaluated once; "
            "refusing to overwrite a completed final evaluation."
        )

    started = time.time()
    result = final_test_evaluation(
        cache_root=args.cache_root,
        manifest=args.manifest,
        device=device,
        authorised=args.authorised,
        checkpoint_dir=args.out_dir / "checkpoints",
    )
    result["provenance"] = provenance
    result["stage_a_verification"] = {
        "selected_context_factor": stage_a["roi_decision"]["selected_context_factor"],
        "rule": stage_a["roi_decision"]["rule"],
        "stage_b_epoch": stage_a["stage_b_epoch"]["final_epochs"],
    }
    result["git_commit"] = roi_v2._git_commit()
    result["versions"] = roi_v2._versions()
    result["device"] = str(device)
    result["wall_seconds"] = round(time.time() - started, 1)
    result["generated_utc"] = dt.datetime.now(dt.UTC).isoformat()

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(roi_v2._jsonable(result), indent=2), encoding="utf-8")
    print(f"\nwrote {target}")
    print("THE TEST SPLIT IS NOW OPEN. It is not evaluated again in this phase.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
