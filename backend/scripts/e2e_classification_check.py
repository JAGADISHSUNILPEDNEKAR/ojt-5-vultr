#!/usr/bin/env python3
"""End-to-end check: a real MRI through the running application.

    python backend/scripts/e2e_classification_check.py --case-dir /path/to/case

Drives the ACTUAL API in-process — signup, upload of four modalities (plus a
ground-truth seg when present), job execution through the real queue, then the
result endpoint — and prints both halves of the unified result.

It asserts what the feature claims rather than merely printing it:

* the job reached COMPLETED
* segmentation, measurements and (with a seg) Dice/HD95 are present
* the classification is `completed` with a real prediction
* the probabilities form a distribution
* WHO grade and benign/malignant are `not_implemented`
* the prediction's provenance points at THIS job's segmentation

Exits non-zero on any failure, so it is usable as a smoke test.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REQUIRED = ("t1", "t1ce", "t2", "flair")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--classifier-path", type=Path, default=Path("models/classifier.pth"))
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Scratch directory for this run's uploads and database.")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        INFERENCE_BACKEND="pytorch",
        MODEL_PATH=str(args.model_path.resolve()),
        CLASSIFIER_ENABLED="true",
        CLASSIFIER_MODEL_PATH=str(args.classifier_path.resolve()),
        UPLOAD_DIR=str(args.data_dir / "uploads"),
        RESULTS_DIR=str(args.data_dir / "results"),
        TEMP_DIR=str(args.data_dir / "tmp"),
        DATABASE_URL=f"sqlite:///{args.data_dir / 'e2e.db'}",
        EMAIL_PROVIDER="console",
        DEV_OUTBOX_DIR=str(args.data_dir / "outbox"),
        JOB_TIMEOUT_SECONDS=str(int(args.timeout)),
        LOG_LEVEL="WARNING",
    )

    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    get_settings.cache_clear()
    app = create_app()

    files = {}
    for modality in REQUIRED:
        path = args.case_dir / f"{modality}.nii.gz"
        if not path.is_file():
            raise SystemExit(f"missing required modality: {path}")
        files[modality] = (path.name, path.read_bytes(), "application/octet-stream")
    seg_path = args.case_dir / "seg.nii.gz"
    has_ground_truth = seg_path.is_file()
    if has_ground_truth:
        files["seg"] = (seg_path.name, seg_path.read_bytes(), "application/octet-stream")

    endpoint = "/api/v1/evaluate" if has_ground_truth else "/api/v1/predict"
    print(f"case          {args.case_dir}")
    print(f"endpoint      {endpoint}")

    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        print(f"health        {health}")
        if not health["model_loaded"]:
            raise SystemExit("the segmentation checkpoint did not load")
        if not health["classifier_loaded"]:
            raise SystemExit("the classifier checkpoint did not load")

        signup = client.post(
            "/api/v1/auth/signup",
            json={
                "full_name": "E2E Check",
                "email": "e2e@example.com",
                "password": "Correct-Horse-9",
                "confirm_password": "Correct-Horse-9",
                "acknowledged_research_use": True,
            },
        )
        signup.raise_for_status()
        client.headers["X-CSRF-Token"] = signup.json()["csrf_token"]

        started = time.perf_counter()
        response = client.post(endpoint, files=files)
        if response.status_code != 202:
            raise SystemExit(f"ingest failed {response.status_code}: {response.text}")
        job_id = response.json()["job_id"]
        print(f"job           {job_id}\nrunning       ", end="", flush=True)

        deadline = time.monotonic() + args.timeout
        job = None
        while time.monotonic() < deadline:
            job = client.get(f"/api/v1/jobs/{job_id}").json()
            if job["status"] in ("COMPLETED", "FAILED"):
                break
            print(".", end="", flush=True)
            time.sleep(2.0)
        print()
        if job is None or job["status"] != "COMPLETED":
            raise SystemExit(f"job did not complete: {job}")
        wall = time.perf_counter() - started
        print(f"completed in  {wall:.1f}s\n")

        result = client.get(f"/api/v1/results/{job['result_id']}").json()

    # ── Segmentation half ────────────────────────────────────────────────────
    measurements = result["measurements"]
    print("── SEGMENTATION ─────────────────────────────────────────────")
    print(f"  inference_source   {result['inference_source']}")
    print(f"  model_version      {result['model_version']}")
    print(f"  provenance status  {result['provenance']['status']}")
    print(f"  whole tumour       {measurements['foreground_volume_cm3']:.2f} cm³ "
          f"({measurements['foreground_voxels']:,} voxels)")
    for region in measurements["regions"] or []:
        print(f"    {region['region']:<26}{region['volume_cm3']:>8.2f} cm³")
    evaluation = result["evaluation"]
    if evaluation["available"]:
        print(f"  mean Dice          {evaluation['mean_dice']['value']:.4f}")
        if evaluation["mean_hd95"] and evaluation["mean_hd95"]["value_mm"] is not None:
            print(f"  mean HD95          {evaluation['mean_hd95']['value_mm']:.2f} mm")
        for entry in evaluation["per_class"] or []:
            dice = entry["dice"]["value"] if entry["dice"] else float("nan")
            print(f"    {entry['class_name']:<8}Dice {dice:.4f}")

    # ── Classification half ──────────────────────────────────────────────────
    classification = result["classification"]
    print("\n── CLASSIFICATION ───────────────────────────────────────────")
    print(f"  status             {classification['status']}")
    if classification["status"] != "completed":
        print(f"  message            {classification['message']}")
        raise SystemExit("classification did not complete")

    prediction = classification["prediction"]
    provenance = classification["provenance"]
    print(f"  Model prediction   {prediction['label']}")
    print(f"  Model confidence   {prediction['confidence'] * 100:.1f}%")
    for entry in prediction["probabilities"]:
        bar = "#" * int(round(entry["probability"] * 40))
        print(f"    {entry['label']:<20}{entry['probability'] * 100:>6.1f}%  {bar}")
    print(f"  WHO grade          {classification['who_grade']['status']}")
    print(f"  Benign/malignant   {classification['benign_malignant']['status']}")
    print(f"  classifier         {provenance['model_version']}")
    print(f"  checkpoint         {provenance['checkpoint_id']}")
    print(f"  modality read      {provenance['source_modality'].upper()}")
    print(f"  slices aggregated  {provenance['slices_used']} {provenance['slice_indices']}")
    print(f"  ROI source         {provenance['roi_source']}")
    print(f"  classify time      {provenance['inference_seconds']:.3f}s")

    # ── Assertions ───────────────────────────────────────────────────────────
    problems: list[str] = []
    if not result["segmentation"]["available"]:
        problems.append("segmentation artefact is missing")
    if measurements["foreground_voxels"] <= 0:
        problems.append("segmentation found no tumour")
    if measurements["synthetic"]:
        problems.append("measurements are flagged synthetic")
    if has_ground_truth and not evaluation["available"]:
        problems.append("ground truth was supplied but no evaluation was computed")
    total = sum(p["probability"] for p in prediction["probabilities"])
    if abs(total - 1.0) > 1e-3:
        problems.append(f"probabilities sum to {total}, not 1")
    if not 0.0 <= prediction["confidence"] <= 1.0:
        problems.append("confidence is outside [0, 1]")
    if prediction["confidence"] != max(p["probability"] for p in prediction["probabilities"]):
        problems.append("confidence is not the winning class's probability")
    if classification["who_grade"]["status"] != "not_implemented":
        problems.append("a WHO grade was reported")
    if classification["benign_malignant"]["status"] != "not_implemented":
        problems.append("a benign/malignant call was reported")
    if provenance["source_modality"] != "t1ce":
        problems.append("the classifier did not read t1ce")
    if not provenance["slices_used"]:
        problems.append("no slices were aggregated")
    if "this job" not in (provenance["roi_source"] or ""):
        problems.append("the ROI was not sourced from this job's segmentation")

    print()
    if problems:
        for problem in problems:
            print(f"  FAIL  {problem}")
        return 1
    print("  PASS  segmentation and classification both produced real, "
          "traceable output for this MRI.")
    print(f"  Total wall clock: {wall:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
