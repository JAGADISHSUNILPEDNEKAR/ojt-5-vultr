#!/usr/bin/env python3
"""Validate the clinical-dicom-v2 registration and skull-strip stages on NON-PATIENT data (Item 20).

Uses only the SRI24 template (CaPTk ``atlastImage.nii.gz``, pinned) and the
pre-2020 CaPTk SRI24 release with its brain mask. No case data, no hold-out, no
patient images. It runs the **production** engine
(``app.dicom.preprocess_engine.PreprocessingEngine``), so the subprocess
runners, pins and QA checks under test are the ones the pipeline uses.

Registration experiments (synthetic subjects):
  each subject is the template moved by a known rigid world transform
  ``M_true`` (a pure header change, no interpolation), given four synthetic
  contrasts (t1 = template; t1ce = template with a bright synthetic lesion;
  t2 = inverted contrast inside the head; flair = a monotone non-linear map),
  with FLAIR additionally resliced to 1 x 1 x 5 mm. The estimated T1ce->atlas
  matrix ``M_est`` (fixed atlas RAS -> moving subject RAS) is compared with
  ``M_true`` as the displacement of template brain voxels: mean / max mm.
Negative controls: a noise "T1ce" and an upside-down subject, which must be
refused by the QA bounds or show a large error.
Skull stripping: HD-BET on the template vs the pre-2020 CaPTk brain mask
carried onto the current grid by a rigid Greedy registration of the two
template images.

Usage (repository root):
  PYTHONPATH=backend .venv/bin/python -I backend/scripts/validate_preprocessing_template.py \
     --registration-python ~/ojt5_item20b/venv/bin/python --skullstrip-python ~/ojt5_item20b/tools/bin/python \
     --atlas ~/ojt5_item20b/downloads/captk_atlas_current/atlastImage.nii.gz \
     --old-atlas-dir ~/ojt5_item20b/downloads/captk_atlas_pre2020 \
     --hdbet-params ~/hd-bet_params/release_2.0.0 --out ~/ojt5_item20_validation [--only registration|skullstrip|dicom_e2e]
End to end (dicom_e2e): the four synthetic contrasts are written as axial classic-MR DICOM
series on the template grid (FLAIR every 5th slice, 5 mm) with no identifying attributes,
parsed, and run through ``app.dicom.pipeline.preprocess`` with the real engine.
Heavy steps run one at a time (8 GB machine).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.dicom.preprocess_engine import PreprocessingEngine, Toolchain, rotation_degrees  # noqa: E402


def rigid(rx: float, ry: float, rz: float, t: tuple[float, float, float], centre: np.ndarray) -> np.ndarray:
    ax, ay, az = np.radians([rx, ry, rz])
    rot_x = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    rot_y = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rot_z = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rot_z @ rot_y @ rot_x
    m[:3, 3] = centre - m[:3, :3] @ centre + np.asarray(t)
    return m


def contrasts(atlas: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    head = atlas > 0
    a = atlas.astype(np.float32)
    top = float(np.percentile(a[head], 99.5))
    lesion = np.zeros_like(head)
    c = np.array(atlas.shape) // 2 + np.array([18, -10, 12])
    zz, yy, xx = np.ogrid[: atlas.shape[0], : atlas.shape[1], : atlas.shape[2]]
    lesion[((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < 12**2] = True
    t1ce = a.copy()
    t1ce[lesion & head] = top * 1.3
    t2 = np.where(head, top - a + 0.05 * top, 0)
    flair = np.where(head, np.sqrt(np.clip(a, 0, None)) * np.sqrt(top), 0)
    out = {"t1": a, "t1ce": t1ce, "t2": t2, "flair": flair}
    for k in out:
        noise = rng.normal(0, 0.01 * top, a.shape).astype(np.float32)
        out[k] = np.where(head, out[k] + noise, 0).astype(np.float32)
    return out


def write_subject(folder: Path, volumes: dict, atlas_affine: np.ndarray, m_true: np.ndarray, thick_flair: bool) -> dict:
    folder.mkdir(parents=True)
    paths = {}
    for name, data in volumes.items():
        affine = m_true @ atlas_affine
        if name == "flair" and thick_flair:
            data = data[:, :, ::5]  # every fifth 1 mm slice: exactly 1 x 1 x 5 mm, header exact
            affine = affine @ np.diag([1, 1, 5.0, 1])
        paths[name] = folder / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(paths[name]))
    return paths


def displacement(m_est: np.ndarray, m_true: np.ndarray, points: np.ndarray) -> tuple[float, float]:
    d = np.linalg.norm((m_est @ points.T).T[:, :3] - (m_true @ points.T).T[:, :3], axis=1)
    return float(d.mean()), float(d.max())


def run_registration(engine: PreprocessingEngine, atlas_img, out: Path, results: dict) -> None:
    atlas = np.asanyarray(atlas_img.dataobj)
    rng = np.random.default_rng(20261118)
    vols = contrasts(atlas, rng)
    brain_idx = np.argwhere(ndimage.binary_erosion(atlas > np.percentile(atlas[atlas > 0], 30), iterations=3))[::50]
    points = (atlas_img.affine @ np.c_[brain_idx, np.ones(len(brain_idx))].T).T
    centre = points[:, :3].mean(axis=0)
    cases = {
        "identity": (0, 0, 0, (0, 0, 0)),
        "translate_10mm": (0, 0, 0, (10, -6, 4)),
        "translate_60mm": (0, 0, 0, (45, -30, 25)),
        "rotate_5deg": (5, 0, 0, (0, 0, 0)),
        "rotate_15deg_mixed": (12, -6, 8, (8, 5, -6)),
        "rotate_30deg_mixed": (25, 10, -12, (20, -15, 10)),
        "large_offset_45deg_100mm": (40, -15, 20, (70, -50, 40)),
        "upside_down_control": (180, 0, 0, (0, 0, 0)),
    }
    for name, (rx, ry, rz, t) in cases.items():
        m_true = rigid(rx, ry, rz, t, centre)
        work = out / "registration" / name
        native = write_subject(work / "native", vols, atlas_img.affine, m_true, thick_flair=True)
        t0 = time.perf_counter()
        outcome = engine.register(native, work)
        entry = {"rotation_deg_true": round(rotation_degrees(m_true), 2), "ok": outcome.ok,
                 "reason_code": outcome.reason_code, "detail": outcome.detail, "checks": outcome.checks,
                 "seconds": round(time.perf_counter() - t0, 1)}
        mats = (outcome.result or {}).get("matrices") or {}
        if "t1ce" in mats:
            m_est = np.asarray(mats["t1ce"]["matrix"])
            entry["error_mm_mean"], entry["error_mm_max"] = (round(v, 3) for v in displacement(m_est, m_true, points))
            entry["metrics"] = outcome.result.get("metrics")
        results["registration"][name] = entry
        print(name, json.dumps({k: entry.get(k) for k in ("ok", "reason_code", "detail", "error_mm_mean", "error_mm_max", "seconds")}), flush=True)

    # negative control: a noise T1ce cannot be registered meaningfully
    noise = {k: v.copy() for k, v in vols.items()}
    head = atlas > 0
    noise["t1ce"] = np.where(head, np.random.default_rng(1).normal(500, 200, atlas.shape), 0).astype(np.float32)
    work = out / "registration" / "noise_t1ce_control"
    native = write_subject(work / "native", noise, atlas_img.affine, np.eye(4), thick_flair=False)
    outcome = engine.register(native, work)
    results["registration"]["noise_t1ce_control"] = {"ok": outcome.ok, "reason_code": outcome.reason_code,
                                                      "checks": outcome.checks,
                                                      "metrics": (outcome.result or {}).get("metrics")}
    print("noise_t1ce_control", outcome.ok, outcome.reason_code, flush=True)

    # reproducibility: the same input twice
    native = write_subject(out / "registration" / "repeat_a" / "native", vols, atlas_img.affine,
                           rigid(12, -6, 8, (8, 5, -6), centre), thick_flair=True)
    a = engine.register(native, out / "registration" / "repeat_a")
    b = engine.register(native, out / "registration" / "repeat_b")
    if a.ok and b.ok:
        ma, mb = (np.asarray(x.result["matrices"]["t1ce"]["matrix"]) for x in (a, b))
        results["registration"]["repeat_max_abs_matrix_diff"] = float(np.abs(ma - mb).max())
        results["registration"]["repeat_displacement_mm"] = [round(v, 4) for v in displacement(ma, mb, points)]
    print("repeat", results["registration"].get("repeat_displacement_mm"), flush=True)


def run_skullstrip(engine: PreprocessingEngine, atlas_img, old_dir: Path, out: Path, results: dict) -> None:
    from app.dicom.preprocess_engine import _run, REGISTER_RUNNER  # noqa: F401  (reuse the registration env)
    import subprocess

    work = out / "skullstrip"
    work.mkdir(parents=True)
    # Reference: the pre-2020 CaPTk SRI24 brain mask, carried rigidly onto the current template grid.
    code = "import sys; from picsl_greedy import Greedy3D; Greedy3D().execute(sys.argv[1])"
    py = str(engine.toolchain.registration_python)
    atlas_path, old_img, old_mask = engine.toolchain.atlas, old_dir / "atlastImage.nii.gz", old_dir / "atlasMask.nii.gz"
    for cmd in (f"-d 3 -moments 1 -i {atlas_path} {old_img} -o {work}/old_moments.mat",
                f"-d 3 -a -dof 6 -m NMI -n 100x50x10 -i {atlas_path} {old_img} -o {work}/old_to_new.mat -ia {work}/old_moments.mat",
                f"-d 3 -rf {atlas_path} -ri LABEL 0.2vox -rm {old_mask} {work}/reference_mask.nii.gz -r {work}/old_to_new.mat"):
        subprocess.run([py, "-I", "-c", code, cmd], check=True, capture_output=True)
    reference = np.asanyarray(nib.load(str(work / "reference_mask.nii.gz")).dataobj) > 0.5
    t0 = time.perf_counter()
    peak_before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    outcome = engine.skull_strip(atlas_path, work)
    peak_after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    entry = {"ok": outcome.ok, "reason_code": outcome.reason_code, "detail": outcome.detail,
             "seconds": round(time.perf_counter() - t0, 1), "child_peak_rss_mb": round(max(peak_before, peak_after) / 1e6, 0)}
    if outcome.ok:
        mask = np.asanyarray(nib.load(outcome.result["mask"]["path"]).dataobj) > 0
        atlas = np.asanyarray(atlas_img.dataobj)
        entry["mask_checks"] = PreprocessingEngine.check_mask(mask.astype(np.uint8), atlas).checks
        entry["mask_check_ok"] = PreprocessingEngine.check_mask(mask.astype(np.uint8), atlas).ok
        inter = float((mask & reference).sum())
        entry["dice_vs_pre2020_reference"] = round(2 * inter / float(mask.sum() + reference.sum()), 4)
        entry["volume_ml"] = round(mask.sum() / 1000, 1)
        entry["reference_volume_ml"] = round(reference.sum() / 1000, 1)
        entry["versions"] = outcome.result.get("versions")
    results["skullstrip"]["template"] = entry
    print("skullstrip", json.dumps({k: entry.get(k) for k in ("ok", "dice_vs_pre2020_reference", "volume_ml", "reference_volume_ml", "seconds")}), flush=True)

    # Failure controls on the real runner and QA: an empty head and a noise image.
    for name, data in (("empty_image", np.zeros(atlas_img.shape, np.int16)),
                       ("noise_image", np.random.default_rng(2).normal(0, 1, atlas_img.shape).astype(np.float32))):
        path = work / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(data, atlas_img.affine), str(path))
        sub = work / name
        sub.mkdir()
        res = engine.skull_strip(path, sub)
        qa = None
        if res.ok:
            mask = np.asanyarray(nib.load(res.result["mask"]["path"]).dataobj)
            qa = PreprocessingEngine.check_mask(mask, data)
        results["skullstrip"][name] = {"runner_ok": res.ok, "reason_code": res.reason_code,
                                        "qa_ok": None if qa is None else qa.ok,
                                        "qa_reason": None if qa is None else qa.detail,
                                        "qa_checks": None if qa is None else qa.checks}
        print(name, results["skullstrip"][name]["runner_ok"], results["skullstrip"][name]["qa_ok"], flush=True)


# -- end to end: synthetic DICOM series made from the template -> preprocess() with the real engine ----

DICOM_SPECS = {  # header values the modality rules recognise (same values as the synthetic test factory)
    "t1": ("AX T1", 10.0, 500.0, None, None),
    "t1ce": ("AX T1 GAD", 10.0, 600.0, None, "GADOLINIUM"),
    "t2": ("AX T2", 100.0, 4000.0, None, None),
    "flair": ("AX FLAIR", 90.0, 9000.0, 2500.0, None),
}


def template_dicom(volumes: dict, slice_step: dict) -> list[bytes]:
    """Axial classic-MR series on the SRI24 grid. Voxel (i, j, k) sits at LPS (i, j - 239, k).

    No identifying attributes are written: the data are synthetic contrasts of a public template.
    """
    from io import BytesIO

    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.filewriter import dcmwrite
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    mr = "1.2.840.10008.5.1.4.1.1.4"
    study, frame = generate_uid(), generate_uid()
    blobs = []
    for slot, (description, te, tr, ti, contrast) in DICOM_SPECS.items():
        series = generate_uid()
        vol = np.clip(np.rint(volumes[slot]), 0, 65535).astype(np.uint16)
        step = slice_step.get(slot, 1)
        for number, k in enumerate(range(0, vol.shape[2], step), start=1):
            meta = FileMetaDataset()
            sop = generate_uid()
            meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = mr, sop
            meta.TransferSyntaxUID, meta.ImplementationClassUID = ExplicitVRLittleEndian, generate_uid()
            ds = Dataset()
            ds.file_meta = meta
            ds.SOPClassUID, ds.SOPInstanceUID = mr, sop
            ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
            ds.Modality, ds.SeriesDescription, ds.SeriesNumber, ds.InstanceNumber = "MR", description, 1, number
            ds.ImageType = ["ORIGINAL", "PRIMARY", "M"]
            ds.ScanningSequence, ds.SequenceVariant = "SE", "SK"
            ds.EchoTime, ds.RepetitionTime = te, tr
            if ti is not None:
                ds.InversionTime = ti
            if contrast:
                ds.ContrastBolusAgent = contrast
            pixels = np.ascontiguousarray(vol[:, :, k].T)
            ds.Rows, ds.Columns = int(pixels.shape[0]), int(pixels.shape[1])
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
            ds.PixelSpacing, ds.SliceThickness = [1.0, 1.0], float(step)
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.ImagePositionPatient = [0.0, -239.0, float(k)]
            ds.PixelData = pixels.tobytes()
            buffer = BytesIO()
            dcmwrite(buffer, ds, enforce_file_format=True)
            blobs.append(buffer.getvalue())
    return blobs


def run_dicom_e2e(engine: PreprocessingEngine, atlas_img, out: Path, results: dict) -> None:
    from app.dicom.eligibility import problems as eligibility_problems
    from app.dicom.objects import parse_dicom
    from app.dicom.pipeline import STAGE_ORDER_V2, preprocess

    atlas = np.asanyarray(atlas_img.dataobj)
    vols = contrasts(atlas, np.random.default_rng(20))
    blobs = template_dicom(vols, {"flair": 5})
    instances = [parse_dicom(blob) for blob in blobs]
    t0 = time.perf_counter()
    doc = preprocess(instances, engine=engine, work_dir=out / "dicom_e2e")
    entry = {"instances": len(instances), "status": doc["status"], "reason_code": doc["reason_code"],
             "profile": doc["profile"], "eligibility_problems": eligibility_problems(doc),
             "stages": {s["name"]: s["status"] for s in doc["stages"]},
             "stage_order_ok": [s["name"] for s in doc["stages"]] == list(STAGE_ORDER_V2),
             "seconds": round(time.perf_counter() - t0, 1)}
    reg = next(s for s in doc["stages"] if s["name"] == "sri24_registration")
    mats = (reg.get("parameters") or {}).get("matrices") or {}
    if "t1ce" in mats:
        entry["t1ce_rotation_deg"] = round(rotation_degrees(np.asarray(mats["t1ce"])), 3)
        entry["t1ce_translation_mm"] = round(float(np.linalg.norm(np.asarray(mats["t1ce"])[:3, 3])), 3)
    if doc.get("model_inputs"):
        head = atlas > 0
        checks = {}
        for slot, info in doc["model_inputs"].items():
            img = nib.load(info["path"])
            data = np.asanyarray(img.dataobj)
            inside = data != 0
            source = vols[slot]
            corr = float(np.corrcoef(data[inside].astype(np.float64), source[inside].astype(np.float64))[0, 1])
            checks[slot] = {"shape": list(data.shape), "dtype": str(img.get_data_dtype()),
                            "affine_matches_atlas": bool(np.allclose(img.affine, atlas_img.affine, atol=1e-4)),
                            "axcodes": "".join(nib.aff2axcodes(img.affine)),
                            "corr_with_source_inside_mask": round(corr, 4),
                            "mask_within_head": bool(not np.any(inside & ~head))}
        entry["model_inputs"] = checks
    entry["disclaimer_fill_has_not_run_claim"] = "was not run" in doc.get("disclaimer", "")
    results["dicom_e2e"] = entry
    print("dicom_e2e", json.dumps({k: entry.get(k) for k in ("status", "reason_code", "eligibility_problems",
                                                         "stage_order_ok", "t1ce_rotation_deg", "seconds")}), flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--registration-python", required=True)
    p.add_argument("--skullstrip-python", required=True)
    p.add_argument("--atlas", required=True)
    p.add_argument("--old-atlas-dir", required=True)
    p.add_argument("--hdbet-params", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", required=True)
    p.add_argument("--only", choices=("registration", "skullstrip", "dicom_e2e"))
    a = p.parse_args()
    tc = Toolchain(Path(a.registration_python).expanduser(), Path(a.skullstrip_python).expanduser(),
                   Path(a.atlas).expanduser(), Path(a.hdbet_params).expanduser(), threads=4, device=a.device, timeout_s=1800)
    problems = tc.problems()
    if problems:
        print("toolchain not usable:", problems)
        return 2
    out = Path(a.out).expanduser() / time.strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    engine = PreprocessingEngine(tc)
    atlas_img = nib.load(str(tc.atlas))
    results = {"atlas_sha256": "pinned", "registration": {}, "skullstrip": {}}
    if a.only in (None, "registration"):
        run_registration(engine, atlas_img, out, results)
    if a.only in (None, "skullstrip"):
        run_skullstrip(engine, atlas_img, Path(a.old_atlas_dir).expanduser(), out, results)
    if a.only in (None, "dicom_e2e"):
        run_dicom_e2e(engine, atlas_img, out, results)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    print("results:", out / "results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
