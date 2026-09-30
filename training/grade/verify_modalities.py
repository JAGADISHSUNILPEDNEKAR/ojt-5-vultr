"""Verify that UCSF-PDGM files hold the sequence their filename claims.

Phase brief §12 requires that modality is not inferred from filenames alone
"if metadata/header information can verify it". For this collection it cannot:
every structural volume carries an **empty** NIfTI ``descrip`` field, the same
``int16`` datatype, the same ``(240, 240, 155)`` shape and the same affine, so
nothing in the header distinguishes T1 from FLAIR. Swapping two filenames would
leave every header check green.

So the verification is physical instead, using the contrast mechanism that
defines each sequence, with the supplied segmentation as the region oracle. Each
measurement is a ratio against the same volume's own normal-brain median, which
cancels the arbitrary per-sequence intensity scale.

===========================  =================================================
check                        physical basis
===========================  =================================================
``T1c`` brighter than ``T1``  Gadolinium shortens T1, so the enhancing
inside label 4                compartment is hyperintense *after* contrast and
                              not before. Separates T1c from T1.
``T2`` bright where ``FLAIR``  FLAIR is an inversion-recovery sequence designed
is dark (CSF proxy)           to null CSF; plain T2 shows CSF as the brightest
                              tissue in the head. Separates T2 from FLAIR, and
                              is the decisive test of the pair.
label 2 bright on both        Label 2 is the FLAIR/T2 abnormality compartment,
``T2`` and ``FLAIR``          so it must be hyperintense on both.
===========================  =================================================

The CSF proxy is the darkest decile of ``T1`` inside non-tumour brain: CSF is
the darkest normal tissue on T1, and using T1 to find it keeps the T2/FLAIR
comparison independent of the two volumes being compared.

Interpreting a per-study failure
--------------------------------
The enhancement check is expected to fail for *some* studies and that is
biology, not a mislabelled file: grade-2 and grade-3 gliomas frequently do not
enhance at all, so label 4 can be empty or a handful of voxels, and the ratio
then measures noise. The check is therefore evaluated in aggregate, with a
per-study minimum compartment size, and the CSF check — which does not depend
on tumour biology at all — is the one required to hold universally.

Usage
-----
    python training/grade/verify_modalities.py \\
        --dataset-root "/Volumes/Extreme SSD/UCSF-PDGM/raw" \\
        [--limit N] [--out docs/grade_modality_verification.json]
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.resolve_data import PACKAGE_DIR  # noqa: E402

#: Minimum voxels in a compartment before a ratio over it means anything.
MIN_COMPARTMENT_VOXELS = 200
#: Label values, verified empirically and against TCIA's own description.
LABEL_ENHANCING = 4
LABEL_EDEMA = 2


def load(path: pathlib.Path) -> np.ndarray:
    import nibabel as nib

    return np.asanyarray(nib.load(str(path)).dataobj).astype(np.float32)


def measure_study(folder: pathlib.Path, study: str) -> dict | None:
    """Return the contrast ratios for one study, or None if unreadable."""
    files = {
        m: folder / f"{study}_{m}.nii.gz"
        for m in ("T1", "T1c", "T2", "FLAIR", "tumor_segmentation")
    }
    if not all(p.is_file() for p in files.values()):
        return None

    segmentation = load(files["tumor_segmentation"])
    volumes = {m: load(files[m]) for m in ("T1", "T1c", "T2", "FLAIR")}

    brain = volumes["T1"] > 0
    normal = brain & (segmentation == 0)
    if int(normal.sum()) < 1000:
        return {"study": study, "usable": False, "reason": "no normal-brain region"}

    reference = {m: float(np.median(v[normal])) for m, v in volumes.items()}
    if any(r <= 0 for r in reference.values()):
        return {"study": study, "usable": False, "reason": "non-positive reference"}

    enhancing = segmentation == LABEL_ENHANCING
    edema = segmentation == LABEL_EDEMA
    threshold = float(np.percentile(volumes["T1"][normal], 10))
    csf = normal & (volumes["T1"] <= threshold)

    def ratio(modality: str, region: np.ndarray) -> float | None:
        if int(region.sum()) < MIN_COMPARTMENT_VOXELS:
            return None
        return float(np.median(volumes[modality][region]) / reference[modality])

    result = {
        "study": study,
        "usable": True,
        "voxels": {
            "enhancing": int(enhancing.sum()),
            "edema": int(edema.sum()),
            "csf_proxy": int(csf.sum()),
        },
        "t1_enhancing_ratio": ratio("T1", enhancing),
        "t1c_enhancing_ratio": ratio("T1c", enhancing),
        "t2_csf_ratio": ratio("T2", csf),
        "flair_csf_ratio": ratio("FLAIR", csf),
        "t2_edema_ratio": ratio("T2", edema),
        "flair_edema_ratio": ratio("FLAIR", edema),
        "identical_volumes": sorted(
            f"{a}=={b}"
            for i, a in enumerate(volumes)
            for b in list(volumes)[i + 1 :]
            if np.array_equal(volumes[a], volumes[b])
        ),
    }

    checks = {}
    if result["t1_enhancing_ratio"] is not None:
        checks["t1c_brighter_than_t1_in_enhancing"] = (
            result["t1c_enhancing_ratio"] > result["t1_enhancing_ratio"]
        )
    if result["t2_csf_ratio"] is not None:
        checks["t2_brighter_than_flair_at_csf"] = (
            result["t2_csf_ratio"] > result["flair_csf_ratio"]
        )
    if result["t2_edema_ratio"] is not None:
        checks["t2_hyperintense_in_edema"] = result["t2_edema_ratio"] > 1.0
        checks["flair_hyperintense_in_edema"] = result["flair_edema_ratio"] > 1.0
    result["checks"] = checks
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", required=True, type=pathlib.Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/grade_modality_verification.json",
    )
    args = parser.parse_args()

    root = args.dataset_root.resolve() / PACKAGE_DIR
    folders = sorted(
        {
            p.parent
            for p in root.glob("*_nifti/*_tumor_segmentation.nii.gz")
            if not p.name.startswith("._")
        }
    )
    if args.limit:
        folders = folders[: args.limit]
    if not folders:
        raise SystemExit(f"no study folders found under {root}")

    measurements = []
    tallies: collections.Counter = collections.Counter()
    totals: collections.Counter = collections.Counter()
    identical: list[dict] = []
    for position, folder in enumerate(folders, start=1):
        study = folder.name[: -len("_nifti")]
        measured = measure_study(folder, study)
        if measured is None:
            continue
        measurements.append(measured)
        if measured.get("identical_volumes"):
            identical.append(
                {"study": study, "pairs": measured["identical_volumes"]}
            )
        for name, passed in measured.get("checks", {}).items():
            totals[name] += 1
            tallies[name] += int(bool(passed))
        if position % 100 == 0:
            print(f"  {position}/{len(folders)}", flush=True)

    def summarise(name: str) -> dict:
        return {
            "evaluated": totals[name],
            "passed": tallies[name],
            "failed": totals[name] - tallies[name],
            "pass_rate": round(tallies[name] / totals[name], 4) if totals[name] else None,
        }

    def median_of(key: str) -> float | None:
        values = [m[key] for m in measurements if m.get(key) is not None]
        return round(float(np.median(values)), 4) if values else None

    report = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "dataset_root": str(args.dataset_root.resolve()),
        "studies_measured": len(measurements),
        "verification_method": {
            "header_based_identification": "IMPOSSIBLE",
            "header_based_identification_reason": (
                "descrip is empty on every structural volume; datatype, shape "
                "and affine are identical across sequences, so no header field "
                "distinguishes them"
            ),
            "method_used": "contrast-mechanism ratios against normal-brain median",
            "csf_proxy": "darkest decile of T1 inside non-tumour brain",
            "min_compartment_voxels": MIN_COMPARTMENT_VOXELS,
            "region_oracle": "supplied tumor_segmentation labels 2 and 4",
        },
        "checks": {name: summarise(name) for name in sorted(totals)},
        "median_ratios": {
            key: median_of(key)
            for key in (
                "t1_enhancing_ratio",
                "t1c_enhancing_ratio",
                "t2_csf_ratio",
                "flair_csf_ratio",
                "t2_edema_ratio",
                "flair_edema_ratio",
            )
        },
        "identical_volume_pairs": identical,
        "interpretation": {
            "t2_vs_flair": (
                "decisive: FLAIR nulls CSF, plain T2 does not. Expected to hold "
                "for every study because it does not depend on tumour biology."
            ),
            "t1c_vs_t1": (
                "aggregate: non-enhancing grade-2/3 gliomas legitimately show no "
                "enhancement, so individual failures are biology, not mislabelled "
                "files."
            ),
        },
        "per_study": measurements,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nstudies measured: {len(measurements)}")
    for name in sorted(totals):
        s = summarise(name)
        print(f"  {name:38} {s['passed']}/{s['evaluated']}  ({s['pass_rate']})")
    print(f"median ratios: {report['median_ratios']}")
    print(f"identical volume pairs: {len(identical)}")
    print(f"wrote: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
