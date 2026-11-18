"""Rebuild docs/input_domain_reference.json from local BraTS studies.

The reference statistics the input-similarity check compares against are
measured, not asserted, so they are rebuilt by this script rather than edited
by hand. It calls `app.validation.input_domain.modality_features` — the same
code the running application calls — so the reference cannot drift from the
runtime statistic.

It needs the studies on local disk and is therefore a maintenance script, not
part of the served application or its test suite.

Usage (from backend/):
    python scripts/build_input_domain_reference.py --studies ~/Downloads

Reference domain  : BraTS 2021 directories (BraTS2021_*/BraTS2021_*_<mod>.nii.gz)
Comparison domain : BraTS-SSA files        (BraTS-SSA-*-<suffix>.nii)
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.validation.input_domain import DOMAIN_MODALITIES, modality_features  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _case_access import guard_cases  # noqa: E402

# BraTS-SSA follows the 2023 naming convention; map it onto this project's slots.
SSA_SUFFIX = {"t1": "t1n", "t1ce": "t1c", "t2": "t2w", "flair": "t2f"}

OUTPUT = Path(__file__).resolve().parents[2] / "docs" / "input_domain_reference.json"


def brats2021_studies(root: Path):
    """BraTS 2021 case directories holding all four modalities."""
    for directory in sorted(root.glob("BraTS2021_*")):
        # A Finder-duplicated directory ("… 2") is the same study twice.
        if not directory.is_dir() or directory.name.endswith(" 2"):
            continue
        paths = {m: directory / f"{directory.name}_{m}.nii.gz" for m in DOMAIN_MODALITIES}
        if all(p.is_file() for p in paths.values()):
            yield directory.name, paths


def brats_ssa_studies(root: Path):
    """BraTS-SSA studies, which are flat files rather than directories."""
    case_ids = sorted({p.name.rsplit("-", 1)[0] for p in root.glob("BraTS-SSA-*.nii")})
    for case_id in case_ids:
        paths = {m: root / f"{case_id}-{SSA_SUFFIX[m]}.nii" for m in DOMAIN_MODALITIES}
        if all(p.is_file() for p in paths.values()):
            yield case_id, paths


def measure(paths: dict[str, Path]) -> dict:
    """Per-modality bulk fraction, mean brain fraction and geometry of a study."""
    bulk: dict[str, float] = {}
    brain: list[float] = []
    for modality in DOMAIN_MODALITIES:
        volume = np.asanyarray(nib.load(str(paths[modality])).dataobj).astype(np.float32)
        features = modality_features(volume)
        bulk[modality] = round(features.bulk_fraction, 6)
        brain.append(features.brain_fraction)
        del volume

    image = nib.load(str(paths["t1"]))
    return {
        "bulk_fraction": bulk,
        "mean_bulk_fraction": round(float(np.mean(list(bulk.values()))), 6),
        "brain_fraction": round(float(np.mean(brain)), 6),
        "shape": [int(v) for v in image.shape],
        "spacing_mm": [round(float(z), 4) for z in image.header.get_zooms()[:3]],
    }


def spread(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": round(float(values.mean()), 6),
        "sd": round(float(values.std(ddof=1)), 6),
        "min": round(float(values.min()), 6),
        "max": round(float(values.max()), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--studies",
        type=Path,
        default=Path.home() / "Downloads",
        help="Directory holding the BraTS 2021 case directories and BraTS-SSA files.",
    )
    args = parser.parse_args()
    root = args.studies.expanduser()

    # Item 20G (F-2): every BraTS 2021 case passes the locked-hold-out guard
    # before any image is read. BraTS-SSA files are not BraTS 2021 cases and
    # cannot be mapped to the hold-out; see docs/dicom_item20g_engineering_audit.md.
    brats = list(brats2021_studies(root))
    if brats:
        guard_cases([name for name, _paths in brats], purpose="input-similarity reference statistics "
                    "(data inspection only; no prediction)", script="build_input_domain_reference")
    reference = {name: measure(paths) for name, paths in brats}
    comparison = {name: measure(paths) for name, paths in brats_ssa_studies(root)}

    if len(reference) < 3:
        print(f"Found only {len(reference)} reference studies under {root}.", file=sys.stderr)
        return 1

    ref_values = np.array([v["mean_bulk_fraction"] for v in reference.values()])
    cmp_values = np.array([v["mean_bulk_fraction"] for v in comparison.values()])

    # Scoring a reference study against a range it helped define is circular, so
    # each one is compared to the range of the others.
    names = list(reference)
    loo_below = [
        name
        for index, name in enumerate(names)
        if ref_values[index] < np.delete(ref_values, index).min()
    ]

    per_modality = {}
    for modality in DOMAIN_MODALITIES:
        values = np.array([v["bulk_fraction"][modality] for v in reference.values()])
        per_modality[modality] = spread(values)

    document = {
        "statistic": (
            "bulk_fraction = IQR / (p95 - p5) of the non-zero foreground, per modality"
        ),
        "statistic_properties": [
            "Invariant to affine rescaling of intensity, to within float rounding.",
            "Unaffected by the per-case foreground z-score the model's preprocessing applies.",
            "Falls when tissue contrast falls, which is what the acquisition changes.",
        ],
        "built_on": datetime.date.today().isoformat(),
        "built_by": "backend/scripts/build_input_domain_reference.py",
        "reference": {
            "domain": "BraTS 2021",
            "why": "The segmentation checkpoint's training distribution.",
            "n": len(reference),
            "limitation": (
                "These are the BraTS 2021 studies available locally, not the "
                "1251-case training set. The spread is estimated from a handful of "
                "studies, so the range is indicative and no detection rate is "
                "claimed from it."
            ),
            "studies": reference,
            "mean_bulk_fraction": spread(ref_values),
            "per_modality": per_modality,
        },
        "comparison": {
            "domain": "BraTS-SSA",
            "why": (
                "The measured degradation domain for both shipped models. "
                "Geometrically identical to the reference domain, so a geometry "
                "check cannot see it."
            ),
            "n": len(comparison),
            "studies": comparison,
            "mean_bulk_fraction": spread(cmp_values) if comparison else None,
        },
        "observed_separation": {
            "reference_range": [round(float(ref_values.min()), 6), round(float(ref_values.max()), 6)],
            "comparison_range": (
                [round(float(cmp_values.min()), 6), round(float(cmp_values.max()), 6)]
                if comparison
                else None
            ),
            "disjoint": bool(comparison and cmp_values.max() < ref_values.min()),
            "margin": round(float(ref_values.min() - cmp_values.max()), 6) if comparison else None,
            "comparison_studies_below_reference_range": (
                int((cmp_values < ref_values.min()).sum()) if comparison else 0
            ),
            "reference_studies_below_leave_one_out_range": loo_below,
            "interpretation": (
                "On the studies available, "
                f"{int((cmp_values < ref_values.min()).sum()) if comparison else 0} of "
                f"{len(comparison)} comparison studies fell below the reference range, "
                f"and under leave-one-out so did {len(loo_below)} of {len(reference)} "
                "reference studies. A below-range result therefore raises the "
                "likelihood that a study resembles the degradation domain; it is not a "
                "verdict, and the check has not been shown to catch every shifted study."
            ),
        },
    }

    OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(json.dumps(document["observed_separation"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
