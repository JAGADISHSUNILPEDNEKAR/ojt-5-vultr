"""Independent comparison: ml.eval.lesionwise vs the official BraTS 2023 metrics.py (S8, S8a).

Not collected by pytest. Three steps, each in its own process, so the two
calculations never share code at run time and nothing is substituted:

1. ``generate`` (project environment): writes synthetic BraTS 2021 label
   volumes and spacings to an .npz file. No case data is read.
2. ``official`` (a separate environment built from the official
   `requirements.txt` at a8c4f77: Python 3.10, connected_components_3d 3.12.1,
   nibabel 5.1.0, numpy 1.24.3, pandas 1.3.4, scipy 1.11.1): runs the
   unmodified official `get_LesionWiseResults` (BraTS-GLI) with its vendored
   `surface_distance` on each case (ET mapped 4 -> 3, in-memory images) and
   writes its outputs. Every official file is pinned by SHA-256. It never
   imports `ml`.
3. ``compare`` (project environment): computes `ml.eval.lesionwise` on the
   same cases and compares. It never imports the official code.

    python -I tests/official/check_lesionwise_brats2023.py generate --repo . --out cases.npz [--random 300 --seed 0] [--golden]
    /path/to/official-env/bin/python -I tests/official/check_lesionwise_brats2023.py official --cases cases.npz --official /path/to/BraTS-2023-Metrics@a8c4f77 --out official.json
    python -I tests/official/check_lesionwise_brats2023.py compare --repo . --cases cases.npz --official-results official.json [--out report.json]

`compare` exits 0 only if lesion counts agree exactly and lesion-wise Dice and
HD95 agree within 1e-9 on every case and region.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OFFICIAL_SHA256 = {  # github.com/rachitsaluja/BraTS-2023-Metrics @ a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc
    "metrics.py": "ae620fe2468ff7e794448a992d6d804924a5752cf74de8d9f43cbe94c8f056a8",
    "surface_distance/__init__.py": "4db2aa7eaae29333dbfaa88bd2b2d2e5c642ea7f5abd50120a8c43f96956fabf",
    "surface_distance/lookup_tables.py": "5afe4ed100bef6e912c560a9cc1d295e6bd1c19c37a17f2a10d2b3d5bf95348d",
    "surface_distance/metrics.py": "ee2bbc5fb36965432d865e55521fc90097e304d57ffa7f8659f7eb8f2c9a0e66",
}
REGIONS = ("WT", "TC", "ET")
TOL = 1e-9
SHAPE = (40, 44, 36)
SPACINGS = [(1.0, 1.0, 1.0), (1.0, 1.0, 2.0), (0.5, 1.0, 1.5), (0.9375, 0.9375, 1.25), (1.2, 0.8, 3.0)]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _f32(spacing):
    """Spacing as the official code sees it: NIfTI header zooms are float32."""
    return tuple(float(np.float32(s)) for s in spacing)


# -- step 1: synthetic cases (raw BraTS 2021 labels: 1 NCR, 2 ED, 4 ET) --------------

def _ball(center, radii, shape=SHAPE):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, center, radii)) <= 1.0


def _box(lo, hi, shape=SHAPE):
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
    return mask


def _labels(*layers, shape=SHAPE):
    out = np.zeros(shape, dtype=np.uint8)
    for mask, label in layers:
        out[mask] = label
    return out


def handcrafted_cases():
    one = (1.0, 1.0, 1.0)
    big = _box((5, 5, 5), (15, 15, 15))
    far = _box((25, 28, 20), (33, 36, 28))
    return [
        ("perfect single lesion", _labels((big, 4)), _labels((big, 4)), one),
        ("lesion split into 3 fragments", _labels((big & ~_box((8, 0, 0), (9, 44, 36)) & ~_box((11, 0, 0), (12, 44, 36)), 4)), _labels((big, 4)), one),
        ("one blob covering two distant lesions", _labels((_box((5, 5, 5), (33, 36, 28)), 4)), _labels((big, 4), (far, 4)), one),
        ("two lesions 2 voxels apart are grouped", _labels((big, 4)), _labels((big, 4), (_box((17, 5, 5), (22, 15, 15)), 4)), one),
        ("two lesions 8 voxels apart stay separate", _labels((big, 4)), _labels((big, 4), (_box((23, 5, 5), (28, 15, 15)), 4)), one),
        ("near miss: prediction 2 voxels away", _labels((_box((17, 5, 5), (20, 15, 15)), 4)), _labels((big, 4)), one),
        ("far false positive", _labels((big, 4), (_box((30, 30, 30), (31, 31, 31)), 4)), _labels((big, 4)), one),
        ("small lesion missed (excluded)", _labels((big, 4)), _labels((big, 4), (_box((25, 30, 25), (28, 33, 28)), 4)), one),
        ("small lesion matched (not FP)", _labels((big, 4), (_box((25, 30, 25), (28, 33, 28)), 4)), _labels((big, 4), (_box((25, 30, 25), (28, 33, 28)), 4)), one),
        ("lesion of exactly 50 mm3 missed", _labels((big, 4)), _labels((big, 4), (_box((25, 30, 25), (30, 35, 27)), 4)), one),
        ("lesion of 51 mm3 missed", _labels((big, 4)), _labels((big, 4), (_box((25, 30, 25), (30, 35, 27)) | _box((30, 30, 25), (31, 31, 26)), 4)), one),
        ("anisotropic spacing moves the threshold", _labels((big, 4)), _labels((big, 4), (_box((25, 30, 25), (29, 34, 27)), 4)), (1.0, 1.0, 2.0)),
        ("empty reference, prediction present", _labels((big, 4)), _labels(), one),
        ("empty prediction, reference present", _labels(), _labels((big, 4)), one),
        ("both empty", _labels(), _labels(), one),
        ("only small reference lesions, empty prediction", _labels(), _labels((_box((5, 5, 5), (8, 8, 8)), 4)), one),
        ("diagonal voxels are one 26-component", _labels((big, 4), (_box((30, 30, 30), (31, 31, 31)), 4), (_box((31, 31, 31), (32, 32, 32)), 4)), _labels((big, 4)), one),
        ("lesion touching the volume border", _labels((_box((0, 0, 0), (9, 10, 10)), 4)), _labels((_box((0, 0, 0), (10, 10, 10)), 4)), one),
        ("shifted lesion, anisotropic", _labels((_box((7, 5, 5), (17, 15, 15)), 4)), _labels((big, 4)), (0.9375, 0.9375, 1.25)),
        ("tumour with NCR, ED and ET", _labels((_ball((20, 22, 18), (12, 13, 10)), 2), (_ball((20, 22, 18), (7, 7, 6)), 4), (_ball((20, 22, 18), (4, 4, 3)), 1)),
         _labels((_ball((21, 22, 18), (11, 12, 10)), 2), (_ball((21, 22, 18), (6, 7, 6)), 4), (_ball((21, 22, 18), (3, 3, 3)), 1)), (0.5, 1.0, 1.5)),
    ]


def ellipsoid_case(rng: np.random.Generator):
    """Multi-lesion reference with nested NCR / ET; prediction = shifted, dropped, fragmented and spurious lesions."""
    ref = np.zeros(SHAPE, dtype=np.uint8)
    pred = np.zeros(SHAPE, dtype=np.uint8)
    for _ in range(rng.integers(1, 5)):
        center = rng.integers(4, np.array(SHAPE) - 4)
        radii = rng.uniform(1.2, 8.0, size=3)
        core = radii * rng.uniform(0.3, 0.8)
        ref[_ball(center, radii)] = 2
        ref[_ball(center, core)] = 4
        if rng.random() < 0.6:
            ref[_ball(center, core * 0.5)] = 1
        if rng.random() < 0.2:
            continue  # missed lesion
        shift = rng.integers(-3, 4, size=3)
        scale = rng.uniform(0.6, 1.3)
        pc = np.clip(center + shift, 0, np.array(SHAPE) - 1)
        pred[_ball(pc, radii * scale)] = 2
        pred[_ball(pc, core * scale)] = 4 if rng.random() < 0.85 else 1
        if rng.random() < 0.5:
            pred[_ball(pc, core * scale * 0.5)] = 1
        if rng.random() < 0.3:  # cut into fragments
            axis = int(rng.integers(0, 3))
            index = [slice(None)] * 3
            index[axis] = slice(max(int(pc[axis]) - 1, 0), int(pc[axis]) + 1)
            pred[tuple(index)] = 0
    for _ in range(rng.integers(0, 4)):  # spurious components of any size
        center = rng.integers(1, np.array(SHAPE) - 1)
        pred[_ball(center, rng.uniform(0.5, 3.5, size=3))] = rng.choice([1, 2, 4])
    return pred, ref, SPACINGS[rng.integers(len(SPACINGS))]


def irregular_case(rng: np.random.Generator, shape=SHAPE):
    """Irregular, multi-component regions from thresholded smoothed noise; prediction = perturbed field."""
    from scipy import ndimage as ndi

    def regions(field, t):
        out = np.zeros(shape, dtype=np.uint8)
        out[field > t[0]] = 2
        out[field > t[1]] = 4
        out[field > t[2]] = 1
        return out

    sigma = rng.uniform(1.5, 3.5)
    field = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
    field /= field.std()
    t = np.sort(rng.uniform(0.9, 2.4, size=3))
    ref = regions(field, t)
    noisy = field + rng.uniform(0.05, 0.6) * ndi.gaussian_filter(rng.standard_normal(shape), rng.uniform(0.7, 2.0)) / 0.3
    noisy = np.roll(noisy, tuple(rng.integers(-2, 3, size=3)), axis=(0, 1, 2))
    pred = regions(noisy, t + rng.uniform(-0.3, 0.3, size=3))
    return pred, ref, SPACINGS[rng.integers(len(SPACINGS))]


def golden_cases(repo: Path):
    spec = importlib.util.spec_from_file_location("test_lesionwise", repo / "tests" / "test_lesionwise.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.golden_cases()


def cmd_generate(args) -> int:
    sys.path.insert(0, str(args.repo.resolve()))
    if args.golden:
        cases = golden_cases(args.repo)
    else:
        rng = np.random.default_rng(args.seed)
        cases = handcrafted_cases()
        cases += [(f"ellipsoids {i}", *ellipsoid_case(rng)) for i in range(args.random)]
        cases += [(f"irregular {i}", *irregular_case(rng)) for i in range(args.random // 2)]
        cases += [(f"irregular large {i}", *irregular_case(rng, (96, 96, 72))) for i in range(args.large)]
    arrays = {}
    for i, (name, pred, ref, spacing) in enumerate(cases):
        arrays[f"pred_{i}"], arrays[f"ref_{i}"] = pred.astype(np.uint8), ref.astype(np.uint8)
        arrays[f"spacing_{i}"] = np.array(_f32(spacing), dtype=np.float64)
    arrays["names"] = np.array(json.dumps([c[0] for c in cases]))
    np.savez_compressed(args.out, **arrays)
    print(json.dumps({"cases": len(cases), "file": str(args.out), "sha256": _sha256(args.out)}))
    return 0


def load_cases(path: Path):
    data = np.load(path)
    names = json.loads(str(data["names"]))
    return [(name, data[f"pred_{i}"], data[f"ref_{i}"], tuple(float(s) for s in data[f"spacing_{i}"])) for i, name in enumerate(names)]


# -- step 2: the official implementation, unmodified, in its own environment ---------

def cmd_official(args) -> int:
    root = args.official
    for name, expected in OFFICIAL_SHA256.items():
        digest = _sha256(root / name)
        if digest != expected:
            sys.exit(f"refusing {root / name}: sha256 {digest} is not the pinned a8c4f77 file ({expected})")
    sys.path.insert(0, str(root.resolve()))  # its vendored surface_distance, not any installed one
    spec = importlib.util.spec_from_file_location("brats2023_metrics", root / "metrics.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    import nibabel

    out = {"cases_sha256": _sha256(args.cases), "official_sha256": OFFICIAL_SHA256, "environment": {}, "results": []}
    import cc3d, numpy, pandas, scipy  # noqa: E401  (recorded, not used directly)

    out["environment"] = {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
                          "pandas": pandas.__version__, "nibabel": nibabel.__version__, "cc3d": importlib.metadata.version("connected-components-3d")}
    for name, pred, ref, spacing in load_cases(args.cases):
        affine = np.diag([*spacing, 1.0])
        arrays = {"pred": np.where(pred == 4, 3, pred), "gt": np.where(ref == 4, 3, ref)}
        # A fresh image per call: the official code edits get_fdata()'s cached array in place.
        official.nib = SimpleNamespace(load=lambda key: nibabel.Nifti1Image(arrays[key].astype(np.float32), affine))
        df = official.get_LesionWiseResults("pred", "gt", "BraTS-GLI")
        rows = {r["Labels"]: r for r in df.to_dict("records")}
        out["results"].append({
            "case": name,
            "zooms": [float(z) for z in official.nib.load("pred").header.get_zooms()],
            **{region: {k: float(rows[region][k]) for k in ("Num_TP", "Num_FN", "Num_FP", "LesionWise_Score_Dice", "LesionWise_Score_HD95")} for region in REGIONS},
        })
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"cases": len(out["results"]), "environment": out["environment"]}))
    return 0


# -- step 3: our implementation, compared -------------------------------------------

def cmd_compare(args) -> int:
    sys.path.insert(0, str(args.repo.resolve()))
    from ml.eval import lesionwise as lw

    theirs = json.loads(Path(args.official_results).read_text())
    if theirs["cases_sha256"] != _sha256(args.cases):
        sys.exit("official results were computed on a different cases file")
    assert "brats2023_metrics" not in sys.modules and "surface_distance" not in sys.modules
    cases = load_cases(args.cases)
    if len(cases) != len(theirs["results"]):
        sys.exit("official results and cases differ in length")
    fields = {"Num_TP": "lesion_n_detected", "Num_FN": "lesion_n_missed", "Num_FP": "lesion_n_fp",
              "LesionWise_Score_Dice": "lesion_dice", "LesionWise_Score_HD95": "lesion_hd95_mm"}
    failures, max_abs = [], {k: 0.0 for k in fields}
    by_spacing: dict[str, int] = {}
    totals = {"region_rows": 0, "scored_lesions": 0, "detected": 0, "missed": 0, "fp_components": 0, "small_excluded": 0, "nothing_scored_rows": 0}
    for (name, pred, ref, spacing), official in zip(cases, theirs["results"]):
        assert official["case"] == name
        if tuple(official["zooms"]) != spacing:
            failures.append({"case": name, "field": "spacing", "official": official["zooms"], "ours": spacing})
        by_spacing[str(spacing)] = by_spacing.get(str(spacing), 0) + 1
        for row in lw.score_case_lesionwise(pred, ref, spacing):
            region, t = row["region"], official[row["region"]]
            for key, ours_key in fields.items():
                a, b = float(t[key]), float(row[ours_key])
                diff = abs(a - b)
                max_abs[key] = max(max_abs[key], diff)
                if not diff <= (0 if key.startswith("Num") else TOL):
                    failures.append({"case": name, "region": region, "field": key, "official": a, "ours": b})
            if row["lesion_hd95_convention"] != lw.LESION_HD95_CONVENTION:
                failures.append({"case": name, "region": region, "field": "convention"})
            totals["region_rows"] += 1
            totals["scored_lesions"] += row["lesion_n_ref"]
            totals["detected"] += row["lesion_n_detected"]
            totals["missed"] += row["lesion_n_missed"]
            totals["fp_components"] += row["lesion_n_fp"]
            totals["small_excluded"] += row["lesion_n_small_excluded"]
            totals["nothing_scored_rows"] += row["lesion_tag"] == lw.TAG_NOTHING_SCORED
    report = {
        "cases": len(cases), "cases_sha256": theirs["cases_sha256"], "official_environment": theirs["environment"],
        "ours": {"lesion_hd95_convention": lw.LESION_HD95_CONVENTION, "lesion_impl": lw.LESION_IMPL_VERSION,
                 "numpy": np.__version__, "python": sys.version.split()[0]},
        **totals, "cases_by_spacing": by_spacing, "max_abs_difference": max_abs, "failures": failures,
    }
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text if failures else json.dumps({k: v for k, v in report.items() if k != "failures"} | {"failures": 0}, indent=1))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--repo", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--random", type=int, default=300)
    g.add_argument("--large", type=int, default=6)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--golden", action="store_true", help="write the golden cases of tests/test_lesionwise.py instead")
    o = sub.add_parser("official")
    o.add_argument("--cases", type=Path, required=True)
    o.add_argument("--official", type=Path, required=True, help="checkout of BraTS-2023-Metrics at commit a8c4f77")
    o.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--repo", type=Path, required=True)
    c.add_argument("--cases", type=Path, required=True)
    c.add_argument("--official-results", type=Path, required=True)
    c.add_argument("--out", type=Path)
    args = parser.parse_args()
    return {"generate": cmd_generate, "official": cmd_official, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
