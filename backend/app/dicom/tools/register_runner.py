"""Isolated SRI24 rigid-registration runner for ``clinical-dicom-v2`` (Item 20).

Run as ``<registration python> -I register_runner.py`` with one JSON request on
stdin. It writes one JSON result on stdout and exits 0, or exits non-zero with
a JSON error. It never imports the application: the subprocess is the
isolation boundary, so a Greedy crash (for example the SIGBUS seen in 20B on a
large initial offset) ends this process, not the server.

Method (CaPTk BraTSPipeline order, verified in 20A/20C; moments
initialisation added because 20B showed the plain CaPTk flags diverge beyond
about 10 degrees / 27 mm):

1. an N4-corrected copy of each reoriented native image, used **only** to
   drive registration (Otsu mask, shrink 4, 4 x 50 iterations);
2. T1ce -> atlas: Greedy ``-moments 1``, then rigid 6-DOF ``-a -dof 6 -m NMI
   -n 100x50x10`` initialised from the moments result;
3. T1, T2, FLAIR -> T1ce: rigid with the same flags, ``-ia-image-centers``;
4. one LINEAR resample per modality, of the non-N4 image, onto the atlas grid,
   composing atlas<-T1ce<-modality (``-rf atlas -ri LINEAR -rm ... -r chain``).

Greedy matrix files map fixed-space RAS points to moving-space RAS points
(verified in 20C-2). The result states that convention explicitly.

Request keys: ``atlas`` (path), ``inputs`` ({"t1","t1ce","t2","flair"} -> path
of an LPS-reoriented native NIfTI), ``work_dir`` (path, exists, empty),
``threads`` (int).
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import sys
import time
from pathlib import Path

MODALITIES = ("t1", "t1ce", "t2", "flair")
FLAGS = "-a -dof 6 -m NMI -n 100x50x10"
NMI_BINS = 64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in ("picsl-greedy", "SimpleITK", "nibabel", "numpy")}


def _nmi(a, b, mask) -> float:
    """Normalised mutual information (H(a)+H(b))/H(a,b) over ``mask``; 1.0 = independent, 2.0 = identical."""
    import numpy as np

    x, y = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if x.size < 1000 or x.std() == 0 or y.std() == 0:
        return float("nan")
    joint, _, _ = np.histogram2d(x, y, bins=NMI_BINS)
    joint = joint / joint.sum()
    px, py = joint.sum(axis=1), joint.sum(axis=0)

    def entropy(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    hxy = entropy(joint.ravel())
    return (entropy(px) + entropy(py)) / hxy if hxy > 0 else float("nan")



# The JSON result goes to a saved copy of the original stdout. fd 1 itself is
# pointed at stderr before any tool runs, so C-level output that a library
# flushes late (Greedy prints its transforms through C stdio) can never follow
# or interleave with the result line. The caller reads only the line that
# starts with RESULT_MARKER.
RESULT_MARKER = "ITEM20_RESULT "
_RESULT_STREAM = None


def _isolate_stdout() -> None:
    global _RESULT_STREAM
    if _RESULT_STREAM is None:
        sys.stdout.flush()
        _RESULT_STREAM = os.fdopen(os.dup(1), "w", buffering=1)
        os.dup2(2, 1)


def _emit(payload: dict) -> None:
    stream = _RESULT_STREAM if _RESULT_STREAM is not None else sys.stdout
    stream.write(RESULT_MARKER + json.dumps(payload) + "\n")
    stream.flush()


def main() -> int:
    import nibabel as nib
    import numpy as np
    import SimpleITK as sitk
    from picsl_greedy import Greedy3D

    request = json.loads(sys.stdin.read())
    atlas = Path(request["atlas"])
    inputs = {m: Path(request["inputs"][m]) for m in MODALITIES}
    work = Path(request["work_dir"])
    threads = int(request.get("threads", 4))
    started = time.perf_counter()

    def greedy(command: str) -> None:
        Greedy3D().execute(f"-d 3 -threads {threads} {command}")

    def n4(source: Path, target: Path) -> None:
        image = sitk.ReadImage(str(source), sitk.sitkFloat32)
        mask = sitk.OtsuThreshold(image, 0, 1, 200)
        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        corrector.SetMaximumNumberOfIterations([50, 50, 50, 50])
        corrector.Execute(sitk.Shrink(image, [4] * 3), sitk.Shrink(mask, [4] * 3))
        sitk.WriteImage(image / sitk.Exp(corrector.GetLogBiasFieldAsImage(image)), str(target))

    n4_paths = {}
    for m in MODALITIES:
        n4_paths[m] = work / f"{m}_n4.nii.gz"
        n4(inputs[m], n4_paths[m])

    mats = {}
    greedy(f"-moments 1 -i {atlas} {n4_paths['t1ce']} -o {work / 't1ce_moments.mat'}")
    mats["t1ce"] = work / "t1ce_to_atlas.mat"
    greedy(f"{FLAGS} -i {atlas} {n4_paths['t1ce']} -o {mats['t1ce']} -ia {work / 't1ce_moments.mat'}")
    for m in ("t1", "t2", "flair"):
        mats[m] = work / f"{m}_to_t1ce.mat"
        greedy(f"{FLAGS} -i {n4_paths['t1ce']} {n4_paths[m]} -o {mats[m]} -ia-image-centers")

    outputs = {}
    for m in MODALITIES:
        out = work / f"{m}_sri24.nii.gz"
        chain = f"{mats['t1ce']}" if m == "t1ce" else f"{mats['t1ce']} {mats[m]}"
        greedy(f"-rf {atlas} -ri LINEAR -rm {inputs[m]} {out} -r {chain}")
        outputs[m] = out

    atlas_img = nib.load(str(atlas))
    atlas_data = np.asanyarray(atlas_img.dataobj).astype(np.float32)
    head = atlas_data > 0
    t1ce = np.asanyarray(nib.load(str(outputs["t1ce"])).dataobj).astype(np.float32)
    metrics = {"nmi_t1ce_vs_atlas": _nmi(t1ce, atlas_data, head)}
    t1ce_head = t1ce > 0
    for m in ("t1", "t2", "flair"):
        data = np.asanyarray(nib.load(str(outputs[m])).dataobj).astype(np.float32)
        metrics[f"nmi_{m}_vs_t1ce"] = _nmi(data, t1ce, t1ce_head & (data > 0))

    result = {
        "ok": True,
        "versions": _versions(),
        "atlas_sha256": _sha256(atlas),
        "inputs_sha256": {m: _sha256(inputs[m]) for m in MODALITIES},
        "n4_sha256": {m: _sha256(n4_paths[m]) for m in MODALITIES},
        "matrices": {
            k: {"path": str(p), "sha256": _sha256(p), "matrix": np.loadtxt(p).tolist()} for k, p in mats.items()
        },
        "matrix_frame": "RAS",
        "transform_direction": "fixed_to_moving",
        "outputs": {},
        "metrics": metrics,
        "seconds": round(time.perf_counter() - started, 2),
    }
    for m, path in outputs.items():
        img = nib.load(str(path))
        result["outputs"][m] = {
            "path": str(path),
            "sha256": _sha256(path),
            "shape": [int(n) for n in img.shape],
            "affine": np.round(img.affine, 6).tolist(),
            "dtype": str(img.get_data_dtype()),
        }
    _emit(result)
    return 0


if __name__ == "__main__":
    _isolate_stdout()
    try:
        sys.exit(main())
    except Exception as exc:  # reported, never swallowed: the caller refuses the study
        _emit(({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}))
        sys.exit(2)
