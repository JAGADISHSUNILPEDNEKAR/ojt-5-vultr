"""Isolated HD-BET skull-stripping runner for ``clinical-dicom-v2`` (Item 20).

Run as ``<skull-strip python> -I skullstrip_runner.py`` with one JSON request on
stdin. It writes one JSON result as the last line of stdout and exits 0, or
exits non-zero with a JSON error. It never imports the application.

HD-BET 2.0.1 is used **without test-time augmentation** (20C-2: TTA took about
27 min per image on this hardware; without it about 1 min). The weights are
loaded only from the pinned folder in the request, the same way
``HD_BET.hd_bet_prediction.get_hdbet_predictor`` builds the predictor, so
nothing is ever downloaded and the configured, checksummed weights are the ones
used. HD-BET expects MNI-like storage order (L, A, S); the atlas-space input is
L, P, S, so axis 1 is flipped on the way in and the mask is flipped back, an
exact index permutation (20C-2).

Request keys: ``image`` (atlas-space T1ce NIfTI), ``params_dir`` (HD-BET
release folder holding ``plans.json``, ``dataset.json``,
``dataset_fingerprint.json`` and ``fold_all/checkpoint_final.pth``),
``out_mask`` (path), ``work_dir`` (path), ``device`` ("cpu", "mps" or "cuda").
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import sys
import time
from pathlib import Path

PARAM_FILES = ("plans.json", "dataset.json", "dataset_fingerprint.json", "fold_all/checkpoint_final.pth")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()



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
    import torch
    from HD_BET.hd_bet_prediction import hdbet_predict
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    request = json.loads(sys.stdin.read())
    image_path = Path(request["image"])
    params = Path(request["params_dir"])
    out_mask = Path(request["out_mask"])
    work = Path(request["work_dir"])
    device = torch.device(request.get("device", "cpu"))
    started = time.perf_counter()

    img = nib.load(str(image_path))
    if nib.aff2axcodes(img.affine) != ("L", "P", "S"):
        raise ValueError("the skull-strip input is not in L, P, S storage order")
    flipped = np.flip(np.asanyarray(img.dataobj), 1)
    affine = img.affine.copy()
    affine[:, 1] *= -1
    affine[:3, 3] = img.affine[:3, 3] + img.affine[:3, 1] * (img.shape[1] - 1)
    if nib.aff2axcodes(affine) != ("L", "A", "S"):
        raise ValueError("the HD-BET input is not in L, A, S storage order")
    hdbet_in = work / "hdbet_in.nii.gz"
    nib.save(nib.Nifti1Image(flipped.astype(np.float32), affine), str(hdbet_in))

    os.environ["nnUNet_compile"] = "F"
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
    )
    predictor.initialize_from_trained_model_folder(str(params), "all")
    hdbet_out = work / "hdbet_out.nii.gz"
    hdbet_predict(str(hdbet_in), str(hdbet_out), predictor, keep_brain_mask=True, compute_brain_extracted_image=False)
    raw = np.asanyarray(nib.load(str(work / "hdbet_out_bet.nii.gz")).dataobj)
    mask = (np.flip(raw, 1) > 0).astype(np.uint8)
    nib.save(nib.Nifti1Image(mask, img.affine), str(out_mask))

    _emit(({
        "ok": True,
        "versions": {name: metadata.version(name) for name in ("hd-bet", "nnunetv2", "torch", "nibabel", "numpy")},
        "weights_sha256": {name: _sha256(params / name) for name in PARAM_FILES},
        "device": str(device),
        "use_tta": False,
        "input_sha256": _sha256(image_path),
        "mask": {
            "path": str(out_mask),
            "sha256": _sha256(out_mask),
            "shape": [int(n) for n in mask.shape],
            "affine": np.round(img.affine, 6).tolist(),
            "voxels": int(mask.sum()),
        },
        "seconds": round(time.perf_counter() - started, 2),
    }))
    return 0


if __name__ == "__main__":
    _isolate_stdout()
    try:
        sys.exit(main())
    except Exception as exc:
        _emit(({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}))
        sys.exit(2)
