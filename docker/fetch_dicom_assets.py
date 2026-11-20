"""Build-time download of the clinical-dicom-v2 assets (ED-15/16), verified against the app's pins.

    python docker/fetch_dicom_assets.py /opt/dicom-assets

Writes:
  <dest>/atlastImage.nii.gz            CaPTk SRI24 atlas (CC BY-SA 3.0; CBICA, University of Pennsylvania)
  <dest>/hdbet/release_2.0.0/...       HD-BET 2.0 weights (CC BY 4.0; Isensee et al.)

Any hash mismatch exits non-zero, so the image build fails instead of shipping unpinned files.
The pins below must equal app.dicom.preprocess_engine.PINNED_* (asserted by
backend/tests/test_dicom_deploy_assets.py). Standard library only.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ATLAS_URL = "https://raw.githubusercontent.com/CBICA/CaPTk/master/data/sri24/atlastImage.nii.gz"
ATLAS_SHA256 = "423fcd9a077586d2a31d2834dd1d4aedd40ae1bda10ffbfeb8c059705a550e10"
# The URL HD-BET 2.0.1 itself downloads from (HD_BET/paths.py ZENODO_DOWNLOAD_URL).
HDBET_URL = "https://zenodo.org/records/14445620/files/release_v1.5.0.zip?download=1"
HDBET_SHA256 = {
    "plans.json": "c4994d570255573277d57dfd2789a4c5c25dfe6c4c050625f1d186adbbcf8811",
    "dataset.json": "aad907d0ec0abbd49da7eabacf640a768efd83e8e96e8b60322a2739b7de766a",
    "dataset_fingerprint.json": "4c94453a38206fe773cfb0a0223dbab39a495ae3bb9b8c485784ec86650825d7",
    "fold_all/checkpoint_final.pth": "d31dc59b4c5fe0028070901870c44c0b526f48c507ce50804941344356df7b52",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=300) as response, dest.open("wb") as fh:
        shutil.copyfileobj(response, fh)


def main(dest_arg: str) -> int:
    dest = Path(dest_arg)
    dest.mkdir(parents=True, exist_ok=True)
    atlas = dest / "atlastImage.nii.gz"
    _download(ATLAS_URL, atlas)
    if _sha256(atlas) != ATLAS_SHA256:
        print("atlas SHA-256 does not match the pin", file=sys.stderr)
        return 1
    params = dest / "hdbet" / "release_2.0.0"
    params.mkdir(parents=True, exist_ok=True)
    archive = dest / "hdbet_download.zip"
    _download(HDBET_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if name.startswith("/") or ".." in Path(name).parts:
                print("unsafe path in the HD-BET archive", file=sys.stderr)
                return 1
        zf.extractall(params)
    archive.unlink()
    for rel, expected in HDBET_SHA256.items():
        path = params / rel
        if not path.is_file() or _sha256(path) != expected:
            print(f"HD-BET file {rel} is missing or does not match the pin", file=sys.stderr)
            return 1
    print("dicom assets verified:", atlas.name, ", ".join(HDBET_SHA256))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "/opt/dicom-assets"))
