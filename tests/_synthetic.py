"""Synthetic BraTS-layout cases and a synthetic locked list, for pipeline tests (no real data).

IDs are in the BraTS2021_9xxxx range, outside the real 1,251-case pool.
"""

import hashlib
import json

import numpy as np
import pytest

from ml.eval import runs
from ml.eval.caselists import case_list_sha256
from ml.train.manifest import table_sha256

SYN_LOCKED = [f"BraTS2021_{i:05d}" for i in range(90001, 90006)]
SYN_TRAIN = [f"BraTS2021_{i:05d}" for i in range(90101, 90104)]
SYN_VAL = [f"BraTS2021_{i:05d}" for i in range(90201, 90203)]
SHAPE = (36, 40, 32)


def _ellipsoid(shape, center, radii):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, center, radii)) <= 1.0


def write_case(root, case_id, seed=0, shape=SHAPE):
    """Four sequences with a two-valued brain (so z-scored brain voxels are never 0) and a nested tumour."""
    import nibabel as nib

    rs = np.random.RandomState(seed)
    brain = _ellipsoid(shape, [s / 2 for s in shape], [s / 2 - 3 for s in shape])
    center = [s / 2 + rs.randint(-2, 3) for s in shape]
    seg = np.zeros(shape, np.uint8)
    seg[_ellipsoid(shape, center, (8, 9, 7)) & brain] = 2
    seg[_ellipsoid(shape, center, (5, 5, 4))] = 4
    seg[_ellipsoid(shape, center, (2, 2, 2))] = 1
    case_dir = root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4)
    for i, seq in enumerate(("t1", "t1ce", "t2", "flair")):
        vol = np.where(brain, np.where(rs.rand(*shape) < 0.5, 100.0 + 20 * i, 300.0 + 20 * i), 0.0).astype(np.float32)
        vol[seg > 0] += 150.0
        nib.save(nib.Nifti1Image(vol, affine), case_dir / f"{case_id}_{seq}.nii.gz")
    nib.save(nib.Nifti1Image(seg, affine), case_dir / f"{case_id}_seg.nii.gz")
    return case_dir


@pytest.fixture
def synthetic_root(tmp_path):
    root = tmp_path / "data"
    for k, cid in enumerate(SYN_TRAIN + SYN_VAL):
        write_case(root, cid, seed=k)
    return root


@pytest.fixture
def syn_locked(monkeypatch):
    """A synthetic locked list, pinned the same way as the real one."""
    monkeypatch.setattr(runs, "LOCKED_TEST_N", len(SYN_LOCKED))
    monkeypatch.setattr(runs, "LOCKED_TEST_SHA256", case_list_sha256(SYN_LOCKED))
    return runs.LockedCaseList.from_ids(SYN_LOCKED)


def file_table(root, case_ids) -> dict:
    """The per-file SHA-256 table of synthetic cases, as `ml.train.manifest.input_hashes` builds it."""
    return {cid: {seq: hashlib.sha256((root / cid / f"{cid}_{seq}.nii.gz").read_bytes()).hexdigest()
                  for seq in ("t1", "t1ce", "t2", "flair", "seg")} for cid in case_ids}


def write_subset_reference(path, table, **fields):
    """A synthetic training_subset.json for `table`, in the schema of `ml.eval.subset` (CODE-4 (a))."""
    doc = {"schema_version": 2, "table_sha256": table_sha256(table), "n_files": sum(len(v) for v in table.values()),
           "source": {"kind": "kaggle_notebook_output", "ref": "synthetic-owner/synthetic-subset", "version": 1}, **fields}
    path.write_text(json.dumps(doc))
    return path


def write_subset_manifest(path, table, **fields):
    """A synthetic SUBSET_MANIFEST.json holding `table` with its hash and file count, as BUILD-1 and BUILD-2 record them."""
    doc = {"schema_version": "2", "table": table, "table_sha256": table_sha256(table), "n_cases": len(table),
           "n_files": sum(len(v) for v in table.values()), **fields}
    path.write_text(json.dumps(doc))
    return path
