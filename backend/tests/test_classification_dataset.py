"""Dataset-integrity tests for the tumour-type classifier.

Two layers:

1. Pure split logic (``training/classification/splitting.py``) — no training
   dependency, always runs. Patient-level leakage is the failure mode that
   silently inflates every downstream metric, so it is tested directly rather
   than inferred from a metric looking plausible.
2. Record validation (``training/classification/prepare_dataset.py``) —
   needs h5py, skipped when absent. Synthetic .mat files are written per test
   so corrupt/missing/invalid inputs are exercised without the 885 MB dataset.

A third layer runs only when the real prepared cache is present on this
machine: it re-checks the WRITTEN manifest for leakage and class coverage, so
a bad split cannot survive merely because the generator was tested in
isolation.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training" / "classification"
PREPARED_DIR = REPO_ROOT / "data" / "classification" / "prepared"


def _load_training_module(name: str):
    """Import a training module by path; it is outside the backend package."""
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    spec = importlib.util.spec_from_file_location(name, TRAINING_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


splitting = _load_training_module("splitting")
h5py = pytest.importorskip("h5py", reason="h5py is a training-only dependency")


# ── Patient-level splitting ──────────────────────────────────────────────────


def test_split_places_every_patient_in_exactly_one_partition():
    labels = {f"patient-{i:03d}": (i % 3) + 1 for i in range(233)}
    splits = splitting.stratified_patient_split(labels, seed=7)

    counts = Counter()
    for members in splits.values():
        counts.update(members)
    assert set(counts) == set(labels)
    assert all(count == 1 for count in counts.values()), "a patient landed in two splits"


def test_split_rejects_leakage_when_verified():
    leaking = {"train": ["a", "b"], "val": ["b"], "test": ["c"]}
    with pytest.raises(splitting.PatientLeakageError, match="appear in both"):
        splitting.assert_no_patient_leakage(leaking)


def test_verify_splits_rejects_a_dropped_patient():
    splits = {"train": ["a"], "val": ["b"], "test": ["c"]}
    with pytest.raises(splitting.PatientLeakageError, match="covers 3 patients"):
        splitting.verify_splits(splits, {"a", "b", "c", "d"})


def test_verify_splits_rejects_an_empty_partition():
    splits = {"train": ["a", "b"], "val": ["c"], "test": []}
    with pytest.raises(splitting.PatientLeakageError, match="is empty"):
        splitting.verify_splits(splits, {"a", "b", "c"})


def test_split_is_deterministic_for_a_seed_and_insensitive_to_dict_order():
    forward = {f"p{i}": (i % 3) + 1 for i in range(60)}
    reversed_order = dict(reversed(list(forward.items())))
    assert splitting.stratified_patient_split(forward, seed=3) == (
        splitting.stratified_patient_split(reversed_order, seed=3)
    )


def test_every_class_appears_in_every_split():
    labels = {f"p{i}": (i % 3) + 1 for i in range(90)}
    splits = splitting.stratified_patient_split(labels, seed=11)
    for name, members in splits.items():
        present = {labels[pid] for pid in members}
        assert present == {1, 2, 3}, f"split {name} is missing a class: {present}"


def test_a_rare_class_still_reaches_validation_and_test():
    # 3 patients is the minimum at which all three splits can be populated.
    labels = {"a": 1, "b": 1, "c": 1, **{f"x{i}": 2 for i in range(40)}}
    splits = splitting.stratified_patient_split(labels, seed=5)
    for name in ("train", "val", "test"):
        assert any(labels[pid] == 1 for pid in splits[name]), f"class 1 absent from {name}"


# ── Record validation ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def prepare():
    return _load_training_module("prepare_dataset")


def write_mat(
    path: Path,
    *,
    label: float = 2.0,
    pid: str = "100360",
    side: int = 512,
    mask_pixels: int = 400,
    omit: str | None = None,
    corrupt: bool = False,
    image: np.ndarray | None = None,
) -> Path:
    """Write a minimal MATLAB v7.3-shaped .mat, optionally broken on purpose."""
    if corrupt:
        path.write_bytes(b"not an HDF5 file at all")
        return path

    rng = np.random.default_rng(0)
    if image is None:
        image = rng.integers(0, 3000, size=(side, side)).astype(np.int16)
    mask = np.zeros((side, side), dtype=np.uint8)
    edge = int(np.sqrt(mask_pixels)) if mask_pixels > 0 else 0
    if edge > 0:
        mask[100 : 100 + edge, 100 : 100 + edge] = 1

    with h5py.File(path, "w") as handle:
        group = handle.create_group("cjdata")
        # h5py hands MATLAB arrays back transposed; write the transpose so the
        # loader's own .T recovers the intended orientation.
        if omit != "label":
            group.create_dataset("label", data=np.array([[label]], dtype=np.float64))
        if omit != "PID":
            group.create_dataset(
                "PID", data=np.array([[ord(c)] for c in pid], dtype=np.uint16)
            )
        if omit != "image":
            group.create_dataset("image", data=image.T)
        if omit != "tumorMask":
            group.create_dataset("tumorMask", data=mask.T)
        if omit != "tumorBorder":
            # A degenerate mask still needs a syntactically valid border: the
            # loader must reject it for the EMPTY MASK, not for a short border.
            corners = edge if edge > 0 else 1
            border = np.array(
                [[100, 100, 100 + corners, 100, 100 + corners, 100 + corners, 100, 100 + corners]],
                dtype=np.float64,
            )
            group.create_dataset("tumorBorder", data=border)
    return path


def test_a_valid_record_is_read_with_its_label_and_patient_id(prepare, tmp_path):
    record = prepare.read_record(write_mat(tmp_path / "1.mat", label=2.0, pid="100360"))
    assert record["label"] == 2
    assert record["class_key"] == "glioma"
    assert record["class_index"] == 1
    assert record["pid"] == "100360"
    assert record["tumour_pixels"] > 0
    assert record["image"].shape == record["mask"].shape


@pytest.mark.parametrize(
    ("label", "class_key"), [(1.0, "meningioma"), (2.0, "glioma"), (3.0, "pituitary")]
)
def test_every_dataset_label_maps_to_its_documented_class(prepare, tmp_path, label, class_key):
    record = prepare.read_record(write_mat(tmp_path / f"{label}.mat", label=label))
    assert record["class_key"] == class_key


@pytest.mark.parametrize("label", [0.0, 4.0, -1.0, 99.0])
def test_an_out_of_range_label_is_rejected(prepare, tmp_path, label):
    with pytest.raises(prepare.RecordRejected, match="not in"):
        prepare.read_record(write_mat(tmp_path / "bad.mat", label=label))


@pytest.mark.parametrize("field", ["label", "PID", "image", "tumorMask", "tumorBorder"])
def test_a_missing_field_is_rejected(prepare, tmp_path, field):
    with pytest.raises(prepare.RecordRejected, match=f"missing field '{field}'"):
        prepare.read_record(write_mat(tmp_path / "missing.mat", omit=field))


def test_a_corrupt_file_is_rejected_rather_than_crashing(prepare, tmp_path):
    with pytest.raises(prepare.RecordRejected, match="unreadable"):
        prepare.read_record(write_mat(tmp_path / "corrupt.mat", corrupt=True))


def test_an_empty_tumour_mask_is_rejected(prepare, tmp_path):
    with pytest.raises(prepare.RecordRejected, match="mask is empty"):
        prepare.read_record(write_mat(tmp_path / "empty.mat", mask_pixels=0))


def test_a_non_finite_image_is_rejected(prepare, tmp_path):
    image = np.full((512, 512), np.nan, dtype=np.float64)
    with pytest.raises(prepare.RecordRejected, match="non-finite"):
        prepare.read_record(write_mat(tmp_path / "nan.mat", image=image))


def test_identical_images_produce_an_identical_content_hash(prepare, tmp_path):
    image = np.random.default_rng(1).integers(0, 2000, (512, 512)).astype(np.int16)
    first = prepare.read_record(write_mat(tmp_path / "a.mat", image=image))
    second = prepare.read_record(write_mat(tmp_path / "b.mat", image=image, pid="999"))
    # The de-duplication step in prepare_dataset keys on exactly this digest.
    assert first["image_sha256"] == second["image_sha256"]

    different = prepare.read_record(
        write_mat(
            tmp_path / "c.mat",
            image=np.random.default_rng(2).integers(0, 2000, (512, 512)).astype(np.int16),
        )
    )
    assert different["image_sha256"] != first["image_sha256"]


# ── The written cache, when this machine has one ─────────────────────────────

prepared_manifest = pytest.mark.skipif(
    not (PREPARED_DIR / "manifest.json").is_file(),
    reason="prepared dataset cache is not present on this machine",
)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((PREPARED_DIR / "manifest.json").read_text(encoding="utf-8"))


@prepared_manifest
def test_written_manifest_has_no_patient_in_two_splits(manifest):
    by_split: dict[str, set[str]] = defaultdict(set)
    for record in manifest["records"]:
        by_split[record["split"]].add(record["pid"])
    splitting.assert_no_patient_leakage({k: sorted(v) for k, v in by_split.items()})


@prepared_manifest
def test_written_manifest_has_no_duplicate_image_content(manifest):
    digests = [record["image_sha256"] for record in manifest["records"]]
    duplicates = [digest for digest, count in Counter(digests).items() if count > 1]
    assert not duplicates, f"{len(duplicates)} duplicated image(s) survived preparation"


@prepared_manifest
def test_written_manifest_covers_all_three_classes_in_all_three_splits(manifest):
    by_split: dict[str, set[str]] = defaultdict(set)
    for record in manifest["records"]:
        by_split[record["split"]].add(record["class_key"])
    for split in ("train", "val", "test"):
        assert by_split[split] == set(manifest["class_keys"]), (
            f"{split} is missing a class: {by_split[split]}"
        )


@prepared_manifest
def test_written_manifest_labels_are_all_in_range(manifest):
    for record in manifest["records"]:
        assert record["label"] in (1, 2, 3)
        assert record["class_key"] in manifest["class_keys"]
        assert record["tumour_pixels"] > 0


@prepared_manifest
def test_written_manifest_records_match_the_cached_arrays(manifest):
    images = np.load(PREPARED_DIR / "images.npy", mmap_mode="r")
    masks = np.load(PREPARED_DIR / "masks.npy", mmap_mode="r")
    assert images.shape[0] == masks.shape[0] == manifest["num_records"]
    assert len(manifest["records"]) == manifest["num_records"]
    assert {r["row"] for r in manifest["records"]} == set(range(manifest["num_records"]))
    # The recorded tumour-pixel count must be the mask that is actually stored.
    for record in manifest["records"][:25]:
        assert int(np.asarray(masks[record["row"]]).sum()) == record["tumour_pixels"]
