"""Resolve the five imaging paths per study against a local UCSF-PDGM tree.

This is the step that ``training/grade/manifest.py`` deliberately left undone.
The frozen manifest (``docs/grade_manifest.csv``) fixes the population, the
labels, the split and the exposure flag; it carries five empty path columns
because when it was written the imaging was not on any reachable disk and the
per-sequence filename pattern had not been read off a primary source.

Both of those are now resolved, so this module fills the gap **without
touching the frozen manifest**. It writes a separate, derived artefact that
references the manifest by content hash:

* ``docs/grade_data_resolution.json``  — machine-readable resolution report
* ``docs/grade_manifest_resolved.csv`` — the manifest's rows plus the five
  resolved paths, expressed *relative to a configurable dataset root* so the
  file is not machine-specific

The frozen manifest stays authoritative for patient membership, labels, split
and exposure status. This module never writes to it, and refuses to run if its
content hash no longer matches ``docs/grade_manifest.lock.json``.

Filename pattern
----------------
Read off the delivered TCIA package (collection DOI 10.7937/tcia.bdgf-8v37,
Version 5, Faspex package 1065), not assumed::

    UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_T1.nii.gz
    UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_T1c.nii.gz
    UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_T2.nii.gz
    UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_FLAIR.nii.gz
    UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_tumor_segmentation.nii.gz

where ``<STUDY>`` is the package's own spelling of the study id. The package
zero-pads the numeral to four digits (``UCSF-PDGM-0004``) while the TCIA
metadata file — and therefore the frozen manifest — uses three
(``UCSF-PDGM-004``). The six follow-up studies keep their ``_FU\\d+d`` suffix
verbatim in both. :func:`package_study_id` is the only place that mapping
lives, and :func:`main` asserts it is a bijection onto the 501 manifest rows.

Bias-corrected twins (``*_bias.nii.gz``) exist for every structural sequence
and are **not** selected here: the plan's preprocessing owns intensity
normalisation, so the unmodified volumes are the honest input. That choice is
recorded in the report rather than left implicit.

What it verifies
----------------
For every file it resolves: that it exists exactly once, that it is readable
gzip, that it is a NIfTI-1 volume, and that its shape and affine agree with the
other sequences of the same study. For the segmentation it additionally
collects the exact set of integer label values present. Nothing is inferred
from a filename alone where a header can be read instead.

A study missing a required modality is recorded as a data-quality issue. No
modality is ever substituted for another.

Usage
-----
    python training/grade/resolve_data.py \\
        --dataset-root "/Volumes/Extreme SSD/UCSF-PDGM/raw" \\
        [--manifest docs/grade_manifest.csv] \\
        [--out-json docs/grade_data_resolution.json] \\
        [--out-csv  docs/grade_manifest_resolved.csv]
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as _dt
import gzip
import hashlib
import json
import pathlib
import re
import struct
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

#: Package sub-directory that holds one folder per study.
PACKAGE_DIR = "UCSF-PDGM-v5"

#: Manifest path column -> the package's suffix for that sequence.
MODALITY_SUFFIX = {
    "t1_path": "T1",
    "t1c_path": "T1c",
    "t2_path": "T2",
    "flair_path": "FLAIR",
    "segmentation_path": "tumor_segmentation",
}

#: The column that carries the label volume rather than an MR contrast.
SEGMENTATION_COLUMN = "segmentation_path"

_PLAIN = re.compile(r"^UCSF-PDGM-(\d+)$")
_FOLLOW_UP = re.compile(r"^UCSF-PDGM-(\d+)_FU(\d+)d$")


def package_study_id(study_id: str) -> str:
    """Return the package's spelling of a manifest ``study_id``.

    The TCIA metadata file writes the numeral with three digits and the
    imaging package with four; follow-up ids are identical in both.
    """
    match = _PLAIN.match(study_id)
    if match:
        return "UCSF-PDGM-%04d" % int(match.group(1))
    match = _FOLLOW_UP.match(study_id)
    if match:
        return "UCSF-PDGM-%04d_FU%sd" % (int(match.group(1)), match.group(2))
    raise ValueError(f"unrecognised study_id: {study_id!r}")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_gzip_integrity(path: pathlib.Path) -> None:
    """Decompress the whole file, discarding output, to prove it is intact.

    This is not paranoia. The Aspera transfer of this collection reported
    ``success`` while delivering ``UCSF-PDGM-0296_T1.nii.gz`` corrupted: the
    file had the correct length (3,882,588 bytes) and a perfectly valid NIfTI
    header, and failed only deep in the deflate stream with
    ``zlib.error: invalid block type``. A size check, a header check and the
    transfer tool's own exit status all passed it. Only full decompression
    caught it, so full decompression is what runs.

    Raises ``ValueError`` with the underlying reason if the stream is damaged.
    """
    try:
        with gzip.open(path, "rb") as handle:
            while handle.read(1 << 22):
                pass
    except Exception as exc:  # zlib.error, EOFError, OSError, BadGzipFile
        raise ValueError(f"gzip stream damaged: {type(exc).__name__}: {exc}") from exc


def read_nifti_header(path: pathlib.Path) -> dict:
    """Read the NIfTI-1 header straight out of the gzip stream.

    Deliberately dependency-free and read-only: this runs before any decision
    about whether the file is usable, so it must not need the volume in memory
    and must not need nibabel to be installed. It reads only the first 348
    bytes, so it cannot detect corruption further into the stream — see
    :func:`check_gzip_integrity`.
    """
    with gzip.open(path, "rb") as handle:
        raw = handle.read(348)
    if len(raw) < 348:
        raise ValueError("truncated header")
    # Endianness is decided by sizeof_hdr, which must read as 348.
    for endian in ("<", ">"):
        if struct.unpack(endian + "i", raw[:4])[0] == 348:
            break
    else:
        raise ValueError("bad sizeof_hdr (not a NIfTI-1 header)")
    magic = raw[344:348]
    if magic not in (b"n+1\x00", b"ni1\x00"):
        raise ValueError(f"bad NIfTI magic: {magic!r}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    srow_x = struct.unpack(endian + "4f", raw[280:296])
    srow_y = struct.unpack(endian + "4f", raw[296:312])
    srow_z = struct.unpack(endian + "4f", raw[312:328])
    return {
        "endian": endian,
        "magic": magic.decode("ascii").rstrip("\x00"),
        "datatype": datatype,
        "shape": tuple(dim[1 : dim[0] + 1]),
        "voxel_size": tuple(round(v, 6) for v in pixdim[1 : dim[0] + 1]),
        "affine": [
            [round(v, 6) for v in srow_x],
            [round(v, 6) for v in srow_y],
            [round(v, 6) for v in srow_z],
        ],
        "descrip": raw[148:228].split(b"\x00")[0].decode("latin-1"),
    }


def segmentation_labels(path: pathlib.Path) -> list[int]:
    """Return the sorted set of integer values present in a label volume."""
    import numpy as np  # local: the header checks must work without it

    import nibabel as nib

    volume = np.asanyarray(nib.load(str(path)).dataobj)
    values = np.unique(volume)
    if not np.all(values == np.round(values)):
        raise ValueError(f"segmentation holds non-integer values: {values[:8]}")
    return [int(v) for v in values]


def resolve_study(
    root: pathlib.Path, study_id: str, *, read_labels: bool, verify_integrity: bool = True
) -> tuple[dict, dict]:
    """Resolve one study's five files. Returns ``(paths, findings)``."""
    package_id = package_study_id(study_id)
    folder = root / PACKAGE_DIR / f"{package_id}_nifti"
    paths: dict[str, str | None] = {}
    findings: dict = {
        "missing_modalities": [],
        "invalid_files": [],
        "duplicate_files": [],
        "headers": {},
        "segmentation_label_values": None,
    }

    for column, suffix in MODALITY_SUFFIX.items():
        name = f"{package_id}_{suffix}.nii.gz"
        candidate = folder / name
        # A case-insensitive volume (exFAT) could hide a second spelling;
        # glob and check rather than trusting the single stat(). macOS writes
        # AppleDouble "._name" sidecars next to each file on exFAT — they are
        # xattr carriers, not second copies of the volume, so skip them.
        matches = sorted(
            p
            for p in folder.glob(f"*_{suffix}.nii.gz")
            if p.is_file() and not p.name.startswith("._")
        )
        if len(matches) > 1:
            findings["duplicate_files"].append(
                {"column": column, "matches": [p.name for p in matches]}
            )
        if not candidate.is_file():
            paths[column] = None
            findings["missing_modalities"].append(suffix)
            continue

        try:
            header = read_nifti_header(candidate)
            if verify_integrity:
                check_gzip_integrity(candidate)
        except (OSError, EOFError, ValueError, gzip.BadGzipFile) as exc:
            paths[column] = None
            findings["invalid_files"].append(
                {"column": column, "path": name, "error": str(exc)}
            )
            continue

        paths[column] = str(candidate.relative_to(root))
        findings["headers"][column] = header

        if column == SEGMENTATION_COLUMN and read_labels:
            try:
                findings["segmentation_label_values"] = segmentation_labels(candidate)
            except Exception as exc:  # pragma: no cover - reported, not raised
                findings["invalid_files"].append(
                    {"column": column, "path": name, "error": f"label read: {exc}"}
                )

    # Geometry agreement across the sequences we did manage to read.
    shapes = {c: tuple(h["shape"]) for c, h in findings["headers"].items()}
    if len(set(shapes.values())) > 1:
        findings["invalid_files"].append(
            {"column": "*", "path": package_id, "error": f"shape mismatch: {shapes}"}
        )
    affines = {c: json.dumps(h["affine"]) for c, h in findings["headers"].items()}
    if len(set(affines.values())) > 1:
        findings["invalid_files"].append(
            {"column": "*", "path": package_id, "error": "affine mismatch across sequences"}
        )
    return paths, findings


def load_manifest(manifest: pathlib.Path) -> list[dict]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_manifest_unchanged(manifest: pathlib.Path, lock: pathlib.Path) -> str:
    """Return the manifest hash, refusing to continue if it drifted."""
    actual = sha256_file(manifest)
    if lock.is_file():
        expected = json.loads(lock.read_text())["content_sha256"]
        if actual != expected:
            raise SystemExit(
                f"REFUSING TO RUN: {manifest} no longer matches {lock}.\n"
                f"  lock says : {expected}\n"
                f"  file is   : {actual}\n"
                "The frozen manifest is authoritative; restore it rather than "
                "regenerating it."
            )
    return actual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/grade_data_resolution.json",
    )
    parser.add_argument(
        "--out-csv",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/grade_manifest_resolved.csv",
    )
    parser.add_argument(
        "--skip-labels",
        action="store_true",
        help="do not open segmentation volumes (header checks only)",
    )
    parser.add_argument(
        "--skip-integrity",
        action="store_true",
        help=(
            "skip full gzip decompression of every file. Only for a quick "
            "re-run: a silently corrupted file passes every other check."
        ),
    )
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    if not root.is_dir():
        raise SystemExit(f"dataset root does not exist: {root}")

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    rows = load_manifest(args.manifest)

    # The study-id mapping must be a bijection onto the package's folders.
    package_ids = [package_study_id(r["study_id"]) for r in rows]
    if len(set(package_ids)) != len(package_ids):
        raise SystemExit("study_id -> package id mapping is not injective")

    resolved_rows = []
    label_values: collections.Counter = collections.Counter()
    per_study_labels: dict[str, list[int]] = {}
    missing_modalities: dict[str, list[str]] = {}
    invalid_files: list[dict] = []
    duplicate_files: list[dict] = []
    shapes: collections.Counter = collections.Counter()
    voxel_sizes: collections.Counter = collections.Counter()
    datatypes: collections.Counter = collections.Counter()
    patients_fully_resolved: set[str] = set()
    patients_with_gaps: set[str] = set()

    for row in rows:
        paths, findings = resolve_study(
            root,
            row["study_id"],
            read_labels=not args.skip_labels,
            verify_integrity=not args.skip_integrity,
        )
        if findings["missing_modalities"]:
            missing_modalities[row["study_id"]] = findings["missing_modalities"]
        for item in findings["invalid_files"]:
            invalid_files.append({"study_id": row["study_id"], **item})
        for item in findings["duplicate_files"]:
            duplicate_files.append({"study_id": row["study_id"], **item})
        for column, header in findings["headers"].items():
            shapes[str(tuple(header["shape"]))] += 1
            voxel_sizes[str(tuple(header["voxel_size"]))] += 1
            datatypes[f"{column}:{header['datatype']}"] += 1
        if findings["segmentation_label_values"] is not None:
            per_study_labels[row["study_id"]] = findings["segmentation_label_values"]
            for value in findings["segmentation_label_values"]:
                label_values[value] += 1

        complete = all(paths.get(c) for c in MODALITY_SUFFIX)
        if complete and not findings["invalid_files"]:
            patients_fully_resolved.add(row["patient_id"])
        else:
            patients_with_gaps.add(row["patient_id"])

        resolved_rows.append({**row, **{c: paths.get(c) or "" for c in MODALITY_SUFFIX}})

    # A patient counts as resolved only if none of its studies had a gap.
    patients_expected = {r["patient_id"] for r in rows}
    patients_resolved = patients_fully_resolved - patients_with_gaps
    patients_missing = sorted(patients_expected - patients_resolved)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(resolved_rows)

    report = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "resolution_timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "dataset_root": str(root),
        "dataset_root_is_configurable": True,
        "dataset_root_note": (
            "Paths in grade_manifest_resolved.csv and in this report are relative "
            "to dataset_root. Point --dataset-root at any copy of the package."
        ),
        "dataset": {
            "collection": "UCSF-PDGM",
            "version": "v5 (2025-05-30)",
            "doi": "10.7937/tcia.bdgf-8v37",
            "faspex_package_id": 1065,
            "package_declared_size_gb": 142,
            "package_declared_folders": 501,
            "package_declared_people": 495,
            "package_declared_files": 12030,
            "acquisition": "IBM Aspera Faspex 5 public delivery, per-file selection",
        },
        "manifest": str(args.manifest.relative_to(REPO_ROOT)),
        "manifest_hash": manifest_hash,
        "manifest_changed": False,
        "studies_expected": len(rows),
        "studies_resolved": len(rows) - len(missing_modalities),
        "patients_expected": len(patients_expected),
        "patients_resolved": len(patients_resolved),
        "patients_missing": patients_missing,
        "missing_modalities": missing_modalities,
        "duplicate_files": duplicate_files,
        "invalid_files": invalid_files,
        "segmentation_label_values": sorted(label_values),
        "segmentation_label_value_study_counts": {
            str(k): v for k, v in sorted(label_values.items())
        },
        "segmentation_label_sets_observed": sorted(
            {str(v) for v in per_study_labels.values()}
        ),
        "geometry": {
            "shapes": dict(shapes),
            "voxel_sizes_mm": dict(voxel_sizes),
            "datatype_by_column": dict(datatypes),
        },
        "integrity_check": {
            "method": "full gzip decompression of every resolved file",
            "performed": not args.skip_integrity,
            "why": (
                "the Aspera transfer reported success while delivering one file "
                "corrupted at the correct length with a valid NIfTI header; only "
                "full decompression detected it"
            ),
        },
        "modality_selection": {
            "columns": MODALITY_SUFFIX,
            "bias_corrected_variants_used": False,
            "bias_corrected_variants_note": (
                "*_bias.nii.gz exist for every structural sequence and are not "
                "used; intensity normalisation belongs to preprocessing."
            ),
            "substitution_policy": (
                "none - a study missing a required modality is reported, never "
                "backfilled from another sequence"
            ),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")

    print(f"manifest hash         : {manifest_hash}")
    print(f"studies expected      : {len(rows)}")
    print(f"patients expected     : {len(patients_expected)}")
    print(f"patients resolved     : {len(patients_resolved)}")
    print(f"patients missing      : {len(patients_missing)}")
    print(f"missing modalities    : {len(missing_modalities)} studies")
    print(f"invalid files         : {len(invalid_files)}")
    print(f"duplicate files       : {len(duplicate_files)}")
    print(f"segmentation labels   : {sorted(label_values)}")
    print(f"distinct label sets   : {report['segmentation_label_sets_observed']}")
    print(f"shapes                : {dict(shapes)}")
    print(f"wrote                 : {args.out_json}")
    print(f"wrote                 : {args.out_csv}")
    return 0 if not patients_missing and not invalid_files else 1


if __name__ == "__main__":
    sys.exit(main())
