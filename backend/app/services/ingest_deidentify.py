"""Ingest de-identification profile for NIfTI volumes stored on a case.

`ingest-nifti-v1` is applied when a study volume is written, not when a
packet is rendered. Packet profile `packet-v1` is a separate presentation
step. Seeing that profile on a document does not mean this one ran.

This is de-identification, not anonymisation. The profile does not claim
that every identifier has been removed. It does not claim HIPAA Safe Harbor,
Expert Determination, GDPR compliance, or any other regulatory certification.

What it changes is limited to identifier-bearing header bytes, NIfTI
extension payloads, unstructured bytes between the header and the voxels,
and the gzip wrapper (so an original filename stored in the gzip header is
not kept). Voxel values, dimensions, spacing, affine, orientation, datatype,
and voxel order are not modified.

A NIfTI extension payload is cleared without being interpreted. DICOM
ingest, DICOM private tags, DICOMweb, and clinical preprocessing are item 20
and are not implemented here. A future DICOM profile would be a new profile
identifier, not a silent change to this one.

Item 15 reference volumes are not rewritten. That path stores the submitted
bytes unchanged. It is documented as a boundary, not as a second policy for
the four-modality study upload.
"""

from __future__ import annotations

import gzip
import json
import os
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.core.constants import ALL_MODALITIES, ErrorCode
from app.core.errors import AppError
from app.schemas.deidentification import (
    IngestDeidentificationView,
    IngestFileView,
    IngestProfileDocument,
    ProfileField,
    ProfileRejection,
)

PROFILE_ID = "ingest-nifti-v1"
PROFILE_VERSION = "1"
PROFILE_LABEL = f"{PROFILE_ID} version {PROFILE_VERSION}"

# In-application inventory. The §7.13 sentence points here. The path has no
# filename extension, so a packet that must not contain an upload name can
# still carry it.
INVENTORY_PATH = "/app/deidentification/ingest-nifti-v1"

# target.md §7.13. The em dash is part of the specified wording.
DISCLAIMER_TEMPLATE = (
    "De-identification profile {profile} removed the identifiers listed in {link}. "
    "This is de-identification, not anonymisation: residual identifiability from "
    "image content — facial structure in particular — and from dates and rare "
    "findings is not eliminated. Do not treat the output as anonymous data."
)

UNSAFE_DETAIL = (
    "This NIfTI contains metadata the ingest profile cannot process safely. "
    "The upload was not stored. Metadata requires review."
)

NOT_RECORDED_STATEMENT = "No ingest profile recorded."
NOT_RECORDED_NOTE = (
    "No ingest profile is recorded for this case. Packet profile packet-v1 "
    "sanitizes this document at presentation. That presentation step does "
    "not establish that the source NIfTI was de-identified at ingestion."
)
APPLIED_STATEMENT = "De-identification applied."
APPLIED_NOTE = (
    "Ingest de-identification and packet presentation are separate. "
    f"Profile {PROFILE_LABEL} was applied to stored NIfTI volumes at ingest. "
    "Profile packet-v1 sanitizes this document at presentation. Packet "
    "sanitization does not prove that the source NIfTI was de-identified "
    "at ingestion."
)

# Text fields the profile sets to NUL. Order is the inventory order.
_NIFTI1_TEXT: tuple[tuple[str, int, int], ...] = (
    ("data_type", 4, 10),
    ("db_name", 14, 18),
    ("descrip", 148, 80),
    ("aux_file", 228, 24),
    ("intent_name", 328, 16),
)
_NIFTI2_TEXT: tuple[tuple[str, int, int], ...] = (
    ("descrip", 240, 80),
    ("aux_file", 320, 24),
    ("intent_name", 508, 16),
    ("unused_str", 525, 15),
)
_NIFTI1_HEADER = 348
_NIFTI2_HEADER = 540

# Ranges that must be byte-identical after the profile runs.
_NIFTI1_KEPT: tuple[tuple[int, int], ...] = (
    (0, 4),
    (32, 148),
    (252, 328),
    (344, 348),
)
_NIFTI2_KEPT: tuple[tuple[int, int], ...] = (
    (0, 240),
    (344, 508),
    (524, 525),
)

CATEGORY_ORDER: tuple[str, ...] = (
    "data_type",
    "db_name",
    "descrip",
    "aux_file",
    "intent_name",
    "unused_str",
    "extension_payload",
    "pre_voxel_gap",
)
_TEXT_FIELDS = frozenset(CATEGORY_ORDER) - {"extension_payload", "pre_voxel_gap"}
_NIFTI1_CATEGORIES = frozenset(name for name, _, _ in _NIFTI1_TEXT)
_NIFTI2_CATEGORIES = frozenset(name for name, _, _ in _NIFTI2_TEXT)

RETAINED_FIELDS: tuple[tuple[str, str], ...] = (
    ("dim", "Volume dimensions. Changing them would change the image grid."),
    ("datatype", "Voxel datatype. Changing it would reinterpret the same bytes."),
    ("bitpix", "Bits per voxel. Required to locate the end of the voxel array."),
    ("pixdim", "Voxel spacing. Required to keep measurements on the stored grid."),
    ("xyzt_units", "Spatial and temporal unit codes for the spacing."),
    ("qform_code", "Marks whether the quaternion form is present."),
    ("sform_code", "Marks whether the srow affine is present."),
    ("quaternion", "Orientation stored in the qform. Not a patient identifier."),
    ("qoffset", "Translation stored in the qform."),
    ("srow", "The sform affine. Spatial geometry of the volume."),
    ("scl_slope", "Stored display scale. Changing it would change interpreted values."),
    ("scl_inter", "Stored display intercept. Same reason as scl_slope."),
    ("cal_min", "Calibration minimum stored in the header."),
    ("cal_max", "Calibration maximum stored in the header."),
    ("slice_timing", "Slice start, end, code, and duration. Acquisition timing, not a calendar date."),
    ("toffset", "Time-axis offset of the first volume. Not a calendar date, and not rewritten."),
    ("intent_code", "Numeric NIfTI intent code. The free-text intent name is cleared separately."),
    ("intent_parameters", "Numeric intent parameters. Not free text."),
    ("vox_offset", "Byte offset of the voxel array. Moving it would detach the voxels from the header."),
    ("magic", "NIfTI version magic. Required to recognise the file."),
    ("endianness", "Byte order of the header. Required to read every other field."),
    ("voxel_data", "The MRI samples. This profile does not alter image content."),
)

RESIDUAL_LIMITATIONS: tuple[str, ...] = (
    "Image content is unchanged. Facial structure and other anatomy can remain identifying.",
    "Dates and rare findings are not removed by this profile.",
    "A subject label, a treatment note, or a pathology line is user-entered text. "
    "This profile does not edit those records. Packet profile packet-v1 may omit "
    "or scrub some of that text when a packet is assembled.",
    "This is de-identification, not anonymisation. Do not treat the output as anonymous data.",
)

_REJECTED: tuple[tuple[str, str], ...] = (
    (
        "malformed_extension",
        "An extension block whose size is not a positive multiple of 16, or which "
        "overruns the voxel offset, is rejected. The upload is not stored.",
    ),
    (
        "extender_reserved",
        "Non-zero reserved bytes in the 4-byte extension flag are rejected. "
        "They are not a field this profile can interpret.",
    ),
    (
        "trailing_bytes",
        "Bytes after the voxel array are rejected. They are not part of the "
        "image and are not a field this profile silently keeps.",
    ),
    (
        "unsupported_bitpix",
        "A bit depth that is not a positive multiple of 8 is rejected, because "
        "the voxel-array length cannot be checked.",
    ),
)


class _NotNifti(Exception):
    """The bytes are not a NIfTI-1 or NIfTI-2 this profile can read."""


class _UnsafeMetadata(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class IngestRejected(AppError):
    """A NIfTI the profile will not store. `reason` is a fixed code, not header text."""

    def __init__(self, reason: str) -> None:
        super().__init__(ErrorCode.METADATA_REQUIRES_REVIEW, UNSAFE_DETAIL, 422)
        self.reason = reason


@dataclass(frozen=True)
class FileOutcome:
    nifti_version: int
    gzip_wrapped: bool
    fields_cleared: tuple[str, ...]
    extension_ecodes_cleared: tuple[int, ...]
    pre_voxel_gap_cleared: bool


def disclaimer_text() -> str:
    """§7.13 with this profile and its inventory path filled in."""
    return DISCLAIMER_TEMPLATE.format(profile=PROFILE_LABEL, link=INVENTORY_PATH)


def profile_document() -> IngestProfileDocument:
    removed = [
        ProfileField(
            field="data_type",
            where="NIfTI-1, 10 bytes at offset 4",
            action="Set to NUL bytes. Previous contents are not stored.",
        ),
        ProfileField(
            field="db_name",
            where="NIfTI-1, 18 bytes at offset 14",
            action="Set to NUL bytes. Previous contents are not stored.",
        ),
        ProfileField(
            field="descrip",
            where="NIfTI-1 at offset 148 and NIfTI-2 at offset 240, 80 bytes",
            action="Set to NUL bytes. Previous contents are not stored.",
        ),
        ProfileField(
            field="aux_file",
            where="NIfTI-1 at offset 228 and NIfTI-2 at offset 320, 24 bytes",
            action="Set to NUL bytes. Previous contents are not stored.",
        ),
        ProfileField(
            field="intent_name",
            where="NIfTI-1 at offset 328 and NIfTI-2 at offset 508, 16 bytes",
            action="Set to NUL bytes. Previous contents are not stored.",
        ),
        ProfileField(
            field="unused_str",
            where="NIfTI-2, 15 bytes at offset 525",
            action="Set to NUL bytes. Previous contents are not stored.",
        ),
        ProfileField(
            field="extension_payload",
            where="NIfTI extension edata, after a well-formed esize and ecode",
            action=(
                "Set to NUL bytes. esize and ecode are kept so the voxel offset "
                "does not move. The payload is not parsed. A DICOM object inside "
                "an extension is cleared as bytes, not read as DICOM."
            ),
        ),
        ProfileField(
            field="pre_voxel_gap",
            where="Unstructured non-zero bytes between the header and the voxel array",
            action="Set to NUL bytes when they are not a well-formed extension list.",
        ),
        ProfileField(
            field="gzip_wrapper",
            where="gzip header of a .nii.gz upload",
            action=(
                "The stored object is recompressed with an empty gzip header. "
                "An original filename, comment, or extra field in the uploaded "
                "gzip header is not kept. The uncompressed voxel bytes are unchanged."
            ),
        ),
    ]
    retained = [
        ProfileField(field=name, where="NIfTI-1 and NIfTI-2 fixed header, or the voxel array", action=reason)
        for name, reason in RETAINED_FIELDS
    ]
    rejected = [ProfileRejection(condition=name, behavior=behavior) for name, behavior in _REJECTED]
    return IngestProfileDocument(
        profile_id=PROFILE_ID,
        profile_version=PROFILE_VERSION,
        label=PROFILE_LABEL,
        inventory_path=INVENTORY_PATH,
        disclaimer=disclaimer_text(),
        description=(
            "One profile for NIfTI study upload. It clears the text-bearing header "
            "fields and well-formed extension payloads, and it refuses a file whose "
            "extra metadata it cannot check. It does not change the image."
        ),
        removed=removed,
        retained=retained,
        rejected=rejected,
        residual_limitations=list(RESIDUAL_LIMITATIONS),
        historical_cases=(
            "A case whose ingest record is empty is reported as not_recorded. "
            "No profile id, version, or timestamp is invented for it, and the "
            "§7.13 sentence is not shown."
        ),
        filename_handling=(
            "The client filename is not stored and is not returned. The file is "
            "kept under the modality name inside the case directory. A gzip "
            "original filename is dropped when the container is recompressed. "
            "Path components in the upload name are not used as a storage path."
        ),
        reference_volumes=(
            "Item 15 reference volumes stay the submitted bytes. This profile "
            "does not rewrite them. An identifier in a reference-volume header "
            "is a known limit of that separate contract, not a second ingest policy."
        ),
        packet_distinction=(
            "packet-v1 sanitizes the tumor board document at presentation. "
            "ingest-nifti-v1 rewrites the stored NIfTI at upload. One does not "
            "stand in for the other."
        ),
        out_of_scope=[
            "DICOM ingest",
            "DICOM private-tag processing",
            "DICOMweb",
            "Clinical preprocessing",
            "Resampling, registration, or intensity normalisation",
        ],
    )


def not_recorded_view() -> IngestDeidentificationView:
    return IngestDeidentificationView()


def view_from_stored(raw: str | None) -> IngestDeidentificationView:
    """Build the public view. Unreadable or foreign JSON stays not_recorded."""
    parsed = _parse_stored(raw)
    if parsed is None:
        return not_recorded_view()
    return _applied_view(parsed)


def merge_file_provenance(
    existing: str | None,
    slot: str,
    outcome: FileOutcome,
    applied_at: datetime,
) -> str:
    """Return the case JSON after one accepted volume. Values are categories, not contents."""
    if slot not in ALL_MODALITIES:
        raise ValueError("slot")
    previous = _parse_stored(existing)
    files: list[dict[str, object]] = []
    if previous is not None:
        files = [row for row in previous["files"] if row["slot"] != slot]
    files.append(
        {
            "slot": slot,
            "nifti_version": outcome.nifti_version,
            "fields_cleared": list(outcome.fields_cleared),
            "extension_ecodes_cleared": list(outcome.extension_ecodes_cleared),
            "pre_voxel_gap_cleared": outcome.pre_voxel_gap_cleared,
        }
    )
    files.sort(key=lambda row: ALL_MODALITIES.index(str(row["slot"])))
    stamp = applied_at if applied_at.tzinfo is not None else applied_at.replace(tzinfo=timezone.utc)
    document = {
        "profile_id": PROFILE_ID,
        "profile_version": PROFILE_VERSION,
        "status": "applied",
        "applied_at": stamp.isoformat(),
        "passed": True,
        "unsupported_fields": [],
        "files": files,
    }
    return json.dumps(document, separators=(",", ":"), sort_keys=True)


def apply_stored_nifti(path: Path) -> FileOutcome:
    """Rewrite `path` in place. On rejection the caller deletes the upload."""
    try:
        original = path.read_bytes()
    except OSError:
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "The file could not be stored.",
            status_code=500,
        ) from None
    try:
        rewritten, outcome = transform_nifti_bytes(original)
    except _NotNifti:
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "The file could not be parsed as NIfTI.",
            status_code=422,
        ) from None
    except _UnsafeMetadata as exc:
        raise IngestRejected(exc.reason) from None
    if rewritten == original:
        return outcome
    temporary = path.with_name(path.name + ".deidtmp")
    try:
        temporary.write_bytes(rewritten)
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "The file could not be stored.",
            status_code=500,
        ) from None
    return outcome


def transform_nifti_bytes(data: bytes) -> tuple[bytes, FileOutcome]:
    """Return de-identified container bytes and a value-free report.

    The same input produces the same output. Gzipped input is recompressed
    with a fixed header so an embedded filename does not survive.
    """
    gzip_wrapped = data.startswith(b"\x1f\x8b")
    if gzip_wrapped:
        try:
            raw = gzip.decompress(data)
        except (OSError, EOFError, gzip.BadGzipFile):
            raise _NotNifti from None
    else:
        raw = data
    rewritten, outcome = _transform_image(raw, gzip_wrapped=gzip_wrapped)
    if gzip_wrapped:
        container = gzip.compress(rewritten, mtime=0)
    else:
        container = rewritten
    return container, outcome


def _transform_image(raw: bytes, *, gzip_wrapped: bool) -> tuple[bytes, FileOutcome]:
    endian, version, extended = _identify(raw)
    header_size = _NIFTI1_HEADER if version == 1 else _NIFTI2_HEADER
    text_fields = _NIFTI1_TEXT if version == 1 else _NIFTI2_TEXT
    kept = _NIFTI1_KEPT if version == 1 else _NIFTI2_KEPT
    vox = _voxel_offset(raw, endian, version)
    nbytes = _voxel_nbytes(raw, endian, version)
    if vox < header_size or vox + nbytes > len(raw):
        raise _NotNifti
    if vox + nbytes != len(raw):
        raise _UnsafeMetadata("trailing_bytes")

    buf = bytearray(raw)
    cleared: list[str] = []
    for name, offset, length in text_fields:
        if any(buf[offset : offset + length]):
            cleared.append(name)
        buf[offset : offset + length] = b"\x00" * length

    ecodes, gap_cleared = _clear_pre_voxel(
        buf,
        endian=endian,
        header_size=header_size,
        vox=vox,
        extended=extended,
    )
    _assert_kept(raw, buf, kept, vox, vox + nbytes)
    outcome = FileOutcome(
        nifti_version=version,
        gzip_wrapped=gzip_wrapped,
        fields_cleared=tuple(cleared),
        extension_ecodes_cleared=tuple(sorted(set(ecodes))),
        pre_voxel_gap_cleared=gap_cleared,
    )
    return bytes(buf), outcome


def _identify(raw: bytes) -> tuple[str, int, bool]:
    if len(raw) < _NIFTI1_HEADER:
        raise _NotNifti
    little = struct.unpack_from("<i", raw, 0)[0]
    big = struct.unpack_from(">i", raw, 0)[0]
    if little == _NIFTI1_HEADER:
        endian, version = "<", 1
    elif big == _NIFTI1_HEADER:
        endian, version = ">", 1
    elif len(raw) >= _NIFTI2_HEADER and little == _NIFTI2_HEADER:
        endian, version = "<", 2
    elif len(raw) >= _NIFTI2_HEADER and big == _NIFTI2_HEADER:
        endian, version = ">", 2
    else:
        raise _NotNifti
    if version == 1:
        magic = raw[344:348]
        if magic not in (b"ni1\x00", b"n+1\x00"):
            raise _NotNifti
        return endian, version, magic == b"n+1\x00"
    magic = raw[4:8]
    if magic not in (b"ni2\x00", b"n+2\x00"):
        raise _NotNifti
    return endian, version, magic == b"n+2\x00"


def _voxel_offset(raw: bytes, endian: str, version: int) -> int:
    if version == 1:
        value = struct.unpack_from(endian + "f", raw, 108)[0]
        if value != value or value in (float("inf"), float("-inf")):
            raise _NotNifti
        if abs(value - round(value)) > 1e-3:
            raise _UnsafeMetadata("malformed_extension")
        return int(round(value))
    value = struct.unpack_from(endian + "q", raw, 168)[0]
    if value < 0:
        raise _NotNifti
    return int(value)


def _voxel_nbytes(raw: bytes, endian: str, version: int) -> int:
    if version == 1:
        dims = struct.unpack_from(endian + "8h", raw, 40)
        bitpix = struct.unpack_from(endian + "h", raw, 72)[0]
    else:
        dims = struct.unpack_from(endian + "8q", raw, 16)
        bitpix = struct.unpack_from(endian + "h", raw, 14)[0]
    ndim = int(dims[0])
    if ndim < 1 or ndim > 7:
        raise _NotNifti
    if bitpix <= 0 or bitpix % 8 != 0:
        raise _UnsafeMetadata("unsupported_bitpix")
    count = 1
    for index in range(1, ndim + 1):
        axis = int(dims[index])
        if axis <= 0:
            raise _NotNifti
        count *= axis
    return count * (bitpix // 8)


def _clear_pre_voxel(
    buf: bytearray,
    *,
    endian: str,
    header_size: int,
    vox: int,
    extended: bool,
) -> tuple[list[int], bool]:
    """Clear extension payloads or an unstructured gap. Return ecodes and whether a gap was cleared."""
    if not extended:
        return [], _zero_gap(buf, header_size, vox)
    if vox < header_size + 4:
        raise _UnsafeMetadata("short_extension_area")
    if bytes(buf[header_size + 1 : header_size + 4]) != b"\x00\x00\x00":
        raise _UnsafeMetadata("extender_reserved")
    flag = buf[header_size]
    if flag not in (0, 1):
        raise _UnsafeMetadata("extender_flag")
    if flag == 0:
        return [], _zero_gap(buf, header_size + 4, vox)
    ecodes: list[int] = []
    pos = header_size + 4
    if pos >= vox:
        raise _UnsafeMetadata("missing_extension")
    while pos < vox:
        if pos + 8 > vox:
            raise _UnsafeMetadata("malformed_extension")
        esize, ecode = struct.unpack_from(endian + "ii", buf, pos)
        if esize < 8 or esize % 16 != 0 or pos + esize > vox:
            raise _UnsafeMetadata("malformed_extension")
        payload_start = pos + 8
        if any(buf[payload_start : pos + esize]):
            buf[payload_start : pos + esize] = b"\x00" * (esize - 8)
        ecodes.append(int(ecode))
        pos += esize
    return ecodes, False


def _zero_gap(buf: bytearray, start: int, end: int) -> bool:
    if start > end:
        raise _UnsafeMetadata("malformed_extension")
    if start == end:
        return False
    if not any(buf[start:end]):
        return False
    buf[start:end] = b"\x00" * (end - start)
    return True


def _assert_kept(
    before: bytes,
    after: bytearray,
    ranges: tuple[tuple[int, int], ...],
    vox_start: int,
    vox_end: int,
) -> None:
    for start, end in ranges:
        if before[start:end] != after[start:end]:
            raise _UnsafeMetadata("geometry_changed")
    if before[vox_start:vox_end] != after[vox_start:vox_end]:
        raise _UnsafeMetadata("voxel_integrity")


def _parse_stored(raw: str | None) -> dict[str, object] | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("profile_id") != PROFILE_ID or data.get("profile_version") != PROFILE_VERSION:
        return None
    if data.get("status") != "applied" or data.get("passed") is not True:
        return None
    files = data.get("files")
    if not isinstance(files, list) or not files:
        return None
    clean: list[dict[str, object]] = []
    for item in files:
        row = _parse_file(item)
        if row is None:
            continue
        clean.append(row)
    if not clean:
        return None
    return {
        "applied_at": _parse_timestamp(data.get("applied_at")),
        "files": clean,
    }


def _parse_file(item: object) -> dict[str, object] | None:
    if not isinstance(item, dict):
        return None
    slot = item.get("slot")
    version = item.get("nifti_version")
    if slot not in ALL_MODALITIES or version not in (1, 2):
        return None
    allowed = _NIFTI1_CATEGORIES if version == 1 else _NIFTI2_CATEGORIES
    fields = item.get("fields_cleared")
    if not isinstance(fields, list) or any(not isinstance(name, str) or name not in allowed for name in fields):
        return None
    ordered = [name for name in CATEGORY_ORDER if name in fields]
    ecodes = item.get("extension_ecodes_cleared")
    if not isinstance(ecodes, list):
        return None
    codes: list[int] = []
    for code in ecodes:
        if isinstance(code, bool) or not isinstance(code, int) or code < -32768 or code > 32767:
            return None
        codes.append(code)
    gap = item.get("pre_voxel_gap_cleared")
    if not isinstance(gap, bool):
        return None
    return {
        "slot": slot,
        "nifti_version": version,
        "fields_cleared": ordered,
        "extension_ecodes_cleared": sorted(set(codes)),
        "pre_voxel_gap_cleared": gap,
    }


def _parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed


def _applied_view(parsed: dict[str, object]) -> IngestDeidentificationView:
    files = parsed["files"]
    assert isinstance(files, list)
    versions = {int(row["nifti_version"]) for row in files}
    present: set[str] = set()
    if 1 in versions:
        present.update(_NIFTI1_CATEGORIES)
    if 2 in versions:
        present.update(_NIFTI2_CATEGORIES)
    if any(row["extension_ecodes_cleared"] for row in files):
        present.add("extension_payload")
    if any(row["pre_voxel_gap_cleared"] for row in files):
        present.add("pre_voxel_gap")
    views = [
        IngestFileView(
            slot=str(row["slot"]),
            nifti_version=1 if row["nifti_version"] == 1 else 2,
            fields_cleared=list(row["fields_cleared"]),
            extension_ecodes_cleared=list(row["extension_ecodes_cleared"]),
            pre_voxel_gap_cleared=bool(row["pre_voxel_gap_cleared"]),
        )
        for row in files
    ]
    return IngestDeidentificationView(
        recorded=True,
        profile_id=PROFILE_ID,
        profile_version=PROFILE_VERSION,
        status="applied",
        applied_at=parsed["applied_at"] if isinstance(parsed["applied_at"], datetime) else None,
        passed=True,
        categories_removed=[name for name in CATEGORY_ORDER if name in present],
        categories_retained=[name for name, _ in RETAINED_FIELDS],
        unsupported_fields=[],
        files=views,
        disclaimer=disclaimer_text(),
        statement=APPLIED_STATEMENT,
        packet_note=APPLIED_NOTE,
        residual_limitations=list(RESIDUAL_LIMITATIONS),
    )
