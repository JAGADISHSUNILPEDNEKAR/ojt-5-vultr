"""Parse one DICOM file into metadata and pixels.

Patient name, identifier, and birth date are not copied onto the result.
Callers learn only whether those elements were present, so a log of this
object cannot reprint them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from app.dicom.contract import (
    CORRUPT_DICOM,
    ENHANCED_MR_IMAGE_STORAGE_UID,
    MR_IMAGE_STORAGE_UID,
    NON_FINITE_PIXELS,
    SUPPORTED_TRANSFER_SYNTAXES,
    UNSUPPORTED_MULTIFRAME,
    UNSUPPORTED_SOP_CLASS,
    UNSUPPORTED_TRANSFER_SYNTAX,
)


@dataclass
class Instance:
    """One parsed DICOM object. Pixels are float32 after rescale, or absent."""

    source_sha256: str
    sop_instance_uid: str | None
    study_instance_uid: str | None
    series_instance_uid: str | None
    frame_of_reference_uid: str | None
    sop_class_uid: str | None
    transfer_syntax_uid: str | None
    dicom_modality: str | None
    rows: int | None
    columns: int | None
    pixel_spacing: tuple[float, float] | None
    slice_thickness: float | None
    image_position: tuple[float, float, float] | None
    image_orientation: tuple[float, float, float, float, float, float] | None
    instance_number: int | None
    series_number: int | None
    samples_per_pixel: int | None
    photometric: str | None
    bits_allocated: int | None
    pixel_representation: int | None
    number_of_frames: int | None
    image_type: tuple[str, ...]
    series_description: str | None
    protocol_name: str | None
    sequence_name: str | None
    scanning_sequence: str | None
    sequence_variant: str | None
    echo_time: float | None
    repetition_time: float | None
    inversion_time: float | None
    contrast_agent: str | None
    burned_in_annotation: str | None
    patient_name_present: bool
    patient_id_present: bool
    pixels: np.ndarray | None = None
    parse_error: str | None = None
    issues: list[str] = field(default_factory=list)


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _floats(value: object, count: int) -> tuple[float, ...] | None:
    if value is None:
        return None
    try:
        numbers = tuple(float(item) for item in value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if len(numbers) != count or not all(np.isfinite(number) for number in numbers):
        return None
    return numbers


def _uid(ds: object, name: str) -> str | None:
    value = getattr(ds, name, None)
    if value is None:
        return None
    text = str(value).strip().strip("\x00")
    return text or None


def parse_dicom(payload: bytes) -> Instance:
    """Parse ``payload``. A failure becomes ``parse_error`` and does not raise.

    The returned object never carries PatientName, PatientID, or PatientBirthDate.
    """
    digest = hashlib.sha256(payload).hexdigest()
    try:
        from pydicom import dcmread
        from pydicom.filebase import DicomBytesIO
    except Exception:
        return _failed(digest, CORRUPT_DICOM)

    try:
        ds = dcmread(DicomBytesIO(payload), force=False)
    except Exception:
        return _failed(digest, CORRUPT_DICOM)

    file_meta = getattr(ds, "file_meta", None)
    syntax = None
    if file_meta is not None:
        syntax = _uid(file_meta, "TransferSyntaxUID")
    if syntax is None:
        syntax = _uid(ds, "TransferSyntaxUID")

    image_type_raw = getattr(ds, "ImageType", None)
    if image_type_raw is None:
        image_type: tuple[str, ...] = ()
    else:
        image_type = tuple(str(item).strip() for item in image_type_raw if str(item).strip())

    frames = getattr(ds, "NumberOfFrames", None)
    try:
        frame_count = int(frames) if frames not in (None, "") else None
    except (TypeError, ValueError):
        frame_count = None

    instance = Instance(
        source_sha256=digest,
        sop_instance_uid=_uid(ds, "SOPInstanceUID"),
        study_instance_uid=_uid(ds, "StudyInstanceUID"),
        series_instance_uid=_uid(ds, "SeriesInstanceUID"),
        frame_of_reference_uid=_uid(ds, "FrameOfReferenceUID"),
        sop_class_uid=_uid(ds, "SOPClassUID"),
        transfer_syntax_uid=syntax,
        dicom_modality=_text(getattr(ds, "Modality", None)),
        rows=_int(getattr(ds, "Rows", None)),
        columns=_int(getattr(ds, "Columns", None)),
        pixel_spacing=_pair(getattr(ds, "PixelSpacing", None)),
        slice_thickness=_float(getattr(ds, "SliceThickness", None)),
        image_position=_triple(getattr(ds, "ImagePositionPatient", None)),
        image_orientation=_orientation(getattr(ds, "ImageOrientationPatient", None)),
        instance_number=_int(getattr(ds, "InstanceNumber", None)),
        series_number=_int(getattr(ds, "SeriesNumber", None)),
        samples_per_pixel=_int(getattr(ds, "SamplesPerPixel", None)),
        photometric=_text(getattr(ds, "PhotometricInterpretation", None)),
        bits_allocated=_int(getattr(ds, "BitsAllocated", None)),
        pixel_representation=_int(getattr(ds, "PixelRepresentation", None)),
        number_of_frames=frame_count,
        image_type=image_type,
        series_description=_text(getattr(ds, "SeriesDescription", None)),
        protocol_name=_text(getattr(ds, "ProtocolName", None)),
        sequence_name=_text(getattr(ds, "SequenceName", None)),
        scanning_sequence=_text(getattr(ds, "ScanningSequence", None)),
        sequence_variant=_text(getattr(ds, "SequenceVariant", None)),
        echo_time=_float(getattr(ds, "EchoTime", None)),
        repetition_time=_float(getattr(ds, "RepetitionTime", None)),
        inversion_time=_float(getattr(ds, "InversionTime", None)),
        contrast_agent=_text(getattr(ds, "ContrastBolusAgent", None)),
        burned_in_annotation=_text(getattr(ds, "BurnedInAnnotation", None)),
        patient_name_present=getattr(ds, "PatientName", None) not in (None, ""),
        patient_id_present=getattr(ds, "PatientID", None) not in (None, ""),
    )
    _classify_object(instance)
    if instance.parse_error is None and not instance.issues:
        _decode_pixels(ds, instance)
    return instance


def _failed(digest: str, code: str) -> Instance:
    return Instance(
        source_sha256=digest,
        sop_instance_uid=None,
        study_instance_uid=None,
        series_instance_uid=None,
        frame_of_reference_uid=None,
        sop_class_uid=None,
        transfer_syntax_uid=None,
        dicom_modality=None,
        rows=None,
        columns=None,
        pixel_spacing=None,
        slice_thickness=None,
        image_position=None,
        image_orientation=None,
        instance_number=None,
        series_number=None,
        samples_per_pixel=None,
        photometric=None,
        bits_allocated=None,
        pixel_representation=None,
        number_of_frames=None,
        image_type=(),
        series_description=None,
        protocol_name=None,
        sequence_name=None,
        scanning_sequence=None,
        sequence_variant=None,
        echo_time=None,
        repetition_time=None,
        inversion_time=None,
        contrast_agent=None,
        burned_in_annotation=None,
        patient_name_present=False,
        patient_id_present=False,
        parse_error=code,
        issues=[code],
    )


def _int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _pair(value: object) -> tuple[float, float] | None:
    numbers = _floats(value, 2)
    if numbers is None:
        return None
    return (numbers[0], numbers[1])


def _triple(value: object) -> tuple[float, float, float] | None:
    numbers = _floats(value, 3)
    if numbers is None:
        return None
    return (numbers[0], numbers[1], numbers[2])


def _orientation(value: object) -> tuple[float, float, float, float, float, float] | None:
    numbers = _floats(value, 6)
    if numbers is None:
        return None
    return (
        numbers[0],
        numbers[1],
        numbers[2],
        numbers[3],
        numbers[4],
        numbers[5],
    )


def _classify_object(instance: Instance) -> None:
    if instance.sop_class_uid == ENHANCED_MR_IMAGE_STORAGE_UID:
        instance.issues.append(UNSUPPORTED_MULTIFRAME)
        instance.parse_error = UNSUPPORTED_MULTIFRAME
        return
    if instance.sop_class_uid != MR_IMAGE_STORAGE_UID:
        instance.issues.append(UNSUPPORTED_SOP_CLASS)
        instance.parse_error = UNSUPPORTED_SOP_CLASS
        return
    if instance.number_of_frames is not None and instance.number_of_frames != 1:
        instance.issues.append(UNSUPPORTED_MULTIFRAME)
        instance.parse_error = UNSUPPORTED_MULTIFRAME
        return
    if instance.transfer_syntax_uid not in SUPPORTED_TRANSFER_SYNTAXES:
        instance.issues.append(UNSUPPORTED_TRANSFER_SYNTAX)
        instance.parse_error = UNSUPPORTED_TRANSFER_SYNTAX
        return
    if (instance.dicom_modality or "").upper() != "MR":
        instance.issues.append(UNSUPPORTED_SOP_CLASS)
        instance.parse_error = UNSUPPORTED_SOP_CLASS


def _decode_pixels(ds: object, instance: Instance) -> None:
    try:
        raw = np.asarray(ds.pixel_array)  # type: ignore[attr-defined]
    except Exception:
        instance.issues.append(CORRUPT_DICOM)
        instance.parse_error = CORRUPT_DICOM
        return
    if raw.ndim != 2:
        instance.issues.append(UNSUPPORTED_MULTIFRAME if raw.ndim > 2 else INVALID_SHAPE)
        instance.parse_error = UNSUPPORTED_MULTIFRAME if raw.ndim > 2 else CORRUPT_DICOM
        return
    slope = _float(getattr(ds, "RescaleSlope", None))
    intercept = _float(getattr(ds, "RescaleIntercept", None))
    if slope is None:
        slope = 1.0
    if intercept is None:
        intercept = 0.0
    values = raw.astype(np.float32) * np.float32(slope) + np.float32(intercept)
    if instance.photometric == "MONOCHROME1":
        stored = instance.bits_allocated or 16
        limit = float((1 << min(stored, 16)) - 1)
        values = np.float32(limit) - values
    elif instance.photometric not in (None, "MONOCHROME2"):
        instance.issues.append(UNSUPPORTED_SOP_CLASS)
        instance.parse_error = UNSUPPORTED_SOP_CLASS
        return
    if instance.samples_per_pixel not in (None, 1):
        instance.issues.append(UNSUPPORTED_SOP_CLASS)
        instance.parse_error = UNSUPPORTED_SOP_CLASS
        return
    if not np.isfinite(values).all():
        instance.issues.append(NON_FINITE_PIXELS)
        instance.parse_error = NON_FINITE_PIXELS
        return
    instance.pixels = values


# Local name used only as a branch marker above. Not a refusal code.
INVALID_SHAPE = "invalid_shape"
