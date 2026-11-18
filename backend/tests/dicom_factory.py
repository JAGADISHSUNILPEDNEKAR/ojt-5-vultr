"""Synthetic single-frame MR objects for DICOM tests.

No real patient identifiers. The patient name is a fixed sentinel so a test
can prove it was not stored.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.filewriter import dcmwrite
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
ENHANCED_MR = "1.2.840.10008.5.1.4.1.1.4.1"
PATIENT_SENTINEL = "DO-NOT-STORE"
PATIENT_ID_SENTINEL = "MRN-SECRET"


def encode_slice(
    *,
    pixels: np.ndarray,
    study_uid: str,
    series_uid: str,
    frame_uid: str,
    sop_uid: str | None = None,
    z_mm: float = 0.0,
    spacing_mm: float = 2.0,
    thickness_mm: float = 2.0,
    instance_number: int = 1,
    description: str = "AX T1",
    echo_time: float | None = 10.0,
    repetition_time: float | None = 500.0,
    inversion_time: float | None = None,
    contrast: str | None = None,
    scanning_sequence: str = "SE",
    image_type: list[str] | None = None,
    orientation: list[float] | None = None,
    sop_class: str = MR_IMAGE_STORAGE,
    transfer_syntax: str = ExplicitVRLittleEndian,
    patient_name: str = PATIENT_SENTINEL,
    include_pixels: bool = True,
) -> bytes:
    file_meta = FileMetaDataset()
    sop = sop_uid or generate_uid()
    file_meta.MediaStorageSOPClassUID = sop_class
    file_meta.MediaStorageSOPInstanceUID = sop
    file_meta.TransferSyntaxUID = transfer_syntax
    file_meta.ImplementationClassUID = generate_uid()

    dataset = Dataset()
    dataset.file_meta = file_meta
    dataset.is_little_endian = True
    dataset.is_implicit_VR = False
    dataset.SOPClassUID = sop_class
    dataset.SOPInstanceUID = sop
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = series_uid
    dataset.FrameOfReferenceUID = frame_uid
    dataset.Modality = "MR"
    dataset.PatientName = patient_name
    dataset.PatientID = PATIENT_ID_SENTINEL
    dataset.PatientBirthDate = "19700101"
    dataset.InstitutionName = "SHOULD-NOT-LEAK"
    dataset.SeriesDescription = description
    dataset.ImageType = image_type or ["ORIGINAL", "PRIMARY", "M"]
    dataset.InstanceNumber = instance_number
    dataset.SeriesNumber = 1
    dataset.Rows = int(pixels.shape[0])
    dataset.Columns = int(pixels.shape[1])
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelSpacing = [spacing_mm, spacing_mm]
    dataset.SliceThickness = thickness_mm
    dataset.ImageOrientationPatient = orientation or [1, 0, 0, 0, 1, 0]
    dataset.ImagePositionPatient = [0, 0, z_mm]
    dataset.ScanningSequence = scanning_sequence
    dataset.SequenceVariant = "SK"
    if echo_time is not None:
        dataset.EchoTime = echo_time
    if repetition_time is not None:
        dataset.RepetitionTime = repetition_time
    if inversion_time is not None:
        dataset.InversionTime = inversion_time
    if contrast:
        dataset.ContrastBolusAgent = contrast
    if include_pixels:
        dataset.PixelData = np.ascontiguousarray(pixels, dtype=np.uint16).tobytes()
    buffer = BytesIO()
    dcmwrite(buffer, dataset, write_like_original=False)
    return buffer.getvalue()


def series_bytes(
    *,
    study_uid: str,
    frame_uid: str,
    description: str,
    echo_time: float | None,
    repetition_time: float | None,
    inversion_time: float | None = None,
    contrast: str | None = None,
    slices: int = 4,
    spacing_mm: float = 2.0,
    thickness_mm: float = 2.0,
    fill: int = 40,
    positions: list[float] | None = None,
    reverse_instance_numbers: bool = False,
    duplicate_sop: bool = False,
    orientation: list[float] | None = None,
    image_type: list[str] | None = None,
    series_uid: str | None = None,
    shape: tuple[int, int] = (8, 8),
) -> list[bytes]:
    series = series_uid or generate_uid()
    if positions is None:
        positions = [index * spacing_mm for index in range(slices)]
    sop = generate_uid()
    blobs = []
    for index, z_mm in enumerate(positions):
        plane = np.full(shape, fill, dtype=np.uint16)
        plane[2:5, 2:5] = fill + 20 + index
        number = (len(positions) - index) if reverse_instance_numbers else (index + 1)
        blobs.append(
            encode_slice(
                pixels=plane,
                study_uid=study_uid,
                series_uid=series,
                frame_uid=frame_uid,
                sop_uid=sop if duplicate_sop else None,
                z_mm=z_mm,
                spacing_mm=spacing_mm,
                thickness_mm=thickness_mm,
                instance_number=number,
                description=description,
                echo_time=echo_time,
                repetition_time=repetition_time,
                inversion_time=inversion_time,
                contrast=contrast,
                orientation=orientation,
                image_type=image_type,
            )
        )
    return blobs


def four_modality_study(*, spacing_mm: float = 2.0, slices: int = 4) -> list[tuple[str, bytes]]:
    """Four series on one shared geometry. Identifiable from headers."""
    study_uid = generate_uid()
    frame_uid = generate_uid()
    specs = (
        ("t1.dcm", "AX T1", 10.0, 500.0, None, None, 30),
        ("t1ce.dcm", "AX T1 GAD", 10.0, 600.0, None, "GADOLINIUM", 80),
        ("t2.dcm", "AX T2", 100.0, 4000.0, None, None, 50),
        ("flair.dcm", "AX FLAIR", 90.0, 9000.0, 2500.0, None, 20),
    )
    files: list[tuple[str, bytes]] = []
    for name, description, te, tr, ti, contrast, fill in specs:
        for blob in series_bytes(
            study_uid=study_uid,
            frame_uid=frame_uid,
            description=description,
            echo_time=te,
            repetition_time=tr,
            inversion_time=ti,
            contrast=contrast,
            slices=slices,
            spacing_mm=spacing_mm,
            thickness_mm=spacing_mm,
            fill=fill,
        ):
            files.append((name, blob))
    return files


def complete_provenance_document() -> dict:
    """A synthetic provenance document that satisfies the full Item 20G contract.

    Built on a real synthetic study (so instance and slot references are
    genuine), with every stage replaced by a complete passed record. No profile
    in the repository produces this; it is the positive control for
    ``app.dicom.eligibility``. Tool names and versions are synthetic labels.
    """
    import hashlib

    from app.dicom.eligibility import ELIGIBLE_DOCUMENT_STATUS, GEOMETRY_STAGES
    from app.dicom.objects import parse_dicom
    from app.dicom.pipeline import STAGE_ORDER, preprocess

    def sha(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    document = preprocess([parse_dicom(blob) for _name, blob in four_modality_study()])
    stages = []
    for name in STAGE_ORDER:
        stage = {
            "name": name,
            "status": "passed",
            "reason_code": None,
            "detail": "synthetic complete record",
            "parameters": {"synthetic_profile": "item20g-control-v1"},
            "software": {"synthetic-tool": "1.0.0"},
            "provenance": {"inputs_sha256": [sha(f"{name}:in")], "outputs_sha256": [sha(f"{name}:out")]},
            "transform_sha256": None,
            "mask_sha256": None,
        }
        if name in GEOMETRY_STAGES:
            stage["geometry"] = {"orientation": "LPS", "shape": [240, 240, 155], "spacing_mm": [1.0, 1.0, 1.0]}
            if name in ("sri24_registration", "skull_stripping"):
                stage["geometry"]["reference_space"] = "SRI24"
        if name == "sri24_registration":
            stage["transform_sha256"] = sha("transform")
            stage["parameters"].update(atlas_sha256=sha("atlas"), transform_direction="fixed_to_moving", matrix_frame="RAS")
        if name == "skull_stripping":
            stage["mask_sha256"] = sha("mask")
        stages.append(stage)
    document.update(
        status=ELIGIBLE_DOCUMENT_STATUS,
        reason_code=None,
        stages=stages,
        similarity={
            "status": "within_reference",
            "source": "preprocessed_model_inputs",
            "treated_as_pass": False,
            "input_checksums": {m: sha(m) for m in ("t1", "t1ce", "t2", "flair")},
        },
    )
    return document
