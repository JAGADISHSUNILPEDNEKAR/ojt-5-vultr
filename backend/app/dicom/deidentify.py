"""DICOM confidentiality profile ``ingest-dicom-v1``.

This is not ``ingest-nifti-v1`` and it is not anonymisation. Geometry and the
sequence tags required to identify a series and rebuild a volume are kept.
Direct identifiers in the header are removed. Burned-in pixels are not
detected by looking at the image. A dataset that declares burned-in
annotation is refused rather than described as de-identified.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.dicom.contract import DEID_PROFILE_ID, DEID_PROFILE_VERSION, UNSUPPORTED_IDENTIFYING_CONTENT

# Header identifiers removed by name. Values are never copied into the manifest.
_REMOVED_KEYWORDS: frozenset[str] = frozenset(
    {
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "PatientBirthTime",
        "PatientSex",
        "PatientAge",
        "PatientAddress",
        "PatientTelephoneNumbers",
        "OtherPatientIDs",
        "OtherPatientNames",
        "EthnicGroup",
        "PatientComments",
        "InstitutionName",
        "InstitutionAddress",
        "InstitutionalDepartmentName",
        "ReferringPhysicianName",
        "ReferringPhysicianAddress",
        "ReferringPhysicianTelephoneNumbers",
        "PerformingPhysicianName",
        "OperatorsName",
        "NameOfPhysiciansReadingStudy",
        "AdmittingDiagnosesDescription",
        "AccessionNumber",
        "StudyID",
        "StationName",
        "DeviceSerialNumber",
        "StudyDescription",
        "IssuerOfPatientID",
        "PatientMotherBirthName",
        "CountryOfResidence",
        "RegionOfResidence",
        "PatientInsurancePlanCodeSequence",
        "MilitaryRank",
        "BranchOfService",
    }
)


class DeidentificationRefusal(Exception):
    """The object cannot be stored under this profile."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class DeidentificationManifest:
    profile: str
    version: int
    removed_keywords: tuple[str, ...]
    private_tags_removed: bool
    burned_in_annotation: str
    pixel_embedded_annotations: str
    claim: str

    def as_dict(self) -> dict:
        return {
            "profile": self.profile,
            "version": self.version,
            "removed_keywords": list(self.removed_keywords),
            "private_tags_removed": self.private_tags_removed,
            "burned_in_annotation": self.burned_in_annotation,
            "pixel_embedded_annotations": self.pixel_embedded_annotations,
            "claim": self.claim,
            "not_anonymisation": True,
            "not_hipaa_safe_harbor": True,
        }


def deidentify_bytes(payload: bytes) -> tuple[bytes, DeidentificationManifest]:
    """Return a rewritten DICOM object and a manifest of keyword names.

    The original bytes are not returned. Patient name and identifier are not
    placed on the manifest.
    """
    from pydicom import dcmread
    from pydicom.filebase import DicomBytesIO

    ds = dcmread(DicomBytesIO(payload), force=False)
    burned = str(getattr(ds, "BurnedInAnnotation", "") or "").strip().upper()
    if burned == "YES":
        raise DeidentificationRefusal(UNSUPPORTED_IDENTIFYING_CONTENT)
    removed: list[str] = []
    _scrub(ds, removed)
    had_private = any(element.tag.is_private for element in ds.iterall())
    ds.remove_private_tags()
    if getattr(ds, "PatientName", None) not in (None, ""):
        raise DeidentificationRefusal(UNSUPPORTED_IDENTIFYING_CONTENT)
    if getattr(ds, "PatientID", None) not in (None, ""):
        raise DeidentificationRefusal(UNSUPPORTED_IDENTIFYING_CONTENT)
    buffer = DicomBytesIO()
    ds.save_as(buffer, write_like_original=False)
    burned_state = burned if burned in {"NO", "YES"} else "absent"
    manifest = DeidentificationManifest(
        profile=DEID_PROFILE_ID,
        version=DEID_PROFILE_VERSION,
        removed_keywords=tuple(sorted(set(removed))),
        private_tags_removed=bool(had_private),
        burned_in_annotation=burned_state,
        pixel_embedded_annotations="not_inspected",
        claim="de-identification, not anonymisation",
    )
    return buffer.getvalue(), manifest


def _scrub(dataset: object, removed: list[str]) -> None:
    elements = list(getattr(dataset, "iterall")()) if hasattr(dataset, "iterall") else []
    # ``iterall`` walks sequences, but deleting during that walk is unsafe.
    # Walk this level, then recurse into sequence items.
    for element in list(dataset):  # type: ignore[arg-type]
        if element.VR == "SQ":
            for item in element.value or []:
                _scrub(item, removed)
            continue
        keyword = element.keyword or ""
        if keyword in _REMOVED_KEYWORDS:
            removed.append(keyword)
            del dataset[element.tag]  # type: ignore[index]
    del elements
