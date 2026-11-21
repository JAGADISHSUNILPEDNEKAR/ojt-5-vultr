"""A FHIR R4 DiagnosticReport bundle for one case.

What is emitted, and why only this much:

* ``DiagnosticReport`` -- the report itself, with the §7.16 designation in
  ``conclusion``, a ``meta.security`` research label, and ``status`` fixed to
  ``preliminary``. Never ``final``: nothing here has been signed by a reader, and
  ``final`` is what tells a clinician a result stands on its own.
* ``Observation`` -- one per reported volume, with UCUM units.
* ``ImagingStudy`` -- only when the case arrived as DICOM, because only then is
  there a study UID to point at.

No ``Patient`` resource is created. The application stores no patient name or
birth date (``DicomStudyRecord`` says so explicitly), so a Patient resource
would either be empty or invent identity. The report references the subject by
the local identifier the receiving system already uses for the order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.interop.designation import (
    CATEGORY_RESEARCH,
    RESEARCH_EXTENSION_URL,
    SECURITY_LABEL,
    SHORT,
    disclaimer,
)

LOINC_MR_BRAIN = {"system": "http://loinc.org", "code": "24590-2", "display": "MR Brain WO and W contrast IV"}

#: Reported volumes. There is no LOINC code for "segmented tumour volume", so
#: these are emitted in a local code system rather than mapped onto a LOINC
#: concept that means something else.
LOCAL_SYSTEM = "http://example.invalid/CodeSystem/brain-tumour-segmentation"
VOLUME_CODES = {
    "WT": ("wt-volume", "Whole tumour volume (segmented)"),
    "TC": ("tc-volume", "Tumour core volume (segmented)"),
    "ET": ("et-volume", "Enhancing tumour volume (segmented)"),
    "NE": ("ne-volume", "Non-enhancing / T2-FLAIR signal volume (segmented)"),
}


@dataclass
class ReportInput:
    case_id: str
    subject_identifier: str
    model_version: str
    checkpoint_id: str
    volumes_ml: dict[str, float] = field(default_factory=dict)
    findings_text: str = ""
    study_instance_uid: str | None = None
    series_instance_uids: tuple[str, ...] = ()
    effective_at: datetime | None = None
    author: str = ""
    author_role: str = ""
    origin: str = "model"
    identifier: str | None = None


def _stamp(value: datetime | None) -> str:
    moment = value or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _meta(text: str) -> dict:
    return {
        "security": [SECURITY_LABEL],
        "tag": [
            {
                "system": LOCAL_SYSTEM,
                "code": "research-use-only",
                "display": SHORT,
            }
        ],
        "extension": [{"url": RESEARCH_EXTENSION_URL, "valueString": text}],
    }


def build_observations(data: ReportInput) -> list[dict]:
    text = disclaimer(data.model_version, data.checkpoint_id)
    observations: list[dict] = []
    for index, (key, millilitres) in enumerate(sorted(data.volumes_ml.items()), start=1):
        code, display = VOLUME_CODES.get(key, (f"{key.lower()}-volume", f"{key} volume (segmented)"))
        observations.append(
            {
                "resourceType": "Observation",
                "id": f"obs-{data.case_id}-{index}",
                "meta": _meta(text),
                # preliminary, for the same reason the report is preliminary.
                "status": "preliminary",
                "category": [{"coding": [CATEGORY_RESEARCH]}],
                "code": {
                    "coding": [{"system": LOCAL_SYSTEM, "code": code, "display": display}],
                    "text": display,
                },
                "subject": {"identifier": {"value": data.subject_identifier}},
                "effectiveDateTime": _stamp(data.effective_at),
                "valueQuantity": {
                    "value": round(float(millilitres), 2),
                    "unit": "mL",
                    "system": "http://unitsofmeasure.org",
                    "code": "mL",
                },
                "note": [{"text": text}],
            }
        )
    return observations


def build_imaging_study(data: ReportInput) -> dict | None:
    if not data.study_instance_uid:
        return None
    study = {
        "resourceType": "ImagingStudy",
        "id": f"study-{data.case_id}",
        "meta": _meta(disclaimer(data.model_version, data.checkpoint_id)),
        "status": "available",
        "subject": {"identifier": {"value": data.subject_identifier}},
        "identifier": [
            {"system": "urn:dicom:uid", "value": f"urn:oid:{data.study_instance_uid}"}
        ],
    }
    if data.series_instance_uids:
        study["series"] = [
            {"uid": uid, "modality": {"system": "http://dicom.nema.org/resources/ontology/DCM", "code": "MR"}}
            for uid in data.series_instance_uids
        ]
    return study


def build_diagnostic_report(data: ReportInput) -> dict:
    text = disclaimer(data.model_version, data.checkpoint_id)
    observations = build_observations(data)
    report = {
        "resourceType": "DiagnosticReport",
        "id": f"report-{data.case_id}",
        "meta": _meta(text),
        # Never "final": no reader has signed this, and "final" is what tells a
        # clinician the result stands without review.
        "status": "preliminary",
        "category": [{"coding": [CATEGORY_RESEARCH]}],
        "code": {"coding": [LOINC_MR_BRAIN], "text": LOINC_MR_BRAIN["display"]},
        "subject": {"identifier": {"value": data.subject_identifier}},
        "effectiveDateTime": _stamp(data.effective_at),
        "issued": _stamp(data.effective_at),
        # The designation sits in the conclusion, which a receiving system shows
        # with the result rather than beside it.
        "conclusion": f"{SHORT}. {text}"
        + (f"\n\n{data.findings_text}" if data.findings_text else ""),
        "result": [{"reference": f"Observation/{item['id']}"} for item in observations],
    }
    if data.identifier:
        report["identifier"] = [{"system": LOCAL_SYSTEM, "value": data.identifier}]
    if data.author:
        report["performer"] = [
            {"display": f"{data.author}{f' ({data.author_role})' if data.author_role else ''}"}
        ]
    study = build_imaging_study(data)
    if study:
        report["imagingStudy"] = [{"reference": f"ImagingStudy/{study['id']}"}]
    return report


def build_bundle(data: ReportInput) -> dict:
    """A transaction Bundle holding the report and everything it references."""
    report = build_diagnostic_report(data)
    entries = [report, *build_observations(data)]
    study = build_imaging_study(data)
    if study:
        entries.append(study)
    return {
        "resourceType": "Bundle",
        "type": "transaction",
        "meta": _meta(disclaimer(data.model_version, data.checkpoint_id)),
        "entry": [
            {
                "fullUrl": f"urn:uuid:{resource['resourceType'].lower()}-{resource['id']}",
                "resource": resource,
                "request": {"method": "POST", "url": resource["resourceType"]},
            }
            for resource in entries
        ],
    }
