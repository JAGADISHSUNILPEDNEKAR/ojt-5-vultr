"""The research-use designation, carried inside the resource.

``target.md`` item 22's acceptance criterion is explicit: "the research-use
designation is carried in the resource itself, not in an accompanying note."
A note travels separately and an interface engine will drop it. So the text
below goes into fields a receiving system displays or stores as part of the
observation: the FHIR ``DiagnosticReport.conclusion``, a ``meta.security``
label, a category coding, and -- for HL7 v2 -- an ``NTE`` segment attached to
the OBX it qualifies rather than one appended at the end of the message.
"""

from __future__ import annotations

# §7.16 of target.md, verbatim apart from the placeholder substitution.
DISCLAIMER_TEMPLATE = (
    "Research prototype output. Not a medical device, not clinically validated, "
    "not for diagnosis or treatment. Produced by {model_version}, checkpoint "
    "{checkpoint_id}, from automated segmentation. Requires review by a "
    "qualified reader before any clinical use."
)

#: HL7 v2 and FHIR both cap some fields; this is the short form for those.
SHORT = "RESEARCH USE ONLY - NOT FOR CLINICAL USE"

SECURITY_LABEL = {
    "system": "http://terminology.hl7.org/CodeSystem/v3-ActReason",
    "code": "HRESCH",
    "display": "healthcare research",
}

CATEGORY_RESEARCH = {
    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
    "code": "imaging",
    "display": "Imaging",
}

#: An explicit, non-standard marker. A receiving system that understands nothing
#: else about this payload can still key on it.
RESEARCH_EXTENSION_URL = "http://example.invalid/fhir/StructureDefinition/research-use-only"


def disclaimer(model_version: str, checkpoint_id: str) -> str:
    return DISCLAIMER_TEMPLATE.format(
        model_version=model_version or "unknown",
        checkpoint_id=checkpoint_id or "unknown",
    )
