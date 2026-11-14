"""Read-only inventory for the ingest de-identification profile.

There is no route that changes the profile, assigns it to a historical case,
or turns it off. Upload applies it. This document only describes it.
"""

from fastapi import APIRouter, Depends

from app.auth.authorization import require_permission
from app.auth.roles import Permission
from app.schemas.deidentification import IngestProfileDocument
from app.services.ingest_deidentify import profile_document

router = APIRouter(prefix="/deidentification", tags=["deidentification"])


@router.get(
    "/profiles/ingest-nifti-v1",
    response_model=IngestProfileDocument,
)
def read_ingest_profile(
    _user=Depends(require_permission(Permission.PATIENT_DATA_READ)),
) -> IngestProfileDocument:
    """The identifier-field inventory named by the §7.13 disclaimer."""
    return profile_document()
