"""Direct file upload endpoint authenticated by scoped upload tokens.

Large NIfTI files (30–100 MB) cannot pass through Vercel's 4.5 MB proxy
rewrite limit. The frontend streams them directly to this endpoint on the
Hugging Face Spaces backend using a short-lived, HMAC-signed upload token
minted during case creation.

This router has NO session-cookie dependency — it validates the upload token
from the Authorization header instead. The token is scoped to a single
case_id and user_id, so it cannot be used to access other cases, read data,
or perform any other action.
"""

from fastapi import APIRouter, Depends, Header, UploadFile
from sqlalchemy.orm import Session

from app.auth.authorization import assert_permission
from app.auth.models import User
from app.auth.roles import Permission
from app.auth.security import verify_upload_token
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.session import get_session
from app.schemas.cases import CaseResponse
from app.services.case_service import CaseService

router = APIRouter(prefix="/upload", tags=["upload"])


def _extract_bearer_token(authorization: str | None = Header(None)) -> str:
    """Parse ``Authorization: Bearer <token>`` and return the raw token."""
    if not authorization:
        raise AppError("AUTH_REQUIRED", "Upload token is required.", 401)
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AppError("AUTH_REQUIRED", "Invalid authorization header.", 401)
    return token.strip()


def _require_case_write(db: Session, user_id: str) -> None:
    user = db.get(User, user_id)
    assert_permission(user, Permission.CASE_WRITE)


@router.post("/{case_id}/files/{modality}", response_model=CaseResponse)
async def upload_file_with_token(
    case_id: str,
    modality: str,
    file: UploadFile,
    token: str = Depends(_extract_bearer_token),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_session),
) -> CaseResponse:
    """Receive a NIfTI volume upload authenticated by an upload token.

    The token was issued by ``POST /api/v1/cases`` and is scoped to exactly
    this ``case_id``. Any mismatch, expiry, or signature failure returns 401.
    """
    result = verify_upload_token(settings, token)
    if result is None:
        raise AppError("AUTH_REQUIRED", "Upload token is invalid or expired.", 401)

    token_user_id, token_case_id = result
    if token_case_id != case_id:
        raise AppError("AUTH_REQUIRED", "Upload token does not match this case.", 401)

    _require_case_write(db, token_user_id)

    # Build a CaseService scoped to the token's owner — same ownership
    # enforcement as the cookie-authenticated path.
    service = CaseService(db, settings, owner_id=token_user_id)

    case = await service.add_file(case_id, modality, file)
    return service.to_response(case)


@router.post("/{case_id}/complete", response_model=CaseResponse)
def complete_case_with_token(
    case_id: str,
    token: str = Depends(_extract_bearer_token),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_session),
) -> CaseResponse:
    """Validate and complete an uploaded case authenticated by an upload token.

    Allows direct case completion from the frontend without passing through
    reverse proxy timeouts or cookie restrictions.
    """
    result = verify_upload_token(settings, token)
    if result is None:
        raise AppError("AUTH_REQUIRED", "Upload token is invalid or expired.", 401)

    token_user_id, token_case_id = result
    if token_case_id != case_id:
        raise AppError("AUTH_REQUIRED", "Upload token does not match this case.", 401)

    _require_case_write(db, token_user_id)
    service = CaseService(db, settings, owner_id=token_user_id)
    case = service.complete_case(case_id)
    return service.to_response(case)

