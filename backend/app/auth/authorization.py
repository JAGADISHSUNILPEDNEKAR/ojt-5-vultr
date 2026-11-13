"""Role checks. Ownership stays in the services that already scope by owner_id.

Permission is checked before the handler looks a record up, so a denied role
gets the same 403 for a missing id and for someone else's id. A role that is
allowed still hits the existing owner filter and receives 404 for another
account's record. No role skips that filter.
"""

from __future__ import annotations

from fastapi import Depends

from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.auth.roles import Permission, permissions_for
from app.core.constants import ErrorCode
from app.core.errors import AppError

_FORBIDDEN = "Your role does not allow this action."


def assert_permission(user: User | None, permission: Permission) -> None:
    role = None if user is None else user.role
    if permission not in permissions_for(role):
        raise AppError(ErrorCode.ROLE_FORBIDDEN, _FORBIDDEN, 403)


def require_permission(permission: Permission):
    """FastAPI dependency. One explicit permission per route."""

    def _enforce(user: User = Depends(get_current_user)) -> User:
        assert_permission(user, permission)
        return user

    return _enforce
