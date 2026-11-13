from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator

from app.auth.security import PASSWORD_MAX_LENGTH, password_policy_violation


def _normalize_email(value: str) -> str:
    return value.strip().lower()


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class SignupRequest(_StrictModel):
    full_name: str = Field(min_length=1, max_length=120)
    email: EmailStr = Field(max_length=254)
    password: str = Field(max_length=PASSWORD_MAX_LENGTH)
    confirm_password: str = Field(max_length=PASSWORD_MAX_LENGTH)
    # The application is a research prototype for de-identified data; the
    # account holder must acknowledge that before an account exists.
    acknowledged_research_use: bool

    @field_validator("full_name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("Full name is required.")
        return value

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        return _normalize_email(value)

    @field_validator("password")
    @classmethod
    def _password(cls, value: str) -> str:
        problem = password_policy_violation(value)
        if problem:
            raise ValueError(problem)
        return value

    @field_validator("acknowledged_research_use")
    @classmethod
    def _ack(cls, value: bool) -> bool:
        if not value:
            raise ValueError("You must acknowledge the research-use terms.")
        return value

    @model_validator(mode="after")
    def _match(self) -> "SignupRequest":
        if self.password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


class LoginRequest(_StrictModel):
    # Not EmailStr: a malformed address must get the same generic
    # "invalid email or password" answer as a wrong password.
    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)
    remember_me: bool = False

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        return _normalize_email(value)


class ForgotPasswordRequest(_StrictModel):
    email: EmailStr = Field(max_length=254)

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        return _normalize_email(value)


class ResetPasswordRequest(_StrictModel):
    token: str = Field(min_length=16, max_length=256)
    password: str = Field(max_length=PASSWORD_MAX_LENGTH)
    confirm_password: str = Field(max_length=PASSWORD_MAX_LENGTH)

    @field_validator("password")
    @classmethod
    def _password(cls, value: str) -> str:
        problem = password_policy_violation(value)
        if problem:
            raise ValueError(problem)
        return value

    @model_validator(mode="after")
    def _match(self) -> "ResetPasswordRequest":
        if self.password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


class ChangePasswordRequest(_StrictModel):
    current_password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)
    new_password: str = Field(max_length=PASSWORD_MAX_LENGTH)
    confirm_password: str = Field(max_length=PASSWORD_MAX_LENGTH)

    @field_validator("new_password")
    @classmethod
    def _password(cls, value: str) -> str:
        problem = password_policy_violation(value)
        if problem:
            raise ValueError(problem)
        return value

    @model_validator(mode="after")
    def _match(self) -> "ChangePasswordRequest":
        if self.new_password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


class UpdateProfileRequest(_StrictModel):
    full_name: str = Field(min_length=1, max_length=120)

    @field_validator("full_name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("Full name is required.")
        return value


class UserPublic(BaseModel):
    """The only user representation that ever leaves the API.

    Deliberately excludes password_hash and every token. ``role`` is the
    stored classification. Clients cannot change it through this schema.
    """

    id: str
    full_name: str
    email: str
    role: str
    created_at: datetime | None
    last_login_at: datetime | None


class AuthSessionResponse(BaseModel):
    user: UserPublic
    # Echo in X-CSRF-Token on state-changing requests. Not a credential on
    # its own: useless without the HttpOnly session cookie.
    csrf_token: str
    session_expires_at: datetime


class MessageResponse(BaseModel):
    message: str
