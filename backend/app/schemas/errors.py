from pydantic import BaseModel


class FieldError(BaseModel):
    field: str
    message: str


class APIError(BaseModel):
    error: str
    detail: str
    request_id: str | None = None
    case_id: str | None = None
    # Per-field validation messages. Never contains the submitted values.
    fields: list[FieldError] | None = None
