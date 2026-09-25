"""Outbound account email (password reset only).

Only account metadata goes into these messages: the recipient's name and a
reset link. No case, job, scan or result information is ever included.

Providers:
  console  – development. Each message is written to DEV_OUTBOX_DIR as an
             .eml file you can open. Not logged (the link is a credential).
             Refused by configuration when ENVIRONMENT=production.
  smtp     – production. Any SMTP relay (SendGrid, Postmark, SES, Mailgun...).
  disabled – accepts requests, sends nothing.
"""

from __future__ import annotations

import logging
import smtplib
import ssl
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from app.core.config import Settings

logger = logging.getLogger(__name__)


class EmailSender(Protocol):
    name: str

    def send(self, message: EmailMessage) -> None: ...


class ConsoleOutboxSender:
    name = "console"

    def __init__(self, outbox_dir: Path) -> None:
        self.outbox_dir = outbox_dir

    def send(self, message: EmailMessage) -> None:
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        path = self.outbox_dir / f"{stamp}-{uuid4().hex[:8]}.eml"
        path.write_bytes(bytes(message))
        # The path is safe to log; the message body (containing the link) is not.
        logger.info("dev_email_written", extra={"status": str(path)})


class SmtpSender:
    name = "smtp"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def send(self, message: EmailMessage) -> None:
        s = self.settings
        password = s.smtp_password.get_secret_value() if s.smtp_password else None
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=15) as client:
            if s.smtp_starttls:
                client.starttls(context=ssl.create_default_context())
            if s.smtp_username and password:
                client.login(s.smtp_username, password)
            client.send_message(message)


class DisabledSender:
    name = "disabled"

    def send(self, message: EmailMessage) -> None:
        logger.warning("email_delivery_disabled")


def build_email_sender(settings: Settings) -> EmailSender:
    if settings.email_provider == "smtp":
        return SmtpSender(settings)
    if settings.email_provider == "console":
        return ConsoleOutboxSender(Path(settings.dev_outbox_dir))
    return DisabledSender()


def password_reset_message(
    settings: Settings, *, to_email: str, full_name: str, reset_url: str
) -> EmailMessage:
    minutes = settings.password_reset_ttl_minutes
    message = EmailMessage()
    message["Subject"] = "Reset your Tumor Segmentation Workbench password"
    message["From"] = settings.email_from or "no-reply@localhost"
    message["To"] = to_email
    message.set_content(
        f"Hello {full_name},\n\n"
        "We received a request to reset the password for your Tumor Segmentation "
        "Workbench account. Use the link below to choose a new password. The link "
        f"expires in {minutes} minutes and can be used once.\n\n"
        f"{reset_url}\n\n"
        "If you did not request this, you can ignore this email; your password "
        "will not change.\n"
    )
    return message


def deliver(sender: EmailSender, message: EmailMessage) -> None:
    """Run after the response is sent. Failures are logged without content."""
    try:
        sender.send(message)
    except Exception:  # noqa: BLE001 — delivery must never surface to the client
        logger.exception("email_delivery_failed", extra={"backend": sender.name})
