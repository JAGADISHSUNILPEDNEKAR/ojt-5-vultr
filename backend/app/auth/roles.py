"""Roles and the owner-scoped permission matrix.

Five roles. Machine values are stable. Display names are for the UI.

Self-registration has no credentialing step, so new accounts and migrated
accounts receive ``researcher``. That is not an attending, oncologist, or
auditor assignment. Nothing in the signup or profile payload can change it.

``attending_radiologist`` and ``researcher`` currently share the full
owner-scoped permission set. The product has no credentialing authority that
could safely take those operations away from the account that already operates
the research prototype, and it has no public role-management API that could
give them back. Restricting one of them would be a guess. Resident,
oncologist, and auditor are narrower. See docs/activity_history.md.

A role never widens ``owner_id`` scoping. An unknown or missing role grants
nothing.
"""

from __future__ import annotations

try:
    from enum import StrEnum
except ImportError:
    from enum import Enum

    class StrEnum(str, Enum):  # type: ignore[no-redef]
        def __str__(self) -> str:
            return str(self.value)


class Role(StrEnum):
    ATTENDING_RADIOLOGIST = "attending_radiologist"
    RESIDENT = "resident"
    ONCOLOGIST = "oncologist"
    RESEARCHER = "researcher"
    AUDITOR = "auditor"


class Permission(StrEnum):
    PATIENT_DATA_READ = "patient_data.read"
    CASE_WRITE = "case.write"
    CASE_DELETE = "case.delete"
    SEGMENTATION_WRITE = "segmentation.write"
    REFERENCE_WRITE = "reference.write"
    SUBJECT_WRITE = "subject.write"
    CLINICAL_WRITE = "clinical.write"
    RANO_WRITE = "rano.write"
    TREATMENT_WRITE = "treatment.write"
    EXPORT = "export"
    AUDIT_READ = "audit.read"


# Open self-registration and the migration of existing rows. Not an elevation.
DEFAULT_ROLE = Role.RESEARCHER

# Stored on events that predate roles. Not a user role and not a permission grant.
UNRECORDED_ROLE = "unrecorded"

# Stored on events the retention scheduler writes. Not a user role, not
# assignable, and not a permission grant. `permissions_for` returns nothing.
RETENTION_SWEEP_ACTOR = "retention_sweep"

# Stored on crash-recovery events. Not a user role and not a permission grant.
JOB_RECOVERY_ACTOR = "job_recovery"

# Stored on DICOM preprocessing events written by the worker. Not a user role
# and not a permission grant.
DICOM_PIPELINE_ACTOR = "dicom_pipeline"

ROLE_LABELS: dict[Role, str] = {
    Role.ATTENDING_RADIOLOGIST: "Attending radiologist",
    Role.RESIDENT: "Resident",
    Role.ONCOLOGIST: "Oncologist",
    Role.RESEARCHER: "Researcher",
    Role.AUDITOR: "Auditor",
}

_FULL: frozenset[Permission] = frozenset(Permission)

# Resident: imaging work on their own studies. Not chart-level clinical writes,
# and not deletion of a case or a subject.
_RESIDENT: frozenset[Permission] = frozenset(
    {
        Permission.PATIENT_DATA_READ,
        Permission.CASE_WRITE,
        Permission.SEGMENTATION_WRITE,
        Permission.REFERENCE_WRITE,
        Permission.EXPORT,
        Permission.AUDIT_READ,
    }
)

# Oncologist: the clinical record and its exports. Not primary MRI upload,
# inference, segmentation editing, or reference-volume editing.
_ONCOLOGIST: frozenset[Permission] = frozenset(
    {
        Permission.PATIENT_DATA_READ,
        Permission.SUBJECT_WRITE,
        Permission.CLINICAL_WRITE,
        Permission.RANO_WRITE,
        Permission.TREATMENT_WRITE,
        Permission.EXPORT,
        Permission.AUDIT_READ,
    }
)

# Auditor: look at their own records and the audit trail. No writes, no exports.
# Ownership is unchanged — this is not cross-account review.
_AUDITOR: frozenset[Permission] = frozenset(
    {
        Permission.PATIENT_DATA_READ,
        Permission.AUDIT_READ,
    }
)

ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.ATTENDING_RADIOLOGIST: _FULL,
    Role.RESEARCHER: _FULL,
    Role.RESIDENT: _RESIDENT,
    Role.ONCOLOGIST: _ONCOLOGIST,
    Role.AUDITOR: _AUDITOR,
}


def permissions_for(role: str | None) -> frozenset[Permission]:
    """Permissions for a stored role. Unknown and missing roles grant nothing."""
    if not role:
        return frozenset()
    try:
        return ROLE_PERMISSIONS[Role(role)]
    except ValueError:
        return frozenset()


def role_label(role: str | None) -> str:
    if role == UNRECORDED_ROLE:
        return "Not recorded"
    if role == RETENTION_SWEEP_ACTOR:
        return "Retention sweep"
    if role == JOB_RECOVERY_ACTOR:
        return "Job recovery"
    try:
        return ROLE_LABELS[Role(role or "")]
    except ValueError:
        return "Unknown role"


def is_assignable_role(role: str) -> bool:
    try:
        Role(role)
    except ValueError:
        return False
    return True
