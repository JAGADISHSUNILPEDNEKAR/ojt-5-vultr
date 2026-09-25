"""Assign cases and jobs created before authentication existed to one account.

Rows from before the auth release have user_id NULL, and the API shows them to
nobody. This script hands all of them to a single existing account, chosen
explicitly by email. It never reassigns a row that already has an owner.

Usage (from backend/):
    python scripts/assign_legacy_owner.py --email you@example.org            # dry run
    python scripts/assign_legacy_owner.py --email you@example.org --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth.models import User  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.db.models import CaseRecord, JobRecord  # noqa: E402
from app.db.session import SessionLocal, configure_database  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--email", required=True, help="account that will own the legacy rows")
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    args = parser.parse_args()

    configure_database(get_settings().database_url)
    with SessionLocal() as session:
        user = session.query(User).filter(User.email == args.email.strip().lower()).one_or_none()
        if user is None:
            print(f"No account with email {args.email!r}. Sign up first.", file=sys.stderr)
            return 1

        cases = session.query(CaseRecord).filter(CaseRecord.user_id.is_(None)).all()
        jobs = session.query(JobRecord).filter(JobRecord.user_id.is_(None)).all()
        print(f"Ownerless cases: {len(cases)}, ownerless jobs: {len(jobs)} -> {user.email}")
        if not args.apply:
            print("Dry run; nothing written. Re-run with --apply.")
            return 0
        for row in (*cases, *jobs):
            row.user_id = user.id
        session.commit()
        print("Assigned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
