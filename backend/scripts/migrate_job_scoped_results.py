"""Migrate legacy results to job-scoped artifact storage.

Before job-scoping, every job for a case wrote `cases/<id>/output/
segmentation.nii.gz`, so a re-run overwrote the file an earlier result pointed
to. Such results carry no segmentation hash and the viewer now refuses them.

A legacy result is migrated ONLY when it can be proven to own the file on
disk: the job that wrote `output/segmentation.nii.gz` also wrote
`output/result.json`, and that file's `inference_timestamp` must equal the one
stored in the result record. For a proven result the segmentation is COPIED
(never moved) to `cases/<id>/jobs/<job_id>/`, input/output hashes are
recorded, and the record is pointed at the job-scoped file. Results that cannot
be proven are left untouched and stay "invalid" in the viewer.

Inputs are immutable once a case is READY, so hashing them now records the
same bytes the job consumed.

Usage (from backend/):
    python scripts/migrate_job_scoped_results.py            # dry run
    python scripts/migrate_job_scoped_results.py --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.db.models import ResultRecord  # noqa: E402
from app.db.session import SessionLocal, configure_database  # noqa: E402
from app.services.provenance import collect_provenance  # noqa: E402
from app.storage.filesystem import LEGACY_SEGMENTATION_FILENAME, CaseStorage  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    args = parser.parse_args()

    settings = get_settings()
    configure_database(settings.database_url)
    storage = CaseStorage(Path(settings.upload_dir))

    migrated = skipped = 0
    with SessionLocal() as session:
        legacy = [
            r for r in session.query(ResultRecord).order_by(ResultRecord.created_at)
            if r.segmentation_path and "/" not in r.segmentation_path
        ]
        for record in legacy:
            paths = storage.paths_for(record.case_id)
            seg = paths.output_dir / LEGACY_SEGMENTATION_FILENAME
            on_disk_meta = paths.output_dir / "result.json"
            metadata = json.loads(record.metadata_json or "{}")

            reason = None
            if not seg.is_file() or not on_disk_meta.is_file():
                reason = "legacy output files are missing"
            else:
                written = json.loads(on_disk_meta.read_text(encoding="utf-8"))
                stamp = metadata.get("inference_timestamp")
                if not stamp or written.get("inference_timestamp") != stamp:
                    reason = "output/ was written by a different job (overwritten)"

            if reason:
                skipped += 1
                print(f"SKIP    result={record.result_id} case={record.case_id}: {reason}")
                continue

            job_dir = storage.job_output_dir(record.case_id, record.job_id)
            target = job_dir / LEGACY_SEGMENTATION_FILENAME
            print(f"{'MIGRATE' if args.apply else 'WOULD  '} result={record.result_id} "
                  f"case={record.case_id} -> jobs/{record.job_id}/")
            migrated += 1
            if not args.apply:
                continue

            job_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(seg, target)
            metadata.update(
                collect_provenance(
                    case_id=record.case_id,
                    job_id=record.job_id,
                    input_dir=paths.input_dir,
                    segmentation_path=target,
                )
            )
            metadata["migrated_from_legacy_output"] = True
            (job_dir / "result.json").write_text(
                json.dumps(metadata, indent=2, default=str), encoding="utf-8"
            )
            record.metadata_json = json.dumps(metadata, default=str)
            record.segmentation_path = storage.job_relpath(
                record.case_id, record.job_id, LEGACY_SEGMENTATION_FILENAME
            )

        if args.apply:
            session.commit()

    verb = "migrated" if args.apply else "migratable"
    print(f"\n{migrated} {verb}, {skipped} left as-is (will show as invalid provenance).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
