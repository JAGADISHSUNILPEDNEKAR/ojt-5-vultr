from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from app.core.constants import ALLOWED_NIFTI_EXTENSIONS, ErrorCode, VIEWER_ARTIFACTS
from app.core.errors import AppError


# Legacy (pre job-scoping) results recorded their segmentation as a bare file
# name inside the shared case-level `output/` directory, which every re-run of
# the same case overwrote.
LEGACY_SEGMENTATION_FILENAME = "segmentation.nii.gz"

# Captured slice images live in their own subdirectory of the job directory,
# so a listing of a job's artifacts is not a listing of reader screenshots.
CAPTURES_DIRNAME = "captures"


@dataclass
class CasePaths:
    root: Path
    input_dir: Path
    output_dir: Path
    metadata_dir: Path
    metadata_file: Path
    jobs_dir: Path


class CaseStorage:
    """Isolated per-case filesystem storage. Original filenames are never used as paths."""

    def __init__(self, upload_root: Path) -> None:
        self.upload_root = upload_root.resolve()
        self.cases_root = self.upload_root / "cases"
        self.cases_root.mkdir(parents=True, exist_ok=True)

    def paths_for(self, case_id: str) -> CasePaths:
        root = self._case_root(case_id)
        input_dir = root / "input"
        output_dir = root / "output"
        metadata_dir = root / "metadata"
        return CasePaths(
            root=root,
            input_dir=input_dir,
            output_dir=output_dir,
            metadata_dir=metadata_dir,
            metadata_file=metadata_dir / "case.json",
            jobs_dir=root / "jobs",
        )

    def job_output_dir(self, case_id: str, job_id: str) -> Path:
        """Per-job artifact directory: cases/<case_id>/jobs/<job_id>/.

        Every inference job writes into its own directory, so re-running a
        case can never overwrite the segmentation an earlier result points to.
        """
        _assert_safe_identifier(job_id, case_id)
        directory = (self.paths_for(case_id).jobs_dir / job_id).resolve()
        self._assert_inside(directory)
        return directory

    def job_relpath(self, case_id: str, job_id: str, filename: str) -> str:
        """Path of a job artifact relative to the case root (what the DB stores)."""
        if filename != Path(filename).name or ".." in filename:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Refusing to record an unsafe artifact filename.",
                status_code=500,
                case_id=case_id,
            )
        _assert_safe_identifier(job_id, case_id)
        return f"jobs/{job_id}/{filename}"

    def correction_path(self, case_id: str, job_id: str, filename: str) -> Path:
        """Where a reader correction for this job is written.

        Beside the job's own segmentation, never over it: the model's output and
        a reader's correction are different claims and both stay readable.
        """
        directory = self.job_output_dir(case_id, job_id)
        destination = (directory / filename).resolve()
        self._assert_inside(destination)
        return destination

    def capture_path(self, case_id: str, job_id: str, filename: str) -> Path:
        """Where a captured slice image for this job is written.

        In a `captures/` subdirectory of the job's own directory, so a capture
        sits with the exact segmentation it was drawn over and is removed with
        it when the case goes. The filename is built from a server-generated
        identifier; nothing a client sent ever reaches a path here.
        """
        if filename != Path(filename).name or ".." in filename:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Refusing to write an unsafe capture filename.",
                status_code=500,
                case_id=case_id,
            )
        directory = (self.job_output_dir(case_id, job_id) / CAPTURES_DIRNAME).resolve()
        self._assert_inside(directory)
        destination = (directory / filename).resolve()
        self._assert_inside(destination)
        return destination

    def capture_relpath(self, case_id: str, job_id: str, filename: str) -> str:
        """Path of a capture relative to the case root (what the DB stores)."""
        # Validates the job id and the filename exactly as a job artifact's
        # does; the subdirectory is this application's own constant.
        self.job_relpath(case_id, job_id, filename)
        return f"jobs/{job_id}/{CAPTURES_DIRNAME}/{filename}"

    def resolve_capture(self, case_id: str, recorded_path: str) -> Path:
        """Resolve a stored capture's file, which must still be inside the case."""
        if not recorded_path:
            raise AppError(
                ErrorCode.CAPTURE_NOT_FOUND,
                "This capture has no stored image.",
                status_code=404,
                case_id=case_id,
            )
        paths = self.paths_for(case_id)
        candidate = (paths.root / recorded_path).resolve()
        if paths.root not in candidate.parents:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Storage path escaped the case directory.",
                status_code=500,
                case_id=case_id,
            )
        if not candidate.is_file():
            raise AppError(
                ErrorCode.CAPTURE_NOT_FOUND,
                "The image for this capture is missing.",
                status_code=404,
                case_id=case_id,
            )
        return candidate

    def resolve_result_segmentation(self, case_id: str, recorded_path: str | None) -> Path:
        """Resolve the segmentation file a result record points to.

        `recorded_path` is relative to the case root (`jobs/<job_id>/...`). A
        bare legacy file name resolves to the shared `output/` directory.
        """
        if not recorded_path:
            raise AppError(
                ErrorCode.ARTIFACT_NOT_FOUND,
                "This result has no segmentation artifact.",
                status_code=404,
                case_id=case_id,
            )
        paths = self.paths_for(case_id)
        if "/" not in recorded_path and "\\" not in recorded_path:
            candidate = (paths.output_dir / recorded_path).resolve()
        else:
            candidate = (paths.root / recorded_path).resolve()
        if candidate != paths.root and paths.root not in candidate.parents:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Storage path escaped the case directory.",
                status_code=500,
                case_id=case_id,
            )
        if not candidate.is_file():
            raise AppError(
                ErrorCode.ARTIFACT_NOT_FOUND,
                "The segmentation artifact for this result is missing.",
                status_code=404,
                case_id=case_id,
            )
        return candidate

    def prepare_case(self, case_id: str) -> CasePaths:
        paths = self.paths_for(case_id)
        paths.input_dir.mkdir(parents=True, exist_ok=True)
        paths.output_dir.mkdir(parents=True, exist_ok=True)
        paths.metadata_dir.mkdir(parents=True, exist_ok=True)
        self._assert_inside(paths.root)
        return paths

    def reference_destination(self, case_id: str, extension: str) -> Path:
        """Where a reference volume is written.

        `cases/<id>/reference/volume.nii[.gz]`, never inside `input/`. Inference
        reads only named modality files from `input/`, and this directory is
        not one of those names. The extension is one of the NIfTI extensions
        this application already accepts. The original upload name is not a
        path segment.
        """
        if extension not in ALLOWED_NIFTI_EXTENSIONS:
            raise AppError(
                ErrorCode.INVALID_EXTENSION,
                "Only NIfTI files with extension .nii or .nii.gz are accepted.",
                status_code=422,
                case_id=case_id,
            )
        directory = (self._case_root(case_id) / "reference").resolve()
        self._assert_inside(directory)
        directory.mkdir(parents=True, exist_ok=True)
        destination = (directory / f"volume{extension}").resolve()
        self._assert_inside(destination)
        if destination.parent != directory:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Refusing to write an unsafe reference filename.",
                status_code=500,
                case_id=case_id,
            )
        return destination

    def resolve_reference(self, case_id: str, recorded_path: str) -> Path:
        """Resolve a stored reference volume. The path must be the reference file."""
        if not recorded_path or ".." in recorded_path or recorded_path.startswith(("/", "\\")):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Storage path escaped the case directory.",
                status_code=500,
                case_id=case_id,
            )
        root = self._case_root(case_id)
        reference_dir = (root / "reference").resolve()
        candidate = (self.upload_root / recorded_path).resolve()
        self._assert_inside(candidate)
        if candidate.parent != reference_dir or candidate.name not in {
            "volume.nii",
            "volume.nii.gz",
        }:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Storage path escaped the reference directory.",
                status_code=500,
                case_id=case_id,
            )
        if not candidate.is_file():
            raise AppError(
                ErrorCode.REFERENCE_VOLUME_NOT_FOUND,
                "The reference volume file is missing.",
                status_code=404,
                case_id=case_id,
            )
        return candidate

    def destination_for(self, case_id: str, stored_name: str) -> Path:
        if stored_name != Path(stored_name).name or ".." in stored_name:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Refusing to write an unsafe storage filename.",
                status_code=500,
                case_id=case_id,
            )
        dest = self.paths_for(case_id).input_dir / stored_name
        self._assert_inside(dest)
        return dest

    def write_metadata(self, case_id: str, payload: dict[str, object]) -> None:
        paths = self.prepare_case(case_id)
        serialized = json.dumps(payload, indent=2, default=str)
        paths.metadata_file.write_text(serialized, encoding="utf-8")

    def cleanup_temp_files(self, case_id: str) -> None:
        """Remove any temporary files left in the case directory."""
        try:
            paths = self.paths_for(case_id)
            if not paths.root.exists():
                return
            for f in paths.output_dir.iterdir():
                if f.is_file() and f.name.endswith(".tmp"):
                    f.unlink(missing_ok=True)
            for f in paths.input_dir.iterdir():
                if f.is_file() and f.name.endswith(".tmp"):
                    f.unlink(missing_ok=True)
            if paths.jobs_dir.is_dir():
                for f in paths.jobs_dir.glob("*/*.tmp"):
                    if f.is_file():
                        f.unlink(missing_ok=True)
        except Exception:
            pass # Best effort

    def resolve_artifact(self, case_id: str, artifact: str) -> Path:
        """Resolve an allowlisted viewer artifact inside the case directory.

        The artifact name is never joined into a path until it matches
        VIEWER_ARTIFACTS exactly. Path traversal, absolute paths, and
        unknown names are rejected.
        """
        if not _is_safe_artifact_name(artifact) or artifact not in VIEWER_ARTIFACTS:
            raise AppError(
                ErrorCode.INVALID_ARTIFACT,
                "Unknown artifact. Allowed values: t1, t1ce, t2, flair, segmentation.",
                status_code=400,
                case_id=case_id,
            )
        folder, stem = VIEWER_ARTIFACTS[artifact]
        paths = self.paths_for(case_id)
        base = paths.input_dir if folder == "input" else paths.output_dir
        self._assert_inside(base)
        for extension in ALLOWED_NIFTI_EXTENSIONS:
            candidate = (base / f"{stem}{extension}").resolve()
            self._assert_inside(candidate)
            if candidate.is_file():
                return candidate
        raise AppError(
            ErrorCode.ARTIFACT_NOT_FOUND,
            f"Artifact '{artifact}' is not available for this case.",
            status_code=404,
            case_id=case_id,
        )

    def relative_to_root(self, path: Path) -> str:
        resolved = path.resolve()
        self._assert_inside(resolved)
        return str(resolved.relative_to(self.upload_root))

    def validated_case_root(self, case_id: str) -> Path | None:
        """Resolve a case directory and refuse anything outside the upload root.

        Returns None when the directory is already absent. Raises on traversal,
        a symlink that resolves outside storage, or a path that is a storage
        root. Does not delete.
        """
        root = self._case_root(case_id)
        if not root.exists():
            return None
        self._assert_inside(root)
        if root == self.upload_root or root == self.cases_root:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Refusing to delete a storage root.",
                status_code=500,
            )
        return root

    def delete_case(self, case_id: str) -> bool:
        """Remove a case's entire directory tree. Irreversible.

        The path is built by `_case_root`, which rejects traversal and asserts
        the result sits inside the upload root, so this can never be pointed at
        a directory outside storage. A case whose directory is already gone is
        not an error: the caller's intent is that it no longer exist.

        Returns True when a directory was removed.
        """
        root = self.validated_case_root(case_id)
        if root is None:
            return False
        # Re-assert on the resolved path immediately before the destructive
        # call, so nothing between construction and deletion can widen it.
        self._assert_inside(root)
        if root == self.upload_root or root == self.cases_root:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Refusing to delete a storage root.",
                status_code=500,
            )
        shutil.rmtree(root)
        return True

    def _case_root(self, case_id: str) -> Path:
        if not case_id or any(part in case_id for part in ("/", "\\", "..")):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Invalid case identifier.",
                status_code=500,
            )
        root = (self.cases_root / case_id).resolve()
        self._assert_inside(root)
        return root

    def _assert_inside(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved != self.upload_root and self.upload_root not in resolved.parents:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Storage path escaped the upload root.",
                status_code=500,
            )


def _assert_safe_identifier(identifier: str, case_id: str | None = None) -> None:
    if (
        not identifier
        or not identifier.isascii()
        or any(part in identifier for part in ("/", "\\", ".."))
        or not identifier.replace("-", "").isalnum()
    ):
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Invalid job identifier.",
            status_code=500,
            case_id=case_id,
        )


def _is_safe_artifact_name(artifact: str) -> bool:
    if not artifact or not artifact.isascii():
        return False
    if artifact != artifact.strip():
        return False
    if "/" in artifact or "\\" in artifact or ".." in artifact:
        return False
    if Path(artifact).is_absolute() or Path(artifact).name != artifact:
        return False
    return artifact.isalnum() or artifact.replace("_", "").isalnum()


def metadata_dict(payload: object) -> dict[str, object]:
    if hasattr(payload, "__dataclass_fields__"):
        return asdict(payload)  # type: ignore[arg-type]
    if isinstance(payload, dict):
        return payload
    raise TypeError("Unsupported metadata payload")
