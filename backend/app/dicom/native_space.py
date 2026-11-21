"""Map a mask produced in SRI24 atlas space back onto a source series' voxel grid.

The models run on the ``clinical-dicom-v2`` output: 1 mm isotropic, skull-stripped,
rigidly registered to SRI24. A segmentation therefore lives in **atlas** space. A
conformant DICOM-SEG or RTSTRUCT must be expressed on the **source series** grid,
because that is what its SOP Instance UIDs and frame of reference describe.

Greedy writes its matrices in RAS and maps *fixed-space* points to *moving-space*
points (``register_runner`` declares both, and ``preprocess_engine`` refuses a run
whose declaration differs or whose matrix is not a proper rigid transform). The
registration is anchored on T1ce:

    t1ce   : fixed = SRI24 atlas, moving = native T1ce   -> atlas RAS to T1ce RAS
    others : fixed = native T1ce, moving = native <mod>  -> T1ce RAS to <mod> RAS

so ``atlas -> <mod>`` composes as ``M_mod @ M_t1ce``.

Because every matrix is rigid, the inverse is exact: no optimisation, no
re-registration and no interpolation of the transform is needed at export time.
Nearest-neighbour sampling is the only resampling applied, which keeps a label
map a label map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.dicom.geometry import dicom_affine

RIGID_TOLERANCE = 1e-4


class NativeSpaceError(ValueError):
    """The mask cannot be expressed on the source grid from the recorded data."""


@dataclass(frozen=True)
class SeriesGrid:
    """The voxel grid of one source DICOM series, as the pipeline assembled it.

    ``shape`` is ``(columns, rows, slices)`` and axis 2 is ordered to match
    ``sop_instance_uids``, exactly as ``series.assemble_series`` built it. The
    export depends on that pairing, so it is carried as one object rather than
    two parallel values a caller could reorder.
    """

    shape: tuple[int, int, int]
    image_orientation: tuple[float, float, float, float, float, float]
    origin_lps: tuple[float, float, float]
    pixel_spacing: tuple[float, float]
    slice_spacing: float
    sop_instance_uids: tuple[str, ...]
    positions_mm: tuple[float, ...] = ()
    series_instance_uid: str | None = None
    frame_of_reference_uid: str | None = None
    sop_class_uid: str | None = None

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or any(int(n) <= 0 for n in self.shape):
            raise NativeSpaceError("the series grid must have three positive dimensions")
        if len(self.sop_instance_uids) != int(self.shape[2]):
            raise NativeSpaceError(
                "the number of SOP Instance UIDs does not match the number of slices; "
                "the export cannot say which instance a frame belongs to"
            )
        if any(not uid for uid in self.sop_instance_uids):
            raise NativeSpaceError("a slice has no SOP Instance UID")
        if float(self.slice_spacing) <= 0.0:
            raise NativeSpaceError("slice spacing must be positive")

    @property
    def affine(self) -> np.ndarray:
        """Voxel-to-RAS affine, axis 0 following the DICOM column direction."""
        return dicom_affine(
            self.image_orientation, self.origin_lps, self.pixel_spacing, self.slice_spacing
        )

    def slice_origin_lps(self, index: int) -> tuple[float, float, float]:
        """ImagePositionPatient for one slice, in LPS millimetres."""
        affine = self.affine
        ras = affine @ np.array([0.0, 0.0, float(index), 1.0])
        return (-float(ras[0]), -float(ras[1]), float(ras[2]))


def is_rigid(matrix: np.ndarray, tolerance: float = RIGID_TOLERANCE) -> bool:
    """True when ``matrix`` is a proper rigid 4x4 transform."""
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (4, 4) or not bool(np.all(np.isfinite(array))):
        return False
    if not np.allclose(array[3], [0.0, 0.0, 0.0, 1.0], atol=tolerance):
        return False
    rotation = array[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=tolerance):
        return False
    return bool(abs(float(np.linalg.det(rotation)) - 1.0) <= tolerance)


def compose_atlas_to_native(
    matrices: dict[str, object], modality: str
) -> np.ndarray:
    """Atlas-RAS to native-RAS for one modality, from the recorded matrices.

    ``matrices`` is the provenance block: ``{name: {"matrix": 4x4 list}}``. The
    T1ce matrix is always required, because every other modality is registered to
    T1ce rather than to the atlas.
    """
    def read(name: str) -> np.ndarray:
        entry = matrices.get(name)
        if isinstance(entry, dict):
            entry = entry.get("matrix")
        if entry is None:
            raise NativeSpaceError(
                f"the recorded transforms do not include '{name}', so the mask cannot "
                "be mapped onto the source grid"
            )
        array = np.asarray(entry, dtype=np.float64)
        if not is_rigid(array):
            raise NativeSpaceError(
                f"the recorded '{name}' transform is not a proper rigid transform"
            )
        return array

    atlas_to_t1ce = read("t1ce")
    key = (modality or "").strip().lower()
    if key in ("t1ce", "t1c", "t1gd"):
        return atlas_to_t1ce
    return read(key) @ atlas_to_t1ce


def resample_mask_to_series(
    mask: np.ndarray,
    mask_affine: np.ndarray,
    grid: SeriesGrid,
    atlas_to_native: np.ndarray,
) -> np.ndarray:
    """Nearest-neighbour resample an atlas-space label map onto ``grid``.

    Returns an integer array shaped ``grid.shape``. Voxels that fall outside the
    mask are 0, which is the background label; nothing is extrapolated.
    """
    labels = np.asarray(mask)
    if labels.ndim != 3:
        raise NativeSpaceError("the mask must be a 3-D label map")
    if not is_rigid(atlas_to_native):
        raise NativeSpaceError("the atlas-to-native transform is not a proper rigid transform")

    source_affine = np.asarray(mask_affine, dtype=np.float64)
    if source_affine.shape != (4, 4) or not bool(np.all(np.isfinite(source_affine))):
        raise NativeSpaceError("the mask affine is not a finite 4x4 matrix")

    # native voxel -> native RAS -> atlas RAS -> atlas voxel
    native_to_atlas = np.linalg.inv(atlas_to_native)
    combined = np.linalg.inv(source_affine) @ native_to_atlas @ grid.affine

    columns, rows, slices = (int(n) for n in grid.shape)
    out = np.zeros((columns, rows, slices), dtype=np.int16)

    # One slice at a time: a whole-volume index grid for a clinical series is
    # large, and a per-slice pass keeps peak memory proportional to one plane.
    grid_i, grid_j = np.meshgrid(
        np.arange(columns, dtype=np.float64), np.arange(rows, dtype=np.float64), indexing="ij"
    )
    flat_i = grid_i.reshape(-1)
    flat_j = grid_j.reshape(-1)
    ones = np.ones_like(flat_i)
    shape = np.asarray(labels.shape, dtype=np.int64)

    for k in range(slices):
        coords = np.stack([flat_i, flat_j, np.full_like(flat_i, float(k)), ones])
        atlas = combined @ coords
        indices = np.rint(atlas[:3]).astype(np.int64)
        inside = np.ones(indices.shape[1], dtype=bool)
        for axis in range(3):
            inside &= (indices[axis] >= 0) & (indices[axis] < shape[axis])
        if not inside.any():
            continue
        plane = np.zeros(indices.shape[1], dtype=np.int16)
        plane[inside] = labels[
            indices[0][inside], indices[1][inside], indices[2][inside]
        ].astype(np.int16)
        out[:, :, k] = plane.reshape(columns, rows)
    return out
