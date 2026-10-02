from __future__ import annotations

import numpy as np

from app.core.constants import (
    BRATS_ED,
    BRATS_ET,
    BRATS_NCR,
    COMPOSITE_REGION_NAMES,
    COMPOSITE_REGIONS,
    REGION_NAMES,
)
from app.schemas.results import (
    CompositeRegionStats,
    DerivedMeasures,
    ExtentStats,
    MeasurementsInfo,
    RegionStats,
)
from app.services import geometry


class MeasurementService:
    """Calculates geometric measurements from a semantic segmentation mask."""

    def compute_measurements(
        self,
        segmentation: np.ndarray,
        spacing: tuple[float, float, float],
        is_synthetic: bool = False,
        description: str | None = None,
        affine: np.ndarray | None = None,
    ) -> MeasurementsInfo:
        """Compute volumes, extents and centroids for BraTS segmentation labels.

        `affine` is optional: without it the scanner-space centroid is reported
        as ``None`` rather than guessed, and the axial plane falls back to the
        RAS+ convention the rest of the application assumes.
        """
        voxel_volume_mm3 = float(np.prod(spacing))
        slice_axis = geometry.axial_axis(affine)

        # BraTS labels: 1=NCR, 2=ED, 4=ET
        labels_of_interest = [BRATS_NCR, BRATS_ED, BRATS_ET]

        regions = []
        total_foreground_voxels = 0
        volume_cm3_by_label: dict[int, float] = {}

        for label in labels_of_interest:
            mask = segmentation == label
            voxel_count = int(np.sum(mask))
            total_foreground_voxels += voxel_count

            volume_mm3 = float(voxel_count * voxel_volume_mm3)
            volume_cm3 = volume_mm3 / 1000.0
            volume_cm3_by_label[label] = volume_cm3

            present = voxel_count > 0
            shape = self._mask_shape(mask, spacing, slice_axis, affine) if present else None

            regions.append(
                RegionStats(
                    region=REGION_NAMES.get(label, f"Label {label}"),
                    label=label,
                    voxel_count=voxel_count,
                    volume_mm3=volume_mm3,
                    volume_cm3=volume_cm3,
                    present=present,
                    bounding_box=shape["bounding_box"] if shape else None,
                    centroid_voxel_mm_offset=shape["centroid_offset"] if shape else None,
                    centroid_scanner_mm=shape["centroid_scanner"] if shape else None,
                    extent=shape["extent"] if shape else None,
                )
            )

        composites = []
        volume_cm3_by_key: dict[str, float] = {}

        for key, labels in COMPOSITE_REGIONS.items():
            mask = np.isin(segmentation, labels)
            voxel_count = int(np.sum(mask))
            volume_mm3 = float(voxel_count * voxel_volume_mm3)
            volume_cm3 = volume_mm3 / 1000.0
            volume_cm3_by_key[key] = volume_cm3

            present = voxel_count > 0
            shape = self._mask_shape(mask, spacing, slice_axis, affine) if present else None

            composites.append(
                CompositeRegionStats(
                    key=key,
                    region=COMPOSITE_REGION_NAMES[key],
                    labels=list(labels),
                    voxel_count=voxel_count,
                    volume_mm3=volume_mm3,
                    volume_cm3=volume_cm3,
                    present=present,
                    bounding_box=shape["bounding_box"] if shape else None,
                    centroid_voxel_mm_offset=shape["centroid_offset"] if shape else None,
                    centroid_scanner_mm=shape["centroid_scanner"] if shape else None,
                    extent=shape["extent"] if shape else None,
                )
            )

        foreground_volume_mm3 = float(total_foreground_voxels * voxel_volume_mm3)

        return MeasurementsInfo(
            synthetic=is_synthetic,
            description=description,
            voxel_spacing_mm=list(spacing),
            voxel_volume_mm3=voxel_volume_mm3,
            foreground_voxels=total_foreground_voxels,
            foreground_volume_mm3=foreground_volume_mm3,
            foreground_volume_cm3=foreground_volume_mm3 / 1000.0,
            regions=regions,
            composites=composites,
            derived=self._derive(volume_cm3_by_label, volume_cm3_by_key),
        )

    def _mask_shape(
        self,
        mask: np.ndarray,
        spacing: tuple[float, float, float],
        slice_axis: int,
        affine: np.ndarray | None,
    ) -> dict:
        """Bounding box, both centroids and the extents of one non-empty mask."""
        coords = np.argwhere(mask)
        min_coords = coords.min(axis=0)
        max_coords = coords.max(axis=0)

        centroid_voxel = coords.mean(axis=0)
        major, minor, slice_index = geometry.in_plane_extent(mask, spacing, slice_axis)

        return {
            "bounding_box": {"min": min_coords.tolist(), "max": max_coords.tolist()},
            # Voxel index × spacing. Not a scanner coordinate; the affine
            # origin and direction are deliberately not applied here.
            "centroid_offset": (centroid_voxel * np.asarray(spacing)).tolist(),
            "centroid_scanner": geometry.to_scanner_mm(centroid_voxel, affine),
            "extent": ExtentStats(
                max_3d_mm=geometry.max_extent_mm(mask, spacing),
                major_axis_mm=major,
                minor_axis_mm=minor,
                bidimensional_product_mm2=major * minor,
                reference_slice_index=slice_index,
                reference_slice_axis=slice_axis,
            ),
        }

    def _derive(
        self,
        volume_cm3_by_label: dict[int, float],
        volume_cm3_by_key: dict[str, float],
    ) -> DerivedMeasures:
        """Ratios off the volumes, with an empty denominator left as None."""
        core = volume_cm3_by_key.get("TC", 0.0)
        necrotic = volume_cm3_by_label.get(BRATS_NCR, 0.0)
        edema = volume_cm3_by_label.get(BRATS_ED, 0.0)

        return DerivedMeasures(
            enhancing_tumor_present=volume_cm3_by_label.get(BRATS_ET, 0.0) > 0.0,
            necrotic_fraction_of_core=(necrotic / core) if core > 0.0 else None,
            edema_to_core_ratio=(edema / core) if core > 0.0 else None,
        )
