"""Measurement exports.

One row per region, with the case, result and model identifiers repeated on
every row. That redundancy is deliberate: rows from many cases concatenate into
one sheet and each stays self-describing, which is the whole point of exporting
to CSV rather than reading the JSON.

Nothing here computes a measurement. It serialises what the result already
carries, so an export can never disagree with the screen.
"""

from __future__ import annotations

import csv
import io

from app.schemas.results import ResultResponse
from app.services.report_pdf import (  # noqa: F401
    PDF_DISCLAIMER,
    ReportCapture,
    report_pdf,
    report_pdf_filename,
)

COLUMNS: tuple[str, ...] = (
    "case_id",
    "result_id",
    "job_id",
    "inference_source",
    "model_version",
    "synthetic",
    "input_similarity_status",
    # Which numbering the uploaded ground truth used, so a Dice column is never
    # read as though it came from the canonical labels when it did not. Empty
    # when the case carried no ground truth.
    "ground_truth_label_convention",
    "region_kind",
    "region",
    "label",
    "composite_key",
    "member_labels",
    "present",
    "voxel_count",
    "volume_mm3",
    "volume_cm3",
    "max_3d_mm",
    "major_axis_mm",
    "minor_axis_mm",
    "bidimensional_product_mm2",
    "dice",
    "hd95_mm",
    "voxel_spacing_mm",
)

# Stated in the filename and in the README the download links to, not inside the
# data, so the file stays machine-readable.
FILENAME_TEMPLATE = "measurements_{result_id}.csv"


def _extent_columns(extent: object) -> dict[str, object]:
    if extent is None:
        return {
            "max_3d_mm": "",
            "major_axis_mm": "",
            "minor_axis_mm": "",
            "bidimensional_product_mm2": "",
        }
    return {
        "max_3d_mm": round(extent.max_3d_mm, 4),
        "major_axis_mm": round(extent.major_axis_mm, 4),
        "minor_axis_mm": round(extent.minor_axis_mm, 4),
        "bidimensional_product_mm2": round(extent.bidimensional_product_mm2, 4),
    }


def measurements_csv(response: ResultResponse) -> str:
    """Serialise a result's regions, extents and metrics as CSV text."""
    measurements = response.measurements
    evaluation = response.evaluation

    dice_by_label: dict[int, float] = {}
    hd95_by_label: dict[int, float] = {}
    for metric in evaluation.per_class or []:
        if metric.dice is not None:
            dice_by_label[metric.label] = metric.dice.value
        if metric.hd95 is not None and metric.hd95.defined and metric.hd95.value_mm is not None:
            hd95_by_label[metric.label] = metric.hd95.value_mm

    dice_by_key: dict[str, float] = {}
    hd95_by_key: dict[str, float] = {}
    for metric in evaluation.per_composite or []:
        if metric.dice is not None:
            dice_by_key[metric.key] = metric.dice.value
        if metric.hd95 is not None and metric.hd95.defined and metric.hd95.value_mm is not None:
            hd95_by_key[metric.key] = metric.hd95.value_mm

    spacing = (
        " x ".join(f"{v:g}" for v in measurements.voxel_spacing_mm)
        if measurements.voxel_spacing_mm
        else ""
    )

    common = {
        "case_id": response.case_id,
        "result_id": response.result_id,
        "job_id": response.job_id,
        "inference_source": response.inference_source,
        "model_version": response.model_version or "",
        "synthetic": measurements.synthetic,
        "input_similarity_status": response.input_similarity.status,
        "ground_truth_label_convention": evaluation.ground_truth_label_convention or "",
        "voxel_spacing_mm": spacing,
    }

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()

    # Nested regions first: they are what a reader acts on.
    for composite in measurements.composites or []:
        writer.writerow(
            {
                **common,
                "region_kind": "composite",
                "region": composite.region,
                "label": "",
                "composite_key": composite.key,
                "member_labels": " ".join(str(v) for v in composite.labels),
                "present": composite.present,
                "voxel_count": composite.voxel_count,
                "volume_mm3": round(composite.volume_mm3, 4),
                "volume_cm3": round(composite.volume_cm3, 6),
                "dice": (
                    round(dice_by_key[composite.key], 6) if composite.key in dice_by_key else ""
                ),
                "hd95_mm": (
                    round(hd95_by_key[composite.key], 4) if composite.key in hd95_by_key else ""
                ),
                **_extent_columns(composite.extent),
            }
        )

    # Beside the nested regions, not one of them. Omitted when the stored
    # result has no non-enhancing measurement — a missing row, not a zero.
    non_enhancing = measurements.non_enhancing
    if non_enhancing is not None:
        writer.writerow(
            {
                **common,
                "region_kind": "non_enhancing",
                "region": non_enhancing.region,
                "label": "",
                "composite_key": non_enhancing.key,
                "member_labels": " ".join(str(value) for value in non_enhancing.labels),
                "present": non_enhancing.present,
                "voxel_count": non_enhancing.voxel_count,
                "volume_mm3": round(non_enhancing.volume_mm3, 4),
                "volume_cm3": round(non_enhancing.volume_cm3, 6),
                "dice": "",
                "hd95_mm": "",
                **_extent_columns(non_enhancing.extent),
            }
        )

    for region in measurements.regions or []:
        writer.writerow(
            {
                **common,
                "region_kind": "label",
                "region": region.region,
                "label": region.label,
                "composite_key": "",
                "member_labels": str(region.label),
                "present": region.present,
                "voxel_count": region.voxel_count,
                "volume_mm3": round(region.volume_mm3, 4),
                "volume_cm3": round(region.volume_cm3, 6),
                "dice": round(dice_by_label[region.label], 6) if region.label in dice_by_label else "",
                "hd95_mm": (
                    round(hd95_by_label[region.label], 4) if region.label in hd95_by_label else ""
                ),
                **_extent_columns(region.extent),
            }
        )

    # Total foreground as its own row, so a sheet summed by hand cannot
    # double-count the nested regions above.
    writer.writerow(
        {
            **common,
            "region_kind": "total",
            "region": "Total foreground",
            "label": "",
            "composite_key": "",
            "member_labels": "1 2 4",
            "present": measurements.foreground_voxels > 0,
            "voxel_count": measurements.foreground_voxels,
            "volume_mm3": round(measurements.foreground_volume_mm3, 4),
            "volume_cm3": round(measurements.foreground_volume_cm3, 6),
            "dice": "",
            "hd95_mm": "",
            **_extent_columns(None),
        }
    )

    return buffer.getvalue()
