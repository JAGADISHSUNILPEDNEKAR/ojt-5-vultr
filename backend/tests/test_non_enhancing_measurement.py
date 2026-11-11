"""Non-enhancing / T2-FLAIR signal, reported beside WT, TC and ET.

The composite is stored labels 1 and 2. Label 4 is excluded. Distances and
volumes use the same helpers as the nested regions. A missing historical
field stays null; an empty mask is a measured zero with no extent.
"""

from __future__ import annotations

import csv
import io
import math
from datetime import date, datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError
from pypdf import PdfReader

from app.core.constants import (
    BRATS_ED,
    BRATS_ET,
    BRATS_NCR,
    COMPOSITE_REGIONS,
    NON_ENHANCING_CAVEAT,
    NON_ENHANCING_LABELS,
)
from app.schemas.classification import ClassificationInfo, UnsupportedTask
from app.schemas.grade import WhoGradeInfo
from app.schemas.results import (
    CompositeRegionStats,
    EvaluationInfo,
    ExtentStats,
    InputSimilarityInfo,
    MeasurementsInfo,
    NonEnhancingMeasurement,
    RegionStats,
    ResultResponse,
    SegmentationInfo,
    SlotPlausibilityInfo,
)
from app.services.export_service import measurements_csv
from app.services.measurement_service import MeasurementService
from app.services.tumor_board_pdf import tumor_board_pdf
from app.services.tumor_board_service import (
    PathologyView,
    StoredMeasurements,
    TumorBoardPacket,
    VolumeRow,
    parse_stored_measurements,
)

CAVEAT = (
    "T2/FLAIR signal is not specific to tumour. "
    "It may include treatment effect and gliosis."
)


def _service() -> MeasurementService:
    return MeasurementService()


def _by_key(result: MeasurementsInfo) -> dict[str, CompositeRegionStats]:
    assert result.composites is not None
    return {item.key: item for item in result.composites}


def test_composite_membership_is_labels_1_and_2_and_leaves_wt_tc_et_alone() -> None:
    assert NON_ENHANCING_LABELS == (BRATS_NCR, BRATS_ED)
    assert COMPOSITE_REGIONS == {
        "WT": (BRATS_NCR, BRATS_ED, BRATS_ET),
        "TC": (BRATS_NCR, BRATS_ET),
        "ET": (BRATS_ET,),
    }
    assert "NE" not in COMPOSITE_REGIONS

    seg = np.zeros((8, 8, 8), dtype=np.int16)
    seg[1, 1, 1] = 1
    seg[2, 1, 1] = 2
    seg[3, 1, 1] = 4
    seg[4, 1, 1] = 3  # not a stored BraTS label in this application
    before = seg.copy()

    result = _service().compute_measurements(seg, (1.0, 1.0, 1.0))

    assert np.array_equal(seg, before)
    assert int(np.sum(seg == 3)) == 1
    signal = result.non_enhancing
    assert signal is not None
    assert signal.key == "NE"
    assert signal.labels == [1, 2]
    assert signal.source == "segmentation_mask"
    assert signal.voxel_count == 2
    assert signal.volume_mm3 == pytest.approx(2.0)
    assert signal.volume_cm3 == pytest.approx(0.002)
    assert signal.present is True
    assert signal.caveat == CAVEAT

    regions = _by_key(result)
    assert [item.key for item in result.composites or []] == ["WT", "TC", "ET"]
    assert regions["WT"].voxel_count == 3
    assert regions["TC"].voxel_count == 2
    assert regions["ET"].voxel_count == 1
    assert regions["WT"].labels == [1, 2, 4]
    assert signal.voxel_count == regions["WT"].voxel_count - regions["ET"].voxel_count


def test_empty_mask_is_a_measured_zero_with_no_extent() -> None:
    result = _service().compute_measurements(np.zeros((6, 6, 6), dtype=np.int16), (1.0, 1.0, 1.0))
    signal = result.non_enhancing
    assert signal is not None
    assert signal.present is False
    assert signal.voxel_count == 0
    assert signal.volume_mm3 == 0.0
    assert signal.volume_cm3 == 0.0
    assert signal.extent is None
    assert signal.bounding_box is None
    assert signal.centroid_scanner_mm is None
    regions = _by_key(result)
    assert regions["WT"].voxel_count == 0
    assert regions["ET"].present is False


def test_single_voxel_has_zero_diameter_and_anisotropic_volume() -> None:
    seg = np.zeros((6, 6, 6), dtype=np.int16)
    seg[1, 2, 3] = 1
    spacing = (1.5, 2.0, 4.0)

    result = _service().compute_measurements(seg, spacing)
    signal = result.non_enhancing
    assert signal is not None and signal.extent is not None
    assert signal.present is True
    assert signal.volume_mm3 == pytest.approx(12.0)
    assert signal.volume_cm3 == pytest.approx(0.012)
    assert signal.extent.max_3d_mm == 0.0
    assert signal.extent.bidimensional_product_mm2 == 0.0
    assert signal.centroid_voxel_mm_offset == pytest.approx([1.5, 4.0, 12.0])
    assert _by_key(result)["ET"].voxel_count == 0
    assert _by_key(result)["WT"].voxel_count == 1


def test_disconnected_regions_use_spacing_not_the_affine_for_diameter() -> None:
    seg = np.zeros((10, 10, 6), dtype=np.int16)
    seg[0, 0, 2] = 1
    seg[3, 0, 2] = 2
    seg[0, 0, 0] = 4
    seg[9, 9, 5] = 4
    spacing = (2.0, 1.0, 1.0)
    affine = np.array(
        [
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 20.0],
            [0.0, 0.0, 1.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    result = _service().compute_measurements(seg, spacing, affine=affine)
    signal = result.non_enhancing
    assert signal is not None and signal.extent is not None
    # Centre-to-centre along axis 0: 3 voxels × 2 mm. The affine scale is 1 mm
    # per index, and that scale is not the diameter definition.
    assert signal.voxel_count == 2
    assert signal.volume_mm3 == pytest.approx(4.0)
    assert signal.volume_cm3 == pytest.approx(0.004)
    assert signal.extent.max_3d_mm == pytest.approx(6.0)
    assert signal.extent.major_axis_mm == pytest.approx(6.0)
    assert signal.extent.minor_axis_mm == pytest.approx(0.0)
    assert signal.extent.bidimensional_product_mm2 == pytest.approx(0.0)
    assert signal.extent.reference_slice_index == 2
    assert signal.extent.reference_slice_axis == 2
    assert signal.centroid_voxel_mm_offset == pytest.approx([3.0, 0.0, 2.0])
    assert signal.centroid_scanner_mm == pytest.approx([8.5, 20.0, 32.0])
    assert _by_key(result)["ET"].voxel_count == 2
    assert _by_key(result)["WT"].extent is not None
    assert _by_key(result)["WT"].extent.max_3d_mm > signal.extent.max_3d_mm


def test_irregular_mask_diameter_is_the_farthest_voxel_centres() -> None:
    seg = np.zeros((6, 6, 4), dtype=np.int16)
    for index in ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2)):
        seg[index[0], index[1], 0] = 2

    result = _service().compute_measurements(seg, (1.0, 1.0, 1.0))
    signal = result.non_enhancing
    assert signal is not None and signal.extent is not None
    assert signal.voxel_count == 5
    assert signal.volume_cm3 == pytest.approx(0.005)
    assert signal.extent.max_3d_mm == pytest.approx(math.sqrt(8.0))
    assert signal.extent.bidimensional_product_mm2 == pytest.approx(
        signal.extent.major_axis_mm * signal.extent.minor_axis_mm
    )
    assert signal.extent.bidimensional_product_mm2 > 0.0
    assert _by_key(result)["TC"].voxel_count == 0


def test_slab_matches_the_established_extent_and_excludes_enhancing_tumour() -> None:
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[2:8, 3:6, 4:5] = 2
    seg[0, 0, 0] = 4

    result = _service().compute_measurements(seg, (1.0, 1.0, 1.0))
    signal = result.non_enhancing
    assert signal is not None and signal.extent is not None
    assert signal.voxel_count == 18
    assert signal.volume_mm3 == pytest.approx(18.0)
    assert signal.extent.max_3d_mm == pytest.approx(math.sqrt(5**2 + 2**2))
    assert signal.extent.major_axis_mm == pytest.approx(math.sqrt(29))
    assert signal.extent.bidimensional_product_mm2 == pytest.approx(
        signal.extent.major_axis_mm * signal.extent.minor_axis_mm
    )
    assert _by_key(result)["ET"].voxel_count == 1
    assert _by_key(result)["WT"].voxel_count == 19


def test_identity_affine_absence_leaves_the_scanner_centroid_null() -> None:
    seg = np.zeros((5, 5, 5), dtype=np.int16)
    seg[1:3, 1:3, 1:3] = 2
    result = _service().compute_measurements(seg, (1.0, 1.0, 1.0))
    signal = result.non_enhancing
    assert signal is not None
    assert signal.centroid_voxel_mm_offset is not None
    assert signal.centroid_scanner_mm is None


def test_missing_historical_field_stays_null() -> None:
    stored = {
        "synthetic": False,
        "voxel_spacing_mm": [1.0, 1.0, 1.0],
        "foreground_voxels": 4,
        "foreground_volume_cm3": 3.5,
        "composites": [
            {
                "key": "WT",
                "region": "WT (Whole Tumor)",
                "labels": [1, 2, 4],
                "voxel_count": 4,
                "volume_mm3": 3500.0,
                "volume_cm3": 3.5,
                "present": True,
            }
        ],
    }
    parsed = MeasurementsInfo.model_validate(stored)
    assert parsed.non_enhancing is None
    assert parsed.model_dump()["non_enhancing"] is None
    assert parsed.composites is not None
    assert parsed.composites[0].volume_cm3 == 3.5
    assert parsed.composites[0].key == "WT"

    explicit = MeasurementsInfo.model_validate({**stored, "non_enhancing": None})
    assert explicit.non_enhancing is None


def test_measured_zero_round_trips_and_a_weakened_caveat_is_rejected() -> None:
    empty = NonEnhancingMeasurement(
        region="NE (Non-enhancing / T2-FLAIR signal)",
        labels=[1, 2],
        voxel_count=0,
        volume_mm3=0.0,
        volume_cm3=0.0,
        present=False,
        caveat=NON_ENHANCING_CAVEAT,
    )
    restored = NonEnhancingMeasurement.model_validate_json(empty.model_dump_json())
    assert restored.volume_cm3 == 0.0
    assert restored.present is False
    assert restored.extent is None
    assert restored.caveat == CAVEAT

    with pytest.raises(ValidationError):
        NonEnhancingMeasurement(
            region="NE",
            labels=[1, 2],
            voxel_count=1,
            volume_mm3=1.0,
            volume_cm3=0.001,
            present=True,
            caveat="Confirmed non-enhancing tumour volume.",
        )
    with pytest.raises(ValidationError):
        NonEnhancingMeasurement(
            region="NE",
            labels=[2],
            voxel_count=1,
            volume_mm3=1.0,
            volume_cm3=0.001,
            present=True,
            caveat=NON_ENHANCING_CAVEAT,
        )


def _result(measurements: MeasurementsInfo) -> ResultResponse:
    return ResultResponse(
        result_id="result-1",
        job_id="job-1",
        case_id="case-1",
        status="COMPLETED",
        inference_source="mock",
        segmentation=SegmentationInfo(available=True),
        measurements=measurements,
        evaluation=EvaluationInfo(available=False),
        classification=ClassificationInfo(
            status="not_available",
            who_grade=UnsupportedTask(status="not_implemented", reason="No grade labels."),
            benign_malignant=UnsupportedTask(status="not_implemented", reason="No malignancy labels."),
            message="No classifier is loaded.",
        ),
        who_grade=WhoGradeInfo(status="not_available", message="No grade model is loaded."),
        input_similarity=InputSimilarityInfo(status="not_available", detail="No reference set."),
        slot_plausibility=SlotPlausibilityInfo(status="not_available", detail="Not run."),
    )


def _signal(**overrides: object) -> NonEnhancingMeasurement:
    payload: dict[str, object] = {
        "region": "NE (Non-enhancing / T2-FLAIR signal)",
        "labels": [1, 2],
        "voxel_count": 8,
        "volume_mm3": 1250.0,
        "volume_cm3": 1.25,
        "present": True,
        "extent": ExtentStats(
            max_3d_mm=6.0,
            major_axis_mm=6.0,
            minor_axis_mm=0.0,
            bidimensional_product_mm2=0.0,
            reference_slice_index=2,
            reference_slice_axis=2,
        ),
        "caveat": NON_ENHANCING_CAVEAT,
    }
    payload.update(overrides)
    return NonEnhancingMeasurement.model_validate(payload)


def test_csv_serialises_the_stored_signal_and_omits_a_missing_one() -> None:
    whole = CompositeRegionStats(
        key="WT",
        region="WT (Whole Tumor)",
        labels=[1, 2, 4],
        voxel_count=20,
        volume_mm3=9000.0,
        volume_cm3=9.0,
        present=True,
    )
    present = MeasurementsInfo(
        synthetic=True,
        composites=[whole],
        non_enhancing=_signal(),
    )
    rows = list(csv.DictReader(io.StringIO(measurements_csv(_result(present)))))
    composites = {row["composite_key"]: row for row in rows if row["region_kind"] == "composite"}
    signal_rows = [row for row in rows if row["region_kind"] == "non_enhancing"]

    assert set(composites) == {"WT"}
    assert composites["WT"]["volume_cm3"] == "9.0"
    assert len(signal_rows) == 1
    assert signal_rows[0]["composite_key"] == "NE"
    assert signal_rows[0]["member_labels"] == "1 2"
    assert signal_rows[0]["volume_cm3"] == "1.25"
    assert signal_rows[0]["max_3d_mm"] == "6.0"
    assert signal_rows[0]["dice"] == ""

    missing = MeasurementsInfo(synthetic=True, composites=[whole], non_enhancing=None)
    missing_rows = list(csv.DictReader(io.StringIO(measurements_csv(_result(missing)))))
    assert [row["region_kind"] for row in missing_rows].count("non_enhancing") == 0
    assert all(row["volume_cm3"] != "0.0" or row["composite_key"] != "NE" for row in missing_rows)


def test_tumor_board_reads_the_stored_volume_without_filling_a_missing_one() -> None:
    parsed = parse_stored_measurements(
        '{"composites": ['
        '{"key": "WT", "volume_cm3": 1.25},'
        '{"key": "TC", "volume_cm3": 0},'
        '{"key": "ET", "volume_cm3": null}'
        '], "non_enhancing": {"volume_cm3": 2.5, "labels": [1, 2]}}'
    )
    assert parsed is not None
    assert parsed.whole_tumor_cm3 == 1.25
    assert parsed.tumor_core_cm3 == 0.0
    assert parsed.enhancing_cm3 is None
    assert parsed.non_enhancing_cm3 == 2.5

    historical = parse_stored_measurements('{"composites": [{"key": "WT", "volume_cm3": 9.125}]}')
    assert historical is not None
    assert historical.whole_tumor_cm3 == 9.125
    assert historical.non_enhancing_cm3 is None

    zero = parse_stored_measurements('{"non_enhancing": {"volume_cm3": 0}}')
    assert zero is not None
    assert zero.non_enhancing_cm3 == 0.0
    assert zero.whole_tumor_cm3 is None


def test_tumor_board_pdf_prints_the_stored_signal_and_the_caveat() -> None:
    packet = TumorBoardPacket(
        case_id="case-a",
        subject_id=None,
        study_date=None,
        timepoint_label=None,
        generated_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
        disclaimer="Research prototype. Not a medical device.",
        omissions=[],
        captures=[],
        capture_omission=None,
        volume_rows=[
            VolumeRow(
                case_id="case-a",
                study_date=date(2026, 1, 1),
                timepoint_label="baseline",
                ordering_basis="study_date",
                result_id="result-a",
                measurements=StoredMeasurements(
                    whole_tumor_cm3=1.25,
                    tumor_core_cm3=0.0,
                    enhancing_cm3=None,
                    regions_cm3={},
                    derived={},
                    legacy_foreground_only=False,
                    non_enhancing_cm3=2.5,
                ),
                unavailable_reason=None,
            ),
            VolumeRow(
                case_id="case-b",
                study_date=date(2026, 2, 1),
                timepoint_label="follow-up",
                ordering_basis="study_date",
                result_id="result-b",
                measurements=StoredMeasurements(
                    whole_tumor_cm3=9.125,
                    tumor_core_cm3=None,
                    enhancing_cm3=None,
                    regions_cm3={},
                    derived={},
                    legacy_foreground_only=False,
                    non_enhancing_cm3=None,
                ),
                unavailable_reason=None,
            ),
        ],
        region_columns=[],
        derived_columns=[],
        rano_rows=[],
        rano_missing_case_ids=[],
        treatments=[],
        pathology=PathologyView(
            present=False,
            lines=[],
            entered_by="",
            entered_on=None,
            note="No pathology record is stored.",
        ),
        resection_items=[],
        resection_recorded=False,
        provenance=[],
    )
    text = " ".join(
        (page.extract_text() or "") for page in PdfReader(io.BytesIO(tumor_board_pdf(packet))).pages
    )
    flat = " ".join(text.split())
    assert "WT cm3" in flat
    assert "1.25" in flat
    assert "9.125" in flat
    assert "2.5" in flat
    assert "NE cm3" in flat
    assert "unavailable" in flat
    assert CAVEAT in flat
    assert "Not recomputed for this packet." in flat
