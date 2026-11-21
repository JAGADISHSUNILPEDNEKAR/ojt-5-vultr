"""Item 21 conformance: what the SEG and RTSTRUCT actually carry."""

from __future__ import annotations

import io

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.pixels import unpack_bits
from pydicom.uid import RTStructureSetStorage, SegmentationStorage

from app.dicom.export_objects import (
    RESEARCH_LABEL_SHORT,
    ROI_NAME_PREFIX,
    ExportIdentity,
    Segment,
    build_segmentation,
    build_structure_set,
    disclaimer,
)
from app.dicom.native_space import SeriesGrid

SOURCE_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.4"


def grid(slices: int = 4) -> SeriesGrid:
    return SeriesGrid(
        shape=(8, 8, slices),
        image_orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin_lps=(-10.0, -20.0, 5.0),
        pixel_spacing=(1.5, 2.0),
        slice_spacing=3.0,
        sop_instance_uids=tuple(f"1.2.9.{i}" for i in range(slices)),
        series_instance_uid="1.2.8.80",
        frame_of_reference_uid="1.2.7.70",
        sop_class_uid=SOURCE_SOP_CLASS,
    )


def identity(**overrides) -> ExportIdentity:
    base = dict(
        model_version="unet3d-v1",
        checkpoint_id="ckpt-abc123",
        series_description="Research segmentation",
        set_name="Model structure set",
        study_instance_uid="1.2.6.60",
        patient_id="CASE-1",
    )
    base.update(overrides)
    return ExportIdentity(**base)


def labels(series: SeriesGrid) -> np.ndarray:
    array = np.zeros(series.shape, dtype=np.int16)
    array[2:5, 2:5, 1] = 1          # WT only
    array[3:5, 3:5, 2] = 2          # core
    array[4, 4, 2] = 3              # enhancing
    return array


def segments() -> list[Segment]:
    return [
        Segment(1, "WT", (1, 2, 3), interpreted_type="CTV"),
        Segment(2, "TC", (2, 3)),
        Segment(3, "ET", (3,)),
    ]


def roundtrip(dataset):
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    buffer.seek(0)
    return dcmread(buffer)


# -- the segmentation object -------------------------------------------------------------

def test_the_segmentation_is_a_binary_seg_on_the_source_study():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    assert read.SOPClassUID == SegmentationStorage
    assert read.Modality == "SEG"
    assert read.SegmentationType == "BINARY"
    assert read.BitsAllocated == 1 and read.BitsStored == 1 and read.HighBit == 0
    # The object belongs to the patient's study, and to a new series of its own.
    assert read.StudyInstanceUID == "1.2.6.60"
    assert read.SeriesInstanceUID != "1.2.8.80"


def test_the_frame_of_reference_is_the_source_series_frame():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    assert read.FrameOfReferenceUID == "1.2.7.70"


def test_every_frame_names_the_source_instance_it_came_from():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    referenced = [
        frame.DerivationImageSequence[0].SourceImageSequence[0]
        for frame in read.PerFrameFunctionalGroupsSequence
    ]
    assert all(item.ReferencedSOPClassUID == SOURCE_SOP_CLASS for item in referenced)
    assert set(item.ReferencedSOPInstanceUID for item in referenced) <= set(
        series.sop_instance_uids
    )


def test_the_referenced_series_lists_every_source_instance():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    block = read.ReferencedSeriesSequence[0]
    assert block.SeriesInstanceUID == "1.2.8.80"
    assert [item.ReferencedSOPInstanceUID for item in block.ReferencedInstanceSequence] == list(
        series.sop_instance_uids
    )


def test_only_slices_that_hold_a_segment_become_frames():
    series = grid()
    array = labels(series)
    read = roundtrip(build_segmentation(array, series, segments(), identity()))
    # WT on slices 1 and 2, TC on slice 2, ET on slice 2 -> 4 frames.
    assert int(read.NumberOfFrames) == 4
    assert len(read.PerFrameFunctionalGroupsSequence) == 4


def test_the_pixel_data_holds_the_voxel_counts_of_each_region():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    bits = unpack_bits(read.PixelData)[
        : int(read.NumberOfFrames) * read.Rows * read.Columns
    ].reshape(int(read.NumberOfFrames), read.Rows, read.Columns)
    per_segment: dict[int, int] = {}
    for frame, group in zip(bits, read.PerFrameFunctionalGroupsSequence):
        number = int(group.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        per_segment[number] = per_segment.get(number, 0) + int(frame.sum())
    # WT = 9 + 4 = 13 (nested regions included), TC = 4, ET = 1.
    assert per_segment == {1: 13, 2: 4, 3: 1}


def test_a_frame_is_written_row_major_like_dicom_expects():
    """Rows and Columns must describe the frame, not the volume's first axis."""
    series = SeriesGrid(
        shape=(4, 6, 1),                      # 4 columns, 6 rows
        image_orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin_lps=(0.0, 0.0, 0.0),
        pixel_spacing=(1.0, 1.0),
        slice_spacing=1.0,
        sop_instance_uids=("1.2.9.91",),
        series_instance_uid="1.2.8.90",
        frame_of_reference_uid="1.2.7.99",
    )
    array = np.zeros(series.shape, dtype=np.int16)
    array[0, 0, 0] = 1                        # column 0, row 0
    read = roundtrip(
        build_segmentation(array, series, [Segment(1, "WT", (1,))], identity())
    )
    assert read.Columns == 4 and read.Rows == 6
    frame = unpack_bits(read.PixelData)[: read.Rows * read.Columns].reshape(
        read.Rows, read.Columns
    )
    assert frame[0, 0] == 1 and int(frame.sum()) == 1


def test_each_plane_position_matches_its_slice_origin():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    for group in read.PerFrameFunctionalGroupsSequence:
        position = [float(v) for v in group.PlanePositionSequence[0].ImagePositionPatient]
        assert position[2] in [
            pytest.approx(series.slice_origin_lps(k)[2]) for k in range(series.shape[2])
        ]


def test_pixel_measures_carry_the_source_spacing():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    measures = read.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0]
    assert [float(v) for v in measures.PixelSpacing] == [1.5, 2.0]
    assert float(measures.SliceThickness) == 3.0


def test_the_segmentation_refuses_a_mask_of_the_wrong_shape():
    series = grid()
    with pytest.raises(ValueError, match="shape of the series grid"):
        build_segmentation(np.zeros((2, 2, 2)), series, segments(), identity())


def test_the_segmentation_refuses_when_no_segment_has_a_voxel():
    series = grid()
    with pytest.raises(ValueError, match="nothing to export"):
        build_segmentation(
            np.zeros(series.shape, dtype=np.int16), series, segments(), identity()
        )


# -- the structure set -------------------------------------------------------------------

def test_the_structure_set_is_an_rtstruct_with_unapproved_status():
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    assert read.SOPClassUID == RTStructureSetStorage
    assert read.Modality == "RTSTRUCT"
    assert read.ApprovalStatus == "UNAPPROVED"


def test_contours_reference_the_slice_they_were_traced_on():
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    for roi in read.ROIContourSequence:
        for contour in roi.ContourSequence:
            image = contour.ContourImageSequence[0]
            assert image.ReferencedSOPClassUID == SOURCE_SOP_CLASS
            assert image.ReferencedSOPInstanceUID in series.sop_instance_uids
            assert contour.ContourGeometricType == "CLOSED_PLANAR"
            assert len(contour.ContourData) == 3 * int(contour.NumberOfContourPoints)


def test_the_referenced_frame_of_reference_chains_study_to_series():
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    block = read.ReferencedFrameOfReferenceSequence[0]
    assert block.FrameOfReferenceUID == "1.2.7.70"
    study = block.RTReferencedStudySequence[0]
    assert study.ReferencedSOPInstanceUID == "1.2.6.60"
    assert study.RTReferencedSeriesSequence[0].SeriesInstanceUID == "1.2.8.80"


def test_each_structure_has_an_observation_with_a_planning_type():
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    types = {
        int(item.ReferencedROINumber): item.RTROIInterpretedType
        for item in read.RTROIObservationsSequence
    }
    assert types == {1: "CTV", 2: "GTV", 3: "GTV"}


def test_the_structure_set_refuses_when_nothing_is_contoured():
    series = grid()
    with pytest.raises(ValueError, match="nothing to export"):
        build_structure_set(
            np.zeros(series.shape, dtype=np.int16), series, segments(), identity()
        )


# -- the research-use designation ---------------------------------------------------------

def test_the_structure_set_label_fits_its_value_representation():
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    # StructureSetLabel is SH: 16 characters. The full sentence cannot fit, so the
    # designation is layered rather than truncated.
    assert read.StructureSetLabel == RESEARCH_LABEL_SHORT
    assert len(read.StructureSetLabel) <= 16
    assert len(read.StructureSetName) <= 64
    assert "RESEARCH USE ONLY" in read.StructureSetDescription
    assert "NOT FOR TREATMENT PLANNING" in read.StructureSetDescription


def test_the_disclaimer_names_the_model_and_the_checkpoint():
    text = disclaimer("unet3d-v1", "ckpt-abc123")
    assert "unet3d-v1" in text and "ckpt-abc123" in text
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    assert read.StructureSetDescription.startswith("RESEARCH USE ONLY")
    assert "unet3d-v1" in read.StructureSetDescription
    assert "ckpt-abc123" in read.StructureSetDescription


def test_every_roi_name_carries_the_research_prefix():
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    names = [item.ROIName for item in read.StructureSetROISequence]
    assert names == [f"{ROI_NAME_PREFIX}WT", f"{ROI_NAME_PREFIX}TC", f"{ROI_NAME_PREFIX}ET"]
    assert all(len(name) <= 64 for name in names)


def test_every_segment_label_carries_the_research_prefix():
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    labels_out = [item.SegmentLabel for item in read.SegmentSequence]
    assert labels_out == [f"{ROI_NAME_PREFIX}WT", f"{ROI_NAME_PREFIX}TC", f"{ROI_NAME_PREFIX}ET"]
    for item in read.SegmentSequence:
        assert "RESEARCH USE ONLY" in item.SegmentDescription


def test_the_designation_survives_in_fields_a_tps_shows():
    """Not in a side-car note: the label, the name and the description itself."""
    series = grid()
    read = roundtrip(build_structure_set(labels(series), series, segments(), identity()))
    assert "RESEARCH" in read.StructureSetLabel
    assert "RESEARCH" in read.StructureSetName.upper()
    for item in read.RTROIObservationsSequence:
        assert "RESEARCH USE ONLY" in item.ROIObservationDescription


def test_no_patient_name_or_birth_date_is_written():
    series = grid()
    for builder in (build_segmentation, build_structure_set):
        read = roundtrip(builder(labels(series), series, segments(), identity()))
        assert str(read.PatientName) == ""
        assert read.PatientBirthDate == ""


# -- model versus reader ------------------------------------------------------------------

def test_a_reader_structure_set_is_a_distinct_named_object():
    series = grid()
    automatic = [Segment(1, "WT", (1, 2, 3))]
    manual = [Segment(1, "WT", (1, 2, 3), algorithm_type="SEMIAUTOMATIC")]
    model = roundtrip(
        build_structure_set(labels(series), series, automatic, identity())
    )
    reader = roundtrip(
        build_structure_set(
            labels(series),
            series,
            manual,
            identity(set_name="Reader structure set", interpreter="reader@example.com"),
        )
    )
    assert model.SeriesInstanceUID != reader.SeriesInstanceUID
    assert model.SOPInstanceUID != reader.SOPInstanceUID
    assert model.StructureSetName != reader.StructureSetName
    assert model.StructureSetROISequence[0].ROIGenerationAlgorithm == "AUTOMATIC"
    assert reader.StructureSetROISequence[0].ROIGenerationAlgorithm == "MANUAL"
    assert reader.RTROIObservationsSequence[0].ROIInterpreter == "reader@example.com"


def test_a_reader_segmentation_declares_a_semiautomatic_algorithm():
    series = grid()
    read = roundtrip(
        build_segmentation(
            labels(series),
            series,
            [Segment(1, "WT", (1, 2, 3), algorithm_type="SEMIAUTOMATIC")],
            identity(),
        )
    )
    assert read.SegmentSequence[0].SegmentAlgorithmType == "SEMIAUTOMATIC"


def test_overlapping_segments_are_declared_as_overlapping():
    """WT contains TC contains ET, so frames do cover the same voxels."""
    series = grid()
    read = roundtrip(build_segmentation(labels(series), series, segments(), identity()))
    assert read.SegmentsOverlap == "YES"
    single = roundtrip(
        build_segmentation(labels(series), series, [Segment(1, "WT", (1, 2, 3))], identity())
    )
    assert single.SegmentsOverlap == "NO"
