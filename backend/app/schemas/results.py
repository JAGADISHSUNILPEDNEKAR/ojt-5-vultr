from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.core.constants import (
    NON_ENHANCING_CAVEAT,
    NON_ENHANCING_LABELS,
    NON_ENHANCING_SOURCE,
)
from app.schemas.classification import ClassificationInfo
from app.schemas.grade import WhoGradeInfo


class SegmentationInfo(BaseModel):
    """Segmentation artifact availability."""

    available: bool


class ExtentStats(BaseModel):
    """Automated extent of a mask, in millimetres.

    Every distance is measured between voxel *centres* scaled by the header
    spacing, so it is up to one voxel width shorter than the edge-to-edge
    distance a reader measures with an on-screen caliper. These are mask
    extents, not a radiologist's caliper measurement, and
    `bidimensional_product_mm2` is not a RANO measurement: RANO requires a
    reader-chosen slice and reader-drawn perpendiculars.
    """

    max_3d_mm: float
    major_axis_mm: float
    minor_axis_mm: float
    bidimensional_product_mm2: float
    reference_slice_index: int
    reference_slice_axis: int


class RegionStats(BaseModel):
    """Per-region geometry and statistics."""

    region: str
    label: int
    voxel_count: int
    volume_mm3: float
    volume_cm3: float
    present: bool
    bounding_box: dict[str, list[int]] | None = None
    # Voxel index × spacing, with no affine applied. Named for what it is: the
    # earlier `centroid_mm` read as a scanner coordinate and was not one.
    centroid_voxel_mm_offset: list[float] | None = None
    # The same centroid through the affine, so it can be quoted as a position.
    # None when the result carries no usable affine.
    centroid_scanner_mm: list[float] | None = None
    extent: ExtentStats | None = None


class CompositeRegionStats(BaseModel):
    """A nested region: the union of several BraTS labels.

    These are the regions the BraTS evaluation convention and clinical reading
    both use. They are reported beside — never instead of — the per-label
    numbers, and carry no single `label`, so a client cannot mistake one for a
    raw segmentation value.
    """

    key: Literal["WT", "TC", "ET"]
    region: str
    labels: list[int]
    voxel_count: int
    volume_mm3: float
    volume_cm3: float
    present: bool
    bounding_box: dict[str, list[int]] | None = None
    centroid_voxel_mm_offset: list[float] | None = None
    centroid_scanner_mm: list[float] | None = None
    extent: ExtentStats | None = None


class NonEnhancingMeasurement(BaseModel):
    """Non-enhancing / T2-FLAIR signal: labels 1 and 2, excluding label 4.

    Reported beside WT, TC and ET, never as one of them. The mask is the
    union of the stored necrotic-core and edema labels. It is not a tumour
    diagnosis, and it is not an additional model class. ``source`` names the
    segmentation mask; model version and checkpoint stay on the result
    provenance, which is where every other mask measurement records them.
    """

    key: Literal["NE"] = "NE"
    region: str
    labels: list[int]
    source: Literal["segmentation_mask"] = NON_ENHANCING_SOURCE
    voxel_count: int
    volume_mm3: float
    volume_cm3: float
    present: bool
    bounding_box: dict[str, list[int]] | None = None
    centroid_voxel_mm_offset: list[float] | None = None
    centroid_scanner_mm: list[float] | None = None
    extent: ExtentStats | None = None
    caveat: str

    @field_validator("labels")
    @classmethod
    def _labels_are_the_non_enhancing_set(cls, value: list[int]) -> list[int]:
        if tuple(value) != NON_ENHANCING_LABELS:
            raise ValueError("Non-enhancing / T2-FLAIR signal is labels 1 and 2 only.")
        return value

    @field_validator("caveat")
    @classmethod
    def _caveat_is_the_specificity_limit(cls, value: str) -> str:
        if value != NON_ENHANCING_CAVEAT:
            raise ValueError("The T2/FLAIR specificity caveat cannot be replaced.")
        return value


class DerivedMeasures(BaseModel):
    """Ratios read straight off the volumes above.

    A ratio whose denominator is empty is `None`, never `0.0`: "no tumour core
    was segmented" and "the core is 0% necrotic" are different statements.
    """

    enhancing_tumor_present: bool
    necrotic_fraction_of_core: float | None = None
    edema_to_core_ratio: float | None = None


class MeasurementsInfo(BaseModel):
    """Synthetic or real geometric measurements."""

    synthetic: bool
    description: str | None = None
    voxel_spacing_mm: list[float] | None = None
    voxel_volume_mm3: float = 0.0
    foreground_voxels: int = 0
    foreground_volume_mm3: float = 0.0
    foreground_volume_cm3: float = 0.0
    regions: list[RegionStats] | None = None
    composites: list[CompositeRegionStats] | None = None
    # Absent on results stored before this measurement existed. Missing stays
    # null; it is not filled in as a zero volume.
    non_enhancing: NonEnhancingMeasurement | None = None
    derived: DerivedMeasures | None = None


class DiceMetric(BaseModel):
    value: float
    both_empty: bool = False


class HD95Metric(BaseModel):
    value_mm: float | None
    defined: bool
    reason: str | None = None


class PerClassMetrics(BaseModel):
    class_name: str
    label: int
    dice: DiceMetric | None = None
    hd95: HD95Metric | None = None


class CompositeMetrics(BaseModel):
    """Dice and HD95 over a nested region."""

    key: Literal["WT", "TC", "ET"]
    class_name: str
    labels: list[int]
    dice: DiceMetric | None = None
    hd95: HD95Metric | None = None


class EvaluationInfo(BaseModel):
    """Evaluation metrics availability.

    `mean_dice` / `mean_hd95` are the mean over the per-label classes and keep
    that meaning unchanged. The BraTS-convention mean over WT/TC/ET is
    reported separately as `mean_composite_dice` / `mean_composite_hd95`; the
    two are different numbers and are never conflated.
    """

    available: bool
    ground_truth_available: bool = False
    per_class: list[PerClassMetrics] | None = None
    mean_dice: DiceMetric | None = None
    mean_hd95: HD95Metric | None = None
    per_composite: list[CompositeMetrics] | None = None
    mean_composite_dice: DiceMetric | None = None
    mean_composite_hd95: HD95Metric | None = None
    ground_truth_label_convention: Literal["brats2021", "brats2023", "brats2024"] | None = None
    """Which BraTS numbering the uploaded ground truth used. `brats2023` (as
    BraTS-Africa ships) means its enhancing tumour was read from label 3, and
    `brats2024` (the post-treatment release) that it was read from label 3 with
    label 4 taken as a resection cavity; the metrics above are always reported
    on canonical labels."""

    ground_truth_resection_cavity_voxels: int | None = None
    """How many ground-truth voxels were labelled resection cavity and so
    scored as background — there is no such class to score them against. Only
    set for `brats2024`; `None` means the question does not arise, never that
    the count was zero."""


class InputSimilarityInfo(BaseModel):
    """How much this study's intensity distribution resembles the reference set.

    An **indicative** comparison, never a gate and never a verdict. The
    statistic is the bulk fraction `IQR / (p95 - p5)` of each modality's
    foreground, which is invariant to intensity rescaling and falls when tissue
    contrast falls. The reference range comes from a handful of BraTS 2021
    studies, so no detection rate is claimed from it; see
    docs/input_domain_check.md.

    `status` values:

    * ``below_reference``  — narrower than every reference study. The direction
                             the measured degradation domain sits in.
    * ``within_reference`` — inside the range. Not a clean bill of health.
    * ``above_reference``  — wider than every reference study. Unmeasured.
    * ``not_available``    — no reference, or the statistic could not be formed.
    """

    status: Literal["below_reference", "within_reference", "above_reference", "not_available"]
    mean_bulk_fraction: float | None = None
    per_modality_bulk_fraction: dict[str, float] = Field(default_factory=dict)
    reference_range: list[float] | None = None
    reference_n: int | None = None
    comparison_domain: str | None = None
    comparison_range: list[float] | None = None
    detail: str


class SlotRelation(BaseModel):
    """One intensity relationship the slot check measures, in plain language."""

    id: str
    asserts: str


class SlotSwapDetection(BaseModel):
    """What a given slot swap did in testing. Measured, and small.

    ``of`` is 15 — the studies available locally. It is carried with every
    entry so a rate can never be quoted without its denominator.
    """

    swap: list[str]
    caught: int
    of: int


class SlotPlausibilityInfo(BaseModel):
    """Whether the four volumes look like the slots they were declared in.

    A reader who uploads T1ce into the T2 slot gets a confident, completely
    invalid segmentation; this is the warning for that. Three rules hold it to
    what it can support:

    * It is **never a gate and never a reassignment.** Slot identity stays the
      user's declaration — the honest design — and this only reports that the
      declaration and the images disagree.
    * ``plausible`` is the **absence of a contradiction, not a confirmation**,
      and ``blind_spot`` says so on every result: a T1/T1ce swap was caught in
      1 of 15 studies and cannot be detected by this method in principle.
    * ``not_available`` is returned whenever the check could not run. An
      absent check must never render as a passing one.

    ``note`` carries the server's exact wording for an implausible result and
    is ``None`` otherwise; a client renders it rather than its own, so the two
    cannot drift.
    """

    status: Literal["plausible", "implausible", "not_available"]
    margins: dict[str, float] = Field(default_factory=dict)
    """Signed margin per relation. Positive means the relation held."""
    failed_relations: list[str] = Field(default_factory=list)
    relations: list[SlotRelation] = Field(default_factory=list)
    swap_detection: list[SlotSwapDetection] = Field(default_factory=list)
    evidence: str | None = None
    blind_spot: str | None = None
    detail: str
    note: str | None = None


class ProvenanceInfo(BaseModel):
    """Where a result came from, and whether that can be trusted.

    Fields are reported exactly as recorded: a missing value stays missing
    (``None`` / ``"unknown"``) instead of being defaulted. `status` is the
    backend's authoritative verdict (see app/services/provenance.py):

    * ``verified_real`` — trained-model output with consistent metadata
    * ``synthetic``     — explicitly synthetic (mock) output
    * ``invalid``       — missing, malformed, unknown or contradictory; the
                          viewer must not present it as a prediction
    """

    inference_source: str
    model_version: str | None = None
    checkpoint_id: str | None = None
    synthetic: bool | None = None
    inference_timestamp: datetime | None = None
    description: str | None = None
    status: Literal["verified_real", "synthetic", "invalid"] = "invalid"
    issues: list[str] = Field(default_factory=list)
    case_id: str | None = None
    job_id: str | None = None
    input_sha256: dict[str, str] | None = None
    segmentation_sha256: str | None = None


class CorrectionInfo(BaseModel):
    """A reader's correction to this result's segmentation.

    Present only when a correction exists. The model's own mask and measurements
    stay on the result unchanged; these sit **beside** them, never in place of
    them, so a reader can see what was changed and by how much.

    `grade_and_type_recomputed` is always false and is a field rather than prose:
    a client must be able to read structurally that the WHO grade and tumour type
    on this result came from the model's mask, not from the corrected one.
    """

    available: bool = True
    corrected_at: datetime
    voxels_added: int
    voxels_removed: int
    voxels_relabelled: int
    note: str | None = None
    sha256: str | None = None
    # The exact model output this was corrected from.
    base_segmentation_sha256: str | None = None
    measurements: MeasurementsInfo | None = None
    grade_and_type_recomputed: bool = False
    detail: str


class ResearchDemoInfo(BaseModel):
    """DICOM origin of a research-demonstration result (ED-15). Identifier-free."""

    label: str
    note: str
    source: str = "dicom"
    profile: str | None = None
    display_space: str | None = None


class ResultResponse(BaseModel):
    """Response for GET /api/v1/results/{result_id}."""

    result_id: str
    job_id: str
    case_id: str
    status: str
    inference_source: str
    model_version: str | None = None
    segmentation: SegmentationInfo
    measurements: MeasurementsInfo
    evaluation: EvaluationInfo
    # Always present, never optional. A client reads `classification.status`
    # first; `prediction` is populated only when that status is "completed".
    # A failed or absent classifier leaves segmentation, measurements and
    # evaluation above completely intact.
    classification: ClassificationInfo
    # Always present, never optional, for the same reason as `classification`:
    # a client reads `who_grade.status` first and a grade appears only when
    # that status is "completed". A THIRD independent pipeline — a failed or
    # absent grade model leaves segmentation, measurements, evaluation and
    # tumour type above completely intact.
    who_grade: WhoGradeInfo
    # Always present, never optional, for the same reason as `classification`
    # and `who_grade`: a client reads `input_similarity.status` rather than
    # probing for a field. It never gates a job and never alters an output.
    input_similarity: InputSimilarityInfo
    slot_plausibility: SlotPlausibilityInfo
    # Present only when a reader has corrected this result's segmentation. The
    # model's own mask and measurements above are unchanged by it.
    correction: CorrectionInfo | None = None
    provenance: ProvenanceInfo | None = None
    # Present only for a result produced from a DICOM study under the
    # research-demonstration handoff (ED-15). Absent for every NIfTI result.
    research_demo: ResearchDemoInfo | None = None
    created_at: datetime | None = None


class ReportPdfRequest(BaseModel):
    """Which stored captures to assemble into the PDF.

    Identifiers only. Model version, checkpoint and the provenance verdict are
    read from the result record. A value supplied here for any of those is
    ignored, not because it is trusted and discarded after the fact, but
    because this body has no field for it.
    """

    capture_ids: list[str] = Field(min_length=1, max_length=16)

    @field_validator("capture_ids")
    @classmethod
    def _ids_are_tokens(cls, value: list[str]) -> list[str]:
        for item in value:
            if (
                not item
                or len(item) > 64
                or any(char in item for char in "/\\")
                or item != item.strip()
            ):
                raise ValueError("A capture id is an identifier, not a path.")
        if len(set(value)) != len(value):
            raise ValueError("Each capture may be included once.")
        return value


class ReportResponse(BaseModel):
    """Structured report data for a result."""
    
    result_id: str
    case_id: str
    job_id: str
    status: str
    measurements: MeasurementsInfo
    evaluation: EvaluationInfo
    classification: ClassificationInfo
    who_grade: WhoGradeInfo
    input_similarity: InputSimilarityInfo
    slot_plausibility: SlotPlausibilityInfo
    correction: CorrectionInfo | None = None
    provenance: ProvenanceInfo
    created_at: datetime
