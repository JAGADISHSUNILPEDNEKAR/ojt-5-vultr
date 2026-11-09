"""Assemble a report PDF from a stored result and browser-captured PNGs.

The browser is the renderer. This module never reads a NIfTI, never draws a
slice, and never recomputes a volume, a diameter, a Dice score or a
probability. It serialises `ReportResponse` — the same object the report page
is built from — and embeds PNG bytes that were already stored with their view
reference.

Every page carries the §7.5 disclaimer and the result's own provenance. A
`synthetic` or `invalid` verdict is also stamped in the header of every page.
A missing model version or checkpoint is written as "not recorded"; nothing
here fills one in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO

from fpdf import FPDF

from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.schemas.results import (
    CompositeRegionStats,
    EvaluationInfo,
    ProvenanceInfo,
    RegionStats,
    ReportResponse,
)
from app.schemas.slice_captures import CAPTURE_NOTE
from app.services.slice_capture_store import read_png_facts

# §7.5 of target.md, the sentence that is on every page. The provenance line
# is appended from the result; it is not part of this constant because the
# verdict, the model and the checkpoint change per result and must not be
# baked into the disclaimer.
PDF_DISCLAIMER = (
    "Research prototype. Not a medical device, not clinically validated, and not for "
    "diagnosis, treatment, or other clinical decisions. Segmentation and "
    "measurements are automated and mask-derived; they are not a radiologist's "
    "measurements."
)

NOT_RECORDED = "not recorded"

# Visible on every page when the stored verdict is one of these. `verified_real`
# is not stamped: the footer still names it, and a warning reserved for the
# other two would make a verified result look like the cases it is not.
_STAMPS: dict[str, str] = {
    "synthetic": (
        "PROVENANCE: synthetic. Synthetic fixture, not a clinical prediction. "
        "Do not treat this result as verified model output."
    ),
    "invalid": (
        "PROVENANCE: invalid. This result's origin could not be verified. "
        "Do not treat it as a model prediction."
    ),
}

_MODALITY_LABEL = {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR"}
_PLANE_BY_AXIS = {0: "sagittal", 1: "coronal", 2: "axial"}

# The same sentences the report page shows above a Dice table. A 2021 ground
# truth is already canonical, so it gets no sentence — matching the page.
_GROUND_TRUTH_2023 = (
    "The uploaded ground truth uses the BraTS 2023 label convention (3 = enhancing "
    "tumour), as BraTS-Africa does. It was read onto the canonical labels for "
    "scoring, so enhancing tumour is reported below as label 4."
)
_GROUND_TRUTH_2024 = (
    "The uploaded ground truth uses the BraTS 2024 post-treatment label convention "
    "(3 = enhancing tumour, 4 = resection cavity). Enhancing tumour was read from "
    "label 3 and is reported below as label 4. The resection cavity is not tumour "
    "and this model has no class for it, so those voxels were scored as background "
    "and anything predicted inside the cavity counts against the scores below."
)

_SIMILARITY_HEADING = {
    "below_reference": "This study is less similar to the model's reference data",
    "above_reference": "This study sits outside the reference range",
    "within_reference": "This study is within the model's reference range",
    "not_available": "Input similarity was not assessed",
}

# Section 9 of the on-screen report. Static text, not a measurement.
_LIMITATIONS: tuple[str, ...] = (
    "Research Prototype: This software is a research prototype and is not a medical device.",
    "Not Clinically Validated: The outputs are not clinically validated and must not be "
    "used for diagnosis, treatment, or clinical decision-making. No clinical diagnosis is produced.",
    "Model Dependence: Segmentation performance depends heavily on the training data "
    "distribution and the specific trained model loaded.",
    "Input similarity is indicative: the similarity check in section 5b compares the shape "
    "of this study's intensity distribution against a small set of reference studies. It is "
    "not a validated out-of-distribution detector, it has no measured detection rate, and a "
    "result inside the reference range is not a statement that the segmentation or any "
    "prediction is correct.",
    "Extents are automated, not caliper measurements: maximal 3D extent and the major/minor "
    "pair are computed from the segmentation mask between voxel centres, so each reads up to "
    "one voxel width shorter than an edge-to-edge measurement. The bidimensional product is "
    "not a RANO measurement - RANO requires a reader-chosen slice and reader-drawn "
    "perpendiculars - and no response category (CR/PR/SD/PD) is computed anywhere in this report.",
    "Metrics Availability: Quantitative evaluation metrics (such as Dice score) require the "
    "presence of a ground truth segmentation and are unavailable otherwise.",
    "Performance Variables: Inference performance (speed) depends significantly on the "
    "underlying hardware (CPU vs. GPU) and the specific patch size configured.",
    "Tumour type only: the classifier predicts tumour type (meningioma / glioma / pituitary). "
    "It does not predict WHO grade or benign/malignant status, because its training dataset "
    "carries no such labels. The WHO CNS grade in this report comes from a separate model "
    "trained on a different dataset.",
    "Benign/malignant is derived, not predicted: no model in this system predicts malignancy, "
    "because neither training dataset carries that label. Where a malignancy is stated, it is "
    "the WHO CNS 2021 definition applied to the predicted grade group - all diffuse gliomas of "
    "grade 2 and above are malignant - and it holds only if the tumour is a diffuse glioma, "
    "which this system cannot establish. It carries no probability and no accuracy figure. "
    "No cancer stage is produced anywhere in this report.",
    "Classifier domain: the tumour-type model was trained on non-skull-stripped clinical T1ce "
    "slices at 0.49 mm in-plane resolution, while this case is skull-stripped BraTS-format "
    "data at 1.0 mm. Cropping to the tumour ROI removes the skull from both, but the "
    "acquisition domains still differ.",
)

_ID_TOKEN = re.compile(r"^[A-Za-z0-9-]{1,64}$")

# Display box for one capture. The pixel buffer is embedded unchanged; these
# numbers only place it on the page, at the PNG's own aspect ratio.
_IMAGE_MAX_W_MM = 120.0
_IMAGE_MAX_H_MM = 78.0


@dataclass(frozen=True)
class ReportCapture:
    """One stored capture handed to the composer. Pixels plus the view reference."""

    modality: str
    plane: str
    slice_index: int
    window_p_low: float
    window_p_high: float
    brightness: float
    contrast: float
    overlay_visible: bool
    overlay_opacity: float | None
    view_mode: str | None
    regions_visible: tuple[int, ...]
    caption: str | None
    provenance_verdict: str
    model_version: str | None
    checkpoint_id: str | None
    png: bytes


def report_pdf_filename(result_id: str) -> str:
    """A download name that carries the result id and nothing identifying a person.

    The id is a server-generated token. Anything that is not that shape is
    dropped rather than written into the content-disposition header.
    """
    token = result_id if _ID_TOKEN.fullmatch(result_id) else "result"
    return f"report_{token}.pdf"


def provenance_footer_line(
    provenance: ProvenanceInfo,
    *,
    generated_at: datetime,
    result_id: str,
) -> str:
    """The second footer sentence. Missing identity stays missing."""
    version = _recorded(provenance.model_version)
    checkpoint = _recorded(provenance.checkpoint_id)
    return (
        f"Model output: {provenance.status} · {version} · {checkpoint}. "
        f"Generated {_timestamp(generated_at)} from result {result_id}."
    )


def display_size(
    width: int,
    height: int,
    *,
    max_w: float = _IMAGE_MAX_W_MM,
    max_h: float = _IMAGE_MAX_H_MM,
) -> tuple[float, float]:
    """Millimetres for a PNG, preserving width/height.

    Scaling is uniform. A tall slice gets shorter in both axes rather than
    being squeezed into the max box.
    """
    aspect = height / width
    draw_w = min(max_w, _IMAGE_MAX_W_MM)
    draw_h = draw_w * aspect
    if draw_h > max_h:
        draw_h = max_h
        draw_w = draw_h / aspect
    return draw_w, draw_h


def report_pdf(
    report: ReportResponse,
    captures: list[ReportCapture],
    *,
    generated_at: datetime,
) -> bytes:
    """Compose the PDF. Raises `AppError` for a capture that must not be included."""
    if report.provenance is None:
        raise AppError(
            ErrorCode.REPORT_PROVENANCE_UNAVAILABLE,
            "This result has no provenance record, so a report is not assembled "
            "with a verdict filled in.",
            status_code=409,
            case_id=report.case_id,
        )
    if not captures:
        raise AppError(
            ErrorCode.REPORT_CAPTURES_REQUIRED,
            "A report PDF includes the MRI views captured in the viewer. None were provided.",
            status_code=422,
            case_id=report.case_id,
        )
    _assert_captures_match(report, captures)

    provenance = report.provenance
    document = _ReportDocument(
        verdict=provenance.status,
        disclaimer=PDF_DISCLAIMER,
        provenance_line=provenance_footer_line(
            provenance, generated_at=generated_at, result_id=report.result_id
        ),
    )
    document.alias_nb_pages()
    document.set_title("Segmentation Report")
    # The exact stored verdict, so a reader of the file info sees the same
    # word the pages are stamped with.
    document.set_subject(provenance.status)
    document.set_keywords(f"provenance_verdict={provenance.status}")
    document.set_creator("Research prototype")
    document.add_page()
    document.set_text_color(0, 0, 0)

    _write_identification(document, report, generated_at)
    _write_imaging(document, report, captures)
    _write_findings(document, report)
    _write_measurements(document, report)
    _write_similarity(document, report)
    _write_classification(document, report)
    _write_who_grade(document, report)
    _write_model(document, report)
    _write_evaluation(document, report)
    _write_limitations(document, report)
    return bytes(document.output())


def _assert_captures_match(report: ReportResponse, captures: list[ReportCapture]) -> None:
    """Refuse an image whose stamped provenance is not this result's.

    The footer will name the result's verdict. An image taken under a
    different one cannot sit next to that line.
    """
    provenance = report.provenance
    for capture in captures:
        read_png_facts(capture.png)
        if (
            capture.provenance_verdict != provenance.status
            or _blank(capture.model_version) != _blank(provenance.model_version)
            or _blank(capture.checkpoint_id) != _blank(provenance.checkpoint_id)
        ):
            raise AppError(
                ErrorCode.CAPTURE_VIEW_STALE,
                "A capture in this report was taken under a provenance verdict "
                "or model identity that is not this result's. Reload the result "
                "and capture the view again. The report is not stamped with a "
                "verdict the images were not taken under.",
                status_code=409,
                case_id=report.case_id,
            )
        if not capture.modality or not capture.plane:
            raise AppError(
                ErrorCode.INVALID_CAPTURE,
                "This capture is missing its view reference, so it cannot be placed in a report.",
                status_code=422,
                case_id=report.case_id,
            )


class _ReportDocument(FPDF):
    """A4 document with a reserved header and a footer that cannot be covered.

    Content flows between the two margins. Images are placed in that flow, so
    a slice cannot paint over the stamp or the disclaimer.
    """

    def __init__(self, *, verdict: str, disclaimer: str, provenance_line: str) -> None:
        super().__init__(format="A4", unit="mm")
        self.verdict = verdict
        self.disclaimer = disclaimer
        self.provenance_line = provenance_line
        self.stamp = _STAMPS.get(verdict)
        top = 24 if self.stamp else 16
        self.set_margins(14, top, 14)
        # The footer occupies the bottom 32 mm. Content stops above it.
        self.set_auto_page_break(auto=True, margin=36)

    def header(self) -> None:
        if self.stamp:
            self.set_xy(self.l_margin, 8)
            self.set_font("Helvetica", "B", 8)
            self.set_fill_color(140, 28, 28)
            self.set_text_color(255, 255, 255)
            self.multi_cell(self.epw, 4.2, _pdf_text(self.stamp), fill=True, align="C")
            self.set_text_color(0, 0, 0)
        else:
            self.set_xy(self.l_margin, 8)
            self.set_font("Helvetica", size=8)
            self.set_text_color(80, 80, 80)
            self.cell(self.epw, 4, "Segmentation Report", align="L")
            self.set_text_color(0, 0, 0)
        # Content starts at the top margin, below the stamp, on the left.
        self.set_xy(self.l_margin, self.t_margin)

    def footer(self) -> None:
        self.set_auto_page_break(auto=False)
        self.set_text_color(50, 50, 50)
        self.set_font("Helvetica", size=7)
        self.set_xy(self.l_margin, -32)
        self.multi_cell(self.epw, 3.1, _pdf_text(self.disclaimer))
        self.set_x(self.l_margin)
        self.multi_cell(self.epw, 3.1, _pdf_text(self.provenance_line))
        self.set_x(self.l_margin)
        self.cell(self.epw, 3.2, f"Page {self.page_no()} of {{nb}}", align="R")
        self.set_text_color(0, 0, 0)

    def heading(self, text: str) -> None:
        self.ln(3)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(20, 20, 20)
        self.multi_cell(self.epw, 6.5, _pdf_text(text))
        y = self.get_y()
        self.set_draw_color(190, 190, 190)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(2)
        self.set_text_color(0, 0, 0)

    def subheading(self, text: str) -> None:
        self.ln(1)
        self.paragraph(text, size=11, style="B", height=5.5)

    def paragraph(self, text: str, *, size: int = 10, style: str = "", height: float = 4.8) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", style, size)
        self.multi_cell(self.epw, height, _pdf_text(text))

    def bullet(self, text: str) -> None:
        self.paragraph(f"- {text}", size=9, height=4.4)

    def field(self, label: str, value: object) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 9)
        self.cell(52, 5, _pdf_text(label))
        self.set_font("Helvetica", size=9)
        self.multi_cell(self.epw - 52, 5, _pdf_text(_recorded(value)))

    def write_table(self, headers: list[str], rows: list[list[str]], widths: tuple[float, ...]) -> None:
        if not rows:
            return
        self.set_x(self.l_margin)
        self.set_font("Helvetica", size=8)
        with super().table(
            col_widths=widths,
            line_height=4.6,
            text_align="LEFT",
            first_row_as_headings=True,
        ) as grid:
            head = grid.row()
            for header in headers:
                head.cell(_pdf_text(header))
            for values in rows:
                row = grid.row()
                for value in values:
                    row.cell(_pdf_text(value))
        self.ln(1)


def _write_identification(
    pdf: _ReportDocument, report: ReportResponse, generated_at: datetime
) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(pdf.epw, 8, "Segmentation Report")
    pdf.paragraph("Multimodal MRI research", size=10)
    pdf.ln(1)
    pdf.heading("1. Case Information")
    pdf.field("Case ID", report.case_id)
    pdf.field("Job ID", report.job_id)
    pdf.field("Result ID", report.result_id)
    pdf.field("Report date", _timestamp(report.created_at))
    pdf.field("Generated", _timestamp(generated_at))
    pdf.field("Model version", report.provenance.model_version)
    pdf.field("Status", report.status)


def _write_imaging(
    pdf: _ReportDocument, report: ReportResponse, captures: list[ReportCapture]
) -> None:
    pdf.heading("2. Imaging Information")
    pdf.field("Modalities analyzed", "T1, T1ce, T2, FLAIR")
    pdf.field("Analysis mode", _analysis_mode(report.provenance))
    spacing = report.measurements.voxel_spacing_mm
    pdf.field(
        "Voxel spacing (mm)",
        " x ".join(f"{value:.2f}" for value in spacing) if spacing else NOT_RECORDED,
    )
    pdf.subheading("Captured MRI views")
    pdf.paragraph(CAPTURE_NOTE, size=9)
    for capture in captures:
        _write_capture(pdf, capture)


def _write_capture(pdf: _ReportDocument, capture: ReportCapture) -> None:
    facts = read_png_facts(capture.png)
    draw_w, draw_h = display_size(facts.width, facts.height)
    # Caption plus the image. Start a new page when the pair would be split
    # across the footer.
    if pdf.get_y() + draw_h + 24 > pdf.page_break_trigger:
        pdf.add_page()
    sequence = _MODALITY_LABEL.get(capture.modality, capture.modality)
    pdf.paragraph(
        f"{sequence}  {capture.plane}  slice {capture.slice_index}",
        size=10,
        style="B",
        height=5,
    )
    regions = ", ".join(str(label) for label in capture.regions_visible) or "none"
    overlay = "on" if capture.overlay_visible else "off"
    opacity = _num(capture.overlay_opacity, 2) if capture.overlay_visible else "n/a"
    pdf.paragraph(
        f"Window {capture.window_p_low:g}-{capture.window_p_high:g}%  "
        f"brightness {_num(capture.brightness, 2)}  contrast {_num(capture.contrast, 2)}  "
        f"overlay {overlay} ({capture.view_mode or 'n/a'}, opacity {opacity})  "
        f"regions {regions}",
        size=8,
        height=4,
    )
    pdf.paragraph(
        f"Provenance stamped on this image: {capture.provenance_verdict}  "
        f"model {_recorded(capture.model_version)}  "
        f"checkpoint {_recorded(capture.checkpoint_id)}",
        size=8,
        height=4,
    )
    if capture.caption:
        pdf.paragraph(capture.caption, size=8, height=4)
    pdf.set_x(pdf.l_margin)
    pdf.image(BytesIO(capture.png), w=draw_w, h=draw_h)
    pdf.ln(3)


def _write_findings(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("3. Segmentation Findings")
    pdf.paragraph(
        "This is a factual summary of the regions detected by the inference service. "
        "It does not constitute a medical diagnosis."
    )
    detected = (report.measurements.foreground_voxels or 0) > 0
    pdf.paragraph(
        "Segmentation regions were detected in this case."
        if detected
        else "Segmentation regions were not detected in this case."
    )
    for region in report.measurements.regions or []:
        if region.present:
            pdf.bullet(f"The region corresponding to {region.region} contains voxels.")
    if report.evaluation.available:
        pdf.paragraph(
            "Ground truth segmentation is available for this case, enabling quantitative evaluation."
        )


def _write_measurements(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("4 & 5. Tumor Regions & Quantitative Measurements")
    measurements = report.measurements
    composites = list(measurements.composites or [])
    if composites:
        pdf.subheading("Tumour burden (WT / TC / ET)")
        pdf.paragraph(
            "Nested, so each region contains the one below it and the volumes are not additive. "
            "Automated mask measurements, not caliper readings: distances run between voxel "
            "centres, so each is up to one voxel width shorter than an edge-to-edge measurement. "
            "The product is not a RANO measurement.",
            size=9,
        )
        pdf.write_table(
            ["Region", "Volume", "Max 3D extent", "Major x minor", "Product"],
            [_composite_row(region) for region in composites],
            (46, 28, 32, 42, 34),
        )
        derived = measurements.derived
        if derived is not None:
            pdf.field(
                "Enhancing tumour",
                "Present" if derived.enhancing_tumor_present else "Not segmented",
            )
            pdf.field("Necrotic fraction of core", _percent(derived.necrotic_fraction_of_core))
            pdf.field("Edema : core ratio", _num(derived.edema_to_core_ratio, 2))
            _write_extent_note(pdf, composites)

    pdf.subheading("Per-label breakdown")
    regions = list(measurements.regions or [])
    pdf.write_table(
        ["Region", "Voxels", "Volume (mm3)", "Volume (cm3)"],
        [_region_row(region) for region in regions],
        (70, 34, 39, 39),
    )
    pdf.field("Total foreground voxels", f"{measurements.foreground_voxels:,}")
    pdf.field("Total foreground (mm3)", _num(measurements.foreground_volume_mm3, 1))
    pdf.field("Total foreground (cm3)", _num(measurements.foreground_volume_cm3, 2))
    if measurements.description:
        pdf.paragraph(measurements.description, size=9)


def _write_similarity(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("5b. Input Similarity")
    similarity = report.input_similarity
    pdf.subheading(_SIMILARITY_HEADING.get(similarity.status, similarity.status))
    pdf.field("Status", similarity.status)
    pdf.paragraph(similarity.detail, size=9)
    pdf.field("Mean bulk fraction", _num(similarity.mean_bulk_fraction, 4))
    if similarity.per_modality_bulk_fraction:
        rendered = ", ".join(
            f"{name} {_num(value, 4)}"
            for name, value in similarity.per_modality_bulk_fraction.items()
        )
        pdf.field("Per modality", rendered)
    if similarity.reference_range:
        pdf.field(
            "Reference range",
            " - ".join(_num(value, 4) for value in similarity.reference_range),
        )
    pdf.field("Reference n", similarity.reference_n)
    if similarity.comparison_domain:
        pdf.field("Comparison domain", similarity.comparison_domain)

    slots = report.slot_plausibility
    if slots.status == "implausible":
        heading = "Are these volumes in the slots you declared?"
    elif slots.status == "plausible":
        heading = "No slot contradiction found"
    else:
        heading = "The slot assignment was not checked"
    pdf.subheading(heading)
    pdf.field("Status", slots.status)
    if slots.note:
        pdf.paragraph(slots.note, size=9)
    pdf.paragraph(slots.detail, size=9)
    if slots.failed_relations:
        pdf.field("Failed relations", ", ".join(slots.failed_relations))
    if slots.blind_spot:
        pdf.paragraph(slots.blind_spot, size=8)
    if slots.evidence:
        pdf.paragraph(slots.evidence, size=8)


def _write_classification(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("6. AI Analysis (Tumour Type)")
    classification = report.classification
    pdf.field("Status", classification.status)
    if classification.message:
        pdf.paragraph(classification.message, size=9)
    prediction = classification.prediction
    if classification.status == "completed" and prediction is not None:
        pdf.field("Predicted type", prediction.label)
        pdf.field("Confidence", _num(prediction.confidence, 4))
        pdf.paragraph(prediction.description, size=9)
        if prediction.probabilities:
            pdf.write_table(
                ["Class", "Probability"],
                [[item.label, _num(item.probability, 4)] for item in prediction.probabilities],
                (110, 72),
            )
    call = classification.call
    if call is not None:
        pdf.field("Call", call.status)
        if call.summary:
            pdf.paragraph(call.summary, size=9)
        if call.reason:
            pdf.paragraph(call.reason, size=9)
        if call.note:
            pdf.paragraph(call.note, size=9)
    pdf.field("WHO grade from this classifier", classification.who_grade.status)
    pdf.paragraph(classification.who_grade.reason, size=8)
    pdf.field("Benign/malignant from this classifier", classification.benign_malignant.status)
    pdf.paragraph(classification.benign_malignant.reason, size=8)
    class_provenance = classification.provenance
    if class_provenance is not None:
        pdf.field("Classifier model", class_provenance.model_version)
        pdf.field("Classifier checkpoint", class_provenance.checkpoint_id)
        if class_provenance.source_modality:
            pdf.field("Source modality", class_provenance.source_modality)
        if class_provenance.dataset_version:
            pdf.field("Dataset", class_provenance.dataset_version)
    for warning in classification.warnings:
        pdf.bullet(warning)
    pdf.paragraph(classification.disclaimer, size=8)


def _write_who_grade(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("WHO CNS grade")
    pdf.paragraph(
        "Model-predicted WHO CNS 2021 grade group. The model is binary: it separates "
        "grade 4 from grade 2-3 taken together, and does not distinguish grade 2 from grade 3.",
        size=9,
    )
    pdf.paragraph(
        "The grade model was developed and evaluated on adult diffuse glioma only, and it "
        "has no tumour-type gate - it grades whatever was segmented. A grade here means where "
        "this study falls if it is an adult diffuse glioma. It is not a finding that the tumour "
        "is one, and WHO CNS 2021 grade 4 does not apply to every tumour type.",
        size=9,
    )
    grade = report.who_grade
    pdf.field("Status", grade.status)
    if grade.message:
        pdf.paragraph(grade.message, size=9)
    if grade.status == "completed":
        pdf.field("Grade group", grade.grade_group)
        pdf.field("Classification", grade.classification)
        # Stored probabilities only. The complement is not derived here when
        # one of them is absent.
        pdf.field("Probability grade 4", _num(grade.probability_grade_4, 4))
        pdf.field("Probability grade 2-3", _num(grade.probability_grade_2_3, 4))
        pdf.field("Threshold", _num(grade.threshold, 4))
        if grade.description:
            pdf.paragraph(grade.description, size=9)
        malignancy = grade.malignancy
        if malignancy is not None:
            pdf.field("Malignancy status", malignancy.status)
            pdf.field("Malignancy call", malignancy.call)
            pdf.field("Malignancy is a prediction", "false" if malignancy.is_prediction is False else NOT_RECORDED)
            if malignancy.basis:
                pdf.paragraph(malignancy.basis, size=8)
            if malignancy.reason:
                pdf.paragraph(malignancy.reason, size=8)
            for item in malignancy.limitations:
                pdf.bullet(item)
        reliability = grade.reliability
        if reliability is not None:
            pdf.field("Reliability", reliability.status)
            if reliability.message:
                pdf.paragraph(reliability.message, size=8)
            bin_ = reliability.calibration_bin
            if bin_ is not None:
                pdf.paragraph(bin_.support_statement, size=8)
                pdf.field("Calibration bin n", bin_.n)
                pdf.field("Calibration support", bin_.support)
        premise = grade.cohort_premise
        if premise is not None:
            pdf.field("Cohort premise", premise.status)
            if premise.message:
                pdf.paragraph(premise.message, size=8)
        grade_provenance = grade.provenance
        if grade_provenance is not None:
            pdf.field("Grade model", grade_provenance.model_version)
            if grade_provenance.checkpoint_ids:
                pdf.field(
                    "Grade checkpoints",
                    ", ".join(
                        f"{seed} {_recorded(digest)}"
                        for seed, digest in grade_provenance.checkpoint_ids.items()
                    ),
                )
        if grade.per_slice:
            pdf.write_table(
                ["Slice", "Probability grade 4"],
                [[str(item.slice_index), _num(item.probability_grade_4, 4)] for item in grade.per_slice],
                (80, 102),
            )
    for item in grade.limitations:
        pdf.bullet(item)
    for warning in grade.warnings:
        pdf.bullet(warning)
    pdf.paragraph(grade.disclaimer, size=8)


def _write_model(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("7. Model Information (Provenance)")
    provenance = report.provenance
    pdf.field("Verdict", provenance.status)
    pdf.field("Source", provenance.inference_source)
    pdf.field("Model", provenance.model_version)
    pdf.field("Checkpoint ID", provenance.checkpoint_id)
    pdf.field("Mode", _provenance_mode(provenance))
    if provenance.synthetic is None:
        pdf.field("Synthetic flag", NOT_RECORDED)
    else:
        pdf.field("Synthetic flag", "true" if provenance.synthetic else "false")
    pdf.field("Inference time", _timestamp(provenance.inference_timestamp) if provenance.inference_timestamp else NOT_RECORDED)
    pdf.field("Segmentation SHA-256", provenance.segmentation_sha256)
    if provenance.description:
        pdf.paragraph(provenance.description, size=9)
    if provenance.issues:
        pdf.paragraph("Provenance issues recorded for this result:", size=9, style="B")
        for issue in provenance.issues:
            pdf.bullet(issue)
    if provenance.status != "verified_real":
        pdf.paragraph(
            "Do not treat this result as a verified model prediction. The verdict above "
            "is the one stored for this result; it has not been changed for this report.",
            size=9,
            style="B",
        )


def _write_evaluation(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("8. Evaluation Metrics")
    evaluation = report.evaluation
    if not evaluation.available or not evaluation.per_class:
        pdf.paragraph(
            "Evaluation metrics are not available because no ground truth segmentation "
            "was provided for this case."
        )
        return
    note = _ground_truth_note(evaluation)
    if note:
        pdf.paragraph(note, size=9)
    if evaluation.per_composite:
        pdf.write_table(
            ["Nested region", "Dice score", "95% Hausdorff (mm)"],
            [
                [metric.class_name, _dice(metric.dice), _hd95(metric.hd95)]
                for metric in evaluation.per_composite
            ]
            + [[
                "Mean (BraTS convention)",
                _dice(evaluation.mean_composite_dice),
                _hd95(evaluation.mean_composite_hd95),
            ]],
            (80, 51, 51),
        )
    pdf.write_table(
        ["Per-label class", "Dice score", "95% Hausdorff (mm)"],
        [
            [metric.class_name, _dice(metric.dice), _hd95(metric.hd95)]
            for metric in evaluation.per_class
        ]
        + [[
            "Mean (per-label)",
            _dice(evaluation.mean_dice),
            _hd95(evaluation.mean_hd95),
        ]],
        (80, 51, 51),
    )
    pdf.paragraph(
        "The two means are computed over different region sets - nested WT/TC/ET against "
        "the disjoint per-label classes - and are not interchangeable.",
        size=8,
    )


def _write_limitations(pdf: _ReportDocument, report: ReportResponse) -> None:
    pdf.heading("9. Limitations & Disclaimers")
    for item in _LIMITATIONS:
        pdf.bullet(item)
    provenance = report.provenance
    synthetic = provenance.status == "synthetic" and provenance.synthetic is True
    verified = provenance.status == "verified_real" and provenance.synthetic is False
    if synthetic:
        pdf.bullet(
            "Synthetic Mode: The current result was produced by a synthetic geometric "
            "fixture. It is not a clinical prediction and should only be used to verify "
            "software pipeline connectivity."
        )
    if not synthetic and not verified:
        issues = " ".join(provenance.issues) or "no provenance recorded"
        pdf.bullet(
            f"Unverified provenance: This result's origin could not be verified ({issues}). "
            "Do not treat it as a model prediction."
        )


def _write_extent_note(pdf: _ReportDocument, composites: list[CompositeRegionStats]) -> None:
    with_extent = next((region.extent for region in composites if region.extent is not None), None)
    plane = ""
    if with_extent is not None:
        name = _PLANE_BY_AXIS.get(with_extent.reference_slice_axis)
        if name:
            plane = f" {name} "
            pdf.field("Extent reference slice", with_extent.reference_slice_index)
            pdf.field("Extent reference plane", name)
    pdf.paragraph(
        "Major and minor are taken on the largest"
        f"{plane if plane else ' '}cross-section, the minor as the widest crossing "
        "perpendicular to the major axis. The product is not a RANO measurement - RANO "
        "requires a reader-chosen slice and reader-drawn perpendiculars, and no response "
        "category is computed anywhere in this application.",
        size=8,
    )


def _composite_row(region: CompositeRegionStats) -> list[str]:
    extent = region.extent
    if not region.present:
        volume = "Not present"
    else:
        volume = f"{_num(region.volume_cm3, 2)} cm3"
    if extent is None:
        return [f"{region.region} ({region.key})", volume, "-", "-", "-"]
    return [
        f"{region.region} ({region.key})",
        volume,
        f"{_num(extent.max_3d_mm, 1)} mm",
        f"{_num(extent.major_axis_mm, 1)} x {_num(extent.minor_axis_mm, 1)} mm",
        f"{extent.bidimensional_product_mm2:.0f} mm2",
    ]


def _region_row(region: RegionStats) -> list[str]:
    return [
        region.region,
        f"{region.voxel_count:,}",
        _num(region.volume_mm3, 1),
        _num(region.volume_cm3, 2),
    ]


def _analysis_mode(provenance: ProvenanceInfo) -> str:
    if provenance.status == "synthetic" and provenance.synthetic is True:
        return "Synthetic (Non-clinical)"
    if provenance.status == "verified_real" and provenance.synthetic is False:
        return "Trained PyTorch model"
    return "Unverified provenance"


def _provenance_mode(provenance: ProvenanceInfo) -> str:
    if provenance.status == "synthetic" and provenance.synthetic is True:
        return "Synthetic"
    if provenance.status == "verified_real" and provenance.synthetic is False:
        return "Model output (not clinically validated)"
    return "Unverified"


def _ground_truth_note(evaluation: EvaluationInfo) -> str | None:
    if evaluation.ground_truth_label_convention == "brats2023":
        return _GROUND_TRUTH_2023
    if evaluation.ground_truth_label_convention != "brats2024":
        return None
    if evaluation.ground_truth_resection_cavity_voxels is None:
        return _GROUND_TRUTH_2024
    count = f"{evaluation.ground_truth_resection_cavity_voxels:,}"
    return (
        f"{_GROUND_TRUTH_2024} {count} ground-truth voxels were labelled resection cavity."
    )


def _dice(metric: object) -> str:
    if metric is None:
        return "N/A"
    value = getattr(metric, "value", None)
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def _hd95(metric: object) -> str:
    if metric is None or not getattr(metric, "defined", False):
        return "N/A"
    value = getattr(metric, "value_mm", None)
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def _percent(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _num(value: float | None, digits: int) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _recorded(value: object) -> str:
    if value is None:
        return NOT_RECORDED
    text = str(value).strip()
    return text or NOT_RECORDED


def _blank(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    return text or None


def _timestamp(value: datetime | None) -> str:
    if value is None:
        return NOT_RECORDED
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _pdf_text(value: object) -> str:
    """Helvetica is a Latin-1 font. Map the punctuation the report uses, then drop the rest.

    A character this font cannot draw would otherwise fail the whole export.
    The replacement is a visible `?`, never a invented word.
    """
    text = "" if value is None else str(value)
    for source, replacement in (
        ("\u2014", " - "),
        ("\u2013", "-"),
        ("\u2018", "'"),
        ("\u2019", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2026", "..."),
        ("\u00a0", " "),
        ("\u2265", ">="),
        ("\u2264", "<="),
        ("\u2287", " contains "),
        ("\u00b3", "3"),
        ("\u00b2", "2"),
    ):
        text = text.replace(source, replacement)
    # Keep the middle dot used in the footer; it is Latin-1.
    return text.encode("latin-1", "replace").decode("latin-1")
