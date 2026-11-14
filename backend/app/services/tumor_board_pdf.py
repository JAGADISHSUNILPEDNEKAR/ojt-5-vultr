"""Compose a tumor board packet PDF from an already assembled packet.

The pixels are the stored PNGs. The numbers are the packet's numbers. This
module does not open a volume and does not decide a category.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from io import BytesIO

from app.core.constants import NON_ENHANCING_CAVEAT
from app.schemas.slice_captures import CAPTURE_NOTE
from app.services.deidentify import (
    PROFILE_LABEL,
    RESIDUAL_LIMITATIONS,
    profile_statement,
)
from app.services.pdf_compose import PROVENANCE_STAMPS, FlowDocument, display_size, pdf_text
from app.services.slice_capture_store import read_png_facts
from app.services.tumor_board_service import (
    PacketCapture,
    RanoRow,
    TumorBoardPacket,
    VolumeRow,
    _sections,
    format_date,
    format_measurement,
)

_MODALITY_LABEL = {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR"}
_ID_TOKEN = re.compile(r"^[A-Za-z0-9-]{1,64}$")

_FOOTER = (
    "Research prototype. Not a medical device and not clinically validated. "
    f"De-identification profile: {PROFILE_LABEL}. This packet is not anonymous. "
    "No item in it is a diagnosis."
)

_NOT_A_SUBSTITUTE = (
    "A captured image is a picture of one display setting. It is not a substitute "
    "for inspecting the original imaging volume. Measure on the volume in the viewer, "
    "never on this image."
)


def packet_filename(case_id: str) -> str:
    """A download name that carries the case id and nothing identifying a person."""
    token = case_id if _ID_TOKEN.fullmatch(case_id) else "case"
    return f"tumor_board_{token}.pdf"


def tumor_board_pdf(packet: TumorBoardPacket) -> bytes:
    """Compose the PDF. The packet has already applied de-identification."""
    verdict = _strictest(
        [item.verdict for item in packet.provenance]
        + [item.provenance_verdict for item in packet.captures]
    )
    document = FlowDocument(
        running_header="Tumor Board Packet",
        verdict=verdict,
        disclaimer=_FOOTER,
        provenance_line=(
            f"De-identification profile: {PROFILE_LABEL}. "
            f"Generated {_timestamp(packet.generated_at)} for case {packet.case_id}. "
            "Provenance is listed in section 8."
        ),
        stamps=PROVENANCE_STAMPS,
    )
    document.alias_nb_pages()
    document.set_title("Tumor Board Packet")
    document.set_subject(PROFILE_LABEL)
    document.set_keywords(f"deidentification_profile={PROFILE_LABEL}")
    document.set_creator("Research prototype")
    document.add_page()
    document.set_text_color(0, 0, 0)

    _write_cover(document, packet)
    _write_imaging(document, packet)
    _write_volumes(document, packet)
    _write_rano(document, packet)
    _write_treatment(document, packet)
    _write_pathology(document, packet)
    _write_clinical_context(document, packet)
    _write_resection(document, packet)
    _write_provenance(document, packet, verdict)
    return bytes(document.output())


def _write_cover(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(pdf.epw, 8, "Tumor Board Packet")
    pdf.paragraph("Prepared for a multidisciplinary discussion", size=10)
    pdf.paragraph("Research prototype. Not for clinical use.", size=10)
    pdf.ln(1)
    pdf.heading("1. Cover and case identification")
    pdf.field("De-identified case", packet.case_id)
    pdf.field(
        "Subject",
        packet.subject_id if packet.subject_id else "not linked to a subject",
    )
    pdf.field("Study date", format_date(packet.study_date))
    pdf.field("Timepoint", packet.timepoint_label or "not recorded")
    pdf.field("Generated", _timestamp(packet.generated_at))
    pdf.field("De-identification profile", PROFILE_LABEL)
    pdf.field("Profile version", "1")
    _write_ingest_summary(pdf, packet)
    pdf.ln(1)
    pdf.subheading("Disclaimer")
    pdf.paragraph(packet.disclaimer, size=9)
    pdf.ln(1)
    pdf.paragraph(profile_statement(), size=9)
    pdf.ln(1)
    ingest = packet.ingest_deidentification
    if ingest.disclaimer:
        pdf.paragraph(ingest.disclaimer, size=9)
    else:
        pdf.paragraph(ingest.statement, size=9)
    pdf.paragraph(ingest.packet_note, size=9)
    pdf.ln(1)
    pdf.subheading("What this profile left out")
    for omission in packet.omissions:
        pdf.bullet(omission)
    if packet.study_date is not None:
        pdf.paragraph(
            "The study date above is retained because the meeting uses it. "
            "Keeping a date is not a claim that the packet is anonymous.",
            size=9,
        )


def _write_imaging(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.heading("2. MRI imaging overview")
    pdf.paragraph(CAPTURE_NOTE, size=9)
    pdf.paragraph(_NOT_A_SUBSTITUTE, size=9)
    pdf.paragraph(
        "Images below are stored PNG captures. This packet does not render a "
        "NIfTI volume and does not generate a synthetic MRI image.",
        size=9,
    )
    if packet.capture_omission:
        pdf.paragraph(packet.capture_omission, size=9)
    if not packet.captures:
        pdf.paragraph(
            "No captured MRI slices are stored for this case. No image has been "
            "generated to fill the gap.",
            size=10,
        )
        return
    for capture in packet.captures:
        _write_capture(pdf, capture)


def _write_capture(pdf: FlowDocument, capture: PacketCapture) -> None:
    facts = read_png_facts(capture.png)
    draw_w, draw_h = display_size(facts.width, facts.height)
    if pdf.get_y() + draw_h + 28 > pdf.page_break_trigger:
        pdf.add_page()
    sequence = _MODALITY_LABEL.get(capture.modality, capture.modality)
    pdf.paragraph(
        f"{sequence}  {capture.plane}  slice {capture.slice_index}",
        size=10,
        style="B",
        height=5,
    )
    pdf.paragraph(
        f"Case {capture.case_id}  ·  result {capture.result_id}  ·  capture {capture.capture_id}",
        size=8,
        height=4,
    )
    regions = ", ".join(str(label) for label in capture.regions_visible) or "none"
    overlay = "on" if capture.overlay_visible else "off"
    opacity = f"{capture.overlay_opacity:.2f}" if capture.overlay_visible and capture.overlay_opacity is not None else "n/a"
    pdf.paragraph(
        f"Window {capture.window_p_low:g}-{capture.window_p_high:g}%  "
        f"brightness {capture.brightness:.2f}  contrast {capture.contrast:.2f}  "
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
    pdf.image(BytesIO(capture.png), w=draw_w, h=draw_h)
    pdf.ln(2)


def _write_volumes(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.heading("3. Longitudinal tumor volume table")
    pdf.paragraph(packet.registration_note, size=9)
    pdf.paragraph(
        "Values are the measurements stored with each completed analysis, in cubic "
        "centimetres (cm3). They were not recomputed for this packet. A cell that "
        "says unavailable was not stored. It is not zero. No timepoint was added.",
        size=9,
    )
    measured = sum(1 for row in packet.volume_rows if row.measurements is not None)
    pdf.paragraph(
        f"No trend line or sparkline is drawn. {measured} of {len(packet.volume_rows)} "
        "timepoints have stored volumes. The table is the record.",
        size=9,
    )
    headers = ["Timepoint", "Study date", "WT cm3", "TC cm3", "ET cm3"]
    widths = (52.0, 28.0, 34.0, 34.0, 34.0)
    rows = [_volume_row(row) for row in packet.volume_rows]
    pdf.write_table(headers, rows, widths)
    for row in packet.volume_rows:
        if row.unavailable_reason:
            pdf.paragraph(
                f"{row.case_id}: {row.unavailable_reason}",
                size=8,
                height=4,
            )
        elif row.measurements is not None and row.measurements.legacy_foreground_only:
            pdf.paragraph(
                f"{row.case_id}: nested regions were not stored. Whole tumour is the "
                "stored foreground volume. Core and enhancing tumour were not filled in as zero.",
                size=8,
                height=4,
            )
    pdf.subheading("Non-enhancing / T2-FLAIR signal")
    pdf.paragraph(
        "Stored beside WT, TC and ET, and not included in those columns. "
        "Not recomputed for this packet. " + NON_ENHANCING_CAVEAT,
        size=9,
    )
    if packet.volume_rows:
        pdf.write_table(
            ["Timepoint", "NE cm3"],
            [
                [
                    _timepoint_cell(row),
                    format_measurement(
                        None
                        if row.measurements is None
                        else row.measurements.non_enhancing_cm3
                    ),
                ]
                for row in packet.volume_rows
            ],
            (90.0, 92.0),
        )
    if packet.region_columns:
        pdf.subheading("Other stored region volumes")
        pdf.paragraph(
            "Per-label volumes stored beside the nested regions, in cm3. "
            "A missing cell was not stored.",
            size=9,
        )
        region_headers = ["Timepoint", *packet.region_columns]
        region_widths = _even_widths(len(region_headers))
        region_rows = []
        for row in packet.volume_rows:
            values = [_timepoint_cell(row), *[_region_cell(row, name) for name in packet.region_columns]]
            region_rows.append(values)
        pdf.write_table(region_headers, region_rows, region_widths)
    if packet.derived_columns:
        pdf.subheading("Stored derived ratios")
        pdf.paragraph(
            "Ratios stored with the measurements. They are not volumes. "
            "An unavailable cell was null in the stored result, not zero, and "
            "it is not a negative finding.",
            size=9,
        )
        derived_headers = ["Timepoint", *packet.derived_columns]
        derived_rows = []
        for row in packet.volume_rows:
            derived_rows.append(
                [
                    _timepoint_cell(row),
                    *[
                        _derived_cell(row, name) for name in packet.derived_columns
                    ],
                ]
            )
        pdf.write_table(derived_headers, derived_rows, _even_widths(len(derived_headers)))


def _write_rano(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.heading("4. RANO response assessment")
    pdf.paragraph(packet.calculator_note, size=9)
    pdf.paragraph(
        "Entered criteria are what a person recorded. The response category, when "
        "one is shown, is calculated from those criteria by the existing RANO "
        "calculator. It is not a model prediction, and this packet does not save "
        "a new assessment.",
        size=9,
    )
    if not packet.rano_rows:
        pdf.paragraph(
            "No RANO criteria have been entered. No response category was generated.",
            size=10,
        )
    for row in packet.rano_rows:
        pdf.subheading(_rano_heading(row))
        pdf.field("Study date", format_date(row.study_date))
        pdf.field("Entered by", row.entered_by)
        pdf.field("Entered on", format_date(row.entered_on))
        pdf.field("Criteria version", row.criteria_version or "not applied")
        if row.clinical_setting:
            pdf.field("Clinical setting", row.clinical_setting)
        if row.antiangiogenic_assessment:
            pdf.field("Antiangiogenic assessment", "yes")
        pdf.paragraph("Entered criteria", size=10, style="B")
        if row.t2_flair_spd_mm2 is not None or (
            row.criteria_version and "RANO-LGG" in row.criteria_version
        ):
            pdf.field(
                "Reader-entered T2/FLAIR product (mm2)",
                _optional_number(row.t2_flair_spd_mm2),
            )
            pdf.paragraph(
                "This product was entered by the reader for RANO-LGG. It is not "
                "the automated NE measurement, and it is not an enhancing SPD.",
                size=9,
            )
        else:
            pdf.field("SPD (mm2)", _optional_number(row.spd_mm2))
        pdf.field("Measurement source", _source_gloss(row.measurement_source))
        pdf.field("Measurable disease", _yes_no(row.measurable_disease))
        pdf.field("New lesion", _yes_no(row.new_lesion))
        if row.criteria_version and "RANO-LGG" in row.criteria_version:
            pdf.field(
                "New or increased enhancement",
                "not recorded"
                if row.new_or_increased_enhancement is None
                else _yes_no(row.new_or_increased_enhancement),
            )
            pdf.field(
                "Unequivocal progression of non-measurable disease",
                "not recorded"
                if row.unequivocal_nonmeasurable_progression is None
                else _yes_no(row.unequivocal_nonmeasurable_progression),
            )
            pdf.field(
                "Residual enhancement",
                "not recorded"
                if row.residual_enhancement is None
                else _yes_no(row.residual_enhancement),
            )
        else:
            pdf.field("Non-enhancing progression", _yes_no(row.non_enhancing_progression))
        pdf.field("Steroid dose (mg)", _optional_number(row.steroid_dose_mg))
        pdf.field("Clinical status", row.clinical_status)
        pdf.paragraph("Calculated category", size=10, style="B")
        pdf.field("Category", row.category or "not calculated")
        pdf.field(
            "Provisional category",
            row.provisional_category or "not recorded",
        )
        pdf.paragraph(row.category_note, size=9)
        if row.confirmation_required:
            pdf.paragraph(
                "Confirmation is still required. The category above is what the "
                "calculator can assert today, not a prediction.",
                size=9,
            )
        if row.pseudoprogression:
            pdf.paragraph(
                "The calculator marked this timepoint as pseudoprogression from "
                "the entered series. That flag is not a model output.",
                size=9,
            )
        for reason in row.reasons:
            pdf.bullet(reason)
    if packet.rano_missing_case_ids:
        pdf.paragraph(
            "No criteria were entered for: " + ", ".join(packet.rano_missing_case_ids) + ".",
            size=9,
        )


def _write_treatment(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.heading("5. Treatment chronology")
    pdf.paragraph(
        "Events are the records a person entered, in start-date order. "
        "An end date that was not entered is shown as not recorded. It was not inferred. "
        "Nothing here infers a treatment response.",
        size=9,
    )
    if not packet.treatments:
        pdf.paragraph("No treatment chronology has been recorded.", size=10)
        return
    rows = []
    for event in packet.treatments:
        end = (
            format_date(event.end_date)
            if event.end_date is not None
            else "not recorded (not inferred)"
        )
        rows.append(
            [
                event.event_type,
                format_date(event.start_date),
                end,
                event.label or "not recorded",
                event.entered_by,
            ]
        )
    pdf.write_table(
        ["Type", "Start", "End", "Note", "Entered by"],
        rows,
        (32.0, 26.0, 42.0, 48.0, 34.0),
    )


def _write_pathology(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.heading("6. Pathology and molecular information")
    if not packet.pathology.present:
        pdf.paragraph(packet.pathology.note, size=10)
        return
    pdf.paragraph(packet.pathology.note, size=9)
    pdf.field("Entered by", packet.pathology.entered_by)
    pdf.field("Entered on", format_date(packet.pathology.entered_on))
    for label, value in packet.pathology.lines:
        pdf.field(label, value)
    pdf.paragraph(
        "A marker recorded as unknown or not_tested is not a negative result.",
        size=9,
    )


def _write_clinical_context(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.heading("Demographic and clinical context")
    # §7.10, on its own, so a wrap in the note cannot replace the sentence.
    pdf.paragraph(packet.clinical_context.disclaimer, size=9)
    pdf.paragraph(packet.clinical_context.note, size=9)
    if not packet.clinical_context.present:
        return
    pdf.field("Entered by", packet.clinical_context.entered_by)
    pdf.field("Entered on", format_date(packet.clinical_context.entered_on))
    # Paragraphs, not fixed-width fields: the steroid unit has to survive intact.
    for label, value in packet.clinical_context.lines:
        pdf.paragraph(f"{label}: {value}", size=9)


def _write_resection(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    pdf.heading("7. Extent of resection")
    pdf.paragraph(packet.resection_note, size=9)
    pdf.paragraph(
        "Figures come from the existing extent-of-resection routine, which reads "
        "stored study volumes and the recorded surgery date. They were not newly "
        "measured for this packet. No gross-total or subtotal category is assigned. "
        "An unavailable percent is undefined, not zero and not 100.",
        size=9,
    )
    if not packet.resection_recorded or not packet.resection_items:
        pdf.paragraph("Extent of resection has not been recorded.", size=10)
        return
    for item in packet.resection_items:
        title = f"Surgery {format_date(item.surgery_date)}"
        if item.surgery_label:
            title = f"{title} — {item.surgery_label}"
        pdf.subheading(title)
        pdf.field("Surgery event", item.surgery_event_id)
        pdf.field("Pre-operative study", item.pre_op_case_id or "not recorded")
        pdf.field("Pre-operative date", format_date(item.pre_op_date))
        pdf.field("Post-operative study", item.post_op_case_id or "not recorded")
        pdf.field("Post-operative date", format_date(item.post_op_date))
        pdf.field(
            "Days before surgery",
            "not recorded" if item.days_before_surgery is None else str(item.days_before_surgery),
        )
        pdf.field(
            "Days after surgery",
            "not recorded" if item.days_after_surgery is None else str(item.days_after_surgery),
        )
        pdf.field("Timing", item.timing)
        if item.regions:
            pdf.write_table(
                ["Region", "Pre-op cm3", "Residual cm3", "Removed cm3", "Percent removed"],
                [
                    [
                        region.key,
                        format_measurement(region.pre_op_cm3),
                        format_measurement(region.residual_cm3),
                        format_measurement(region.removed_cm3),
                        format_measurement(region.percent_removed),
                    ]
                    for region in item.regions
                ],
                (28.0, 36.0, 38.0, 38.0, 42.0),
            )
        for reason in item.reasons:
            pdf.bullet(reason)


def _write_provenance(pdf: FlowDocument, packet: TumorBoardPacket, verdict: str) -> None:
    pdf.heading("8. Provenance and data limitations")
    pdf.paragraph(
        "Automated measurements and human-entered records are listed separately "
        "in the sections above. They are not one attribution, and none of them "
        "is a diagnosis.",
        size=9,
    )
    pdf.field("De-identification profile", PROFILE_LABEL)
    pdf.field("Strictest provenance verdict", verdict)
    _write_ingest_detail(pdf, packet)
    pdf.paragraph(
        "Measurements in section 3 were read from each result's stored "
        "measurements. They were not recomputed.",
        size=9,
    )
    pdf.paragraph(
        "RANO categories in section 4 were calculated on read from entered "
        "criteria. The criteria version on each assessment is the version the "
        "calculator applied. Historical categories are not stored, so none was "
        "recategorised.",
        size=9,
    )
    if not packet.provenance:
        pdf.paragraph("No completed result is referenced by this packet.", size=9)
    for item in packet.provenance:
        pdf.subheading(f"Result {item.result_id}")
        pdf.field("Case", item.case_id)
        pdf.field("Provenance verdict", item.verdict)
        pdf.field("Model version", item.model_version)
        pdf.field("Checkpoint", item.checkpoint_id)
        pdf.field(
            "Captures",
            ", ".join(item.capture_ids) if item.capture_ids else "none in this packet",
        )
        pdf.paragraph(
            "Source of volumes: stored measurements on this result. "
            "Source of any entered criteria: the case's RANO record, attributed "
            "in section 4. The model did not produce the criteria or the category.",
            size=8,
            height=4,
        )
    pdf.subheading("Unavailable or partial sections")
    for section in _sections(packet):
        if section.status == "included":
            continue
        pdf.bullet(f"{section.title}: {section.status}. {section.detail}")
    included = [section.title for section in _sections(packet) if section.status == "included"]
    pdf.paragraph("Included: " + "; ".join(included) + ".", size=9)
    pdf.subheading("Residual limitations of this profile")
    for limitation in RESIDUAL_LIMITATIONS:
        pdf.bullet(limitation)
    pdf.paragraph(
        "This is de-identification, not anonymisation. Do not treat this packet as anonymous data.",
        size=9,
    )


def _write_ingest_summary(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    """Cover line for the case this packet was requested for."""
    view = packet.ingest_deidentification
    if view.recorded and view.profile_id and view.profile_version:
        pdf.field("Ingest profile", f"{view.profile_id} version {view.profile_version}")
        pdf.field("Ingest status", "De-identification applied")
        return
    pdf.field("Ingest profile", "No ingest profile recorded")


def _write_ingest_detail(pdf: FlowDocument, packet: TumorBoardPacket) -> None:
    """Per-study ingest record. Packet-v1 above is not this record."""
    pdf.subheading("Ingest de-identification")
    studies = packet.ingest_studies
    if not studies:
        studies_views = [(packet.case_id, packet.ingest_deidentification)]
    else:
        studies_views = [(item.case_id, item.view) for item in studies]
    anchor_disclaimer: str | None = None
    anchor_note = packet.ingest_deidentification.packet_note
    for case_id, view in studies_views:
        if view.recorded and view.profile_id and view.profile_version:
            pdf.field("Case", case_id)
            pdf.field("Ingest status", "De-identification applied")
            pdf.field("Profile", view.profile_id)
            pdf.field("Profile version", view.profile_version)
            removed = ", ".join(view.categories_removed) if view.categories_removed else "none"
            pdf.paragraph(f"Categories sanitized: {removed}.", size=9)
            if view.unsupported_fields:
                pdf.paragraph(
                    "Unsupported fields: " + ", ".join(view.unsupported_fields) + ".",
                    size=9,
                )
            else:
                pdf.paragraph(
                    "No unsupported metadata fields remained on the stored volumes.",
                    size=9,
                )
            if case_id == packet.case_id and view.disclaimer:
                anchor_disclaimer = view.disclaimer
        else:
            pdf.field("Case", case_id)
            pdf.field("Ingest status", "No ingest profile recorded")
    pdf.paragraph(anchor_note, size=9)
    if anchor_disclaimer:
        pdf.paragraph(anchor_disclaimer, size=9)
    for limitation in packet.ingest_deidentification.residual_limitations:
        pdf.bullet(limitation)


def _volume_row(row: VolumeRow) -> list[str]:
    measurements = row.measurements
    return [
        _timepoint_cell(row),
        _date_cell(row),
        format_measurement(None if measurements is None else measurements.whole_tumor_cm3),
        format_measurement(None if measurements is None else measurements.tumor_core_cm3),
        format_measurement(None if measurements is None else measurements.enhancing_cm3),
    ]


def _region_cell(row: VolumeRow, name: str) -> str:
    if row.measurements is None or name not in row.measurements.regions_cm3:
        return "unavailable"
    return format_measurement(row.measurements.regions_cm3[name])


def _derived_cell(row: VolumeRow, name: str) -> str:
    if row.measurements is None or name not in row.measurements.derived:
        return "unavailable"
    return format_measurement(row.measurements.derived[name])


def _rano_heading(row: RanoRow) -> str:
    label = row.timepoint_label or "unlabelled"
    version = f" — {row.criteria_version}" if row.criteria_version else ""
    return f"{label} {row.case_id}{version}"


def _timepoint_cell(row: VolumeRow) -> str:
    label = row.timepoint_label or "unlabelled"
    basis = "study date" if row.ordering_basis == "study_date" else "upload order, not a study date"
    return f"{label} ({basis}) {row.case_id}"


def _date_cell(row: VolumeRow) -> str:
    if row.study_date is None:
        return "not recorded"
    return row.study_date.isoformat()


def _even_widths(count: int) -> tuple[float, ...]:
    width = 182.0 / count
    return tuple(width for _ in range(count))


def _optional_number(value: float | None) -> str:
    if value is None:
        return "not recorded"
    return format_measurement(value)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _source_gloss(source: str) -> str:
    if source == "reader_entered":
        return "reader_entered — entered by a reader, not a model measurement"
    if source == "automated_extent":
        return (
            "automated_extent — this application's mask extent, not a RANO measurement"
        )
    return source


def _recorded(value: object) -> str:
    if value is None:
        return "not recorded"
    text = str(value).strip()
    return text or "not recorded"


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _strictest(verdicts: list[str]) -> str:
    rank = {"invalid": 3, "synthetic": 2, "verified_real": 1}
    best = "not_recorded"
    score = 0
    for verdict in verdicts:
        current = rank.get(verdict, 0)
        if current > score:
            score = current
            best = verdict
    return best


# pdf_text is re-exported for tests that want the same Latin-1 mapping.
__all__ = ["packet_filename", "tumor_board_pdf", "pdf_text"]
