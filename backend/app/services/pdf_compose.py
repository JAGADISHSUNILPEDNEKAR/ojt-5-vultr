"""Shared PDF composition used by the report and the tumor board packet.

Both documents are assembled by fpdf2 from stored text and stored PNGs. This
module draws pages. It does not read a NIfTI, render a slice, or recompute a
measurement. Callers keep their own section text and their own disclaimer.
"""

from __future__ import annotations

from fpdf import FPDF

# Visible on every page when the stored verdict is one of these. `verified_real`
# is not stamped: the footer still names it, and a warning reserved for the
# other two would make a verified result look like the cases it is not.
PROVENANCE_STAMPS: dict[str, str] = {
    "synthetic": (
        "PROVENANCE: synthetic. Synthetic fixture, not a clinical prediction. "
        "Do not treat this result as verified model output."
    ),
    "invalid": (
        "PROVENANCE: invalid. This result's origin could not be verified. "
        "Do not treat it as a model prediction."
    ),
}

# Display box for one capture. The pixel buffer is embedded unchanged; these
# numbers only place it on the page, at the PNG's own aspect ratio.
IMAGE_MAX_W_MM = 120.0
IMAGE_MAX_H_MM = 78.0


def pdf_text(value: object) -> str:
    """Helvetica is a Latin-1 font. Map the punctuation these documents use, then drop the rest.

    A character this font cannot draw would otherwise fail the whole export.
    The replacement is a visible `?`, never an invented word.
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


def display_size(
    width: int,
    height: int,
    *,
    max_w: float = IMAGE_MAX_W_MM,
    max_h: float = IMAGE_MAX_H_MM,
) -> tuple[float, float]:
    """Millimetres for a PNG, preserving width/height.

    Scaling is uniform. A tall slice gets shorter in both axes rather than
    being squeezed into the max box.
    """
    aspect = height / width
    draw_w = min(max_w, IMAGE_MAX_W_MM)
    draw_h = draw_w * aspect
    if draw_h > max_h:
        draw_h = max_h
        draw_w = draw_h / aspect
    return draw_w, draw_h


class FlowDocument(FPDF):
    """A4 document with a reserved header and a footer that cannot be covered.

    Content flows between the two margins. Images are placed in that flow, so
    a slice cannot paint over the stamp or the disclaimer.
    """

    def __init__(
        self,
        *,
        running_header: str,
        verdict: str,
        disclaimer: str,
        provenance_line: str,
        stamps: dict[str, str] | None = None,
    ) -> None:
        super().__init__(format="A4", unit="mm")
        self.running_header = running_header
        self.verdict = verdict
        self.disclaimer = disclaimer
        self.provenance_line = provenance_line
        self.stamp = (stamps or PROVENANCE_STAMPS).get(verdict)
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
            self.multi_cell(self.epw, 4.2, pdf_text(self.stamp), fill=True, align="C")
            self.set_text_color(0, 0, 0)
        else:
            self.set_xy(self.l_margin, 8)
            self.set_font("Helvetica", size=8)
            self.set_text_color(80, 80, 80)
            self.cell(self.epw, 4, pdf_text(self.running_header), align="L")
            self.set_text_color(0, 0, 0)
        # Content starts at the top margin, below the stamp, on the left.
        self.set_xy(self.l_margin, self.t_margin)

    def footer(self) -> None:
        self.set_auto_page_break(auto=False)
        self.set_text_color(50, 50, 50)
        self.set_font("Helvetica", size=7)
        self.set_xy(self.l_margin, -32)
        self.multi_cell(self.epw, 3.1, pdf_text(self.disclaimer))
        self.set_x(self.l_margin)
        self.multi_cell(self.epw, 3.1, pdf_text(self.provenance_line))
        self.set_x(self.l_margin)
        self.cell(self.epw, 3.2, f"Page {self.page_no()} of {{nb}}", align="R")
        self.set_text_color(0, 0, 0)

    def heading(self, text: str) -> None:
        self.ln(3)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(20, 20, 20)
        self.multi_cell(self.epw, 6.5, pdf_text(text))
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
        self.multi_cell(self.epw, height, pdf_text(text))

    def bullet(self, text: str) -> None:
        self.paragraph(f"- {text}", size=9, height=4.4)

    def field(self, label: str, value: object) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 9)
        self.cell(52, 5, pdf_text(label))
        self.set_font("Helvetica", size=9)
        self.multi_cell(self.epw - 52, 5, pdf_text(_recorded(value)))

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
                head.cell(pdf_text(header))
            for values in rows:
                row = grid.row()
                for value in values:
                    row.cell(pdf_text(value))
        self.ln(1)


def _recorded(value: object) -> str:
    if value is None:
        return "not recorded"
    text = str(value).strip()
    return text or "not recorded"
