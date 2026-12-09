"""Build a PDF report of one symptom check.

The report is a printable record of what the user entered and what the page
showed. It is built from the same result dict as the page (see ``_run_check``
in ``app.py``), so every safety gate carries over unchanged: tips only appear
when the care gate named a specialty, and severity is absent on urgent-care
results. Follow-up suggestions are left out because they are prompts to
explore, not results.

Nothing is written to disk: the PDF is built in memory for one response.
"""

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.explain import format_points
from src.preprocessing import normalize_symptom

TITLE = "Educational Symptom Checker - Report"
DISCLAIMER = (
    "This is a student demonstration, not a diagnosis or medical advice. Do not "
    "use it to make healthcare decisions. Contact a qualified healthcare "
    "professional about health concerns, and seek emergency help for urgent "
    "symptoms."
)
FOOTER = "Educational demo only - not medical advice."
EXPLANATION_NOTE = (
    "Points are the drop in the model's score when that one symptom is removed. "
    "This shows how the model reacts, not medical reasoning."
)

# RGB colours for the care banner, by gate outcome.
ACCENTS = {
    "emergency": (200, 40, 70),
    "specialty": (20, 130, 120),
    "uncertain": (190, 130, 20),
    "unavailable": (110, 110, 130),
}
TEXT = (30, 30, 46)
MUTED = (95, 95, 115)
RULE = (205, 205, 215)
TABLE_FILL = (242, 242, 246)

# Characters the built-in Latin-1 fonts cannot draw, mapped to plain text.
_REPLACEMENTS = {
    "−": "-",  # minus sign
    "–": "-",  # en dash
    "—": "-",  # em dash
    "·": "|",  # middle dot
    "…": "...",
    "→": "->",
    "←": "<-",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "×": "x",
}


def _pdf_text(value):
    """Return text the built-in fonts can draw, never raising on odd input."""
    text = str(value)
    for source, target in _REPLACEMENTS.items():
        text = text.replace(source, target)
    return text.encode("latin-1", "replace").decode("latin-1")


def _format_time(moment):
    """Format a time with a short UTC offset, the same on every OS."""
    text = f"{moment:%d %b %Y, %H:%M}"
    offset = moment.utcoffset()
    if offset is None:
        return text
    minutes = int(offset.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    hours, minutes = divmod(abs(minutes), 60)
    return f"{text} (UTC{sign}{hours:02d}:{minutes:02d})"


def _symptom_name(name):
    return name.replace("_", " ").title()


class _ReportPDF(FPDF):
    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", size=8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, _pdf_text(FOOTER), align="L")
        self.set_x(self.l_margin)
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="R")


class _Writer:
    def __init__(self, pdf):
        self.pdf = pdf

    @property
    def width(self):
        return self.pdf.w - self.pdf.l_margin - self.pdf.r_margin

    def heading(self, text):
        pdf = self.pdf
        if pdf.get_y() > pdf.h - 45:
            pdf.add_page()
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*TEXT)
        pdf.cell(0, 7, _pdf_text(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(*RULE)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(2)

    def para(self, text, size=10, style="", color=TEXT, height=5):
        pdf = self.pdf
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(0, height, _pdf_text(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def note(self, text):
        self.pdf.ln(1)
        self.para(text, size=8, color=MUTED, height=4)

    def table(self, header, rows, widths, align_last="RIGHT"):
        pdf = self.pdf
        pdf.set_font("Helvetica", size=9.5)
        pdf.set_text_color(*TEXT)
        pdf.set_draw_color(*RULE)
        pdf.set_fill_color(*TABLE_FILL)
        text_align = ["LEFT"] * (len(header) - 1) + [align_last]
        with pdf.table(
            col_widths=widths,
            text_align=text_align,
            line_height=6,
            borders_layout="HORIZONTAL_LINES",
            headings_style=_heading_style(),
        ) as table:
            table.row([_pdf_text(cell) for cell in header])
            for row in rows:
                table.row([_pdf_text(cell) for cell in row])


def _heading_style():
    from fpdf.fonts import FontFace

    return FontFace(emphasis="BOLD", color=MUTED, size_pt=8.5)


def build_report_pdf(
    selected,
    result,
    generated_at,
    model_label=None,
    trained_at=None,
    compress=True,
):
    """Return the report for one check as PDF bytes."""
    pdf = _ReportPDF(format="A4")
    pdf.set_compression(compress)
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_title(TITLE)
    pdf.set_creator("Educational Symptom Checker")
    pdf.add_page()
    out = _Writer(pdf)

    # Header
    out.para(TITLE, size=17, style="B", height=8)
    meta = f"Generated {_format_time(generated_at)}"
    if model_label:
        meta += f"  |  Model: {model_label}"
        if trained_at:
            meta += f" (trained {str(trained_at)[:10]})"
    out.para(meta, size=9, color=MUTED)
    pdf.ln(3)

    # Disclaimer box
    pdf.set_draw_color(*ACCENTS["emergency"])
    pdf.set_fill_color(253, 240, 243)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*TEXT)
    pdf.multi_cell(
        0, 5, _pdf_text("Not medical advice. " + DISCLAIMER),
        border=1, fill=True, padding=3,
        new_x=XPos.LMARGIN, new_y=YPos.NEXT,
    )

    # Symptoms entered
    # List symptoms as the model saw them: normalised and each one once.
    seen = []
    for name in selected:
        normalized = normalize_symptom(name)
        if normalized and normalized not in seen:
            seen.append(normalized)
    names = [_symptom_name(name) for name in seen]
    out.heading(f"Symptoms entered ({len(names)})")
    out.para(", ".join(names))

    # Result (care gate)
    care = result.get("care") or {}
    accent = ACCENTS.get(care.get("kind"), ACCENTS["unavailable"])
    out.heading("Result")
    out.para(care.get("title", ""), size=11, style="B", color=accent, height=6)
    if care.get("kind") == "specialty" and care.get("specialty"):
        out.para(care["specialty"], size=15, style="B", height=8)
    if care.get("message"):
        out.para(care["message"])
    if care.get("caveat"):
        out.note(care["caveat"])

    # Ranked labels
    predictions = result.get("predictions") or []
    if predictions:
        out.heading("Top dataset labels")
        rows = [
            (
                str(rank),
                item["label"],
                "-" if item.get("probability") is None
                else f"{item['probability'] * 100:.1f}%",
            )
            for rank, item in enumerate(predictions, start=1)
        ]
        out.table(("#", "Label", "Model score"), rows, (8, 120, 46))
        out.note("A model score is not a probability of illness.")

    # Explanation
    explanation = result.get("explanation")
    if explanation and explanation.get("contributions"):
        out.heading(f"Why {explanation['label']}?")
        out.para(
            f"How the score of {explanation['score'] * 100:.1f}% changes if each "
            "symptom is removed.",
            size=9, color=MUTED,
        )
        pdf.ln(1)
        rows = [
            (_symptom_name(item["symptom"]), format_points(item["delta"]))
            for item in explanation["contributions"]
        ]
        out.table(("Symptom", "Contribution"), rows, (128, 46))
        out.note(EXPLANATION_NOTE)

    # Tips, only when the care gate allowed them
    precautions = result.get("precautions")
    if precautions and precautions.get("items"):
        out.heading(f"General tips for {precautions['label']}")
        for item in precautions["items"]:
            out.para(f"-  {item}")
        out.note(precautions.get("note", ""))

    # Severity, absent on urgent-care results
    severity = result.get("severity")
    if severity:
        out.heading("Symptom severity")
        out.para(
            f"{severity['level'].capitalize()} - highest symptom weight "
            f"{severity['max_weight']}/7 (total {severity['total']})",
            style="B",
        )
        pdf.ln(1)
        rows = [(_symptom_name(item["symptom"]), str(item["weight"]))
                for item in severity["scored"]]
        rows += [(_symptom_name(name), "no weight") for name in severity.get("unscored", [])]
        out.table(("Symptom", "Weight (1-7)"), rows, (128, 46))
        out.note(severity.get("note", ""))

    # Descriptions
    descriptions = result.get("descriptions") or {}
    if descriptions:
        out.heading("About the top labels")
        for item in predictions:
            text = descriptions.get(item["label"])
            if not text:
                continue
            out.para(item["label"], size=10, style="B")
            out.para(text, size=9.5)
            pdf.ln(2)

    return bytes(pdf.output())
