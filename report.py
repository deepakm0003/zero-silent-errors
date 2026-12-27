"""The downloadable PDF: each page beside its fields, with who approved every value."""
import io
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# DejaVu ships with matplotlib and has the rupee sign and accented letters.
FONTS = Path(matplotlib.get_data_path())/"fonts/ttf"
pdfmetrics.registerFont(TTFont("Body", FONTS/"DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Bold", FONTS/"DejaVuSans-Bold.ttf"))
BLUE, MUTE, LINE = (colors.HexColor(c) for c in ("#00539f", "#566171", "#cfdeed"))
LABELS = {"seller_name": "Seller", "buyer_name": "Buyer", "seller_gstin": "Seller GSTIN", "buyer_gstin": "Buyer GSTIN",
          "taxable_value": "Taxable value", "invoice_number": "Invoice number", "invoice_date": "Invoice date",
          "cgst": "CGST", "sgst": "SGST", "igst": "IGST"}
OUTCOME = {"accept": ("Accepted", "#0b6b4b"), "checked": ("Checked by a person", "#00539f"),
           "review": ("Needs review", "#8a4b00"), "abstain": ("Unreadable", "#a3210f")}
AMOUNTS = {"taxable_value", "cgst", "sgst", "igst", "total"}


def style(size=9, font="Body", color=colors.HexColor("#1d2632"), **k):
    return ParagraphStyle("s", fontName=font, fontSize=size, leading=size*1.4, textColor=color, wordWrap="CJK", **k)


def grouped(value):
    """212887.38 as 2,12,887.38."""
    try:
        whole, part = f"{abs(float(value)):.2f}".split(".")
    except (TypeError, ValueError):
        return str(value)
    head, tail = whole[:-3], whole[-3:]
    while head:
        head, tail = head[:-2], head[-2:]+","+tail
    return ("-" if float(value) < 0 else "")+tail+"."+part


def shown(field, value, schema):
    if value is None:
        return "Not on the page"
    return grouped(value) if schema == "gst" and field in AMOUNTS else str(value)


def build(pages, source):
    """pages: dicts with name, page, schema, image (JPEG bytes) and fields (field, value, status, reasons)."""
    text = lambda s, **k: Paragraph(escape(str(s)), style(**k))  # noqa: E731
    count = lambda *s: sum(f["status"] in s for p in pages for f in p["fields"])  # noqa: E731
    waiting = count("review", "abstain")
    story = [text("Document reading report", size=20, font="Bold", color=BLUE), Spacer(1, 3*mm),
             text(f"{len(pages)} page{'s' * (len(pages) != 1)}. Fields: {count('accept')} accepted, {count('checked')} checked by a person, "
                  f"{waiting} waiting for a check.", size=10), Spacer(1, 1*mm)]
    if waiting:
        story.append(text("Values marked Needs review or Unreadable are not approved.", size=10, font="Bold", color=colors.HexColor("#8a4b00")))
    for n, p in enumerate(pages):
        if n:
            story.append(PageBreak())
        story += [Spacer(1, 6*mm), text(p["name"], size=13, font="Bold"), text(f"Page {p['page']}", color=MUTE), Spacer(1, 3*mm)]
        w, h = ImageReader(io.BytesIO(p["image"])).getSize()
        k = min(58*mm/w, 110*mm/h)
        rows = [[text("Field", color=MUTE), text("Value", color=MUTE), text("Status", color=MUTE)]]
        for f in p["fields"]:
            name, color = OUTCOME[f["status"]]
            rows.append([text(LABELS.get(f["field"], f["field"].capitalize())), text(shown(f["field"], f["value"], p["schema"]), font="Bold"),
                         text(name, size=8, color=colors.HexColor(color))])
        fields = Table(rows, colWidths=[30*mm, 54*mm, 28*mm], style=TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), .5, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (0, -1), 0)]))
        story.append(Table([[Image(io.BytesIO(p["image"]), w*k, h*k), fields]], colWidths=[64*mm, 114*mm], style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("BOX", (0, 0), (0, 0), 0, colors.white)])))
        held = [f for f in p["fields"] if f["status"] in ("review", "abstain")]
        if held:
            story += [Spacer(1, 5*mm), text("Why these need a check", size=11, font="Bold"), Spacer(1, 1*mm)]
            for f in held:
                why = "; ".join(r.rstrip(".") for r in f["reasons"][:3])
                story.append(text(f"{LABELS.get(f['field'], f['field'].capitalize())}: {why}."))

    def footer(c, d):
        c.setFont("Body", 8)
        c.setFillColor(MUTE)
        c.drawString(16*mm, 10*mm, f"{source}. {datetime.now():%d %b %Y, %H:%M}")
        c.drawRightString(A4[0]-16*mm, 10*mm, str(d.page))
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=16*mm, rightMargin=16*mm, topMargin=16*mm, bottomMargin=18*mm,
                      title="Document reading report", author="Zero Silent Errors").build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()
