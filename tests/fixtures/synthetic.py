"""Helpers that build small synthetic FR documents at runtime.

Keeping the fixtures in code rather than committing binary blobs guarantees the
golden corpus stays in sync with the format libraries and avoids storing
PII-shaped data in the repository.
"""

from __future__ import annotations

import io

import fitz  # type: ignore[import-untyped]
from docx import Document  # type: ignore[import-untyped]
from openpyxl import Workbook

# Canonical PII sample reused across tests. Each item is intentionally fake.
PII_EMAIL = "marie.dupont@example.fr"
PII_PHONE = "06 12 34 56 78"
PII_IBAN = "FR76 3000 4000 0312 3456 7890 143"
PII_DATE = "15/03/1985"
PII_URL = "https://lethe.example/profile"


def build_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    cursor_y = 72
    for line in text.split("\n"):
        page.insert_text((72, cursor_y), line, fontsize=11)
        cursor_y += 16
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    return out.getvalue()


def build_docx(text: str) -> bytes:
    doc = Document()
    for line in text.split("\n"):
        doc.add_paragraph(line)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def build_xlsx(rows: list[list[str]]) -> bytes:
    wb = Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def build_csv(rows: list[list[str]]) -> bytes:
    import csv

    sio = io.StringIO()
    writer = csv.writer(sio)
    for row in rows:
        writer.writerow(row)
    return sio.getvalue().encode("utf-8")


def make_png(width: int = 24, height: int = 24, gray: int = 200) -> bytes:
    """Distinctive (non-black) PNG used as a fake logo/photo in fixtures."""
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height))
    pix.clear_with(gray)
    return pix.tobytes("png")


def build_pdf_with_images(pages: int = 2, with_photo: bool = True) -> bytes:
    """PDF with a recurring header logo on every page and, optionally, one
    large centered photo on the last page (must survive the LOGOS policy)."""
    logo = make_png(60, 30)
    photo = make_png(160, 160, gray=120)
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()  # A4: 595 x 842 pt
        page.insert_image(fitz.Rect(40, 30, 140, 80), stream=logo)
        page.insert_text((72, 200), f"Texte page {i + 1}", fontsize=11)
    if with_photo:
        doc[-1].insert_image(fitz.Rect(100, 250, 500, 650), stream=photo)
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    return out.getvalue()


def build_docx_with_images() -> bytes:
    """DOCX with one image in the body and one in the section header."""
    from docx.shared import Inches

    doc = Document()
    doc.add_paragraph("Corps du document")
    doc.add_picture(io.BytesIO(make_png(64, 64, gray=120)), width=Inches(2))
    header = doc.sections[0].header
    header.paragraphs[0].add_run().add_picture(io.BytesIO(make_png(60, 30)), width=Inches(1))
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def build_xlsx_with_images() -> bytes:
    """XLSX with one image in the title band (B2) and one far below (C30)."""
    from openpyxl.drawing.image import Image as XlsxImage

    wb = Workbook()
    ws = wb.active
    ws["A1"] = "données"
    ws.add_image(XlsxImage(io.BytesIO(make_png(60, 30))), "B2")
    ws.add_image(XlsxImage(io.BytesIO(make_png(64, 64, gray=120))), "C30")
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def fr_canonical_text() -> str:
    return (
        f"Bonjour,\n"
        f"Mon email est {PII_EMAIL} et mon téléphone {PII_PHONE}.\n"
        f"IBAN : {PII_IBAN}\n"
        f"Date de naissance : {PII_DATE}\n"
        f"Profil en ligne : {PII_URL}\n"
        f"Référence interne : 123\n"
    )
