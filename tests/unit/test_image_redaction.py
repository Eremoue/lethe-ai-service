"""Image redaction: the original image bytes must vanish from the output.

The LOGOS policy is heuristic-driven (deterministic, documented in
``pipeline/redactors/_images.py``) — these tests pin the heuristics:
recurring header image on a PDF, header part on a DOCX, title-band anchor on
an XLSX. The large "photo" placed in the document body must always survive
LOGOS and always disappear under ALL.
"""

from __future__ import annotations

import io
import zipfile

import fitz  # type: ignore[import-untyped]
from docx import Document  # type: ignore[import-untyped]
from openpyxl import load_workbook

from lethe_ai.models import ImageRedaction, RedactOptions
from lethe_ai.pipeline.redactors import redact_docx, redact_pdf, redact_xlsx

from ..fixtures.synthetic import (
    build_docx_with_images,
    build_pdf_with_images,
    build_xlsx_with_images,
    make_png,
)

LOGO_PNG = make_png(60, 30)
BODY_PNG = make_png(64, 64, gray=120)


def _zip_media(data: bytes) -> list[bytes]:
    zf = zipfile.ZipFile(io.BytesIO(data))
    return [zf.read(name) for name in zf.namelist() if "/media/" in name]


def _pdf_image_count(data: bytes) -> int:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return sum(len(page.get_image_info()) for page in doc)
    finally:
        doc.close()


# ---------------------------------------------------------------- options


def test_redact_options_parse_image_redaction():
    opts = RedactOptions.model_validate({"image_redaction": "logos"})
    assert opts.image_redaction is ImageRedaction.LOGOS
    assert RedactOptions().image_redaction is ImageRedaction.NONE


# ---------------------------------------------------------------- PDF


def test_pdf_policy_none_keeps_images():
    data = build_pdf_with_images()
    redacted, _, images = redact_pdf(data, [], image_policy=ImageRedaction.NONE)
    assert images == 0
    assert _pdf_image_count(redacted) == _pdf_image_count(data)


def test_pdf_policy_all_removes_every_image_and_keeps_text():
    data = build_pdf_with_images(pages=2, with_photo=True)
    redacted, _, images = redact_pdf(data, [], image_policy=ImageRedaction.ALL)
    assert images == 3  # 2 logos + 1 photo
    assert _pdf_image_count(redacted) == 0

    doc = fitz.open(stream=redacted, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert "Texte page 1" in text and "Texte page 2" in text


def test_pdf_policy_logos_removes_recurring_header_keeps_photo():
    data = build_pdf_with_images(pages=2, with_photo=True)
    redacted, _, images = redact_pdf(data, [], image_policy=ImageRedaction.LOGOS)
    assert images == 2  # the header logo on both pages

    doc = fitz.open(stream=redacted, filetype="pdf")
    try:
        assert len(doc[0].get_image_info()) == 0
        remaining = doc[1].get_image_info()
        assert len(remaining) == 1
        # The survivor is the large centered photo, not the header logo.
        rect = fitz.Rect(remaining[0]["bbox"])
        assert rect.y0 > 200
    finally:
        doc.close()


def test_pdf_policy_logos_single_page_band_heuristic():
    # One page only — no recurrence signal, the band+size rule must catch the
    # header logo on its own.
    data = build_pdf_with_images(pages=1, with_photo=False)
    redacted, _, images = redact_pdf(data, [], image_policy=ImageRedaction.LOGOS)
    assert images == 1
    assert _pdf_image_count(redacted) == 0


def _build_pdf_with_vector_logo() -> bytes:
    """PDF whose 'logo' is pure line art (Scaleway-style wordmark) + body text."""
    doc = fitz.open()
    page = doc.new_page()
    # Cluster of 5 filled shapes in the top band (the vector wordmark).
    x = 40.0
    for _ in range(5):
        page.draw_rect(fitz.Rect(x, 40, x + 9, 56), color=None, fill=(0.3, 0.0, 0.6))
        x += 11
    # A decorative hairline (must NOT be treated as a logo stroke).
    page.draw_line(fitz.Point(30, 80), fitz.Point(560, 80), color=(0.8, 0.8, 0.8), width=0.5)
    page.insert_text((72, 200), "Texte du corps conservé", fontsize=11)
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    return out.getvalue()


def test_pdf_vector_logo_cluster_removed_under_logos_policy():
    data = _build_pdf_with_vector_logo()
    redacted, _, images = redact_pdf(data, [], image_policy=ImageRedaction.LOGOS)
    assert images == 1, "the 5-shape cluster counts as one masked logo"

    doc = fitz.open(stream=redacted, filetype="pdf")
    try:
        page = doc[0]
        purple = [d for d in page.get_drawings() if d.get("fill") and d["fill"][2] > 0.5]
        assert not purple, "the original wordmark paths must leave the content stream"
        assert "Texte du corps conservé" in page.get_text("text")
    finally:
        doc.close()


def test_pdf_vector_drawings_untouched_under_none_policy():
    data = _build_pdf_with_vector_logo()
    redacted, _, images = redact_pdf(data, [], image_policy=ImageRedaction.NONE)
    assert images == 0

    doc = fitz.open(stream=redacted, filetype="pdf")
    try:
        purple = [d for d in doc[0].get_drawings() if d.get("fill") and d["fill"][2] > 0.5]
        assert len(purple) == 5
    finally:
        doc.close()


# ---------------------------------------------------------------- DOCX


def test_docx_policy_all_purges_original_bytes():
    data = build_docx_with_images()
    redacted, _, images = redact_docx(data, [], image_policy=ImageRedaction.ALL)
    assert images == 2

    media = _zip_media(redacted)
    assert LOGO_PNG not in media
    assert BODY_PNG not in media
    # Output is still a valid DOCX and the drawings are still in place.
    assert len(Document(io.BytesIO(redacted)).inline_shapes) == 1


def test_docx_policy_logos_targets_header_only():
    data = build_docx_with_images()
    redacted, _, images = redact_docx(data, [], image_policy=ImageRedaction.LOGOS)
    assert images == 1

    media = _zip_media(redacted)
    assert LOGO_PNG not in media, "header logo must be destroyed"
    assert BODY_PNG in media, "body image must survive the LOGOS policy"


def test_docx_policy_none_keeps_images():
    data = build_docx_with_images()
    redacted, _, images = redact_docx(data, [], image_policy=ImageRedaction.NONE)
    assert images == 0
    media = _zip_media(redacted)
    assert LOGO_PNG in media and BODY_PNG in media


def test_docx_thumbnail_always_removed():
    # The OPC thumbnail is a rendered preview of page 1 — it must never reach
    # the output, whatever the image policy.
    data = build_docx_with_images()
    assert any("docProps/thumbnail" in n for n in zipfile.ZipFile(io.BytesIO(data)).namelist())

    redacted, _, _ = redact_docx(data, [], image_policy=ImageRedaction.NONE)
    names = zipfile.ZipFile(io.BytesIO(redacted)).namelist()
    assert not any("docProps/thumbnail" in n for n in names)


def test_docx_policy_all_scrubs_image_parts_without_drawing():
    # Simulates a chart/SmartArt-referenced image: an image part related to
    # the document but with no a:blip in the story XML. The blip pass misses
    # it; the ALL scrub must still destroy the bytes.
    extra_png = make_png(40, 40, gray=60)
    doc = Document(io.BytesIO(build_docx_with_images()))
    doc.part.get_or_add_image(io.BytesIO(extra_png))
    raw = io.BytesIO()
    doc.save(raw)
    assert extra_png in _zip_media(raw.getvalue())

    redacted, _, images = redact_docx(raw.getvalue(), [], image_policy=ImageRedaction.ALL)
    assert images == 3  # header logo + body image + scrubbed orphan part
    assert extra_png not in _zip_media(redacted)


# ---------------------------------------------------------------- XLSX


def test_xlsx_policy_all_replaces_every_image():
    data = build_xlsx_with_images()
    redacted, _, images = redact_xlsx(data, [], image_policy=ImageRedaction.ALL)
    assert images == 2

    media = _zip_media(redacted)
    assert LOGO_PNG not in media and BODY_PNG not in media

    wb = load_workbook(io.BytesIO(redacted))
    try:
        # Anchors preserved: still two pictures, same top-left cells.
        anchors = sorted((img.anchor._from.row, img.anchor._from.col) for img in wb.active._images)
        assert anchors == [(1, 1), (29, 2)]
        assert wb.active["A1"].value == "données"
    finally:
        wb.close()


def test_xlsx_policy_logos_targets_title_band_only():
    data = build_xlsx_with_images()
    redacted, _, images = redact_xlsx(data, [], image_policy=ImageRedaction.LOGOS)
    assert images == 1

    media = _zip_media(redacted)
    assert LOGO_PNG not in media, "title-band image must be destroyed"
    assert BODY_PNG in media, "image far below the title band must survive"


def test_xlsx_policy_none_keeps_images():
    data = build_xlsx_with_images()
    redacted, _, images = redact_xlsx(data, [], image_policy=ImageRedaction.NONE)
    assert images == 0
    media = _zip_media(redacted)
    assert LOGO_PNG in media and BODY_PNG in media
