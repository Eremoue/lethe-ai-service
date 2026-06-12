"""Redactors: verify that the PII strings disappear from the produced bytes."""

from __future__ import annotations

import fitz  # type: ignore[import-untyped]

from lethe_ai.models import DetectionSource, PiiCategory, SpanInternal
from lethe_ai.pipeline.extractors import extract_docx, extract_xlsx
from lethe_ai.pipeline.redactors import redact_csv, redact_docx, redact_pdf, redact_xlsx

from ..fixtures.synthetic import (
    PII_EMAIL,
    PII_IBAN,
    PII_PHONE,
    build_csv,
    build_docx,
    build_pdf,
    build_xlsx,
    fr_canonical_text,
)


def _span(text: str, cat: PiiCategory) -> SpanInternal:
    return SpanInternal(text=text, category=cat, confidence=0.99, source=DetectionSource.REGEX_FR)


def test_redact_pdf_destroys_text_in_content_stream():
    data = build_pdf(fr_canonical_text())
    spans = [
        _span(PII_EMAIL, PiiCategory.PRIVATE_EMAIL),
        _span(PII_PHONE, PiiCategory.PRIVATE_PHONE),
        _span(PII_IBAN, PiiCategory.IBAN),
    ]
    redacted, count, images = redact_pdf(data, spans)
    assert count >= 3
    assert images == 0

    doc = fitz.open(stream=redacted, filetype="pdf")
    try:
        full_text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()

    assert PII_EMAIL not in full_text, "email must not survive in the content stream"
    assert PII_PHONE.replace(" ", "") not in full_text.replace(" ", "")
    assert "FR76" not in full_text


def test_redact_pdf_label_mode_renders_labels():
    # Regression: insert_textbox renders NOTHING when fontsize * lineheight
    # exceeds the box height — category labels silently vanished on standard
    # 11pt text lines.
    from lethe_ai.models import RedactMode

    data = build_pdf(f"Contact : {PII_EMAIL}\nTéléphone : {PII_PHONE}\n")
    spans = [
        _span(PII_EMAIL, PiiCategory.PRIVATE_EMAIL),
        _span(PII_PHONE, PiiCategory.PRIVATE_PHONE),
    ]
    redacted, count, _ = redact_pdf(data, spans, mode=RedactMode.LABEL)
    assert count >= 2

    doc = fitz.open(stream=redacted, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert PII_EMAIL not in text
    assert "[EMAIL]" in text, "the category label must actually render"
    assert "[TÉLÉPHONE]" in text


def test_redact_pdf_label_mode_no_stacked_labels_on_nested_spans():
    # "AUVRAY" is contained in "AUVRAY SAS": only the enclosing rect gets a
    # label, otherwise the two overlap into unreadable ink.
    from lethe_ai.models import RedactMode

    data = build_pdf("Fournisseur : AUVRAY SAS\n")
    spans = [
        _span("AUVRAY SAS", PiiCategory.PRIVATE_PERSON),
        _span("AUVRAY", PiiCategory.PRIVATE_PERSON),
    ]
    redacted, _, _ = redact_pdf(data, spans, mode=RedactMode.LABEL)

    doc = fitz.open(stream=redacted, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert text.count("[NOM]") == 1


def test_redact_docx_replaces_runs():
    data = build_docx(fr_canonical_text())
    spans = [
        _span(PII_EMAIL, PiiCategory.PRIVATE_EMAIL),
        _span(PII_IBAN, PiiCategory.IBAN),
    ]
    redacted, count, images = redact_docx(data, spans)
    assert count >= 2
    assert images == 0

    re_extracted = extract_docx(redacted)
    assert PII_EMAIL not in re_extracted.text
    assert PII_IBAN not in re_extracted.text


def test_redact_xlsx_replaces_cells():
    rows = [["Nom", "Email", "Téléphone"], ["Marie", PII_EMAIL, PII_PHONE]]
    data = build_xlsx(rows)
    spans = [
        _span(PII_EMAIL, PiiCategory.PRIVATE_EMAIL),
        _span(PII_PHONE, PiiCategory.PRIVATE_PHONE),
    ]
    redacted, count, images = redact_xlsx(data, spans)
    assert count >= 2
    assert images == 0

    re_extracted = extract_xlsx(redacted)
    assert PII_EMAIL not in re_extracted.text
    assert PII_PHONE not in re_extracted.text


def test_redact_csv_replaces_cells():
    rows = [["a", "b"], ["c", PII_EMAIL]]
    data = build_csv(rows)
    spans = [_span(PII_EMAIL, PiiCategory.PRIVATE_EMAIL)]
    redacted, count = redact_csv(data, spans)
    assert count == 1
    assert PII_EMAIL.encode() not in redacted
