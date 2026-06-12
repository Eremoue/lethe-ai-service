"""Extractors: ensure each format yields its text and a sensible page count."""

from __future__ import annotations

from lethe_ai.pipeline.extractors import (
    extract_csv,
    extract_docx,
    extract_pdf,
    extract_xlsx,
)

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


def test_extract_pdf_returns_text():
    data = build_pdf(fr_canonical_text())
    extracted = extract_pdf(data)
    assert extracted.pages == 1
    assert PII_EMAIL in extracted.text
    assert PII_PHONE in extracted.text


def test_extract_docx_returns_text():
    data = build_docx(fr_canonical_text())
    extracted = extract_docx(data)
    assert extracted.pages >= 1
    assert PII_EMAIL in extracted.text
    assert PII_IBAN in extracted.text


def test_extract_xlsx_returns_text():
    data = build_xlsx(
        [
            ["Nom", "Email"],
            ["Marie Dupont", PII_EMAIL],
            ["Téléphone", PII_PHONE],
        ]
    )
    extracted = extract_xlsx(data)
    assert extracted.pages == 1
    assert PII_EMAIL in extracted.text


def test_extract_csv_returns_text():
    data = build_csv([["a", "b"], ["c", PII_EMAIL]])
    extracted = extract_csv(data)
    assert extracted.pages == 1
    assert PII_EMAIL in extracted.text
