"""End-to-end /detect and /redact tests with the regex_fr-only profile.

Presidio and privacy-filter are disabled (settings defaults), so the pipeline
runs the deterministic French detector alone — fast, no model download, and
sufficient to exercise every layer of the pipeline.
"""

from __future__ import annotations

import fitz  # type: ignore[import-untyped]
from fastapi.testclient import TestClient

from lethe_ai.settings import settings

from ..fixtures.synthetic import (
    PII_EMAIL,
    PII_IBAN,
    PII_PHONE,
    build_csv,
    build_docx,
    build_pdf,
    build_pdf_with_images,
    build_xlsx,
    fr_canonical_text,
)

INTERNAL_TOKEN = settings.internal_token


def _auth() -> dict[str, str]:
    return {"X-Internal-Token": INTERNAL_TOKEN}


def test_detect_pdf_returns_hashed_spans(client: TestClient):
    data = build_pdf(fr_canonical_text())
    response = client.post(
        "/detect",
        headers=_auth(),
        files={"file": ("sample.pdf", data, "application/pdf")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["pages"] == 1
    categories = {span["category"] for span in body["spans"]}
    assert "private_email" in categories
    assert "private_phone" in categories
    assert "iban" in categories
    # spans must never carry cleartext
    for span in body["spans"]:
        assert "text" not in span
        assert len(span["text_sha256"]) == 64


def test_detect_rejects_missing_token(client: TestClient):
    data = build_pdf("text")
    response = client.post(
        "/detect",
        files={"file": ("sample.pdf", data, "application/pdf")},
    )
    assert response.status_code == 401


def test_detect_rejects_wrong_token(client: TestClient):
    data = build_pdf("text")
    response = client.post(
        "/detect",
        headers={"X-Internal-Token": "wrong"},
        files={"file": ("sample.pdf", data, "application/pdf")},
    )
    assert response.status_code == 401


def test_redact_pdf_returns_clean_binary(client: TestClient):
    data = build_pdf(fr_canonical_text())
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("sample.pdf", data, "application/pdf")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert int(response.headers["X-Lethe-Pages"]) == 1
    assert int(response.headers["X-Lethe-Spans"]) >= 3
    assert "private_email" in response.headers["X-Lethe-Categories"]

    doc = fitz.open(stream=response.content, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert PII_EMAIL not in text
    assert "FR76" not in text


def test_redact_docx_roundtrip(client: TestClient):
    data = build_docx(fr_canonical_text())
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("s.docx", data, "application/octet-stream")},
    )
    assert response.status_code == 200
    assert PII_EMAIL.encode() not in response.content
    assert PII_IBAN.encode() not in response.content


def test_redact_xlsx_roundtrip(client: TestClient):
    data = build_xlsx([["Nom", "Email", "Téléphone"], ["Marie", PII_EMAIL, PII_PHONE]])
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("s.xlsx", data, "application/octet-stream")},
    )
    assert response.status_code == 200
    assert PII_EMAIL.encode() not in response.content


def test_redact_csv_roundtrip(client: TestClient):
    data = build_csv([["name", "email"], ["alice", PII_EMAIL]])
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("s.csv", data, "text/csv")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert PII_EMAIL.encode() not in response.content


def test_redact_pdf_image_redaction_all(client: TestClient):
    data = build_pdf_with_images(pages=2, with_photo=True)
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("logo.pdf", data, "application/pdf")},
        data={"options": '{"image_redaction": "all"}'},
    )
    assert response.status_code == 200
    assert int(response.headers["X-Lethe-Images"]) == 3

    doc = fitz.open(stream=response.content, filetype="pdf")
    try:
        assert sum(len(page.get_image_info()) for page in doc) == 0
    finally:
        doc.close()


def test_redact_default_keeps_images_and_reports_zero(client: TestClient):
    data = build_pdf_with_images(pages=1, with_photo=False)
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("logo.pdf", data, "application/pdf")},
    )
    assert response.status_code == 200
    assert int(response.headers["X-Lethe-Images"]) == 0

    doc = fitz.open(stream=response.content, filetype="pdf")
    try:
        assert sum(len(page.get_image_info()) for page in doc) == 1
    finally:
        doc.close()


def test_redact_rejects_unknown_image_policy(client: TestClient):
    data = build_pdf("texte")
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("a.pdf", data, "application/pdf")},
        data={"options": '{"image_redaction": "blur"}'},
    )
    assert response.status_code == 400


def test_invalid_options_400_never_echoes_values(client: TestClient):
    # Zero-retention: custom_terms are PII; a validation failure must not
    # reflect the submitted values into the error detail (it lands in the
    # backend's logs).
    data = build_pdf("texte")
    response = client.post(
        "/detect",
        headers=_auth(),
        files={"file": ("a.pdf", data, "application/pdf")},
        data={"options": '{"custom_terms": ["NomClientSecret", "x"]}'},
    )
    assert response.status_code == 400
    assert "NomClientSecret" not in response.text
    assert "custom_terms" in response.text


def test_redact_custom_terms_and_company_scope(client: TestClient):
    data = build_pdf("Fournisseur : AUVRAY SAS\nClient : Cabinet Mistral\nContact : a@b.fr\n")
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("c.pdf", data, "application/pdf")},
        data={
            "options": '{"enabled_categories": ["company", "private_email"],'
            ' "custom_terms": ["cabinet mistral"]}'
        },
    )
    assert response.status_code == 200

    doc = fitz.open(stream=response.content, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert "AUVRAY" not in text, "company scope must redact the legal-form anchored name"
    assert "Mistral" not in text, "custom term must be redacted case-insensitively"
    assert "a@b.fr" not in text
    assert "Fournisseur" in text and "Client" in text


def test_unsupported_format_returns_415(client: TestClient):
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("a.bin", b"\x00\x01\x02 not a real file", "application/octet-stream")},
    )
    assert response.status_code == 415


def test_options_min_confidence_filters_postal_code(client: TestClient):
    # POSTAL_CODE in regex_fr has confidence 0.7 — setting min_confidence above 0.7
    # must filter it out while keeping the IBAN/email (0.99).
    data = build_pdf("Adresse 75001 Paris, email marie.dupont@example.fr")
    response = client.post(
        "/detect",
        headers=_auth(),
        files={"file": ("a.pdf", data, "application/pdf")},
        data={"options": '{"min_confidence": 0.95}'},
    )
    assert response.status_code == 200
    cats = {s["category"] for s in response.json()["spans"]}
    assert "postal_code" not in cats
    assert "private_email" in cats
