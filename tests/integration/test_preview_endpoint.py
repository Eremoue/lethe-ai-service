"""/preview + excluded_values: the human review loop (regex_fr-only profile)."""

from __future__ import annotations

import fitz  # type: ignore[import-untyped]
from fastapi.testclient import TestClient

from lethe_ai.settings import settings

from ..fixtures.synthetic import PII_EMAIL, build_pdf

INTERNAL_TOKEN = settings.internal_token


def _auth() -> dict[str, str]:
    return {"X-Internal-Token": INTERNAL_TOKEN}


def test_preview_requires_token(client: TestClient):
    data = build_pdf("texte")
    response = client.post("/preview", files={"file": ("a.pdf", data, "application/pdf")})
    assert response.status_code == 401


def test_preview_returns_grouped_cleartext_values(client: TestClient):
    data = build_pdf(
        f"Contact : {PII_EMAIL}\nRappel : {PII_EMAIL}\nSociété : AUVRAY SAS, dossier 7\n"
    )
    response = client.post(
        "/preview",
        headers=_auth(),
        files={"file": ("a.pdf", data, "application/pdf")},
        data={"options": '{"enabled_categories": ["private_email", "company"]}'},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["pages"] == 1
    by_value = {v["value"]: v for v in body["values"]}
    # Cleartext values, grouped, with real occurrence counts.
    assert by_value[PII_EMAIL]["category"] == "private_email"
    assert by_value[PII_EMAIL]["occurrences"] == 2
    assert by_value["AUVRAY SAS"]["category"] == "company"


def test_excluded_values_keep_unchecked_rows_readable(client: TestClient):
    data = build_pdf(f"Contact : {PII_EMAIL}\nTél : 06 12 34 56 78\n")
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("a.pdf", data, "application/pdf")},
        data={"options": f'{{"excluded_values": ["{PII_EMAIL}"]}}'},
    )
    assert response.status_code == 200

    doc = fitz.open(stream=response.content, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert PII_EMAIL in text, "excluded value must stay readable"
    assert "06 12 34 56 78" not in text, "other detections still redacted"


def test_excluded_values_never_override_custom_terms(client: TestClient):
    data = build_pdf("Dossier : Cabinet Mistral\n")
    response = client.post(
        "/redact",
        headers=_auth(),
        files={"file": ("a.pdf", data, "application/pdf")},
        data={
            "options": '{"custom_terms": ["Cabinet Mistral"],'
            ' "excluded_values": ["Cabinet Mistral"]}'
        },
    )
    assert response.status_code == 200
    doc = fitz.open(stream=response.content, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert "Mistral" not in text, "an explicit custom term wins over its exclusion"
