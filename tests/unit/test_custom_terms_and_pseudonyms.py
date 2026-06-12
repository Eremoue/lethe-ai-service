"""User-supplied custom terms (lot B) and LABEL-mode pseudonymization (lot D)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from lethe_ai.models import (
    DetectionSource,
    PiiCategory,
    RedactMode,
    RedactOptions,
    SpanInternal,
)
from lethe_ai.pipeline.fusion import fuse
from lethe_ai.pipeline.runner import (
    _assign_pseudonyms,
    _custom_term_spans,
    detect_and_redact,
)

from ..fixtures.synthetic import build_csv


def _span(text: str, cat: PiiCategory, conf: float = 0.99) -> SpanInternal:
    return SpanInternal(text=text, category=cat, confidence=conf, source=DetectionSource.REGEX_FR)


# ---------------------------------------------------------------- custom terms


def test_custom_terms_one_span_per_term_case_deduplicated():
    opts = RedactOptions(custom_terms=["Dupont & Associés", "DUPONT & ASSOCIÉS", "  ok  "])
    spans = _custom_term_spans(opts)
    assert [s.text for s in spans] == ["Dupont & Associés", "ok"]
    assert all(s.category is PiiCategory.CUSTOM and s.confidence == 1.0 for s in spans)
    assert all(s.source is DetectionSource.USER_TERMS for s in spans)


def test_custom_terms_bypass_scope_and_stoplists():
    # "Modèle" is generic document vocabulary (dropped as NER PERSON) and the
    # enabled set excludes CUSTOM — the user term must survive both.
    spans = _custom_term_spans(RedactOptions(custom_terms=["Modèle"]))
    fused = fuse(spans, min_confidence=0.5, enabled_categories={PiiCategory.PRIVATE_EMAIL})
    assert any(s.text == "Modèle" and s.category is PiiCategory.CUSTOM for s in fused)


def test_custom_terms_validation_limits():
    with pytest.raises(ValidationError):
        RedactOptions(custom_terms=["x"])  # below min_length 2
    with pytest.raises(ValidationError):
        RedactOptions(custom_terms=["ok"] * 51)  # above max 50 terms


def test_custom_terms_redacted_end_to_end_csv():
    data = build_csv([["client", "notes"], ["SCI Les Tilleuls", "dossier 12"]])
    opts = RedactOptions(custom_terms=["sci les tilleuls"])
    result = detect_and_redact(data, "a.csv", "text/csv", opts)
    assert result.redacted_bytes is not None
    assert b"Tilleuls" not in result.redacted_bytes
    assert b"dossier 12" in result.redacted_bytes


# ---------------------------------------------------------------- pseudonyms


def test_pseudonyms_numbered_by_first_appearance():
    text = "Alice écrit à bob@x.fr puis à carol@y.fr. Bob répond."
    spans = [
        _span("carol@y.fr", PiiCategory.PRIVATE_EMAIL),
        _span("bob@x.fr", PiiCategory.PRIVATE_EMAIL),
        _span("Alice", PiiCategory.PRIVATE_PERSON),
    ]
    labeled = _assign_pseudonyms(spans, text)
    by_text = {s.text: s.label for s in labeled}
    assert by_text["Alice"] == "[PERSONNE-1]"
    assert by_text["bob@x.fr"] == "[EMAIL-1]", "first email in the text gets number 1"
    assert by_text["carol@y.fr"] == "[EMAIL-2]"


def test_pseudonyms_custom_case_variants_share_one_number():
    text = "DUPONT SAS et Dupont SAS sont la même partie."
    spans = [
        SpanInternal(
            text=t,
            category=PiiCategory.CUSTOM,
            confidence=1.0,
            source=DetectionSource.USER_TERMS,
        )
        for t in ("DUPONT SAS", "Dupont SAS")
    ]
    labeled = _assign_pseudonyms(spans, text)
    assert {s.label for s in labeled} == {"[CONFIDENTIEL-1]"}


def test_pseudonymize_end_to_end_csv_label_mode():
    data = build_csv([["email"], ["bob@x.fr"], ["carol@y.fr"]])
    opts = RedactOptions(mode=RedactMode.LABEL, pseudonymize=True)
    result = detect_and_redact(data, "a.csv", "text/csv", opts)
    assert result.redacted_bytes is not None
    out = result.redacted_bytes.decode("utf-8")
    assert "[EMAIL-1]" in out
    assert "[EMAIL-2]" in out
    assert "bob@x.fr" not in out


def test_pseudonym_label_rendered_in_pdf_despite_narrow_rect():
    # insert_textbox clips silently: the long "[CONFIDENTIEL-1]" must still be
    # visible (font shrunk to fit) where the short original value was.
    from ..fixtures.synthetic import build_pdf

    data = build_pdf("Dossier : Cabinet Mistral\nRéférence interne 42\n")
    opts = RedactOptions(mode=RedactMode.LABEL, pseudonymize=True, custom_terms=["cabinet mistral"])
    result = detect_and_redact(data, "a.pdf", "application/pdf", opts)
    assert result.redacted_bytes is not None

    import fitz

    doc = fitz.open(stream=result.redacted_bytes, filetype="pdf")
    try:
        text = "".join(page.get_text("text") for page in doc)
    finally:
        doc.close()
    assert "Mistral" not in text
    assert "[CONFIDENTIEL-1]" in text


def test_no_pseudonyms_without_option():
    data = build_csv([["email"], ["bob@x.fr"]])
    opts = RedactOptions(mode=RedactMode.LABEL)
    result = detect_and_redact(data, "a.csv", "text/csv", opts)
    assert result.redacted_bytes is not None
    assert b"[EMAIL]" in result.redacted_bytes
    assert b"[EMAIL-1]" not in result.redacted_bytes
