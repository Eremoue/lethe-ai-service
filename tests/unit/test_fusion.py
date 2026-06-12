"""Span fusion: confidence filter, category whitelist, priority, substring drop."""

from __future__ import annotations

from lethe_ai.models import DetectionSource, PiiCategory, SpanInternal
from lethe_ai.pipeline.fusion import fuse


def s(text: str, cat: PiiCategory, conf: float, src: DetectionSource) -> SpanInternal:
    return SpanInternal(text=text, category=cat, confidence=conf, source=src)


def test_drops_below_confidence():
    spans = [s("alice", PiiCategory.PRIVATE_PERSON, 0.4, DetectionSource.PRIVACY_FILTER)]
    assert fuse(spans, min_confidence=0.5, enabled_categories=None) == []


def test_filters_by_enabled_categories():
    spans = [
        s("alice", PiiCategory.PRIVATE_PERSON, 0.9, DetectionSource.PRIVACY_FILTER),
        s("alice@x.fr", PiiCategory.PRIVATE_EMAIL, 0.99, DetectionSource.REGEX_FR),
    ]
    out = fuse(spans, min_confidence=0.0, enabled_categories={PiiCategory.PRIVATE_EMAIL})
    assert {span.category for span in out} == {PiiCategory.PRIVATE_EMAIL}


def test_specific_category_wins_over_generic_for_same_text():
    # privacy-filter says "FR76 3000…" is generic ACCOUNT_NUMBER, regex_fr says IBAN.
    iban_text = "FR7630004000031234567890143"
    spans = [
        s(iban_text, PiiCategory.ACCOUNT_NUMBER, 0.97, DetectionSource.PRIVACY_FILTER),
        s(iban_text, PiiCategory.IBAN, 0.99, DetectionSource.REGEX_FR),
    ]
    out = fuse(spans, min_confidence=0.0, enabled_categories=None)
    assert len(out) == 1
    assert out[0].category == PiiCategory.IBAN
    assert out[0].source == DetectionSource.REGEX_FR


def test_drops_substring_subsumed_by_longer_span():
    spans = [
        s("marie.dupont@example.fr", PiiCategory.PRIVATE_EMAIL, 0.99, DetectionSource.REGEX_FR),
        s("marie.dupont", PiiCategory.PRIVATE_PERSON, 0.9, DetectionSource.PRIVACY_FILTER),
    ]
    out = fuse(spans, min_confidence=0.0, enabled_categories=None)
    texts = {span.text for span in out}
    assert "marie.dupont@example.fr" in texts
    assert "marie.dupont" not in texts


def test_keeps_disjoint_spans():
    spans = [
        s("alice@x.fr", PiiCategory.PRIVATE_EMAIL, 0.99, DetectionSource.REGEX_FR),
        s("bob@y.fr", PiiCategory.PRIVATE_EMAIL, 0.99, DetectionSource.REGEX_FR),
    ]
    out = fuse(spans, min_confidence=0.0, enabled_categories=None)
    assert len(out) == 2


def test_drops_empty_text():
    spans = [s("", PiiCategory.PRIVATE_PERSON, 0.99, DetectionSource.REGEX_FR)]
    assert fuse(spans, min_confidence=0.0, enabled_categories=None) == []


def test_drops_english_heading_mis_tagged_as_person():
    # French NER on an English invoice tags "Workspace Standard" as a high-confidence
    # PERSON. Fusion re-applies the stop-list and must drop it.
    spans = [
        s("Workspace Standard", PiiCategory.PRIVATE_PERSON, 0.85, DetectionSource.PRESIDIO_FR),
        s("Camille Moreau", PiiCategory.PRIVATE_PERSON, 0.85, DetectionSource.PRESIDIO_FR),
    ]
    out = fuse(spans, min_confidence=0.5, enabled_categories=None)
    texts = {span.text for span in out}
    assert "Workspace Standard" not in texts
    assert "Camille Moreau" in texts


def test_newline_split_fragment_of_product_label_dropped():
    # Regression (certificate FNUCI): spaCy merges the brand value and the next
    # field label into one PERSON span "LAPIERRE\nModèle". The newline split
    # must keep the surname-like value and drop the generic "Modèle" fragment.
    spans = [
        s("LAPIERRE\nModèle", PiiCategory.PRIVATE_PERSON, 0.85, DetectionSource.PRESIDIO_FR),
    ]
    out = fuse(spans, min_confidence=0.5, enabled_categories=None)
    texts = {span.text for span in out}
    assert texts == {"LAPIERRE"}
