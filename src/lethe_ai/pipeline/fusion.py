"""Fuse the spans produced by all detectors into a single, deduplicated list.

With the search-then-redact strategy, span ``text`` is the canonical identity.
Fusion therefore boils down to:

1. drop spans below ``min_confidence``;
2. keep only categories the caller opted into (``enabled_categories``);
3. for each (text) keep the most specific category emitted by the most trusted source;
4. drop spans whose text is a substring of another retained span (avoids double-redacting
   ``marie.dupont`` after ``marie.dupont@example.fr`` is already caviardé).
"""

from __future__ import annotations

from collections.abc import Iterable

from lethe_ai.models import DetectionSource, PiiCategory, SpanInternal
from lethe_ai.pipeline.detectors.presidio_fr import route_span_category

# Higher number = more specific. Used to pick a winner when several detectors
# label the same string differently.
_CATEGORY_SPECIFICITY: dict[PiiCategory, int] = {
    PiiCategory.CUSTOM: 120,
    PiiCategory.IBAN: 100,
    PiiCategory.SIRET: 95,
    PiiCategory.SIREN: 90,
    PiiCategory.NIR: 90,
    PiiCategory.PRIVATE_EMAIL: 80,
    PiiCategory.PRIVATE_PHONE: 75,
    PiiCategory.PRIVATE_URL: 70,
    PiiCategory.PRIVATE_DATE: 65,
    PiiCategory.POSTAL_CODE: 60,
    PiiCategory.PRIVATE_ADDRESS: 55,
    # Above PERSON: when the same text is tagged both ways, the company
    # marker (legal form, business keyword) is the stronger signal.
    PiiCategory.COMPANY: 52,
    PiiCategory.PRIVATE_PERSON: 50,
    PiiCategory.SECRET: 45,
    PiiCategory.ACCOUNT_NUMBER: 10,
}

# Higher number = more trusted. User-supplied terms are absolute; deterministic
# regex with validators wins over LLMs.
_SOURCE_PRIORITY: dict[DetectionSource, int] = {
    DetectionSource.USER_TERMS: 110,
    DetectionSource.REGEX_FR: 100,
    DetectionSource.PRESIDIO_FR: 60,
    DetectionSource.PRIVACY_FILTER: 50,
}

# Search-then-redact + a 1-2 char span = collateral damage everywhere in the document
# (the literal "UI" matches "LOUISE", "lie" matches "client"…). Validated regex spans
# may legitimately be short, but NER outputs without context are dropped under this bar.
_MIN_NER_SPAN_LENGTH = 3


def fuse(
    spans: Iterable[SpanInternal],
    min_confidence: float,
    enabled_categories: set[PiiCategory] | None,
) -> list[SpanInternal]:
    expanded = list(_split_on_newlines(spans))
    filtered: list[SpanInternal] = []
    for span in expanded:
        if not span.text or span.confidence < min_confidence:
            continue
        # User-supplied terms are absolute: no stop-list, no scope filter —
        # providing the term IS the opt-in.
        if span.category is PiiCategory.CUSTOM:
            filtered.append(span)
            continue
        if not _passes_length_floor(span):
            continue
        # Re-route after the newline split: detectors only see the raw chunk
        # (e.g. ``"Martin\nOFF"`` or ``"LAPIERRE\nModèle"``), so stop-lists,
        # institution filtering and the PERSON→COMPANY rerouting must be
        # re-applied to each post-split fragment.
        routed = route_span_category(span.text, span.category)
        if routed is None:
            continue
        if enabled_categories is not None and routed not in enabled_categories:
            continue
        filtered.append(
            span if routed is span.category else span.model_copy(update={"category": routed})
        )

    by_text: dict[str, SpanInternal] = {}
    for span in filtered:
        existing = by_text.get(span.text)
        if existing is None or _is_more_authoritative(span, existing):
            by_text[span.text] = span

    survivors = list(by_text.values())
    return _drop_substring_subsumed(survivors)


def _is_more_authoritative(candidate: SpanInternal, current: SpanInternal) -> bool:
    """Return True if ``candidate`` should replace ``current`` for the same text."""
    candidate_score = (
        _SOURCE_PRIORITY.get(candidate.source, 0) * 1000
        + _CATEGORY_SPECIFICITY.get(candidate.category, 0) * 10
        + candidate.confidence
    )
    current_score = (
        _SOURCE_PRIORITY.get(current.source, 0) * 1000
        + _CATEGORY_SPECIFICITY.get(current.category, 0) * 10
        + current.confidence
    )
    return candidate_score > current_score


def _split_on_newlines(spans: Iterable[SpanInternal]) -> Iterable[SpanInternal]:
    """NER detectors sometimes return spans that span a line break — e.g. PyMuPDF
    extracts ``"DUVAL NOEL\\nAPPARTEMENT"`` because the two values are visually
    adjacent. Such a literal will never match in the redactor (``search_for`` does
    not cross line boundaries), and it shadows the legitimate one-line span via
    substring subsumption. Splitting on the newline restores both parts as
    independent, individually-redactable spans."""
    for span in spans:
        if "\n" not in span.text:
            yield span
            continue
        for segment in span.text.split("\n"):
            cleaned = segment.strip()
            if not cleaned:
                continue
            yield SpanInternal(
                text=cleaned,
                category=span.category,
                confidence=span.confidence,
                source=span.source,
            )


def _passes_length_floor(span: SpanInternal) -> bool:
    """Reject overly short NER spans that would cause collateral damage during
    substring search-then-redact. Regex spans always pass since they carry their
    own validators (Luhn, IBAN mod-97, NIR clé, …); user terms are explicit."""
    if span.source in (DetectionSource.REGEX_FR, DetectionSource.USER_TERMS):
        return True
    return len(span.text.strip()) >= _MIN_NER_SPAN_LENGTH


# Categories whose standalone occurrences MUST be redacted even when the value
# also appears inside a longer retained span. Search-then-redact only finds the
# exact retained text: dropping "488087719" because "FR57488087719" subsumes it
# would leave the bare SIREN visible elsewhere in the document. Validated
# identifiers and company/custom names are exact values — never subsume them.
_NEVER_SUBSUMED: frozenset[PiiCategory] = frozenset(
    {
        PiiCategory.IBAN,
        PiiCategory.SIREN,
        PiiCategory.SIRET,
        PiiCategory.NIR,
        PiiCategory.COMPANY,
        PiiCategory.CUSTOM,
    }
)


def _drop_substring_subsumed(spans: list[SpanInternal]) -> list[SpanInternal]:
    """Drop spans whose text is a substring of another span's text in the same set.

    Sorted descending by length so the longer survivor is considered first.
    Spans in _NEVER_SUBSUMED keep their standalone coverage.
    """
    sorted_spans = sorted(spans, key=lambda s: len(s.text), reverse=True)
    keepers: list[SpanInternal] = []
    for span in sorted_spans:
        if span.category in _NEVER_SUBSUMED or not any(
            span.text != k.text and span.text in k.text for k in keepers
        ):
            keepers.append(span)
    return keepers
