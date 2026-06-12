"""Top-level orchestrator: extract → detect → fuse → redact.

Keeps every byte in memory and gives the caller back a (bytes, metadata) tuple.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass

from lethe_ai.exceptions import UnsupportedFormatError
from lethe_ai.models import (
    DEFAULT_ENABLED_CATEGORIES,
    DetectionSource,
    FileKind,
    PiiCategory,
    RedactMode,
    RedactOptions,
    SpanInternal,
)

from .extractors import extract_csv, extract_docx, extract_pdf, extract_xlsx
from .extractors.base import ExtractedDocument
from .fusion import fuse
from .redactors import redact_csv, redact_docx, redact_pdf, redact_xlsx
from .registry import registry
from .sniff import sniff

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    file_kind: FileKind
    pages: int
    spans: list[SpanInternal]
    redacted_bytes: bytes | None
    redactions_applied: int
    images_redacted: int
    duration_ms: int
    # Full extracted text — in-memory only (GC'd with the request), used by
    # /preview to count occurrences. NEVER log or persist it.
    extracted_text: str = ""


def detect_only(
    data: bytes,
    filename: str | None,
    content_type: str | None,
    options: RedactOptions,
) -> PipelineResult:
    """Run the detection pipeline without modifying the document."""
    return _run(data, filename, content_type, options, redact=False)


def detect_and_redact(
    data: bytes,
    filename: str | None,
    content_type: str | None,
    options: RedactOptions,
) -> PipelineResult:
    """Run the detection pipeline and apply redactions to the original document."""
    return _run(data, filename, content_type, options, redact=True)


def _run(
    data: bytes,
    filename: str | None,
    content_type: str | None,
    options: RedactOptions,
    redact: bool,
) -> PipelineResult:
    started = time.monotonic()
    kind = sniff(data, filename, content_type)
    extracted = _extract(kind, data)
    spans = _detect_all(extracted.text, options)
    if options.pseudonymize and options.mode is RedactMode.LABEL:
        spans = _assign_pseudonyms(spans, extracted.text)

    redacted_bytes: bytes | None = None
    redactions = 0
    images_redacted = 0
    if redact:
        redacted_bytes, redactions, images_redacted = _redact(kind, data, spans, options)

    duration = int((time.monotonic() - started) * 1000)
    LOGGER.info(
        "pipeline.complete kind=%s pages=%d spans=%d redactions=%d images=%d "
        "duration_ms=%d data_sha256=%s",
        kind.value,
        extracted.pages,
        len(spans),
        redactions,
        images_redacted,
        duration,
        hashlib.sha256(data).hexdigest()[:16],
    )
    return PipelineResult(
        file_kind=kind,
        pages=extracted.pages,
        spans=spans,
        redacted_bytes=redacted_bytes,
        redactions_applied=redactions,
        images_redacted=images_redacted,
        duration_ms=duration,
        extracted_text=extracted.text,
    )


def _extract(kind: FileKind, data: bytes) -> ExtractedDocument:
    match kind:
        case FileKind.PDF:
            return extract_pdf(data)
        case FileKind.DOCX:
            return extract_docx(data)
        case FileKind.XLSX:
            return extract_xlsx(data)
        case FileKind.CSV:
            return extract_csv(data)
    raise UnsupportedFormatError(f"No extractor for {kind}")


def _redact(
    kind: FileKind,
    data: bytes,
    spans: list[SpanInternal],
    options: RedactOptions,
) -> tuple[bytes, int, int]:
    mode = options.mode
    image_policy = options.image_redaction
    match kind:
        case FileKind.PDF:
            return redact_pdf(data, spans, mode, image_policy)
        case FileKind.DOCX:
            return redact_docx(data, spans, mode, image_policy)
        case FileKind.XLSX:
            return redact_xlsx(data, spans, mode, image_policy)
        case FileKind.CSV:
            # CSV is plain text — no embedded images by construction.
            redacted, count = redact_csv(data, spans, mode)
            return redacted, count, 0
    raise UnsupportedFormatError(f"No redactor for {kind}")


def _detect_all(text: str, options: RedactOptions) -> list[SpanInternal]:
    if not registry.loaded:
        registry.load_all()
    raw: list[SpanInternal] = []
    for detector in registry.detectors:
        try:
            raw.extend(detector.detect(text))
        except Exception as ex:  # pragma: no cover - defensive
            LOGGER.warning("Detector '%s' failed: %s", detector.name, ex)

    raw.extend(_custom_term_spans(options))

    enabled: set[PiiCategory] = (
        set(options.enabled_categories)
        if options.enabled_categories
        else set(DEFAULT_ENABLED_CATEGORIES)
    )
    fused = fuse(raw, options.min_confidence, enabled)
    return _apply_exclusions(fused, options)


def _apply_exclusions(spans: list[SpanInternal], options: RedactOptions) -> list[SpanInternal]:
    """Drop spans the user chose to keep readable in the review step.

    User custom_terms stay untouchable: the two lists are edited from the same
    review table, so a value cannot be in both — but if a raw API caller sends
    a contradiction, redacting wins for the explicit term.
    """
    if not options.excluded_values:
        return spans
    excluded = {value.casefold() for value in options.excluded_values}
    return [
        s for s in spans if s.category is PiiCategory.CUSTOM or s.text.casefold() not in excluded
    ]


def _custom_term_spans(options: RedactOptions) -> list[SpanInternal]:
    """Spans for caller-supplied terms (client names, case references).

    Matching is case-insensitive end to end: PDF search is insensitive
    natively, and the DOCX/XLSX/CSV replacement engine treats CUSTOM spans
    insensitively (see redactors/_common.py). The terms are PII by
    definition: never logged.
    """
    if not options.custom_terms:
        return []
    out: list[SpanInternal] = []
    seen: set[str] = set()
    for term in options.custom_terms:
        cleaned = term.strip()
        if len(cleaned) < 2 or cleaned.casefold() in seen:
            continue
        seen.add(cleaned.casefold())
        out.append(
            SpanInternal(
                text=cleaned,
                category=PiiCategory.CUSTOM,
                confidence=1.0,
                source=DetectionSource.USER_TERMS,
            )
        )
    return out


# French label stems used by the pseudonymizer ([PERSONNE-1], [SOCIÉTÉ-2]…).
_PSEUDONYM_STEMS: dict[PiiCategory, str] = {
    PiiCategory.PRIVATE_PERSON: "PERSONNE",
    PiiCategory.COMPANY: "SOCIÉTÉ",
    PiiCategory.PRIVATE_ADDRESS: "ADRESSE",
    PiiCategory.PRIVATE_EMAIL: "EMAIL",
    PiiCategory.PRIVATE_PHONE: "TÉLÉPHONE",
    PiiCategory.PRIVATE_DATE: "DATE",
    PiiCategory.PRIVATE_URL: "URL",
    PiiCategory.IBAN: "IBAN",
    PiiCategory.SIREN: "SIREN",
    PiiCategory.SIRET: "SIRET",
    PiiCategory.NIR: "NIR",
    PiiCategory.POSTAL_CODE: "CODE-POSTAL",
    PiiCategory.ACCOUNT_NUMBER: "COMPTE",
    PiiCategory.SECRET: "SECRET",
    PiiCategory.CUSTOM: "CONFIDENTIEL",
}


def _assign_pseudonyms(spans: list[SpanInternal], text: str) -> list[SpanInternal]:
    """Give every distinct value a stable numbered label per category.

    Numbering follows the order of first appearance in the extracted text
    (anonymized court-decision style: the first person mentioned is
    [PERSONNE-1] throughout). Case variants of the same custom term share one
    number.
    """
    folded_text = text.casefold()

    def first_position(span: SpanInternal) -> int:
        # Custom terms carry the user's spelling, not the document's — locate
        # them case-insensitively so numbering still follows the document.
        if span.category is PiiCategory.CUSTOM:
            idx = folded_text.find(span.text.casefold())
        else:
            idx = text.find(span.text)
        return idx if idx >= 0 else len(text)

    ordered = sorted(spans, key=lambda s: (first_position(s), s.text))
    counters: dict[PiiCategory, int] = {}
    label_by_key: dict[tuple[PiiCategory, str], str] = {}
    labeled: dict[tuple[str, PiiCategory], SpanInternal] = {}
    for span in ordered:
        identity = span.text.casefold() if span.category is PiiCategory.CUSTOM else span.text
        key = (span.category, identity)
        label = label_by_key.get(key)
        if label is None:
            counters[span.category] = counters.get(span.category, 0) + 1
            stem = _PSEUDONYM_STEMS.get(span.category, "PII")
            label = f"[{stem}-{counters[span.category]}]"
            label_by_key[key] = label
        labeled[(span.text, span.category)] = span.model_copy(update={"label": label})
    # Preserve the caller's span order (fusion output), now labeled.
    return [labeled[(s.text, s.category)] for s in spans]
