"""Shared helpers used by every redactor."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

from lethe_ai.models import PiiCategory, RedactMode, SpanInternal

# U+2588 FULL BLOCK keeps text-flow widths roughly stable in Word/Excel/CSV.
REDACTION_CHAR = "█"

# Bracketed category labels shown to the reader in ``label`` mode. French because
# the product is FR-first; expose a setting later if multi-locale is needed.
_LABELS: dict[PiiCategory, str] = {
    PiiCategory.PRIVATE_PERSON: "[NOM]",
    PiiCategory.PRIVATE_EMAIL: "[EMAIL]",
    PiiCategory.PRIVATE_PHONE: "[TÉLÉPHONE]",
    PiiCategory.PRIVATE_ADDRESS: "[ADRESSE]",
    PiiCategory.PRIVATE_DATE: "[DATE]",
    PiiCategory.PRIVATE_URL: "[URL]",
    PiiCategory.POSTAL_CODE: "[CODE POSTAL]",
    PiiCategory.IBAN: "[IBAN]",
    PiiCategory.SIREN: "[SIREN]",
    PiiCategory.SIRET: "[SIRET]",
    PiiCategory.NIR: "[NIR]",
    PiiCategory.ACCOUNT_NUMBER: "[N° COMPTE]",
    PiiCategory.SECRET: "[SECRET]",
    PiiCategory.COMPANY: "[SOCIÉTÉ]",
    PiiCategory.CUSTOM: "[CONFIDENTIEL]",
}


def label_for(category: PiiCategory) -> str:
    """Return the bracketed replacement label for a PII category."""
    return _LABELS.get(category, "[PII]")


def effective_label(span: SpanInternal) -> str:
    """LABEL-mode replacement: the span's pseudonym when assigned, else the
    generic category label."""
    return span.label or label_for(span.category)


# Categories whose value has a strict, validated shape (Luhn, IBAN mod-97, regex
# pinned by digits, …). For those, expanding to the surrounding word would
# introduce arbitrary characters and break the contract; keep the literal slice.
_STRICT_SHAPE_CATEGORIES: frozenset[PiiCategory] = frozenset(
    {
        PiiCategory.PRIVATE_EMAIL,
        PiiCategory.PRIVATE_URL,
        PiiCategory.PRIVATE_PHONE,
        PiiCategory.PRIVATE_DATE,
        PiiCategory.POSTAL_CODE,
        PiiCategory.IBAN,
        PiiCategory.SIREN,
        PiiCategory.SIRET,
        PiiCategory.NIR,
        PiiCategory.ACCOUNT_NUMBER,
        PiiCategory.SECRET,
    }
)


def _is_wordy(ch: str) -> bool:
    """A "word" character for the purpose of redaction boundary expansion.

    Includes letters (incl. accented), digits, straight apostrophe, typographic
    apostrophe U+2019, hyphen, and dot (used in compound surnames like
    ``Saint-Just`` or ``J.M. Dupont``) — but not whitespace or other punctuation.
    """
    return ch.isalnum() or ch in "-'\u2019."


def replacement_for(span: SpanInternal, mode: RedactMode, value_length: int | None = None) -> str:
    """Compute the string that should overwrite the matched value."""
    if mode is RedactMode.LABEL:
        return effective_label(span)
    return REDACTION_CHAR * (value_length if value_length is not None else len(span.text))


def replace_all_occurrences(
    text: str,
    spans: Iterable[SpanInternal],
    mode: RedactMode = RedactMode.BLACK,
) -> tuple[str, int]:
    """Replace every occurrence of any span's ``text`` in ``text``.

    For "soft" categories (names, addresses, ORG…) the match is *expanded to
    the surrounding word* so ``"Dor"`` inside ``"Doré"`` redacts the whole word
    (otherwise the ``é`` leaks out as ``"[NOM]é"``). Strict-shape categories
    (IBAN/email/phone/…) are replaced verbatim because their value is the
    canonical identifier.

    Longer spans are processed first so we never partially overwrite a longer match.
    Returns the redacted text and the number of replacements actually applied.
    """
    if not text:
        return text, 0
    redactions = 0
    ordered = sorted(spans, key=lambda s: len(s.text), reverse=True)
    out_parts: list[str] = []
    cursor = 0

    # Build the redacted output left-to-right. For each detector run we scan
    # the *remaining* text and at each match decide how far to extend.
    while cursor < len(text):
        # For every position, find the earliest match across all spans.
        best_start = -1
        best_length = 0
        best_span: SpanInternal | None = None
        for span in ordered:
            if not span.text:
                continue
            # Detector spans carry the document's exact spelling — literal find.
            # User-supplied terms don't ("dupont sas" must catch "Dupont SAS"):
            # match those case-insensitively.
            if span.category is PiiCategory.CUSTOM:
                found = _insensitive_pattern(span.text).search(text, cursor)
                if found is None:
                    continue
                idx, length = found.start(), found.end() - found.start()
            else:
                idx = text.find(span.text, cursor)
                if idx == -1:
                    continue
                length = len(span.text)
            if best_start == -1 or idx < best_start:
                best_start = idx
                best_length = length
                best_span = span
        if best_start == -1 or best_span is None:
            out_parts.append(text[cursor:])
            break

        match_end = best_start + best_length
        # Expand to word boundaries unless the category is strict-shape.
        if best_span.category not in _STRICT_SHAPE_CATEGORIES:
            left = best_start
            while left > 0 and _is_wordy(text[left - 1]):
                left -= 1
            right = match_end
            while right < len(text) and _is_wordy(text[right]):
                right += 1
        else:
            left = best_start
            right = match_end

        out_parts.append(text[cursor:left])
        out_parts.append(replacement_for(best_span, mode, value_length=right - left))
        redactions += 1
        cursor = right

    return "".join(out_parts), redactions


@lru_cache(maxsize=256)
def _insensitive_pattern(value: str) -> re.Pattern[str]:
    return re.compile(re.escape(value), re.IGNORECASE)


def deduplicate_texts(spans: Iterable[SpanInternal]) -> list[str]:
    """Unique span texts, longest first (so substring overlaps don't shadow the long one)."""
    seen: set[str] = set()
    ordered = sorted(spans, key=lambda s: len(s.text), reverse=True)
    out: list[str] = []
    for span in ordered:
        if span.text and span.text not in seen:
            seen.add(span.text)
            out.append(span.text)
    return out
