"""Pydantic models exchanged between the pipeline layers and the HTTP layer."""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class FileKind(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    CSV = "csv"


class PiiCategory(str, Enum):
    """Unified taxonomy across all detectors.

    Each detector emits one of these labels (mapping its native label to this enum).
    More specific labels (IBAN, SIREN, NIR) win over generic ones (account_number)
    during span fusion.
    """

    PRIVATE_PERSON = "private_person"
    PRIVATE_EMAIL = "private_email"
    PRIVATE_PHONE = "private_phone"
    PRIVATE_ADDRESS = "private_address"
    PRIVATE_DATE = "private_date"
    PRIVATE_URL = "private_url"
    ACCOUNT_NUMBER = "account_number"
    IBAN = "iban"
    SIREN = "siren"
    SIRET = "siret"
    NIR = "nir"
    POSTAL_CODE = "postal_code"
    SECRET = "secret"
    # Legal entities (company names). Opt-in: not part of the default scope —
    # see DEFAULT_ENABLED_CATEGORIES.
    COMPANY = "company"
    # Spans injected from the caller's ``custom_terms`` list. Always redacted
    # when provided (supplying a term IS the opt-in), never subject to
    # stop-lists or the default scope.
    CUSTOM = "custom"


# Default redaction scope when the caller sends no ``enabled_categories``:
# physical persons only (product decision 2026-06-03). Company names and the
# registry identifiers that designate a company (SIREN/SIRET) are opt-in —
# regulated professionals (avocats, experts-comptables) enable them per
# request because their client is often a legal entity. CUSTOM is excluded
# because it is not scope-driven at all: fusion redacts user terms
# unconditionally (supplying them is the opt-in).
DEFAULT_ENABLED_CATEGORIES: frozenset[PiiCategory] = frozenset(PiiCategory) - {
    PiiCategory.COMPANY,
    PiiCategory.SIREN,
    PiiCategory.SIRET,
    PiiCategory.CUSTOM,
}


class DetectionSource(str, Enum):
    REGEX_FR = "regex_fr"
    PRESIDIO_FR = "presidio_fr"
    PRIVACY_FILTER = "privacy_filter"
    USER_TERMS = "user_terms"


class SpanInternal(BaseModel):
    """A PII span detected somewhere in the extracted text.

    Internal to the pipeline — the redactor uses ``text`` to find every occurrence
    in the native document. Coordinates are not carried here on purpose: we use a
    search-then-redact strategy per format (PyMuPDF.search_for, run replacement,
    cell scan) to keep the model simple and the fidelity native.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    category: PiiCategory
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    source: DetectionSource
    # Pseudonymization (LABEL mode): pre-assigned numbered label such as
    # ``[PERSONNE-1]``; when None the redactors fall back to the generic
    # category label (``[NOM]``).
    label: str | None = None


class SpanHash(BaseModel):
    """Public-facing representation of a detected span (never the cleartext)."""

    text_sha256: str
    category: PiiCategory
    confidence: float
    source: DetectionSource


class RedactMode(str, Enum):
    """How detected PII is overwritten in the output document.

    - ``BLACK`` — search-then-redact destroys the text and paints a black rectangle
      (PDF) / writes full-block U+2588 characters (DOCX/XLSX/CSV).
    - ``LABEL`` — replaces each occurrence with the category tag in brackets
      (``[NOM]``, ``[ADRESSE]``, …). The output is still readable but the PII is
      destroyed irreversibly.
    """

    BLACK = "black"
    LABEL = "label"


class ImageRedaction(str, Enum):
    """Which embedded images are destroyed in the output document.

    - ``NONE`` (default) — images are left untouched.
    - ``LOGOS`` — only images that look like logos are masked, using
      deterministic heuristics per format: page band position + recurrence
      across pages (PDF), header/footer placement (DOCX), top-of-sheet anchor
      (XLSX). No ML involved — the rules are documented in the redactors.
    - ``ALL`` — every embedded image is masked.

    Masking is destructive in every format: the original image bytes are
    removed from the output file, not hidden under an overlay. PDF vector
    logos (wordmarks drawn as paths) are covered by a band-cluster heuristic;
    DOCX shapes/WordArt remain out of scope.

    Known limits:
    - ``LOGOS`` on DOCX masks the header/footer instances only; if the same
      picture is also placed in the body, that (visible) copy stays — use
      ``ALL`` for a full guarantee.
    - ``ALL`` on XLSX covers floating pictures (``ws._images``); images
      embedded inside chart parts are not modelled by openpyxl.
    - ``ALL`` on DOCX additionally scrubs every image part left in the
      package (charts, SmartArt, themes) by overwriting its bytes.
    """

    NONE = "none"
    LOGOS = "logos"
    ALL = "all"


class RedactOptions(BaseModel):
    """User-supplied options for /detect and /redact."""

    model_config = ConfigDict(extra="forbid")

    min_confidence: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    locale: str = "fr"
    enabled_categories: list[PiiCategory] | None = None
    mode: RedactMode = RedactMode.BLACK
    image_redaction: ImageRedaction = ImageRedaction.NONE
    # Caller-provided values to redact unconditionally (client names, case
    # references…). Matched case-insensitively, never logged (zero-retention).
    custom_terms: Annotated[
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)]]
        | None,
        Field(max_length=50),
    ] = None
    # LABEL mode only: replace each distinct value with a stable numbered
    # pseudonym ([PERSONNE-1], [SOCIÉTÉ-2]…) so the document stays readable
    # (anonymized court-decision style).
    pseudonymize: bool = False
    # Review loop (/preview → user unchecks → /redact): detected values the
    # caller wants to KEEP readable. Matched case-insensitively against the
    # final spans; user custom_terms are not overridable. PII-adjacent by
    # nature: never logged.
    excluded_values: Annotated[
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] | None,
        Field(max_length=500),
    ] = None


class DetectResult(BaseModel):
    """Response body of /detect (binary file is not returned)."""

    pages: int
    spans: list[SpanHash]
    categories_count: dict[PiiCategory, int]


class DetectedValue(BaseModel):
    """One distinct detected value, in CLEARTEXT, for the review table.

    Only ever returned to the authenticated owner of the uploaded document
    (via the Spring backend) — never logged, never persisted.
    """

    value: str
    category: PiiCategory
    occurrences: int
    confidence: float


class PreviewResult(BaseModel):
    """Response body of /preview — the human review step before /redact."""

    pages: int
    values: list[DetectedValue]
