"""Deterministic French-specific PII detectors.

Each pattern is paired with a validator (Luhn for SIREN/SIRET, mod-97 for IBAN,
clé de sécurité sociale for NIR) so a regex hit alone is never enough to call
something a PII — false positives are filtered out before fusion.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from lethe_ai.models import DetectionSource, PiiCategory, SpanInternal


@dataclass(frozen=True)
class _Pattern:
    name: str
    regex: re.Pattern[str]
    category: PiiCategory
    validate: Callable[[str], bool]
    confidence: float = 0.99
    # Capture group emitted as the span (0 = whole match). Lets an anchored
    # pattern (civility + name) redact only the sensitive part.
    group: int = 0
    # Optional cleanup applied to the captured value before emission.
    transform: Callable[[str], str] | None = None


def _always_valid(_: str) -> bool:
    return True


# --- Validators ----------------------------------------------------------------------


def luhn_valid(digits: str) -> bool:
    """Standard Luhn / mod-10 check used by SIREN and SIRET."""
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_mod97_valid(raw: str) -> bool:
    """ISO 13616 IBAN check: rearrange and compute mod-97 == 1.

    Only the FR country prefix is accepted in the regex, but the check is generic.
    """
    # Strip every kind of whitespace (regular + non-breaking space, and the
    # newline PyMuPDF inserts when an IBAN wraps across two lines), otherwise the
    # mod-97 loop hits a non-alphanumeric char and rejects a valid IBAN.
    iban = re.sub(r"\s+", "", raw).upper()
    if len(iban) < 15 or not iban[:2].isalpha():
        return False
    rearranged = iban[4:] + iban[:4]
    converted: list[str] = []
    for ch in rearranged:
        if ch.isdigit():
            converted.append(ch)
        elif ch.isalpha():
            converted.append(str(ord(ch) - ord("A") + 10))
        else:
            return False
    try:
        return int("".join(converted)) % 97 == 1
    except ValueError:
        return False


def tva_fr_valid(raw: str) -> bool:
    """Validate a French intra-community VAT number (FR + key + SIREN).

    The 2-digit key is derived from the SIREN: ``(12 + 3 * (SIREN mod 97)) mod 97``.
    Alphanumeric keys exist (old scheme) but are rare — only the numeric form is
    validated; anything else is rejected rather than guessed.
    """
    cleaned = re.sub(r"\s+", "", raw).upper()
    match = re.fullmatch(r"FR(\d{2})(\d{9})", cleaned)
    if not match:
        return False
    key, siren = match.groups()
    if not luhn_valid(siren):
        return False
    return int(key) == (12 + 3 * (int(siren) % 97)) % 97


def nir_valid(raw: str) -> bool:
    """Validate a French social-security number (13 digits + 2-digit key).

    Key formula: ``97 - (N mod 97)`` where N is the 13-digit number, with the
    Corsica special case (``2A``/``2B`` substituted to 19/18 respectively before
    computation).
    """
    cleaned = re.sub(r"\s+", "", raw)
    match = re.fullmatch(
        r"([12])(\d{2})(\d{2})(\d{2}|2A|2B)(\d{3})(\d{3})(\d{2})",
        cleaned,
        re.IGNORECASE,
    )
    if not match:
        return False
    sex, year, month, dept, city, serial, key = match.groups()
    dept_normalized = dept.upper().replace("2A", "19").replace("2B", "18")
    body = sex + year + month + dept_normalized + city + serial
    try:
        return int(key) == 97 - (int(body) % 97)
    except ValueError:
        return False


# --- Patterns ------------------------------------------------------------------------

# Email — RFC 5322 simplified.
_EMAIL = _Pattern(
    name="email",
    regex=re.compile(r"\b[\w!#$%&'*+/=?`{|}~^.-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    category=PiiCategory.PRIVATE_EMAIL,
    validate=_always_valid,
)

# French phone numbers: +33 X XX XX XX XX or 0X XX XX XX XX, with spaces or dots.
_PHONE_FR = _Pattern(
    name="phone_fr",
    regex=re.compile(
        r"(?:(?<!\d)\+33\s?[1-9](?:[\s.]?\d{2}){4})" r"|(?:(?<!\d)0[1-9](?:[\s.]?\d{2}){4}(?!\d))"
    ),
    category=PiiCategory.PRIVATE_PHONE,
    validate=_always_valid,
)

# French postal code: 5 digits, not surrounded by a digit, a decimal separator
# (',' or '.') or a thousand separator — AND with a plausible city next to it
# on the same line (handled in _detect_postal_codes). A bare 5-digit number is
# ambiguous by nature: PCG account numbers ("60400 - Achats d'études"),
# quantities and amounts all collide with valid postcodes, so the burden of
# proof is on the address context (same philosophy as _has_address_marker for
# NER locations).
_POSTAL_RE = re.compile(r"(?<![\d.,])\d{5}(?![\d.,])")
_POSTAL_CONFIDENCE = 0.7

# Date dd/mm/yyyy (also dd-mm-yyyy and dd.mm.yyyy).
_DATE_FR = _Pattern(
    name="date_fr",
    regex=re.compile(r"\b(0?[1-9]|[12]\d|3[01])[/.\-](0?[1-9]|1[0-2])[/.\-](19|20)\d{2}\b"),
    category=PiiCategory.PRIVATE_DATE,
    validate=_always_valid,
)

# URL with scheme.
_URL = _Pattern(
    name="url",
    regex=re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE),
    category=PiiCategory.PRIVATE_URL,
    validate=_always_valid,
)

# French postal street address: ``<number>[bis|ter] <type> <name>``.
# spaCy NER reliably tags cities (LOC) but rarely whole street addresses, so we
# back it up with a deterministic pattern that covers the common French way-types.
# Constrained to a single line: ``[^\n]`` everywhere so a newline-adjacent token
# (e.g. the recipient's name on the next line of a PDF extraction) cannot bleed
# into the captured address and inherit the ``private_address`` category.
_ADDRESS_FR = _Pattern(
    name="address_fr",
    regex=re.compile(
        r"\b\d{1,4}(?:[ \t]?(?:bis|ter|quater))?[ \t]+"
        r"(?:rue|avenue|av\.|boulevard|bd|place|impasse|all[ée]e|"
        r"chemin|route|cours|quai|square|villa|sentier|passage|voie|parvis|esplanade|"
        r"rond-point|rond[ \t]+point|hameau|domaine|résidence|lotissement)"
        r"[ \t]+(?:de[ \t]+|du[ \t]+|des[ \t]+|d['\u2019][ \t]?"
        r"|le[ \t]+|la[ \t]+|les[ \t]+|l['\u2019][ \t]?)?"
        r"[A-ZÀ-ÖØ-Þ][A-ZÀ-ÖØ-Þa-zà-öø-ÿ.'\u2019\-]{1,40}"
        r"(?:[ \t]+[A-ZÀ-ÖØ-Þ][A-ZÀ-ÖØ-Þa-zà-öø-ÿ.'\u2019\-]{1,40}){0,4}",
        re.IGNORECASE,
    ),
    category=PiiCategory.PRIVATE_ADDRESS,
    validate=_always_valid,
    confidence=0.85,
)

# IBAN — FR variant only (27 chars), with optional spaces in groups of 4.
_IBAN_FR = _Pattern(
    name="iban_fr",
    regex=re.compile(r"\bFR\d{2}(?:\s?\d){10}(?:\s?[0-9A-Z]){11}(?:\s?\d){2}\b"),
    category=PiiCategory.IBAN,
    validate=iban_mod97_valid,
)

# SIREN/SIRET separators: regular space, NBSP or dot ("939.617.981" is common
# in legal filings). NEVER \s — it matches newlines, and 9 digits glued
# across wrapped accounting columns would otherwise form Luhn-valid fake
# SIRENs out of amounts. The same separator must be used consistently.
_SIREN_BODY = r"\d{3}(?P<sep>[ \u00a0.]?)\d{3}(?P=sep)\d{3}"


def _strip_id_separators(raw: str) -> str:
    return re.sub(r"[ \u00a0.]", "", raw)


# SIREN — 9 digits, validated with Luhn.
_SIREN = _Pattern(
    name="siren",
    regex=re.compile(rf"(?<![\d.,]){_SIREN_BODY}(?![.,]?\d)"),
    category=PiiCategory.SIREN,
    validate=lambda raw: luhn_valid(_strip_id_separators(raw))
    and len(_strip_id_separators(raw)) == 9,
    confidence=0.9,
)

# SIRET — 14 digits, validated with Luhn.
_SIRET = _Pattern(
    name="siret",
    regex=re.compile(
        r"(?<![\d.,])\d{3}(?P<sep>[ \u00a0.]?)\d{3}(?P=sep)\d{3}(?P=sep)\d{5}(?![.,]?\d)"
    ),
    category=PiiCategory.SIRET,
    validate=lambda raw: luhn_valid(_strip_id_separators(raw))
    and len(_strip_id_separators(raw)) == 14,
    confidence=0.95,
)

# Role words that follow a name after a comma in legal prose ("Monsieur X,
# Président de la Société") — capitalized, so the regex would swallow them.
_CIVILITY_ROLE_WORDS: frozenset[str] = frozenset(
    (
        "président",
        "présidente",
        "gérant",
        "gérante",
        "directeur",
        "directrice",
        "déclarant",
        "déclarante",
        "soussigné",
        "soussignée",
        "agissant",
        "demeurant",
        "représentant",
        "représentante",
        "associé",
        "associée",
        "trésorier",
        "trésorière",
        "secrétaire",
        "avocat",
        "avocate",
        "notaire",
    )
)


def _trim_civility_capture(value: str) -> str:
    """Drop comma-separated trailing segments that start with a role word."""
    segments = [segment.strip() for segment in value.split(",")]
    kept: list[str] = []
    for segment in segments:
        tokens = segment.split()
        if tokens and tokens[0].casefold() in _CIVILITY_ROLE_WORDS:
            break
        kept.append(segment)
    return ", ".join(kept)


# Civility-anchored person names: French legal/administrative documents
# systematically introduce people as "Monsieur Prénom NOM" — a deterministic
# anchor the NER cannot miss, robust to foreign names ("Monsieur Aylin DEMIR")
# and to comma-separated middle names from civil-status records
# ("Monsieur Antoine, Jean, Marc DUVAL"). The captured span excludes the
# civility itself, so the output reads "Monsieur ████".
_CIVILITY_PERSON = _Pattern(
    name="civility_person",
    regex=re.compile(
        r"\b(?:Monsieur|Madame|Mademoiselle|M\.|Mme|Mlle|Me|Dr)"
        r"[ \u00a0]+"
        r"((?:[A-ZÀ-ÖØ-Þ][\wà-öø-ÿ'\u2019-]*,?[ \u00a0]+){0,4}"
        r"[A-ZÀ-ÖØ-Þ][\wà-öø-ÿA-ZÀ-ÖØ-Þ'\u2019-]+)",
        re.UNICODE,
    ),
    category=PiiCategory.PRIVATE_PERSON,
    validate=_always_valid,
    confidence=0.9,
    group=1,
    transform=_trim_civility_capture,
)

# NIR — French social security number.
_NIR = _Pattern(
    name="nir",
    regex=re.compile(
        r"(?<!\d)[12]\s?\d{2}\s?\d{2}\s?(?:\d{2}|2A|2B)\s?\d{3}\s?\d{3}\s?\d{2}(?!\d)",
        re.IGNORECASE,
    ),
    category=PiiCategory.NIR,
    validate=nir_valid,
)

# French intra-community VAT number: FR + 2-digit key + SIREN. The key is
# arithmetically derived from the SIREN (see tva_fr_valid), making this as
# deterministic as an IBAN. Lookahead rejects a longer digit run (an FR IBAN
# also starts with "FR" + digits).
_TVA_FR = _Pattern(
    name="tva_fr",
    regex=re.compile(r"\bFR\s?\d{2}\s?\d{3}\s?\d{3}\s?\d{3}(?!\s?\d)"),
    category=PiiCategory.SIREN,
    validate=tva_fr_valid,
)

# Order matters: more specific patterns first so they shadow generic ones inside fusion.
_PATTERNS: tuple[_Pattern, ...] = (
    _IBAN_FR,
    _NIR,
    _SIRET,
    _TVA_FR,
    _SIREN,
    _EMAIL,
    _PHONE_FR,
    _URL,
    _DATE_FR,
    _ADDRESS_FR,
    _CIVILITY_PERSON,
)

# --- Company names anchored on a French legal form -----------------------------------
#
# The legal form (SAS, SARL, SCI…) acts as the validator: "<Name> SAS" or
# "SARL <Name>" is a company name with near certainty. Both the full match
# ("AUVRAY SAS") and the bare name ("AUVRAY") are emitted so the
# search-then-redact pass also catches the name used alone elsewhere in the
# document. Lowercase forms are not matched (legal forms are written in caps).
#
# "SA" is deliberately ABSENT: in all-caps French prose (payslips, contracts)
# it is indistinguishable from the possessive ("RELATIF À SA VIE PRIVÉE" would
# yield a fake company "RELATIF À"). Precision wins for a destructive
# operation — "<Name> SA" companies are still caught by the NER ORG layer and
# by user custom_terms.

_LEGAL_FORMS = r"(?:SASU|SAS|SARL|EURL|SELARL|SELAS|SELAFA|SCI|SCM|SCP|SCEA|SNC|SCS|SCA|GIE)"
_NAME_TOKEN = r"[A-ZÀ-ÖØ-Þ][\w&'\u2019.-]*"
# Each additional name word: optional French particle, then a capitalized
# token — lowercase prose ("représentée par…") must not bleed into the name.
_NAME_TAIL = r"(?:[ \t](?:(?:de|du|des|et|le|la|les)[ \t])?[A-ZÀ-ÖØ-Þ][\w&'\u2019.-]*){0,4}"
# Articles/lead-ins that start a sentence, not a company name ("La société X SAS").
_NOT_LEADIN = r"(?!(?:LA|LE|LES|La|Le|Les|DE|De|DU|Du|DES|Des|UN|Un|UNE|Une|ET|Et)\b)"

# "<Name> SAS" — name first, legal form as suffix.
_COMPANY_SUFFIX = re.compile(
    rf"\b{_NOT_LEADIN}({_NAME_TOKEN}{_NAME_TAIL})[ \t]+{_LEGAL_FORMS}\b(?![\w.])"
)

# "SARL <Name>" — legal form first. Unlike the suffix form, the first name
# token may be an article ("SCI Les Tilleuls").
_COMPANY_PREFIX = re.compile(rf"\b{_LEGAL_FORMS}[ \t]+({_NAME_TOKEN}{_NAME_TAIL})")

_COMPANY_CONFIDENCE = 0.95
_COMPANY_MIN_NAME_LENGTH = 3

# Capitalized words that precede a company name without being part of it
# ("Facture AUVRAY SAS", "Client : Fournisseur MERIDIO SAS"). Kept to document
# vocabulary and role words — "Société"/"Groupe" are NOT here because they are
# frequently part of real company names. Without this strip, the generic-token
# stop-list would reject the whole span ("Facture …" contains "facture").
_COMPANY_LEAD_TOKENS: frozenset[str] = frozenset(
    (
        "facture",
        "devis",
        "attestation",
        "certificat",
        "contrat",
        "client",
        "fournisseur",
        "employeur",
        "destinataire",
        "émetteur",
        "emetteur",
        "dénomination",
        "denomination",
        "raison",
        "sociale",
    )
)


def _strip_company_lead(value: str) -> str:
    tokens = value.split()
    while tokens and tokens[0].strip(",.;:()[]—-'").casefold() in _COMPANY_LEAD_TOKENS:
        tokens.pop(0)
    return " ".join(tokens)


# --- Postal codes with mandatory city context -----------------------------------------

# PCG account labels and tabular vocabulary that frequently follows a 5-digit
# number in accounting documents — the union with the NER stop-lists forms the
# "definitely not a city" vocabulary.
_ACCOUNT_LABEL_TOKENS: frozenset[str] = frozenset(
    (
        "achats",
        "achat",
        "ventes",
        "vente",
        "frais",
        "honoraires",
        "fournitures",
        "entretien",
        "locations",
        "location",
        "transports",
        "déplacements",
        "deplacements",
        "missions",
        "réceptions",
        "receptions",
        "publicité",
        "publicite",
        "documentation",
        "redevances",
        "commissions",
        "pénalités",
        "penalites",
        "intérêts",
        "interets",
        "agios",
        "eau",
        "électricité",
        "electricite",
        "énergie",
        "energie",
        "gaz",
        "carburants",
        "assurances",
        "assurance",
        "impôts",
        "impots",
        "foires",
        "expositions",
        "téléphone",
        "telephone",
        "internet",
        "indemnités",
        "indemnites",
        "cadeaux",
        "pourboires",
        "dons",
        "cotisations",
        "salaires",
        "charges",
        "produits",
        "services",
        "études",
        "etudes",
        "prestations",
        "matières",
        "matieres",
        "marchandises",
        "emballages",
        "rabais",
        "ristournes",
        "escomptes",
    )
)


def _not_city_vocab() -> frozenset[str]:
    # Imported lazily to keep module import order trivial (presidio_fr only
    # depends on models/settings — no cycle).
    from .presidio_fr import _FR_STOPLIST, _FUNCTION_WORDS, _GENERIC_DOC_TOKENS, _ORG_TERMS

    return _GENERIC_DOC_TOKENS | _FR_STOPLIST | _ORG_TERMS | _FUNCTION_WORDS | _ACCOUNT_LABEL_TOKENS


_POSTAL_NEIGHBOR_SEPARATORS = " \u00a0\t-\u2013\u2014,:;()."


def _plausible_city_token(token: str) -> bool:
    cleaned = token.strip(_POSTAL_NEIGHBOR_SEPARATORS + "'\u2019\u00ab\u00bb\"")
    if len(cleaned) < 2 or any(ch.isdigit() for ch in cleaned):
        return False
    first = cleaned[0]
    if not (first.isalpha() and first == first.upper()):
        return False
    return cleaned.casefold() not in _not_city_vocab()


def _detect_postal_codes(text: str) -> list[SpanInternal]:
    """5-digit numbers are postcodes only when a plausible city adjoins them.

    "94370 Sucy-en-Brie" and "75366 - Paris CEDEX 08" qualify; a PCG account
    line ("60400 - Achats d'études"), a quantity column or an isolated number
    do not — their neighbour is generic vocabulary, a digit, or nothing.
    """
    out: list[SpanInternal] = []
    for match in _POSTAL_RE.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        if line_end == -1:
            line_end = len(text)

        right = text[match.end() : line_end].strip(_POSTAL_NEIGHBOR_SEPARATORS)
        right_token = right.split()[0] if right.split() else ""
        left = text[line_start : match.start()].strip(_POSTAL_NEIGHBOR_SEPARATORS)
        left_token = left.split()[-1] if left.split() else ""

        if _plausible_city_token(right_token) or _plausible_city_token(left_token):
            out.append(
                SpanInternal(
                    text=match.group(0),
                    category=PiiCategory.POSTAL_CODE,
                    confidence=_POSTAL_CONFIDENCE,
                    source=DetectionSource.REGEX_FR,
                )
            )
    return out


class RegexFrDetector:
    """Layer A — deterministic French detectors. Fast, no external dependency."""

    name = "regex_fr"

    def detect(self, text: str) -> list[SpanInternal]:
        if not text:
            return []
        spans: list[SpanInternal] = []
        for pattern in _PATTERNS:
            for match in pattern.regex.finditer(text):
                value = match.group(pattern.group)
                if pattern.transform is not None:
                    value = pattern.transform(value)
                if value and pattern.validate(value):
                    spans.append(
                        SpanInternal(
                            text=value,
                            category=pattern.category,
                            confidence=pattern.confidence,
                            source=DetectionSource.REGEX_FR,
                        )
                    )
        spans.extend(_detect_companies(text))
        spans.extend(_detect_postal_codes(text))
        return _dedupe(spans)


def _detect_companies(text: str) -> list[SpanInternal]:
    """Emit COMPANY spans for names anchored on a legal form.

    Both the anchored match and the bare name are emitted; fusion deduplicates
    and the COMPANY category is opt-in (outside DEFAULT_ENABLED_CATEGORIES),
    so these spans cost nothing under the default physical-persons scope.
    """
    out: list[SpanInternal] = []
    for regex in (_COMPANY_SUFFIX, _COMPANY_PREFIX):
        for match in regex.finditer(text):
            for value in (match.group(0), match.group(1)):
                # Trailing sentence punctuation is never part of the name.
                cleaned = _strip_company_lead(value.strip().rstrip(".,;:"))
                if len(cleaned) < _COMPANY_MIN_NAME_LENGTH:
                    continue
                out.append(
                    SpanInternal(
                        text=cleaned,
                        category=PiiCategory.COMPANY,
                        confidence=_COMPANY_CONFIDENCE,
                        source=DetectionSource.REGEX_FR,
                    )
                )
    return out


def _dedupe(spans: Iterable[SpanInternal]) -> list[SpanInternal]:
    """Keep one span per (text, category) pair — the search-then-redact strategy
    finds every occurrence of the value in the document anyway."""
    seen: dict[tuple[str, PiiCategory], SpanInternal] = {}
    for span in spans:
        key = (span.text, span.category)
        if key not in seen or span.confidence > seen[key].confidence:
            seen[key] = span
    return list(seen.values())
