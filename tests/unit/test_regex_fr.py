"""Layer A — French regex detectors."""

from __future__ import annotations

import pytest

from lethe_ai.models import PiiCategory
from lethe_ai.pipeline.detectors.regex_fr import (
    RegexFrDetector,
    iban_mod97_valid,
    luhn_valid,
    nir_valid,
)


@pytest.fixture
def detector() -> RegexFrDetector:
    return RegexFrDetector()


# --- IBAN mod-97 -------------------------------------------------------------


def test_iban_valid_french():
    assert iban_mod97_valid("FR7630004000031234567890143")


def test_iban_invalid_checksum():
    assert not iban_mod97_valid("FR7630004000031234567890144")


def test_iban_with_spaces_is_accepted():
    assert iban_mod97_valid("FR76 3000 4000 0312 3456 7890 143")


def test_iban_split_across_a_line_break_is_accepted():
    # PyMuPDF extracts a wrapped IBAN with a newline mid-number; the validator
    # must strip it like any other whitespace, otherwise the IBAN is left in clear.
    assert iban_mod97_valid("FR76 3000 4000 0312 3456 7890\n143")


# --- Luhn --------------------------------------------------------------------


def test_luhn_valid_siret():
    assert luhn_valid("73282932000074")


def test_luhn_invalid():
    assert not luhn_valid("73282932000075")


def test_luhn_rejects_non_digits():
    assert not luhn_valid("abc")


# --- NIR ---------------------------------------------------------------------


def test_nir_valid():
    # 1 85 12 75 116 001 74 — well-formed body with matching check-key (97 - 1851275116001 % 97).
    assert nir_valid("1 85 12 75 116 001 74")


def test_nir_invalid_key():
    assert not nir_valid("1 85 12 75 116 001 26")


def test_nir_corsica():
    # NIR with 2A department uses 19 in the checksum body.
    raw = "185122A116001"
    body = raw.replace("2A", "19")
    expected_key = 97 - (int(body) % 97)
    full = f"{raw}{expected_key:02d}"
    assert nir_valid(full)


# --- detector end-to-end -----------------------------------------------------


def test_detects_email(detector: RegexFrDetector):
    spans = detector.detect("Contactez marie.dupont@example.fr pour plus d'informations.")
    assert any(
        s.category == PiiCategory.PRIVATE_EMAIL and s.text == "marie.dupont@example.fr"
        for s in spans
    )


@pytest.mark.parametrize(
    "phone",
    [
        "06 12 34 56 78",
        "+33 6 12 34 56 78",
        "01.45.67.89.00",
    ],
)
def test_detects_phone_fr(detector: RegexFrDetector, phone: str):
    spans = detector.detect(f"Téléphone : {phone}")
    assert any(s.category == PiiCategory.PRIVATE_PHONE for s in spans), f"missed {phone}"


def test_detects_iban_fr(detector: RegexFrDetector):
    spans = detector.detect("IBAN : FR76 3000 4000 0312 3456 7890 143")
    assert any(s.category == PiiCategory.IBAN for s in spans)


def test_detects_iban_split_across_a_line_break(detector: RegexFrDetector):
    # A wrapped IBAN (PyMuPDF inserts a newline mid-number) must still be detected.
    spans = detector.detect("IBAN FR76 3000 4000 0312 3456 7890\n143\nBIC")
    assert any(s.category == PiiCategory.IBAN for s in spans)


def test_rejects_invalid_iban(detector: RegexFrDetector):
    spans = detector.detect("IBAN : FR76 3000 4000 0312 3456 7890 144")
    assert not any(s.category == PiiCategory.IBAN for s in spans)


def test_detects_siret(detector: RegexFrDetector):
    spans = detector.detect("SIRET 732 829 320 00074")
    assert any(s.category == PiiCategory.SIRET for s in spans)


def test_detects_url(detector: RegexFrDetector):
    spans = detector.detect("Voir https://lethe.example/page pour la suite.")
    assert any(s.category == PiiCategory.PRIVATE_URL for s in spans)


def test_detects_date_fr(detector: RegexFrDetector):
    spans = detector.detect("Né le 15/03/1985 à Paris.")
    assert any(s.category == PiiCategory.PRIVATE_DATE and s.text == "15/03/1985" for s in spans)


def test_does_not_match_random_number(detector: RegexFrDetector):
    # A bare "123" should never be flagged.
    spans = detector.detect("Référence interne 123.")
    assert all(s.category != PiiCategory.IBAN for s in spans)


def test_siren_with_dots_and_nbsp_detected():
    # Legal filings write dotted or NBSP-separated SIRENs.
    from lethe_ai.pipeline.detectors.regex_fr import RegexFrDetector

    det = RegexFrDetector()
    spans = det.detect("SIREN : 552.100.554 et SIREN : 552\u00a0100\u00a0554")
    sirens = {s.text for s in spans if s.category.value == "siren"}
    assert "552.100.554" in sirens
    assert "552\u00a0100\u00a0554" in sirens


def test_siren_never_matches_across_newlines_or_mixed_separators():
    # Wrapped accounting columns must not glue into Luhn-valid fake SIRENs,
    # and the separator must be homogeneous.
    from lethe_ai.pipeline.detectors.regex_fr import RegexFrDetector

    det = RegexFrDetector()
    spans = det.detect("Montants :\n552\n100\n554\nMixte : 552.100 554")
    assert not [s for s in spans if s.category.value == "siren"]


def test_civility_anchor_catches_foreign_and_compound_names():
    from lethe_ai.pipeline.detectors.regex_fr import RegexFrDetector

    det = RegexFrDetector()
    text = (
        "Je soussigné Monsieur Aylin DEMIR, gérant.\n"
        "Monsieur Antoine, Jean, Marc DUVAL, Président.\n"
        "Mme Anne-Sophie LE GALL est présente."
    )
    persons = {s.text for s in det.detect(text) if s.category.value == "private_person"}
    assert "Aylin DEMIR" in persons
    assert "Antoine, Jean, Marc DUVAL" in persons
    assert any("LE GALL" in p for p in persons)


def test_civility_anchor_ignores_titles_without_names():
    from lethe_ai.pipeline.detectors.regex_fr import RegexFrDetector

    det = RegexFrDetector()
    spans = det.detect("Monsieur le Président ouvre la séance. Madame la Directrice répond.")
    assert not [s for s in spans if s.category.value == "private_person"]


def test_postal_code_requires_adjacent_city():
    from lethe_ai.pipeline.detectors.regex_fr import RegexFrDetector

    det = RegexFrDetector()
    text = (
        "94370 Sucy-en-Brie\n"
        "75366 - Paris CEDEX 08\n"
        "Compiègne (60200)\n"
        "60400 - Achats d'études et prestations\n"
        "61610 ASSURANCES MULTIRISQUES\n"
        "62700\n"
        "Total 64500\n"
    )
    postals = {s.text for s in det.detect(text) if s.category.value == "postal_code"}
    assert postals == {
        "94370",
        "75366",
        "60200",
    }, "city-adjacent postcodes kept, PCG account lines and bare numbers dropped"
