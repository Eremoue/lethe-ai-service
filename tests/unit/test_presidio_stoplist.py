"""Stop-list / person-name heuristics of the Presidio FR detector.

These guard against over-redaction when a French NER model is run on a
non-French document (e.g. an English invoice), where ordinary business
vocabulary gets mis-tagged as PERSON/LOCATION. The functions under test are
pure (no spaCy/Presidio model needed)."""

from __future__ import annotations

import pytest

from lethe_ai.models import PiiCategory
from lethe_ai.pipeline.detectors.presidio_fr import (
    _contains_org_term,
    _has_address_marker,
    _is_stopword,
    _looks_like_person_name,
    route_span_category,
)

PERSON = PiiCategory.PRIVATE_PERSON
ADDRESS = PiiCategory.PRIVATE_ADDRESS


@pytest.mark.parametrize(
    "value",
    [
        "Workspace Standard",
        "Billing Period",
        "Amount Due",
        "VAT Details",
        "Next Billing Date",
        "Invoice",
        "Description",
        "Subscription",
    ],
)
def test_english_document_vocabulary_rejected_as_person(value: str) -> None:
    assert _is_stopword(value, PERSON) is True


@pytest.mark.parametrize("value", ["Switzerland", "France", "Suisse"])
def test_country_names_rejected_as_address(value: str) -> None:
    assert _is_stopword(value, ADDRESS) is True


@pytest.mark.parametrize("value", ["Modèle", "Marque", "Model", "Brand"])
def test_product_sheet_vocabulary_rejected_as_person(value: str) -> None:
    # Regression (certificate FNUCI): spaCy tags "LAPIERRE\nModèle" as one
    # PERSON span; after the newline split the "Modèle" fragment must be
    # rejected, otherwise the literal word is redacted document-wide.
    assert _is_stopword(value, PERSON) is True


def test_multiline_span_kept_when_one_fragment_is_real() -> None:
    # The detector must not reject a whole multi-line span because one line is
    # generic — "LAPIERRE" (surname-shaped) must survive to the fusion split.
    assert _is_stopword("LAPIERRE\nModèle", PERSON) is False
    assert _is_stopword("Jean Dupont\nMarque", PERSON) is False


def test_multiline_span_rejected_when_all_fragments_generic() -> None:
    assert _is_stopword("Marque\nModèle", PERSON) is True


@pytest.mark.parametrize("value", ["Camille Moreau", "Manon Prouvée", "Lucas Lemoine"])
def test_real_person_names_kept(value: str) -> None:
    assert _is_stopword(value, PERSON) is False


def test_real_street_address_kept() -> None:
    # "rue" is a generic location noun on its own, but a full address that merely
    # contains it must still be redactable.
    assert _is_stopword("15 rue Thiers", ADDRESS) is False


def test_generic_vocabulary_dropped_even_as_address() -> None:
    # The generic-vocabulary rule now applies to ADDRESS too: the FR NER model tags
    # "Prix u. HT" and VAT lines as LOCATION. Real addresses never contain business
    # vocabulary, so this is safe (see test_real_street_addresses_kept).
    assert _is_stopword("Prix u. HT", ADDRESS) is True
    assert _is_stopword("TVA FR11938112349", ADDRESS) is True


@pytest.mark.parametrize(
    "value",
    ["Workspace Standard", "Billing Period", "Amount Due", "VAT Details"],
)
def test_headings_not_promoted_to_person(value: str) -> None:
    assert _looks_like_person_name(value) is False


@pytest.mark.parametrize("value", ["Manon Prouvée", "Lucas Lemoine"])
def test_proper_name_bigrams_still_promoted(value: str) -> None:
    assert _looks_like_person_name(value) is True


@pytest.mark.parametrize("value", ["De La", "DE LA", "Le Les", "De La De", "Du"])
def test_function_word_only_spans_rejected(value: str) -> None:
    # "11 PROMENADE DE LA SOURCE" normalizes to "De La" which, promoted to PERSON,
    # search-then-redacts "DE LA" everywhere. A span made only of articles /
    # prepositions is never PII.
    assert _is_stopword(value, PERSON) is True
    assert _is_stopword(value, ADDRESS) is True


def test_function_word_only_not_promoted_to_person() -> None:
    assert _looks_like_person_name("De La") is False


def test_real_name_with_particles_kept() -> None:
    # Particles inside a real full name must not trigger the rule.
    assert _is_stopword("Jean De La Fontaine", PERSON) is False
    assert _looks_like_person_name("Jean De La Fontaine") is True


# ── "an address must look like an address" (physical-persons-only policy) ──


@pytest.mark.parametrize(
    "value",
    ["15 rue Thiers", "11 PROMENADE DE LA SOURCE", "32 Route de la Galaise", "BP 438 CEDEX 08"],
)
def test_real_addresses_have_a_marker(value: str) -> None:
    assert _has_address_marker(value) is True


@pytest.mark.parametrize(
    "value",
    [
        "Genève",
        "Paris",
        "Plan-les-Ouates",
        "Navarin",
        # A digit alone is no longer a marker: the FR NER tags "May 1" or
        # "DEV1-M - fr-par-1" as LOCATION on English documents. "77200 TORCY"
        # loses its NER span too — the postal code is still redacted by the
        # deterministic regex layer, and bare city names stay readable.
        "May 1",
        "DEV1-M - fr-par-1",
        "77200 TORCY",
    ],
)
def test_bare_place_names_have_no_marker(value: str) -> None:
    assert _has_address_marker(value) is False


@pytest.mark.parametrize("value", ["Genève", "Paris", "Plan-les-Ouates", "Prestation", "Référence"])
def test_bare_place_or_vocab_rejected_as_address(value: str) -> None:
    assert _is_stopword(value, ADDRESS) is True


@pytest.mark.parametrize("value", ["15 rue Thiers", "11 PROMENADE DE LA SOURCE"])
def test_real_street_addresses_kept(value: str) -> None:
    assert _is_stopword(value, ADDRESS) is False


# ── "an organisation is not a physical person" — now REROUTED to COMPANY ──


@pytest.mark.parametrize("value", ["Olinda SAS", "Proton AG", "Béka Expertise Audit"])
def test_company_spans_rerouted_to_company(value: str) -> None:
    # The historical rule dropped these spans; companies are now a first-class
    # opt-in category, so the same signal reroutes instead of rejecting.
    assert _contains_org_term(value) is True
    assert route_span_category(value, PERSON) is PiiCategory.COMPANY
    assert _looks_like_person_name(value) is False


@pytest.mark.parametrize(
    "value",
    ["URSSAF Rhône-Alpes", "Tribunal de commerce de Lyon", "Direction des Finances Publiques"],
)
def test_institutions_never_redacted(value: str) -> None:
    # Public bodies are dropped even under the companies scope.
    assert route_span_category(value, PiiCategory.COMPANY) is None


@pytest.mark.parametrize("value", ["BNP Paribas", "Cabinet Durand Expertise", "EDF"])
def test_private_companies_survive_company_routing(value: str) -> None:
    assert route_span_category(value, PiiCategory.COMPANY) is PiiCategory.COMPANY


def test_cafe_not_caught_by_institution_token() -> None:
    # "caf" is an institution token; "Café de la Gare" must not match it.
    assert route_span_category("Café de la Gare", PiiCategory.COMPANY) is PiiCategory.COMPANY


@pytest.mark.parametrize("value", ["Camille Moreau", "Jean Dupont", "Manon Prouvée"])
def test_real_persons_not_treated_as_org(value: str) -> None:
    assert _contains_org_term(value) is False
    assert _is_stopword(value, PERSON) is False
