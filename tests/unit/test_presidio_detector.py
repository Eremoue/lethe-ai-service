"""Presidio FR detector orchestration — NLP-pass reuse (perf).

The real spaCy/Presidio models are heavy and skipped in CI, so these tests inject
fakes for the analyzer and the NLP engine to assert the *number* of model passes
and that a single set of artifacts is shared between Presidio's analyze() and the
MISC sweep (instead of running spaCy twice per text variant)."""

from __future__ import annotations

from lethe_ai.models import PiiCategory
from lethe_ai.pipeline.detectors.presidio_fr import PresidioFrDetector


class _Result:
    """Mimics presidio_analyzer.RecognizerResult."""

    def __init__(self, entity_type: str, start: int, end: int, score: float) -> None:
        self.entity_type = entity_type
        self.start = start
        self.end = end
        self.score = score


class _Ent:
    """Mimics a spaCy entity Span as exposed via NlpArtifacts.entities."""

    def __init__(self, text: str, label: str, start: int, end: int) -> None:
        self.text = text
        self.label_ = label
        self.start_char = start
        self.end_char = end


class _Artifacts:
    def __init__(self, entities: list[_Ent]) -> None:
        self.entities = entities


class _FakeEngine:
    def __init__(self, artifacts: _Artifacts) -> None:
        self._artifacts = artifacts
        self.calls = 0

    def process_text(self, text: str, language: str) -> _Artifacts:
        self.calls += 1
        return self._artifacts


class _FakeAnalyzer:
    def __init__(self, results: list[_Result]) -> None:
        self._results = results
        self.received_artifacts: list[object] = []

    def analyze(self, text: str, language: str, nlp_artifacts: object = None) -> list[_Result]:
        self.received_artifacts.append(nlp_artifacts)
        return self._results


def _detector(engine: _FakeEngine, analyzer: _FakeAnalyzer) -> PresidioFrDetector:
    det = PresidioFrDetector()
    det._enabled = True
    det._nlp_engine = engine
    det._analyzer = analyzer
    return det


def test_variant_runs_one_pass_and_reuses_artifacts() -> None:
    arts = _Artifacts(entities=[])
    engine = _FakeEngine(arts)
    analyzer = _FakeAnalyzer(results=[])
    det = _detector(engine, analyzer)

    det._analyze_variant("Jean Dupont habite ici")

    # spaCy is run exactly once, and that same artifacts object is handed to
    # Presidio's analyze() so it does not re-run process_text internally.
    assert engine.calls == 1
    assert analyzer.received_artifacts == [arts]


def test_misc_person_extracted_from_shared_artifacts() -> None:
    text = "Manon Prouvée et autres"
    ents = [_Ent("Manon Prouvée", "MISC", 0, len("Manon Prouvée"))]
    engine = _FakeEngine(_Artifacts(entities=ents))
    analyzer = _FakeAnalyzer(results=[])
    det = _detector(engine, analyzer)

    out = det._analyze_variant(text)

    assert engine.calls == 1
    assert any(s.text == "Manon Prouvée" and s.category == PiiCategory.PRIVATE_PERSON for s in out)


def test_uppercase_document_runs_two_passes_total() -> None:
    engine = _FakeEngine(_Artifacts(entities=[]))
    analyzer = _FakeAnalyzer(results=[])
    det = _detector(engine, analyzer)

    # "FACTURE" is an ALL-CAPS run, so detect() runs the original + a normalized
    # variant — one NLP pass each, never four.
    det.detect("FACTURE pour Jean Dupont")

    assert engine.calls == 2


def test_org_entities_extracted_as_company_from_artifacts() -> None:
    # Presidio's NlpArtifacts renames spaCy ORG to "ORGANIZATION"; MISC
    # entities carrying a company marker must also surface as COMPANY.
    text = "Client : Cabinet Mistral et BNP Paribas chez URSSAF Centre"

    def ent(value: str, label: str) -> _Ent:
        start = text.index(value)
        return _Ent(value, label, start, start + len(value))

    ents = [
        ent("BNP Paribas", "ORGANIZATION"),
        ent("Cabinet Mistral", "MISC"),
        ent("URSSAF Centre", "ORGANIZATION"),
    ]
    engine = _FakeEngine(_Artifacts(entities=ents))
    analyzer = _FakeAnalyzer(results=[])
    det = _detector(engine, analyzer)

    out = det._analyze_variant(text)

    companies = {s.text for s in out if s.category == PiiCategory.COMPANY}
    assert "BNP Paribas" in companies
    assert "Cabinet Mistral" in companies, "MISC with org marker must surface as COMPANY"
    assert not any("URSSAF" in c for c in companies), "institutions are never companies"


def test_acronym_runs_never_become_companies() -> None:
    # FR NER on English documents tags timezone/acronym runs as ORG
    # ("1:24:47 PM UTC" → "PM UTC"); they must not surface as COMPANY.
    text = "Issued: June 1, 2026 at 1:24:47 PM UTC by NAF EC"

    def ent(value: str, label: str) -> _Ent:
        start = text.index(value)
        return _Ent(value, label, start, start + len(value))

    ents = [ent("PM UTC", "ORGANIZATION"), ent("NAF EC", "ORGANIZATION")]
    engine = _FakeEngine(_Artifacts(entities=ents))
    analyzer = _FakeAnalyzer(results=[])
    det = _detector(engine, analyzer)

    out = det._analyze_variant(text)
    assert not [s for s in out if s.category == PiiCategory.COMPANY]


def test_product_codes_and_fragments_never_become_companies() -> None:
    # Cloud-invoice noise: region codes carry digits ("PAR1"), table cells are
    # glued around spaced dashes ("Run — PAR") — neither is a company.
    text = "Run — PAR et PAR1 et Edge Services — Cache mais Banque Martin reste"

    def ent(value: str, label: str) -> _Ent:
        start = text.index(value)
        return _Ent(value, label, start, start + len(value))

    ents = [
        ent("Run — PAR", "ORGANIZATION"),
        ent("PAR1", "ORGANIZATION"),
        ent("Edge Services — Cache", "ORGANIZATION"),
        ent("Banque Martin", "ORGANIZATION"),
    ]
    engine = _FakeEngine(_Artifacts(entities=ents))
    analyzer = _FakeAnalyzer(results=[])
    det = _detector(engine, analyzer)

    out = det._analyze_variant(text)
    companies = {s.text for s in out if s.category == PiiCategory.COMPANY}
    assert companies == {"Banque Martin"}
