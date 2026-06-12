"""Golden-corpus harness: per-category recall and precision floors.

Deterministic layer (regex_fr + fusion) runs everywhere, including CI.
NER-dependent expectations run only when spaCy ``fr_core_news_lg`` and
Presidio are installed locally.
"""

from __future__ import annotations

import pytest

from lethe_ai.models import DEFAULT_ENABLED_CATEGORIES, PiiCategory, SpanInternal
from lethe_ai.pipeline.detectors.regex_fr import RegexFrDetector
from lethe_ai.pipeline.fusion import fuse

from .cases import CASES, CorpusCase

PERSONS_SCOPE: set[PiiCategory] = set(DEFAULT_ENABLED_CATEGORIES)
COMPANIES_SCOPE: set[PiiCategory] = PERSONS_SCOPE | {
    PiiCategory.COMPANY,
    PiiCategory.SIREN,
    PiiCategory.SIRET,
}


def _ner_available() -> bool:
    try:
        import presidio_analyzer  # noqa: F401
        import spacy

        return bool(spacy.util.is_package("fr_core_news_lg"))
    except Exception:
        return False


_NER_AVAILABLE = _ner_available()


@pytest.fixture(scope="module")
def ner_detector():
    from lethe_ai.pipeline.detectors.presidio_fr import PresidioFrDetector

    detector = PresidioFrDetector()
    detector.load()
    return detector


def _fuse_regex(text: str, scope: set[PiiCategory]) -> list[SpanInternal]:
    return fuse(RegexFrDetector().detect(text), min_confidence=0.5, enabled_categories=scope)


# Over-redaction is only meaningful on name-like spans: a strict-shape span
# (email, URL, IBAN…) that happens to contain a brand inside its value
# ("compta@auvray.example") is a legitimate redaction of that identifier.
_NAME_CATEGORIES: frozenset[PiiCategory] = frozenset(
    {
        PiiCategory.PRIVATE_PERSON,
        PiiCategory.COMPANY,
        PiiCategory.PRIVATE_ADDRESS,
        PiiCategory.CUSTOM,
    }
)


def _violates(keep: str, span: SpanInternal) -> bool:
    if span.category not in _NAME_CATEGORIES:
        return False
    import re

    return re.search(rf"\b{re.escape(keep.casefold())}\b", span.text.casefold()) is not None


def _assert_expectations(
    case_name: str,
    spans: list[SpanInternal],
    expect: frozenset[tuple[str, str]],
    forbid: frozenset[str],
) -> None:
    found = {(s.category.value, s.text) for s in spans}
    missing = expect - found
    assert not missing, f"[{case_name}] recall failure — expected but not detected: {missing}"
    over = {(keep, s.text) for s in spans for keep in forbid if _violates(keep, s)}
    assert not over, f"[{case_name}] precision failure — must-keep value redacted: {over}"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_persons_scope_deterministic(case: CorpusCase) -> None:
    spans = _fuse_regex(case.text, PERSONS_SCOPE)
    _assert_expectations(case.name, spans, case.persons_expect, case.persons_forbid)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_companies_scope_deterministic(case: CorpusCase) -> None:
    spans = _fuse_regex(case.text, COMPANIES_SCOPE)
    # The companies scope is a superset: persons expectations still hold.
    _assert_expectations(
        case.name,
        spans,
        case.persons_expect | case.companies_expect,
        case.companies_forbid,
    )


@pytest.mark.skipif(not _NER_AVAILABLE, reason="fr_core_news_lg / presidio not installed")
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_companies_scope_with_ner(case: CorpusCase, ner_detector) -> None:
    raw = RegexFrDetector().detect(case.text) + ner_detector.detect(case.text)
    spans = fuse(raw, min_confidence=0.5, enabled_categories=COMPANIES_SCOPE)
    _assert_expectations(
        case.name,
        spans,
        case.persons_expect | case.companies_expect | case.ner_companies_expect,
        case.companies_forbid | case.ner_companies_forbid,
    )


def test_corpus_summary_metrics() -> None:
    """Aggregate recall over the deterministic corpus — a one-glance health figure.

    Per-case tests pinpoint failures; this asserts the global floor (100% of
    annotated expectations) and prints the tally for humans.
    """
    total = 0
    hit = 0
    for case in CASES:
        for scope, expect in (
            (PERSONS_SCOPE, case.persons_expect),
            (COMPANIES_SCOPE, case.persons_expect | case.companies_expect),
        ):
            found = {(s.category.value, s.text) for s in _fuse_regex(case.text, scope)}
            total += len(expect)
            hit += len(expect & found)
    print(f"\ncorpus deterministic recall: {hit}/{total}")
    assert hit == total
