"""Layer C — ``openai/privacy-filter`` token classifier.

Loaded lazily at FastAPI lifespan startup. Disable in CI by setting
``LETHE_ENABLE_PRIVACY_FILTER=false`` (default).
"""

from __future__ import annotations

import logging
from typing import Any

from lethe_ai.models import DetectionSource, PiiCategory, SpanInternal
from lethe_ai.pipeline.detectors.presidio_fr import _is_stopword
from lethe_ai.settings import settings


def _is_wordy(ch: str) -> bool:
    return ch.isalnum() or ch in "-'\u2019"


def _expand_to_word_boundaries(text: str, start: int, end: int) -> tuple[int, int]:
    """Grow the BPE-token offsets outward until we hit a non-word character.

    Token-classification pipelines often return sub-word fragments
    (``"undi"`` for ``"Lundi"``). Without expansion, the redactor would see the
    fragment, then ``replace_all_occurrences`` would later widen the match to
    the surrounding word — but the stop-list never sees that widened text and
    can't reject it. Expanding here puts the full word in front of the
    stop-list early."""
    left = start
    while left > 0 and _is_wordy(text[left - 1]):
        left -= 1
    right = end
    while right < len(text) and _is_wordy(text[right]):
        right += 1
    return left, right


LOGGER = logging.getLogger(__name__)

# privacy-filter labels (BIOES decoded by ``aggregation_strategy="simple"``).
_PRIVACY_FILTER_TO_CATEGORY: dict[str, PiiCategory] = {
    "private_person": PiiCategory.PRIVATE_PERSON,
    "private_email": PiiCategory.PRIVATE_EMAIL,
    "private_phone": PiiCategory.PRIVATE_PHONE,
    "private_address": PiiCategory.PRIVATE_ADDRESS,
    "private_url": PiiCategory.PRIVATE_URL,
    "private_date": PiiCategory.PRIVATE_DATE,
    "account_number": PiiCategory.ACCOUNT_NUMBER,
    "secret": PiiCategory.SECRET,
}


class PrivacyFilterDetector:
    name = "privacy_filter"

    def __init__(self) -> None:
        self._pipeline: Any | None = None
        self._enabled = settings.enable_privacy_filter

    def load(self) -> None:
        if not self._enabled:
            LOGGER.info("privacy_filter detector disabled by configuration.")
            return
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
        except ImportError as ex:
            LOGGER.warning("transformers not installed (%s) — detector disabled.", ex)
            self._enabled = False
            return
        try:
            self._pipeline = pipeline(
                task="token-classification",
                model=settings.privacy_filter_model,
                aggregation_strategy="simple",
            )
            LOGGER.info("privacy-filter loaded: model '%s'.", settings.privacy_filter_model)
        except Exception as ex:  # pragma: no cover - depends on model availability
            LOGGER.warning("Failed to load privacy-filter (%s) — detector disabled.", ex)
            self._enabled = False
            self._pipeline = None

    def detect(self, text: str) -> list[SpanInternal]:
        if not self._enabled or self._pipeline is None or not text:
            return []
        try:
            results = self._pipeline(text)
        except Exception as ex:  # pragma: no cover
            LOGGER.warning("privacy-filter inference failed: %s", ex)
            return []

        spans: list[SpanInternal] = []
        for item in results:
            label = str(item.get("entity_group", "")).lower()
            category = _PRIVACY_FILTER_TO_CATEGORY.get(label)
            if category is None:
                continue
            # Slice from the source text rather than trust the tokenizer's "word"
            # field — token-classification pipelines can return BPE artifacts
            # (e.g. "##lie", " ui") that, when fed to a substring-based PDF
            # redactor, end up redacting unrelated occurrences ("client" → "c█i██nt").
            # On top of that, expand the slice to the surrounding word so the
            # stop-list (next step) sees the full token: ``"undi"`` becomes
            # ``"Lundi"`` and gets rejected as a weekday rather than redacted.
            start = item.get("start")
            end = item.get("end")
            if isinstance(start, int) and isinstance(end, int) and end > start:
                word_start, word_end = _expand_to_word_boundaries(text, start, end)
                word = text[word_start:word_end].strip()
            else:
                word = str(item.get("word", "")).strip()
            if not word:
                continue
            if _is_stopword(word, category):
                continue
            spans.append(
                SpanInternal(
                    text=word,
                    category=category,
                    confidence=float(item.get("score", 0.0)),
                    source=DetectionSource.PRIVACY_FILTER,
                )
            )
        return spans
