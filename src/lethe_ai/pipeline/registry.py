"""Detector registry — singleton built at FastAPI startup.

Holds the regex, Presidio and privacy-filter detector instances and exposes
them as a single list. ``load_all`` is called from the lifespan; ``detectors``
is consumed by the runner.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from lethe_ai.settings import settings

from .detectors.presidio_fr import PresidioFrDetector
from .detectors.privacy_filter import PrivacyFilterDetector
from .detectors.regex_fr import RegexFrDetector

if TYPE_CHECKING:
    from .detectors.base import Detector

LOGGER = logging.getLogger(__name__)


class DetectorRegistry:
    def __init__(self) -> None:
        self._detectors: list[Detector] = []
        self._loaded = False

    def load_all(self) -> None:
        if self._loaded:
            return
        if settings.enable_regex_fr:
            self._detectors.append(RegexFrDetector())
        if settings.enable_presidio:
            presidio = PresidioFrDetector()
            presidio.load()
            self._detectors.append(presidio)
        if settings.enable_privacy_filter:
            privacy = PrivacyFilterDetector()
            privacy.load()
            self._detectors.append(privacy)
        self._loaded = True
        LOGGER.info("Detector registry loaded: %s", [d.name for d in self._detectors])

    @property
    def detectors(self) -> list[Detector]:
        return list(self._detectors)

    @property
    def loaded(self) -> bool:
        return self._loaded


registry = DetectorRegistry()
