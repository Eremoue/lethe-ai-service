"""PII detectors (regex_fr, presidio_fr, privacy_filter)."""

from .base import Detector
from .regex_fr import RegexFrDetector

__all__ = ["Detector", "RegexFrDetector"]
