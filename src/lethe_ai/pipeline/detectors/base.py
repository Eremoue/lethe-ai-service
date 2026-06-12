"""Detector protocol."""

from __future__ import annotations

from typing import Protocol

from lethe_ai.models import SpanInternal


class Detector(Protocol):
    """Stateless detector: takes a text blob and returns the PII spans it found."""

    name: str

    def detect(self, text: str) -> list[SpanInternal]: ...
