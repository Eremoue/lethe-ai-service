"""Common data types for extractors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedDocument:
    """Result of extracting plain text from a document.

    ``pages`` is the unit charged against the user's monthly quota:
    PDF pages, Word pages (approximated), Excel sheets, CSV files (1).
    """

    text: str
    pages: int
