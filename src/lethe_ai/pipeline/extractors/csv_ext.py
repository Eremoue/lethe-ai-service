"""CSV text extraction.

Uses the stdlib ``csv`` module rather than pandas to avoid loading 60 MB of
dependencies for what is fundamentally a stream of strings.
"""

from __future__ import annotations

import csv
import io

from lethe_ai.exceptions import ExtractionError

from .base import ExtractedDocument


def extract_csv(data: bytes) -> ExtractedDocument:
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception as ex:
        raise ExtractionError(f"Not a valid CSV: {ex}") from ex

    parts: list[str] = []
    reader = csv.reader(io.StringIO(text))
    for row in reader:
        for cell in row:
            if cell:
                parts.append(cell)
    return ExtractedDocument(text="\n".join(parts), pages=1)
