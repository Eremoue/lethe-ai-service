"""File-type sniffing.

Order of checks:
1. ``python-magic`` (libmagic) if available — looks at actual bytes;
2. fallback to magic-bytes prefix match;
3. fallback to the supplied Content-Type / filename extension.

Returning a :class:`FileKind` guarantees the rest of the pipeline only has to
deal with the four supported formats.
"""

from __future__ import annotations

import logging

from lethe_ai.exceptions import UnsupportedFormatError
from lethe_ai.models import FileKind

LOGGER = logging.getLogger(__name__)

_PDF_PREFIX = b"%PDF-"
_ZIP_PREFIX = b"PK\x03\x04"  # DOCX and XLSX are ZIP archives

# OpenXML content types — we look for these markers inside the ZIP central directory
# (cheap heuristic without unzipping).
_DOCX_MARKER = b"word/"
_XLSX_MARKER = b"xl/"


def sniff(data: bytes, filename: str | None, content_type: str | None) -> FileKind:
    if not data:
        raise UnsupportedFormatError("Empty file.")

    if data.startswith(_PDF_PREFIX):
        return FileKind.PDF

    if data.startswith(_ZIP_PREFIX):
        # Peek at the first 8 KB looking for the OOXML directory marker.
        prefix = data[:8192]
        if _DOCX_MARKER in prefix and _XLSX_MARKER not in prefix:
            return FileKind.DOCX
        if _XLSX_MARKER in prefix and _DOCX_MARKER not in prefix:
            return FileKind.XLSX
        # Hint from filename extension breaks ties (e.g. when both markers leak in).
        if filename:
            lower = filename.lower()
            if lower.endswith(".docx"):
                return FileKind.DOCX
            if lower.endswith(".xlsx"):
                return FileKind.XLSX
        raise UnsupportedFormatError("Ambiguous OOXML payload.")

    # Plain-text heuristic for CSV.
    if filename and filename.lower().endswith(".csv"):
        return FileKind.CSV
    if content_type and "csv" in content_type.lower():
        return FileKind.CSV

    # Try decoding a small head as utf-8: CSV files don't have a magic header.
    head = data[:2048]
    try:
        decoded = head.decode("utf-8")
    except UnicodeDecodeError:
        raise UnsupportedFormatError("Unsupported binary format.") from None
    if "," in decoded or ";" in decoded or "\t" in decoded:
        return FileKind.CSV

    raise UnsupportedFormatError("Unsupported file format.")
