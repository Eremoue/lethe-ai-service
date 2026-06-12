"""DOCX text extraction with python-docx.

Iterates paragraphs, table cells, headers and footers so PII located outside
the main body (e.g. a letterhead) is still detected.
"""

from __future__ import annotations

import io

from docx import Document

from lethe_ai.exceptions import ExtractionError

from .base import ExtractedDocument

# python-docx does not return a pagination count. We approximate with one page per
# ~3000 characters which matches the heuristic Word uses for plain text.
_CHARS_PER_PAGE = 3000


def extract_docx(data: bytes) -> ExtractedDocument:
    try:
        doc = Document(io.BytesIO(data))
    except Exception as ex:
        raise ExtractionError(f"Not a valid DOCX: {ex}") from ex

    parts: list[str] = []
    for paragraph in doc.paragraphs:
        parts.append(paragraph.text)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)

    for section in doc.sections:
        if section.header is not None:
            for paragraph in section.header.paragraphs:
                parts.append(paragraph.text)
        if section.footer is not None:
            for paragraph in section.footer.paragraphs:
                parts.append(paragraph.text)

    text = "\n".join(p for p in parts if p)
    pages = max(1, (len(text) // _CHARS_PER_PAGE) + (1 if len(text) % _CHARS_PER_PAGE else 0))
    return ExtractedDocument(text=text, pages=pages)
