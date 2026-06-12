"""XLSX text extraction with openpyxl.

Counts one ``page`` per sheet so the billing unit aligns with how users perceive
the workbook.
"""

from __future__ import annotations

import io

from openpyxl import load_workbook

from lethe_ai.exceptions import ExtractionError

from .base import ExtractedDocument


def extract_xlsx(data: bytes) -> ExtractedDocument:
    try:
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as ex:
        raise ExtractionError(f"Not a valid XLSX: {ex}") from ex

    try:
        parts: list[str] = []
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                for value in row:
                    if value is None:
                        continue
                    parts.append(str(value))
        return ExtractedDocument(text="\n".join(parts), pages=len(wb.worksheets) or 1)
    finally:
        wb.close()
