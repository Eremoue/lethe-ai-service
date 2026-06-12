"""PDF text extraction with PyMuPDF (fitz)."""

from __future__ import annotations

import io

import fitz

from lethe_ai.exceptions import EncryptedDocumentError, ExtractionError

from .base import ExtractedDocument


def extract_pdf(data: bytes) -> ExtractedDocument:
    """Read a PDF byte stream entirely in memory and return its concatenated text.

    Encrypted PDFs are rejected — OCR is out of scope for the MVP.
    """
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as ex:
        raise ExtractionError(f"Not a valid PDF: {ex}") from ex

    try:
        if doc.is_encrypted:
            raise EncryptedDocumentError("Encrypted PDFs are not supported.")

        chunks: list[str] = []
        for page in doc:
            chunks.append(page.get_text("text"))
        return ExtractedDocument(text="\n".join(chunks), pages=doc.page_count)
    finally:
        doc.close()
        _ = io.BytesIO  # keep import referenced; the function is pure
