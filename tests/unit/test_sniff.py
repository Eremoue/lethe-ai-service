"""File sniffing."""

from __future__ import annotations

import io

import fitz  # type: ignore[import-untyped]
import pytest
from docx import Document  # type: ignore[import-untyped]
from openpyxl import Workbook

from lethe_ai.exceptions import UnsupportedFormatError
from lethe_ai.models import FileKind
from lethe_ai.pipeline.sniff import sniff


def _pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello")
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    return out.getvalue()


def _docx_bytes() -> bytes:
    doc = Document()
    doc.add_paragraph("Hello")
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def _xlsx_bytes() -> bytes:
    wb = Workbook()
    wb.active["A1"] = "Hello"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def test_sniff_pdf():
    assert sniff(_pdf_bytes(), "file.pdf", "application/pdf") == FileKind.PDF


def test_sniff_docx_via_marker():
    assert sniff(_docx_bytes(), "file.docx", None) == FileKind.DOCX


def test_sniff_xlsx_via_marker():
    assert sniff(_xlsx_bytes(), "file.xlsx", None) == FileKind.XLSX


def test_sniff_csv_by_extension():
    assert sniff(b"name,email\nAlice,a@x.fr\n", "data.csv", None) == FileKind.CSV


def test_sniff_csv_by_heuristic():
    assert sniff(b"col1;col2\n1;2\n", None, None) == FileKind.CSV


def test_sniff_empty_raises():
    with pytest.raises(UnsupportedFormatError):
        sniff(b"", "x.txt", None)


def test_sniff_unsupported_binary():
    with pytest.raises(UnsupportedFormatError):
        sniff(b"\x00\x01\x02\x03 not text", None, None)
