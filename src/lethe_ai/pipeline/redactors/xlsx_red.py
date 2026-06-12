"""XLSX redaction with openpyxl.

Iterates every cell across every sheet. When the cell contains a span as a
substring, the substring is replaced by full-block characters of the same
length — cell formatting (font, fill, number format) is preserved because we
mutate ``cell.value`` only.

Image redaction swaps the targeted floating images for a black PNG while
keeping the original anchor (same cell, same display size), so the original
bytes never reach the output zip. ``LOGOS`` only targets images anchored in
the first rows of a sheet (title band); ``ALL`` targets every image.
"""

from __future__ import annotations

import io
from typing import Any

from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XlsxImage

from lethe_ai.exceptions import RedactionError
from lethe_ai.models import ImageRedaction, RedactMode, SpanInternal

from ._common import replace_all_occurrences
from ._images import BLACK_PNG, XLSX_LOGO_MAX_ANCHOR_ROW


def redact_xlsx(
    data: bytes,
    spans: list[SpanInternal],
    mode: RedactMode = RedactMode.BLACK,
    image_policy: ImageRedaction = ImageRedaction.NONE,
) -> tuple[bytes, int, int]:
    try:
        wb = load_workbook(io.BytesIO(data), data_only=False)
    except Exception as ex:
        raise RedactionError(f"Not a valid XLSX: {ex}") from ex

    total = 0
    images_redacted = 0
    try:
        for sheet in wb.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.value is None or not isinstance(cell.value, str):
                        continue
                    redacted, count = replace_all_occurrences(cell.value, spans, mode)
                    if count > 0:
                        cell.value = redacted
                        total += count
            images_redacted += _redact_images(sheet, image_policy)
        out = io.BytesIO()
        wb.save(out)
        return out.getvalue(), total, images_redacted
    finally:
        wb.close()


def _redact_images(sheet: Any, policy: ImageRedaction) -> int:
    # ``_images`` is openpyxl's storage for floating pictures; there is no
    # public accessor as of 3.1.
    images = list(getattr(sheet, "_images", None) or [])
    if policy is ImageRedaction.NONE or not images:
        return 0

    replaced = 0
    out_images = []
    for image in images:
        if policy is ImageRedaction.ALL or _is_probable_logo(image):
            black = XlsxImage(io.BytesIO(BLACK_PNG))
            # Reusing the anchor keeps cell position and display size (the
            # anchor extent wins over the pixel size of the PNG).
            black.anchor = image.anchor
            out_images.append(black)
            replaced += 1
        else:
            out_images.append(image)
    sheet._images = out_images
    return replaced


def _is_probable_logo(image: Any) -> bool:
    anchor_from = getattr(image.anchor, "_from", None)
    row = getattr(anchor_from, "row", None)
    return row is not None and row < XLSX_LOGO_MAX_ANCHOR_ROW
