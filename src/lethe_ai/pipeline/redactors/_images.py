"""Shared material for image redaction across the format redactors.

The logo heuristics are deliberately deterministic (no ML): they must be
explainable to a customer and reproducible in tests. Thresholds below are
shared so the PDF/DOCX/XLSX redactors stay consistent.

- PDF — an image is a probable logo when it recurs on several pages (same
  content digest, letterhead pattern) with a bounded footprint, or when it
  sits in the top/bottom page band with a small footprint.
- DOCX — any image referenced from a header or footer part is a logo by
  convention; body images are only touched by the ``ALL`` policy.
- XLSX — an image anchored in the first rows of a sheet (title band) is a
  probable logo.
"""

from __future__ import annotations

import base64

# Minimal valid 8x8 opaque black PNG used as the destructive replacement for
# DOCX/XLSX images (the drawing/anchor keeps the original display size, so the
# reader sees a black box where the image was). PDF paints its own black fill.
BLACK_PNG: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAA"
    "DElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"
)

# PDF: vertical fraction of the page height considered the header/footer band.
PDF_LOGO_BAND_RATIO = 0.20
# PDF: max area fraction for a band image to qualify as a logo.
PDF_LOGO_BAND_MAX_AREA_RATIO = 0.15
# PDF: min number of pages a digest must appear on to count as recurrent.
PDF_LOGO_RECURRENT_MIN_PAGES = 2
# PDF: max area fraction for a recurrent image (a full-page scan background
# repeated on every page must not be wiped).
PDF_LOGO_RECURRENT_MAX_AREA_RATIO = 0.35

# XLSX: an image anchored above this 0-based row is in the sheet title band.
XLSX_LOGO_MAX_ANCHOR_ROW = 6

# PDF vector logos: a wordmark drawn as paths (Scaleway-style) is a tight
# cluster of filled drawings in the page band. Hairlines below this size are
# decorative rules, not logo strokes.
PDF_VECTOR_MIN_STROKE_PT = 2.0
# Minimum drawings per cluster — a lone shape is a bullet or separator.
PDF_VECTOR_MIN_DRAWINGS = 3
# Clusters wider than this fraction of the page are header bars, not logos.
PDF_VECTOR_MAX_WIDTH_RATIO = 0.5
# Two drawings closer than this gap (pt) belong to the same cluster.
PDF_VECTOR_CLUSTER_GAP_PT = 8.0
