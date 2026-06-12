"""PDF redaction with PyMuPDF.

For every span text we ask PyMuPDF to find the rectangles where it appears
(``page.search_for``), draw a redaction annotation, then call
``apply_redactions`` which **deletes the underlying text from the content
stream** — not just an overlay. ``pdftotext`` on the output therefore returns
no PII trace.

Two modes are supported:

- ``BLACK`` (default) — opaque black rectangle is painted on top of the now-empty
  region.
- ``LABEL`` — the rectangle is filled white and the bracketed category label
  (``[NOM]``, ``[ADRESSE]``, …) is inserted in its place using PyMuPDF's
  ``insert_textbox``. The original text is still destroyed from the content
  stream by ``apply_redactions``; only the visible overlay differs.
"""

from __future__ import annotations

import io
from collections import defaultdict
from typing import Any

import fitz

from lethe_ai.exceptions import EncryptedDocumentError, RedactionError
from lethe_ai.models import ImageRedaction, RedactMode, SpanInternal

from ._common import effective_label
from ._images import (
    PDF_LOGO_BAND_MAX_AREA_RATIO,
    PDF_LOGO_BAND_RATIO,
    PDF_LOGO_RECURRENT_MAX_AREA_RATIO,
    PDF_LOGO_RECURRENT_MIN_PAGES,
    PDF_VECTOR_CLUSTER_GAP_PT,
    PDF_VECTOR_MAX_WIDTH_RATIO,
    PDF_VECTOR_MIN_DRAWINGS,
    PDF_VECTOR_MIN_STROKE_PT,
)


def redact_pdf(
    data: bytes,
    spans: list[SpanInternal],
    mode: RedactMode = RedactMode.BLACK,
    image_policy: ImageRedaction = ImageRedaction.NONE,
) -> tuple[bytes, int, int]:
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as ex:
        raise RedactionError(f"Not a valid PDF: {ex}") from ex

    try:
        if doc.is_encrypted:
            raise EncryptedDocumentError("Encrypted PDFs are not supported.")

        # We need to keep the span alongside the search text so that LABEL
        # mode can pick the right replacement (pseudonym or category label).
        # Longer text first so the substring overlaps don't shadow the long match.
        targets: list[SpanInternal] = _deduplicate_spans(spans)
        image_rects = _select_image_rects(doc, image_policy)
        vector_rects = _select_vector_logo_rects(doc, image_policy)

        applied = 0
        images_redacted = 0
        for page_index, page in enumerate(doc):
            # Collect (rect, label) before applying — we need the geometry to
            # write the label back after apply_redactions has wiped the area.
            redaction_targets: list[tuple[fitz.Rect, str]] = []
            for span in targets:
                for rect in page.search_for(span.text, quads=False):
                    fill = (0, 0, 0) if mode is RedactMode.BLACK else (1, 1, 1)
                    page.add_redact_annot(rect, fill=fill)
                    redaction_targets.append((rect, effective_label(span)))
                    applied += 1
            page.apply_redactions()

            # Image pass, separate from the text pass: PDF_REDACT_IMAGE_REMOVE
            # deletes the image instances under the rects from the content
            # stream (irreversible), while TEXT_NONE/LINE_ART_NONE leave any
            # text or vector art overlapping the rect untouched — text PII is
            # the text pass's job.
            page_image_rects = image_rects.get(page_index, [])
            for rect in page_image_rects:
                page.add_redact_annot(rect, fill=(0, 0, 0))
                images_redacted += 1
            if page_image_rects:
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_REMOVE,
                    graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                    text=fitz.PDF_REDACT_TEXT_NONE,
                )

            # Vector-logo pass: wordmarks drawn as paths (no raster image at
            # all). The covered line art is removed from the content stream;
            # text inside the cluster is removed too (a wordmark may mix paths
            # and real glyphs) — the cluster rect only spans the drawings, so
            # surrounding prose is untouched.
            page_vector_rects = vector_rects.get(page_index, [])
            for rect in page_vector_rects:
                page.add_redact_annot(rect, fill=(0, 0, 0))
                images_redacted += 1
            if page_vector_rects:
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_NONE,
                    graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                    text=fitz.PDF_REDACT_TEXT_REMOVE,
                )

            if mode is RedactMode.LABEL:
                # Nested targets ("AUVRAY" inside "AUVRAY SAS", a custom term
                # equal to a detected company) would stack labels on top of
                # each other: insert largest-first and skip any rect already
                # covered by an inserted one.
                inserted: list[fitz.Rect] = []
                for rect, label in sorted(redaction_targets, key=lambda t: -t[0].get_area()):
                    if any(prev.contains(rect) for prev in inserted):
                        continue
                    _insert_label(page, rect, label)
                    inserted.append(rect)

        out = io.BytesIO()
        doc.save(out, garbage=4, deflate=True, clean=True)
        return out.getvalue(), applied, images_redacted
    finally:
        doc.close()


def _select_image_rects(
    doc: fitz.Document,
    policy: ImageRedaction,
) -> dict[int, list[fitz.Rect]]:
    """Pick the image display rects to destroy, per page index.

    ``LOGOS`` keeps the rules deterministic (see ``_images``): an image is a
    probable logo when its content digest recurs across pages with a bounded
    footprint (letterhead), or when it sits in the top/bottom band of the page
    with a small footprint.
    """
    if policy is ImageRedaction.NONE:
        return {}

    infos_by_page: dict[int, list[dict[str, Any]]] = {}
    pages_by_digest: dict[bytes, set[int]] = defaultdict(set)
    for page_index, page in enumerate(doc):
        infos = page.get_image_info(hashes=True)
        infos_by_page[page_index] = infos
        for info in infos:
            pages_by_digest[info["digest"]].add(page_index)

    selected: dict[int, list[fitz.Rect]] = {}
    for page_index, infos in infos_by_page.items():
        page_rect = doc[page_index].rect
        rects: list[fitz.Rect] = []
        for info in infos:
            rect = fitz.Rect(info["bbox"])
            if rect.is_empty or rect.is_infinite:
                continue
            # An image with no visible footprint can't be a logo; ALL still
            # removes it (off-page bytes are a retention risk, not a visual).
            if policy is ImageRedaction.LOGOS and not rect.intersects(page_rect):
                continue
            recurrent_pages = len(pages_by_digest[info["digest"]])
            if policy is ImageRedaction.ALL or _is_probable_logo(rect, page_rect, recurrent_pages):
                rects.append(rect)
        if rects:
            selected[page_index] = rects
    return selected


def _select_vector_logo_rects(
    doc: fitz.Document,
    policy: ImageRedaction,
) -> dict[int, list[fitz.Rect]]:
    """Detect vector logos: tight clusters of drawings in the page bands.

    Many corporate logos (Scaleway, most modern wordmarks) carry no raster
    image at all — the icon and the lettering are vector paths. Heuristic:
    take the non-hairline drawings whose center sits in the top/bottom band,
    cluster them by proximity, and keep small clusters of several shapes
    (header bars and lone separators are filtered out).
    """
    if policy is ImageRedaction.NONE:
        return {}

    selected: dict[int, list[fitz.Rect]] = {}
    for page_index, page in enumerate(doc):
        page_rect = page.rect
        band = page_rect.height * PDF_LOGO_BAND_RATIO
        candidates: list[fitz.Rect] = []
        for drawing in page.get_drawings():
            rect = fitz.Rect(drawing["rect"])
            if rect.is_empty or rect.is_infinite:
                continue
            # Hairlines are decorative rules/table borders, not logo strokes.
            if rect.width < PDF_VECTOR_MIN_STROKE_PT or rect.height < PDF_VECTOR_MIN_STROKE_PT:
                continue
            center_y = (rect.y0 + rect.y1) / 2
            if center_y <= page_rect.y0 + band or center_y >= page_rect.y1 - band:
                candidates.append(rect)

        rects: list[fitz.Rect] = []
        for cluster in _cluster_rects(candidates, PDF_VECTOR_CLUSTER_GAP_PT):
            if len(cluster) < PDF_VECTOR_MIN_DRAWINGS:
                continue
            union = fitz.Rect(cluster[0])
            for rect in cluster[1:]:
                union |= rect
            if union.width / max(page_rect.width, 1.0) > PDF_VECTOR_MAX_WIDTH_RATIO:
                continue
            area_ratio = (union.width * union.height) / max(page_rect.width * page_rect.height, 1.0)
            if area_ratio <= PDF_LOGO_BAND_MAX_AREA_RATIO:
                # REMOVE_IF_COVERED requires strict coverage: a drawing whose
                # bounds equal the union's edge survives. Inflate slightly.
                rects.append(
                    fitz.Rect(union.x0 - 2.0, union.y0 - 2.0, union.x1 + 2.0, union.y1 + 2.0)
                )
        if rects:
            selected[page_index] = rects
    return selected


def _cluster_rects(rects: list[fitz.Rect], gap: float) -> list[list[fitz.Rect]]:
    """Group rects whose expanded bounds touch, merging until stable."""
    clusters: list[list[fitz.Rect]] = [[r] for r in rects]
    merged = True
    while merged:
        merged = False
        out: list[list[fitz.Rect]] = []
        for cluster in clusters:
            union = fitz.Rect(cluster[0])
            for rect in cluster[1:]:
                union |= rect
            expanded = fitz.Rect(union.x0 - gap, union.y0 - gap, union.x1 + gap, union.y1 + gap)
            target = None
            for existing in out:
                existing_union = fitz.Rect(existing[0])
                for rect in existing[1:]:
                    existing_union |= rect
                if expanded.intersects(existing_union):
                    target = existing
                    break
            if target is not None:
                target.extend(cluster)
                merged = True
            else:
                out.append(list(cluster))
        clusters = out
    return clusters


def _is_probable_logo(rect: fitz.Rect, page_rect: fitz.Rect, recurrent_pages: int) -> bool:
    page_area = max(page_rect.width * page_rect.height, 1.0)
    area_ratio = (rect.width * rect.height) / page_area

    if (
        recurrent_pages >= PDF_LOGO_RECURRENT_MIN_PAGES
        and area_ratio <= PDF_LOGO_RECURRENT_MAX_AREA_RATIO
    ):
        return True

    center_y = (rect.y0 + rect.y1) / 2
    band = page_rect.height * PDF_LOGO_BAND_RATIO
    in_band = bool(center_y <= page_rect.y0 + band or center_y >= page_rect.y1 - band)
    return in_band and area_ratio <= PDF_LOGO_BAND_MAX_AREA_RATIO


def _deduplicate_spans(spans: list[SpanInternal]) -> list[SpanInternal]:
    seen: set[str] = set()
    ordered = sorted(spans, key=lambda s: len(s.text), reverse=True)
    out: list[SpanInternal] = []
    for span in ordered:
        if span.text and span.text not in seen:
            seen.add(span.text)
            out.append(span)
    return out


def _insert_label(page: fitz.Page, rect: fitz.Rect, label: str) -> None:
    """Write ``label`` inside the cleared rectangle.

    Font size is derived from the rect height and reduced if the label would
    overflow the available width. ``insert_textbox`` silently clips overflow,
    which is acceptable for our purpose (the original PII is already gone).
    """
    height = rect.height
    if height <= 0:
        return
    # ``insert_textbox`` renders NOTHING (negative return) when the text does
    # not fit the box — vertically (line height) or horizontally (its usable
    # width is smaller than the rect). Geometry guesses proved unreliable, so
    # iterate on the actual return code: a failed attempt paints nothing, and
    # we shrink until the label renders (floor 4pt — below that, no label is
    # the lesser evil; the PII itself is already destroyed).
    # Use a small bottom margin so descenders are not clipped.
    box = fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y1 + 1.0)
    fontsize = max(4.0, min(height * 0.85, 14.0))
    while fontsize >= 4.0:
        leftover = page.insert_textbox(
            box,
            label,
            fontsize=fontsize,
            fontname="helv",
            color=(0, 0, 0),
            align=fitz.TEXT_ALIGN_LEFT,
            render_mode=0,
            overlay=True,
            lineheight=1.0,
        )
        if leftover >= 0:
            return
        fontsize -= 0.5
