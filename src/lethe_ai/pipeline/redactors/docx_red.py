"""DOCX redaction.

Walks paragraphs, table cells, headers and footers, replacing matches at the
run level. A span that straddles several runs in the same paragraph is fused
into the first run (and the trailing runs cleared) so cross-run matches are
still redacted; formatting on the first run is preserved.

Image redaction reroutes every targeted ``a:blip`` (and legacy VML
``v:imagedata``) to a black PNG part, then drops the relationship to the
original image part — an OPC part with no remaining relationship is not
serialized, so the original bytes are gone from the output zip while the
drawing keeps its extent (the reader sees a black box of the same size).
``LOGOS`` targets header/footer parts only (that is where letterhead logos
live by convention); ``ALL`` adds the document body.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE

from lethe_ai.exceptions import RedactionError
from lethe_ai.models import ImageRedaction, RedactMode, SpanInternal

from ._common import replace_all_occurrences
from ._images import BLACK_PNG

if TYPE_CHECKING:
    from docx.document import Document as DocumentObject
    from docx.parts.story import StoryPart
    from docx.text.paragraph import Paragraph

_NSMAP = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "v": "urn:schemas-microsoft-com:vml",
}
_RELS_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_R_EMBED = f"{{{_RELS_NS}}}embed"
_R_LINK = f"{{{_RELS_NS}}}link"
_R_ID = f"{{{_RELS_NS}}}id"


def redact_docx(
    data: bytes,
    spans: list[SpanInternal],
    mode: RedactMode = RedactMode.BLACK,
    image_policy: ImageRedaction = ImageRedaction.NONE,
) -> tuple[bytes, int, int]:
    try:
        doc = Document(io.BytesIO(data))
    except Exception as ex:
        raise RedactionError(f"Not a valid DOCX: {ex}") from ex

    # Keep the real SpanInternal list (with category) so the helper can pick the
    # right replacement per span when running in LABEL mode.
    targets = _deduplicate_spans(spans)
    total = 0

    for paragraph in doc.paragraphs:
        total += _redact_paragraph(paragraph, targets, mode)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    total += _redact_paragraph(paragraph, targets, mode)

    for section in doc.sections:
        if section.header is not None:
            for paragraph in section.header.paragraphs:
                total += _redact_paragraph(paragraph, targets, mode)
        if section.footer is not None:
            for paragraph in section.footer.paragraphs:
                total += _redact_paragraph(paragraph, targets, mode)

    _drop_package_thumbnail(doc)
    images_redacted = _redact_images(doc, image_policy)

    out = io.BytesIO()
    doc.save(out)
    return out.getvalue(), total, images_redacted


def _drop_package_thumbnail(doc: DocumentObject) -> None:
    """Always remove the OPC thumbnail (``/docProps/thumbnail.*``).

    Word stores a rendered preview of page 1 there — it would carry the
    original, un-redacted content into the output file, defeating the text
    redaction. Dropping the package relationship is enough: an unreferenced
    part is not serialized.
    """
    package = doc.part.package
    for rid, rel in list(package.rels.items()):
        if rel.reltype == RELATIONSHIP_TYPE.THUMBNAIL:
            del package.rels[rid]


def _redact_images(doc: DocumentObject, policy: ImageRedaction) -> int:
    if policy is ImageRedaction.NONE:
        return 0

    parts: list[StoryPart] = []
    seen_ids: set[int] = set()
    for section in doc.sections:
        for hdr_ftr in (section.header, section.footer):
            if hdr_ftr is not None and id(hdr_ftr.part) not in seen_ids:
                seen_ids.add(id(hdr_ftr.part))
                parts.append(hdr_ftr.part)
    if policy is ImageRedaction.ALL:
        parts.append(doc.part)

    count = sum(_blackout_part_images(part) for part in parts)
    if policy is ImageRedaction.ALL:
        count += _scrub_remaining_image_parts(doc)
    return count


def _scrub_remaining_image_parts(doc: DocumentObject) -> int:
    """Belt and braces for ``ALL``: destroy image parts the story walk missed.

    Images referenced from non-story parts (charts, SmartArt, themes) keep
    their part alive after the blip pass — overwrite the bytes in place so
    nothing original survives in the zip, even if the referencing part renders
    a broken picture afterwards (privacy wins over chart cosmetics).
    """
    scrubbed = 0
    for part in doc.part.package.iter_parts():
        if not part.content_type.startswith("image/"):
            continue
        if part.blob == BLACK_PNG:
            continue
        part._blob = BLACK_PNG  # python-docx has no public setter for part bytes
        scrubbed += 1
    return scrubbed


def _blackout_part_images(part: StoryPart) -> int:
    """Repoint every image reference of ``part`` to a black PNG.

    The black PNG is registered once per part (``get_or_add_image`` dedupes by
    content hash); the original parts lose their last relationship and vanish
    from the saved package.
    """
    blips = part.element.findall(".//a:blip", _NSMAP)
    vml_images = part.element.findall(".//v:imagedata", _NSMAP)
    if not blips and not vml_images:
        return 0

    black_rid, _ = part.get_or_add_image(io.BytesIO(BLACK_PNG))
    count = 0
    dropped_rids: set[str] = set()

    for blip in blips:
        old_rid = blip.get(_R_EMBED)
        if old_rid == black_rid:
            continue
        if old_rid:
            dropped_rids.add(old_rid)
        # Externally linked images: drop the link, embed the black PNG instead.
        if blip.get(_R_LINK) is not None:
            del blip.attrib[_R_LINK]
        blip.set(_R_EMBED, black_rid)
        count += 1

    for imagedata in vml_images:
        old_rid = imagedata.get(_R_ID)
        if old_rid == black_rid:
            continue
        if old_rid:
            dropped_rids.add(old_rid)
        imagedata.set(_R_ID, black_rid)
        count += 1

    for rid in dropped_rids:
        try:
            part.drop_rel(rid)
        except KeyError:
            pass
    return count


def _redact_paragraph(
    paragraph: Paragraph,
    targets: list[SpanInternal],
    mode: RedactMode,
) -> int:
    if not paragraph.runs or not targets:
        return 0
    full_text = paragraph.text
    if not any(t.text in full_text for t in targets):
        return 0
    redacted_text, count = replace_all_occurrences(full_text, targets, mode)
    if count == 0:
        return 0
    paragraph.runs[0].text = redacted_text
    for run in paragraph.runs[1:]:
        run.text = ""
    return count


def _deduplicate_spans(spans: list[SpanInternal]) -> list[SpanInternal]:
    """Keep one span per text value (longest text first so substrings don't shadow)."""
    seen: set[str] = set()
    ordered = sorted(spans, key=lambda s: len(s.text), reverse=True)
    out: list[SpanInternal] = []
    for span in ordered:
        if span.text and span.text not in seen:
            seen.add(span.text)
            out.append(span)
    return out
