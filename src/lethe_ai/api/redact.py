"""POST /redact — detect PII and return the redacted document inline.

The response body is the binary file in its native format, with the response
headers carrying the metadata the Spring backend needs (page count, span count,
categories) to write the audit log and update the usage quota.
"""

from __future__ import annotations

from collections import Counter
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from starlette.concurrency import run_in_threadpool

from lethe_ai.exceptions import (
    EncryptedDocumentError,
    ExtractionError,
    RedactionError,
    UnsupportedFormatError,
)
from lethe_ai.models import FileKind
from lethe_ai.pipeline.runner import detect_and_redact
from lethe_ai.security import require_internal_token

from .admission import pipeline_slot
from .detect import _parse_options, _read_upload

router = APIRouter(tags=["pipeline"])


_MIME_BY_KIND: dict[FileKind, str] = {
    FileKind.PDF: "application/pdf",
    FileKind.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    FileKind.XLSX: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    FileKind.CSV: "text/csv; charset=utf-8",
}

_EXT_BY_KIND: dict[FileKind, str] = {
    FileKind.PDF: "pdf",
    FileKind.DOCX: "docx",
    FileKind.XLSX: "xlsx",
    FileKind.CSV: "csv",
}


@router.post("/redact", dependencies=[Depends(require_internal_token)])
async def redact(
    file: Annotated[UploadFile, File(...)],
    options: Annotated[str | None, Form()] = None,
) -> Response:
    data = await _read_upload(file)
    opts = _parse_options(options)
    try:
        # The pipeline is CPU-bound (spaCy/Presidio inference). Run it in a
        # worker thread so the event loop stays free to answer /health — a
        # blocking call here starves the liveness/readiness probes and gets the
        # pod SIGKILLed mid-request. pipeline_slot() bounds how many pipelines
        # run at once: beyond the limit we answer 503 + Retry-After (backpressure)
        # instead of letting requests pile up and hit the backend's 60s timeout.
        with pipeline_slot():
            result = await run_in_threadpool(
                detect_and_redact, data, file.filename, file.content_type, opts
            )
    except (UnsupportedFormatError, EncryptedDocumentError) as ex:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(ex)
        ) from ex
    except ExtractionError as ex:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ex)
        ) from ex
    except RedactionError as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(ex)
        ) from ex

    if result.redacted_bytes is None:
        # Should never happen — detect_and_redact always sets the bytes.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Redactor returned no bytes.",
        )

    counter: Counter[str] = Counter(s.category.value for s in result.spans)
    categories = ",".join(sorted(counter))

    out_filename = _suggest_filename(file.filename, result.file_kind)
    return Response(
        content=result.redacted_bytes,
        media_type=_MIME_BY_KIND[result.file_kind],
        headers={
            "Content-Disposition": _content_disposition(out_filename),
            "X-Lethe-Pages": str(result.pages),
            "X-Lethe-Spans": str(len(result.spans)),
            "X-Lethe-Categories": categories,
            "X-Lethe-Images": str(result.images_redacted),
            "X-Lethe-Duration-Ms": str(result.duration_ms),
        },
    )


def _suggest_filename(original: str | None, kind: FileKind) -> str:
    ext = _EXT_BY_KIND[kind]
    if not original:
        return f"redacted.{ext}"
    # Strip path component to avoid Content-Disposition injection.
    stem = original.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return f"redacted-{stem}"


def _content_disposition(filename: str) -> str:
    """Build a `Content-Disposition` header that is latin-1 safe.

    HTTP headers must be encodable as latin-1, so unicode filenames need RFC 5987
    syntax (``filename*=UTF-8''<percent-encoded>``) plus an ASCII fallback for
    legacy clients.
    """
    ascii_fallback = filename.encode("ascii", "replace").decode("ascii").replace("?", "_")
    quoted_utf8 = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quoted_utf8}"
