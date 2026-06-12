"""POST /preview — the human review step before /redact.

Returns the distinct detected values in CLEARTEXT, grouped for the review
table (value, category, occurrences, confidence). This is the one route that
ships detected values back: they only ever travel to the authenticated owner
of the uploaded document, through the Spring backend. Nothing is logged,
nothing is persisted — the client re-uploads the file for the final /redact
call, so no state survives between the two steps (zero-retention).
"""

from __future__ import annotations

import re
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from lethe_ai.exceptions import (
    EncryptedDocumentError,
    ExtractionError,
    UnsupportedFormatError,
)
from lethe_ai.models import DetectedValue, PiiCategory, PreviewResult, SpanInternal
from lethe_ai.pipeline.runner import detect_only
from lethe_ai.security import require_internal_token

from .admission import pipeline_slot
from .detect import _parse_options, _read_upload

router = APIRouter(tags=["pipeline"])


@router.post(
    "/preview", response_model=PreviewResult, dependencies=[Depends(require_internal_token)]
)
async def preview(
    file: Annotated[UploadFile, File(...)],
    options: Annotated[str | None, Form()] = None,
) -> PreviewResult:
    data = await _read_upload(file)
    opts = _parse_options(options)
    try:
        with pipeline_slot():
            result = await run_in_threadpool(
                detect_only, data, file.filename, file.content_type, opts
            )
    except (UnsupportedFormatError, EncryptedDocumentError) as ex:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(ex)
        ) from ex
    except ExtractionError as ex:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ex)
        ) from ex

    return PreviewResult(
        pages=result.pages,
        values=_group_values(result.spans, result.extracted_text),
    )


def _group_values(spans: list[SpanInternal], text: str) -> list[DetectedValue]:
    """One review row per distinct (value, category), with occurrence counts.

    Occurrences are counted case-insensitively on the extracted text so the
    user sees the real blast radius of unchecking a row ("as well x16").
    """
    folded = text.casefold()
    grouped: dict[tuple[str, PiiCategory], DetectedValue] = {}
    for span in spans:
        key = (span.text.casefold(), span.category)
        existing = grouped.get(key)
        if existing is not None:
            if span.confidence > existing.confidence:
                grouped[key] = existing.model_copy(update={"confidence": span.confidence})
            continue
        occurrences = len(re.findall(re.escape(span.text.casefold()), folded)) or 1
        grouped[key] = DetectedValue(
            value=span.text,
            category=span.category,
            occurrences=occurrences,
            confidence=span.confidence,
        )
    return sorted(
        grouped.values(),
        key=lambda v: (v.category.value, -v.occurrences, v.value.casefold()),
    )
