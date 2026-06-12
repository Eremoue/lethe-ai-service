"""POST /detect — run the detection pipeline without modifying the document.

Returns JSON spans with the SHA-256 of each detected cleartext (never the
cleartext itself) so the caller can audit the detector behaviour without
re-introducing PII into logs.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from lethe_ai.exceptions import (
    EncryptedDocumentError,
    ExtractionError,
    UnsupportedFormatError,
)
from lethe_ai.models import DetectResult, RedactOptions, SpanHash
from lethe_ai.pipeline.runner import detect_only
from lethe_ai.security import require_internal_token
from lethe_ai.settings import settings

from .admission import pipeline_slot

router = APIRouter(tags=["pipeline"])


@router.post("/detect", response_model=DetectResult, dependencies=[Depends(require_internal_token)])
async def detect(
    file: Annotated[UploadFile, File(...)],
    options: Annotated[str | None, Form()] = None,
) -> DetectResult:
    data = await _read_upload(file)
    opts = _parse_options(options)
    try:
        # CPU-bound pipeline — keep it off the event loop (see /redact for why).
        # pipeline_slot() applies the same backpressure as /redact (503 + Retry-After).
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

    counter: Counter[str] = Counter()
    hashed_spans: list[SpanHash] = []
    for span in result.spans:
        text_sha256 = hashlib.sha256(span.text.encode("utf-8")).hexdigest()
        hashed_spans.append(
            SpanHash(
                text_sha256=text_sha256,
                category=span.category,
                confidence=span.confidence,
                source=span.source,
            )
        )
        counter[span.category.value] += 1

    return DetectResult(
        pages=result.pages,
        spans=hashed_spans,
        categories_count={k: counter[k.value] for k in {s.category for s in hashed_spans}},
    )


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if len(data) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_file_size_bytes} bytes.",
        )
    return data


def _parse_options(raw: str | None) -> RedactOptions:
    if not raw:
        return RedactOptions()
    try:
        parsed = json.loads(raw)
        return RedactOptions.model_validate(parsed)
    except json.JSONDecodeError as ex:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid options JSON: {ex}",
        ) from ex
    except ValidationError as ex:
        # Never echo input values back: options may carry custom_terms (PII by
        # definition) and the detail string ends up in the backend's logs.
        # Field paths and error types are enough to debug.
        summary = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['type']}" for err in ex.errors()
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid options: {summary}",
        ) from ex
