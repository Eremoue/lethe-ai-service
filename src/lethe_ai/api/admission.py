"""Admission control for the CPU-bound pipeline endpoints.

The pipeline (spaCy/Presidio inference + redaction) is CPU-bound; the default
``run_in_threadpool`` pool accepts up to 40 concurrent calls, which on a 1-2 vCPU
pod only makes every request slower and piles documents up in memory (OOM risk).
Beyond ``settings.max_concurrent_pipelines`` in-flight pipelines we fail fast with
``503 + Retry-After`` — the backend retries with backoff instead of timing out.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException, status

from lethe_ai.settings import settings

_SLOTS = threading.BoundedSemaphore(settings.max_concurrent_pipelines)


def try_acquire() -> bool:
    """Reserve a pipeline slot without blocking. Returns False when saturated."""
    return _SLOTS.acquire(blocking=False)


def release() -> None:
    """Give a pipeline slot back (BoundedSemaphore raises on double-release)."""
    _SLOTS.release()


@contextmanager
def pipeline_slot() -> Iterator[None]:
    """Hold a pipeline slot for the duration of one pipeline run.

    Raises ``503 Service Unavailable`` with a ``Retry-After`` header when every
    slot is taken — callers must NOT queue, the whole point is backpressure.
    """
    if not try_acquire():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline at capacity, retry shortly.",
            headers={"Retry-After": str(settings.saturated_retry_after_seconds)},
        )
    try:
        yield
    finally:
        release()
