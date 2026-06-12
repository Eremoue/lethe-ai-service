"""FastAPI application entrypoint for the Lethe AI service.

Copyright (C) 2026 Kaizenic. Licensed under the GNU AGPL v3 (see LICENSE):
this service embeds PyMuPDF (AGPL-3.0); its corresponding source is published.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from lethe_ai.api.detect import router as detect_router
from lethe_ai.api.health import router as health_router
from lethe_ai.api.preview import router as preview_router
from lethe_ai.api.redact import router as redact_router
from lethe_ai.pipeline.registry import registry


def _configure_logging() -> None:
    """Single-line text logs on stdout. Never log file contents or PII values."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)s %(name)s - %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _configure_logging()
    logging.getLogger(__name__).info("Lethe AI service starting — loading detectors.")
    registry.load_all()
    yield
    logging.getLogger(__name__).info("Lethe AI service shutting down.")


app = FastAPI(
    title="Lethe AI service",
    description="Document anonymization pipeline (FR-first).",
    version="0.0.1",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(detect_router)
app.include_router(preview_router)
app.include_router(redact_router)
