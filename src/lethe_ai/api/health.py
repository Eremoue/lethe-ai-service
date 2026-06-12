"""Health endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from lethe_ai.pipeline.registry import registry

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", models_loaded=registry.loaded)
