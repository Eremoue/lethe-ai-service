"""Admission control: 503 + Retry-After when every pipeline slot is taken.

The pipeline is CPU-bound; instead of queueing (and tripping the backend's 60s
timeout), saturated requests must fail fast so the backend can retry with
backoff. See ``lethe_ai.api.admission``.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from lethe_ai.api import admission
from lethe_ai.settings import settings

from ..fixtures.synthetic import build_csv

INTERNAL_TOKEN = settings.internal_token


def _auth() -> dict[str, str]:
    return {"X-Internal-Token": INTERNAL_TOKEN}


def _csv_upload() -> dict[str, tuple[str, bytes, str]]:
    data = build_csv([["nom", "email"], ["Jean Dupont", "jean.dupont@example.fr"]])
    return {"file": ("clients.csv", data, "text/csv")}


def _drain_slots() -> int:
    """Take every available slot; returns how many were taken."""
    taken = 0
    while admission.try_acquire():
        taken += 1
    return taken


def test_redact_returns_503_with_retry_after_when_saturated(client: TestClient) -> None:
    taken = _drain_slots()
    try:
        response = client.post("/redact", files=_csv_upload(), headers=_auth())
        assert response.status_code == 503
        assert response.headers["Retry-After"] == str(settings.saturated_retry_after_seconds)
    finally:
        for _ in range(taken):
            admission.release()


def test_detect_returns_503_with_retry_after_when_saturated(client: TestClient) -> None:
    taken = _drain_slots()
    try:
        response = client.post("/detect", files=_csv_upload(), headers=_auth())
        assert response.status_code == 503
        assert response.headers["Retry-After"] == str(settings.saturated_retry_after_seconds)
    finally:
        for _ in range(taken):
            admission.release()


def test_redact_recovers_once_slots_are_released(client: TestClient) -> None:
    """Slots must be released after each request — sequential calls all pass."""
    for _ in range(2):
        response = client.post("/redact", files=_csv_upload(), headers=_auth())
        assert response.status_code == 200
