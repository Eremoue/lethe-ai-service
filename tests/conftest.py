"""Shared pytest fixtures."""

from __future__ import annotations

import builtins
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lethe_ai.main import app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def forbid_user_file_disk_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Zero-retention guard: fail if production code writes user file content to disk.

    Pytest, coverage and library internals are allowed (tmp_path, .pytest_cache, etc).
    """
    real_open = builtins.open
    allowed_substrings = (
        str(tmp_path),
        "/pytest",
        ".pytest_cache",
        "/.cache/",
        "/site-packages/",
        "/lib/python",
        "/proc/",
        "/sys/",
    )

    def guarded_open(file, mode="r", *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(mode, str) and any(flag in mode for flag in ("w", "a", "x", "+")):
            path_str = str(file)
            if not any(s in path_str for s in allowed_substrings):
                raise RuntimeError(f"Forbidden disk write in production code: {path_str}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)
