"""Runtime settings for the AI service."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Service configuration loaded from environment variables (prefix ``LETHE_``)."""

    model_config = SettingsConfigDict(env_prefix="LETHE_", env_file=".env", extra="ignore")

    internal_token: str = "dev-internal-token"

    # Detector toggles (set to False in CI to skip heavy model downloads).
    enable_regex_fr: bool = True
    enable_presidio: bool = False
    enable_privacy_filter: bool = False

    # Model identifiers (overridable for CI mocking).
    privacy_filter_model: str = "openai/privacy-filter"
    spacy_model: str = "fr_core_news_lg"

    # Limits.
    max_file_size_bytes: int = 50 * 1024 * 1024  # 50 MB
    min_confidence: float = 0.5
    enable_metrics: bool = True

    # Admission control — bound on concurrently running CPU-bound pipelines.
    # Beyond this, /detect and /redact answer 503 + Retry-After so the backend
    # retries instead of letting requests pile up and time out (see api/admission.py).
    max_concurrent_pipelines: int = 2
    saturated_retry_after_seconds: int = 5


settings = Settings()
