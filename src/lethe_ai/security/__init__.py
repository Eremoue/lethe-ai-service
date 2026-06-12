"""Internal HTTP authentication for the AI service."""

from .internal_token import require_internal_token

__all__ = ["require_internal_token"]
