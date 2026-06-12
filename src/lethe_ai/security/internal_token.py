"""``X-Internal-Token`` header verification.

The AI service is reachable only from the Spring backend over a private ClusterIP.
This shared-secret header is the second line of defence in case of mis-configuration.
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from lethe_ai.settings import settings


def require_internal_token(
    x_internal_token: str | None = Header(default=None, alias="X-Internal-Token"),
) -> None:
    """FastAPI dependency that rejects requests without the matching shared secret.

    Comparison is constant-time to avoid timing side-channels.
    Returns 401 with no body — never leak whether the header was missing vs. wrong.
    """
    expected = settings.internal_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="server misconfigured",
        )
    if x_internal_token is None or not hmac.compare_digest(x_internal_token, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
