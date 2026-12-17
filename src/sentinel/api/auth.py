"""API key authentication: every endpoint except /health needs the X-API-Key header.

The key lives in the environment (SENTINEL_API_KEY, from .env), never in code or Git.
Without a configured key the API refuses requests: a missing setting must never mean open.
"""

import os
import secrets
from typing import Annotated

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

API_KEY_ENV = "SENTINEL_API_KEY"
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(provided: Annotated[str | None, Security(api_key_header)] = None) -> None:
    """Let the request through only with the configured key."""
    expected = os.environ.get(API_KEY_ENV)
    if not expected:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail=f"{API_KEY_ENV} is not configured"
        )
    # compare_digest takes the same time for every wrong key, so timing reveals nothing.
    if provided is None or not secrets.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "APIKey"},
        )
