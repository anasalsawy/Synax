"""Who is calling.

This box keeps no accounts. Identity belongs to the host application, and two
kinds of caller are accepted:

1. The host itself, holding the shared service key (``x-service-secret`` ==
   PERSONA_API_KEY), naming the persona it already authenticated
   (``x-persona-id``).
2. An end user's own key (``Authorization: Bearer``), which the host resolves
   at ``POST {SAWII_RAILWAY_INTERNAL_URL}/internal/resolve_persona``,
   authenticated with GATEWAY_INTERNAL_SECRET. Answers are remembered for 60s.

Anything else is refused. There is no local fallback.
"""
from __future__ import annotations

import hmac
import os
import time

import httpx
from fastapi import HTTPException


class _KeyCache:
    """Short-lived memo of key -> persona id, so a busy caller does not cost one
    round trip per request and a revoked key stops working quickly."""

    def __init__(self, ttl_s: float = 60.0):
        self.ttl_s = ttl_s
        self._entries: dict[str, tuple[float, int]] = {}

    def get(self, key: str) -> int | None:
        hit = self._entries.get(key)
        if hit is None:
            return None
        at, persona_id = hit
        if time.monotonic() - at > self.ttl_s:
            self._entries.pop(key, None)
            return None
        return persona_id

    def put(self, key: str, persona_id: int) -> None:
        self._entries[key] = (time.monotonic(), persona_id)


_cache = _KeyCache()


def host_config() -> tuple[str, str] | None:
    """(base_url, secret) of the host's identity service, or None if unset."""
    url = os.environ.get("SAWII_RAILWAY_INTERNAL_URL", "").strip().rstrip("/")
    secret = os.environ.get("GATEWAY_INTERNAL_SECRET", "").strip()
    return (url, secret) if url and secret else None


async def resolve_key(persona_key: str) -> dict | None:
    """An end user's key -> {"id": persona_id} as the host resolves it; None
    when the host is not configured or does not know the key."""
    cached = _cache.get(persona_key)
    if cached is not None:
        return {"id": cached}
    config = host_config()
    if config is None:
        return None
    url, secret = config
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.post(f"{url}/internal/resolve_persona", json={"persona_key": persona_key},
                              headers={"x-internal-secret": secret})
    if r.status_code != 200:
        return None
    persona_id = r.json().get("persona_id")
    if persona_id is None:
        return None
    _cache.put(persona_key, persona_id)
    return {"id": persona_id}


async def resolve_persona(
    authorization: str | None, *, service_secret: str | None, service_persona_id: str | None,
) -> dict:
    """The persona a request acts for, or 401."""
    if service_secret and service_persona_id is not None:
        expected = os.environ.get("PERSONA_API_KEY", "").strip()
        if expected and hmac.compare_digest(service_secret.encode(), expected.encode()):
            try:
                return {"id": int(service_persona_id), "via_service": True}
            except (TypeError, ValueError):
                pass
        raise HTTPException(status_code=401, detail="bad service secret or persona id")
    key = (authorization or "").removeprefix("Bearer ").strip()
    persona = await resolve_key(key) if key else None
    if persona is None:
        raise HTTPException(status_code=401, detail="bad or missing bearer token")
    return persona
