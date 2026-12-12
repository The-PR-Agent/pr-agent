"""Resolve a captured Azure OIDC environment selector for a chat attempt."""

from __future__ import annotations

import json
import os
from asyncio import get_running_loop
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from threading import Lock
from time import monotonic
from weakref import ref

import httpx
from openai import APIError, APIStatusError, AuthenticationError, BadRequestError
from pydantic import SecretStr

_DEFAULT_AUTHORITY = "https://login.microsoftonline.com"
_DEFAULT_SCOPE = "https://cognitiveservices.azure.com/.default"
_ENV_SELECTOR = "oidc/env/"
_SDK_AUTH_TTL_SECONDS = 3600
_MAX_CACHED_TOKENS = 200


class _AzureTokenCache:
    def __init__(self):
        self._tokens: dict[Hashable, tuple[float, SecretStr]] = {}
        self._lock = Lock()

    def get(self, key: Hashable) -> str | None:
        with self._lock:
            entry = self._tokens.get(key)
            if entry is None:
                return None
            deadline, token = entry
            if monotonic() > deadline:
                del self._tokens[key]
                return None
            return token.get_secret_value()

    def set(self, key: Hashable, token: str, ttl: float) -> None:
        if not isfinite(ttl) or ttl <= 0:
            return
        with self._lock:
            if len(self._tokens) == _MAX_CACHED_TOKENS and key not in self._tokens:
                earliest = min(self._tokens, key=lambda cached_key: self._tokens[cached_key][0])
                del self._tokens[earliest]
            self._tokens[key] = (monotonic() + ttl, SecretStr(token))


_sdk_auth = _AzureTokenCache()
_exchange_tokens = _AzureTokenCache()


def _identity_digest(*parts: str | None) -> str:
    return sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, repr=False)
class AzureOIDCExchange:
    """Captured identity and authority, with the exchange timeout set on its own HTTP client."""

    client_id: str | None
    tenant_id: str | None
    authority: str | None
    scope: str | None
    http_client_factory: Callable[[], httpx.AsyncClient]

    async def resolve_for_sdk(self, selector: str, *, base_url: str, api_version: str, api_key: str) -> str:
        # The legacy SDK reuses its resolved auth before reading the live assertion.
        sdk_key = (ref(get_running_loop()), _identity_digest(
            base_url, api_version, api_key or None, selector,
            self.tenant_id, self.client_id, self.authority, self.scope,
        ))
        token = _sdk_auth.get(sdk_key)
        if token is None:
            token = await self.resolve(selector)
            _sdk_auth.set(sdk_key, token, _SDK_AUTH_TTL_SECONDS)
        return token

    async def resolve(self, selector: str) -> str:
        if not selector.startswith(_ENV_SELECTOR):
            raise ValueError("Azure chat supports an OIDC environment variable selector")
        if self.client_id is None or self.tenant_id is None:
            raise ValueError("Azure OIDC requires captured client and tenant identifiers")
        assertion = os.getenv(selector.removeprefix(_ENV_SELECTOR))
        if assertion is None:
            raise ValueError("Azure OIDC assertion is unavailable")

        authority = _DEFAULT_AUTHORITY if self.authority is None else self.authority
        scope = _DEFAULT_SCOPE if self.scope is None else self.scope
        # Entra tokens are reusable across SDK identities for the same assertion and effective scope.
        exchange_key = _identity_digest(authority, self.tenant_id, self.client_id, scope, assertion)
        token = _exchange_tokens.get(exchange_key)
        if token is None:
            token, ttl = await self._exchange(authority, scope, assertion)
            _exchange_tokens.set(exchange_key, token, ttl)
        return token

    async def _exchange(self, authority: str, scope: str, assertion: str) -> tuple[str, float]:
        request = httpx.Request("POST", f"{authority}/{self.tenant_id}/oauth2/v2.0/token")
        async with self.http_client_factory() as client:
            try:
                response = await client.post(request.url, follow_redirects=False, data={
                    "client_id": self.client_id,
                    "grant_type": "client_credentials",
                    "scope": scope,
                    "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                    "client_assertion": assertion,
                })
            except httpx.HTTPError:
                response = None

        # Do not retain the transport exception, whose request includes the assertion.
        if response is None:
            raise APIError("Azure OIDC token exchange failed", request=request, body=None)

        status_code = response.status_code
        if status_code == 200:
            try:
                payload = response.json()
            except ValueError:
                payload = None
            if isinstance(payload, dict) and payload.get("expires_in") is not None:
                token = payload.get("access_token")
                if isinstance(token, str) and token:
                    try:
                        return token, float(payload["expires_in"])
                    except (ValueError, TypeError, OverflowError):
                        # A successful exchange can still be used if its expiry cannot be cached.
                        return token, 0
            status_code = 422

        error_type = {401: AuthenticationError, 422: BadRequestError}.get(status_code, APIStatusError)
        raise error_type(
            "Azure OIDC token exchange failed",
            response=httpx.Response(status_code, request=request),
            body=None,
        )
