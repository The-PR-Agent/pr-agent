"""Resolve a captured Azure OIDC environment selector for a cold chat attempt."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from openai import APIError, APIStatusError, AuthenticationError, BadRequestError

_DEFAULT_AUTHORITY = "https://login.microsoftonline.com"
_DEFAULT_SCOPE = "https://cognitiveservices.azure.com/.default"
_ENV_SELECTOR = "oidc/env/"


@dataclass(frozen=True, repr=False)
class AzureOIDCExchange:
    """Captured identity and authority, with the exchange timeout set on its own HTTP client."""

    client_id: str | None
    tenant_id: str | None
    authority: str | None
    scope: str | None
    http_client_factory: Callable[[], httpx.AsyncClient]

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
                    return token
            status_code = 422

        error_type = {401: AuthenticationError, 422: BadRequestError}.get(status_code, APIStatusError)
        raise error_type(
            "Azure OIDC token exchange failed",
            response=httpx.Response(status_code, request=request),
            body=None,
        )
