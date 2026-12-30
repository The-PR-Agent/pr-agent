"""Exchange captured Databricks service-principal credentials on their workspace origin."""

from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
import openai


@dataclass(frozen=True)
class DatabricksOAuth:
    client_id: str
    client_secret: str = field(repr=False)

    async def bearer_token(self, workspace: str, client_factory: Callable[[], httpx.AsyncClient]) -> str:
        token_url = urlsplit(workspace)._replace(path="/oidc/v1/token").geturl()
        safe_request = httpx.Request("POST", "/oidc/v1/token")
        try:
            async with client_factory() as client:
                client.headers = {}
                client.params = {}
                client.cookies = {}
                response = await client.post(
                    token_url, data={"grant_type": "client_credentials", "scope": "all-apis"},
                    auth=(self.client_id, self.client_secret), follow_redirects=False,
                )
        except httpx.HTTPError:
            raise openai.APIConnectionError(message="Databricks OAuth exchange failed", request=safe_request) from None
        if not response.is_success:
            raise openai.APIStatusError(
                "Databricks OAuth exchange failed", response=httpx.Response(response.status_code, request=safe_request),
                body=None,
            )
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            payload = None
        token = payload.get("access_token") if isinstance(payload, dict) else None
        if not isinstance(token, str) or not token or not all(33 <= ord(char) <= 126 for char in token):
            raise openai.APIError(
                "Databricks OAuth response did not contain a usable access token", safe_request, body=None,
            )
        return token
