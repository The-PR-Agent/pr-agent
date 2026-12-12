"""Count a prepared text input on Bedrock Runtime with a captured bearer token or static SigV4."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import BedrockSigV4Credentials

_INPUT_COUNT = TypeAdapter(int)
_HEADER_VALUE = re.compile(r"[a-zA-Z0-9._~+/-]+=*")
_NOVA_PRO = "amazon.nova-pro-v1:0"
_CLAUDE_SONNET_4_6 = "anthropic.claude-sonnet-4-6"


def _is_static_sigv4(credentials: BedrockSigV4Credentials | None, region: str) -> bool:
    if credentials is None:
        return False
    key, secret, token = credentials.access_key_id, credentials.secret_access_key, credentials.session_token
    return (
        credentials.region == region and isinstance(key, str) and isinstance(secret, str)
        and _HEADER_VALUE.fullmatch(key) is not None and bool(secret)
        and (not token or (isinstance(token, str) and _HEADER_VALUE.fullmatch(token) is not None))
    )


async def count_bedrock_input_tokens(
    model: str,
    text: str,
    *,
    region: str | None,
    auth_token: str | None,
    http_client_factory: Callable[[], httpx.AsyncClient],
    credentials: BedrockSigV4Credentials | None = None,
) -> int:
    """Count Nova Pro in us-west-2 with a bearer token or Claude Sonnet 4.6 in us-east-1 with SigV4.

    Runtime 400 and 404 stay local: the legacy Mantle fallback is excluded."""
    nova = model == _NOVA_PRO and region == "us-west-2"
    claude = model in (_CLAUDE_SONNET_4_6, f"us.{_CLAUDE_SONNET_4_6}") and region == "us-east-1"
    if not (nova or claude):
        raise ValueError("Bedrock CountTokens requires the prepared Nova Pro model in us-west-2 or Claude Sonnet 4.6 "
                         "in us-east-1")
    if claude:
        if auth_token is not None or not _is_static_sigv4(credentials, region):
            raise ValueError("Bedrock CountTokens requires only captured us-east-1 SigV4 credentials for Claude")
    elif credentials is not None or not auth_token or not _HEADER_VALUE.fullmatch(auth_token):
        raise ValueError("Bedrock CountTokens requires only a captured bearer token for Nova Pro")

    runtime_model = model.removeprefix("us.")
    endpoint = f"https://bedrock-runtime.{region}.amazonaws.com/model/{quote(runtime_model, safe='')}/count-tokens"
    payload = {"input": {"converse": {
        "messages": [{"role": "user", "content": [{"text": text}]}],
        "system": [{"text": "system"}],
    }}}
    content, headers = json.dumps(payload).encode(), {"Content-Type": "application/json"}
    if claude:
        # Only SigV4 needs botocore, so bearer counts stay independent of it.
        from botocore.awsrequest import AWSRequest

        from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import _sign_converse_request

        signed = AWSRequest(method="POST", url=endpoint, data=content, headers=headers)
        _sign_converse_request(signed, credentials)
        headers = dict(signed.headers)
    else:
        headers["Authorization"] = f"Bearer {auth_token}"
    # One signed request is reused, so a reconnect carries the same signature.
    request = httpx.Request(
        "POST", endpoint, content=content, headers=headers,
        # Runtime CountTokens fixes these phase timeouts. TokenHandler owns the whole-call timeout.
        extensions={"timeout": httpx.Timeout(30.0).as_dict()},
    )
    for attempt in range(2):
        async with http_client_factory() as client:
            if not isinstance(client, httpx.AsyncClient):
                raise ValueError("Bedrock CountTokens requires a request-owned HTTPX client")
            try:
                response = await client.send(request, auth=None, follow_redirects=False)
                if response.status_code != 200:
                    return 0
                body = response.json()
                return _INPUT_COUNT.validate_python(body.get("inputTokens", 0)) if isinstance(body, dict) else 0
            except httpx.ConnectError:
                # Legacy Runtime CountTokens opens one new connection before receiving a response.
                if not attempt:
                    continue
                return 0
            except (httpx.RequestError, OSError, ValueError):
                return 0
    return 0
