"""Count a prepared text input on Bedrock Runtime with a captured bearer token."""

import json
import re
from collections.abc import Callable
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter

_INPUT_COUNT = TypeAdapter(int)


async def count_bedrock_input_tokens(
    model: str,
    text: str,
    *,
    region: str | None,
    auth_token: str | None,
    http_client_factory: Callable[[], httpx.AsyncClient],
) -> int:
    """Count the verified Nova Pro foundation model in us-west-2."""
    if model != "amazon.nova-pro-v1:0" or region != "us-west-2":
        raise ValueError("Bedrock CountTokens requires the prepared Nova Pro model in us-west-2")
    if not auth_token or not re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", auth_token):
        raise ValueError("Bedrock CountTokens requires a captured bearer token")

    endpoint = f"https://bedrock-runtime.{region}.amazonaws.com/model/{quote(model, safe='')}/count-tokens"
    payload = {"input": {"converse": {
        "messages": [{"role": "user", "content": [{"text": text}]}],
        "system": [{"text": "system"}],
    }}}
    request = httpx.Request(
        "POST", endpoint, content=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {auth_token}", "Content-Type": "application/json"},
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
