"""Count plain text with the Gemini Developer and Vertex AI APIs."""

import math
import re
from collections.abc import Callable
from urllib.parse import urlsplit

import httpx


async def count_gemini_input_tokens(
    model: str,
    text: str,
    *,
    base_url: str,
    api_key: str,
    timeout: float,
    http_client_factory: Callable[[], httpx.AsyncClient],
) -> int:
    """Count one captured system and user prompt, returning zero on provider failure."""
    base_url = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    origin = urlsplit(base_url)
    if (
        not api_key.strip() or origin.scheme not in ("http", "https") or not origin.hostname
        or origin.username is not None or origin.query or origin.fragment
        or not re.fullmatch(r"[a-zA-Z0-9_.-]+", model)
    ):
        raise ValueError("Gemini CountTokens requires a resolved endpoint, model name, and API key")

    endpoint = f"{base_url}/v1beta/models/{model}:countTokens"
    payload = {"generateContentRequest": {"model": f"models/{model}", **_plain_text_contents(text)}}
    return await _count_google_input_tokens(
        endpoint, payload, {"x-goog-api-key": api_key}, timeout, http_client_factory,
    )


async def count_vertex_input_tokens(
    model: str,
    text: str,
    *,
    project: str | None,
    location: str | None,
    auth_token: str | None,
    timeout: float,
    http_client_factory: Callable[[], httpx.AsyncClient],
) -> int:
    """Count prepared Google publisher text at the resolved Vertex resource location."""
    if not re.fullmatch(r"(?:gemini-[a-zA-Z0-9_.-]+|(?:chat|text)-bison(?:@[0-9]+)?)", model) or not (
        project and re.fullmatch(r"[a-zA-Z0-9_-]+", project)
        and location and re.fullmatch(r"[a-z][a-z0-9-]*", location)
        and auth_token and re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", auth_token)
    ):
        raise ValueError("Vertex CountTokens requires a resolved Google model, project, location, and bearer token")

    if location == "global":
        host = "aiplatform.googleapis.com"
    elif "-" in location:
        host = f"{location}-aiplatform.googleapis.com"
    else:
        host = f"aiplatform.{location}.rep.googleapis.com"
    endpoint = (
        f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:countTokens"
    )
    return await _count_google_input_tokens(
        endpoint, _plain_text_contents(text), {"Authorization": f"Bearer {auth_token}"}, timeout, http_client_factory,
    )


def _plain_text_contents(text: str) -> dict:
    return {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "systemInstruction": {"parts": [{"text": "system"}]},
    }


async def _count_google_input_tokens(
    endpoint: str,
    payload: dict,
    headers: dict[str, str],
    timeout: float,
    http_client_factory: Callable[[], httpx.AsyncClient],
) -> int:
    for attempt in range(2):
        async with http_client_factory() as client:
            if not isinstance(client, httpx.AsyncClient):
                raise ValueError("Google CountTokens requires a request-owned HTTPX client")
            request = httpx.Request(
                "POST", endpoint, json=payload, headers=headers,
                extensions={"timeout": httpx.Timeout(timeout, connect=5).as_dict()},
            )
            try:
                response = await client.send(request, auth=None, follow_redirects=False)
                if not response.is_success:
                    return 0
                data = response.json()
            except httpx.ConnectError:
                # The legacy count opens one new connection before it receives a response.
                if not attempt:
                    continue
                return 0
            except (httpx.RequestError, OSError, ValueError):
                return 0

            if not isinstance(data, dict):
                return 0
            tokenizer = data.get("tokenizer_used", "")
            if not isinstance(tokenizer, str) or tokenizer == "local_tokenizer":
                return 0
            count = data.get("totalTokens")
            if type(count) is float and math.isfinite(count) and count.is_integer():
                count = int(count)
            return count if type(count) is int and count > 0 else 0
    return 0
