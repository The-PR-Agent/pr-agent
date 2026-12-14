"""Run one prepared native Anthropic Messages attempt."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from contextlib import aclosing
from functools import partial
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds
from pr_agent.algo.ai_handlers.providers.anthropic_messages_cost import estimate_anthropic_messages_cost
from pr_agent.log import get_logger

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic
    from httpx2 import AsyncClient, Response
    from langchain_core.messages import UsageMetadata

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
    from pr_agent.telemetry.attempt_tracing import AttemptTracing

_DEFAULT_MAX_TOKENS = 128_000
_MESSAGES_VERSION = "2023-06-01"
_TOKEN_COUNTING_BETA = "token-counting-2024-11-01"
_MAX_CACHE_BLOCKS = 4
_STATUS_ERRORS = {
    400: BadRequestError,
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: NotFoundError,
    429: RateLimitError,
    500: InternalServerError,
    529: InternalServerError,
}


def _cache_targets(point: dict, messages: list[dict]) -> Iterable[int]:
    index = point.get("index")
    if isinstance(index, str):
        try:
            index = int(index)
        except ValueError:
            index = None
    if index is None:
        role = point.get("role")
        if role is None:
            return ()
        return (idx for idx, message in enumerate(messages) if message.get("role") == role)

    original_index = index
    if index < 0:
        index += len(messages)
    if 0 <= index < len(messages):
        return (index,)
    get_logger().warning(f"Anthropic cache point index {original_index} is outside {len(messages)} messages")
    return ()


def _insert_cache_points(messages: list[dict], points: list[object]) -> None:
    """Mark text blocks in configuration order, retaining any prepared marks."""
    marked = [
        sum(block.get("cache_control") is not None for block in message["content"]) for message in messages
    ]
    used = sum(marked)
    for point in points:
        if used >= _MAX_CACHE_BLOCKS:
            return
        if not isinstance(point, dict) or point.get("location") != "message":
            continue
        control = point.get("control") or {"type": "ephemeral"}
        for index in _cache_targets(point, messages):
            if used >= _MAX_CACHE_BLOCKS:
                return
            if marked[index]:
                continue
            blocks = messages[index]["content"]
            messages[index]["content"] = [*blocks[:-1], {**blocks[-1], "cache_control": control}]
            marked[index] = 1
            used += 1


def _build_owned_client(
    *, base_url: str, api_key: str, auth_token: str | None, timeout: float | None,
    extra_headers: Mapping[str, str] | None, http_client: AsyncClient,
) -> AsyncAnthropic:
    import anthropic

    sdk = anthropic.AsyncAnthropic(
        base_url=base_url, api_key=api_key or None, auth_token=None if api_key else auth_token,
        webhook_key="", timeout=timeout, max_retries=0, http_client=http_client,
        open_telemetry={"propagation": False, "traces": False},
    )
    headers: dict[str, str | anthropic.Omit] = {
        name.lower(): value for name, value in (extra_headers or {}).items()
    }
    headers.setdefault("anthropic-version", _MESSAGES_VERSION)
    if api_key:
        headers.setdefault("x-api-key", api_key)
        headers.setdefault("authorization", anthropic.Omit())
    # Explicit SDK defaults still inherit ANTHROPIC_CUSTOM_HEADERS at construction.
    sdk._custom_headers = headers
    return sdk


async def request_anthropic_input_count(
    model: str, patch: str, *, base_url: str, api_key: str, auth_token: str | None,
    timeout: float, http_client: AsyncClient,
) -> Response:
    """Send one direct Anthropic CountTokens request with captured static credentials."""
    if api_key.startswith("oidc/") or (not api_key and (not auth_token or auth_token.startswith("oidc/"))):
        raise ValueError("Anthropic CountTokens requires a captured API key or literal bearer")
    beta = _TOKEN_COUNTING_BETA
    if api_key.startswith("sk-ant-oat"):
        auth_token, api_key = api_key, ""
        beta = f"oauth-2025-04-20,{beta}"

    parts = urlsplit(base_url)
    if not parts.scheme or not parts.netloc:
        raise ValueError("Anthropic CountTokens requires a resolved base URL")
    path = parts.path.rstrip("/")
    while path.endswith(("/v1/messages", "/v1")):
        suffix = "/v1/messages" if path.endswith("/v1/messages") else "/v1"
        path = path.removesuffix(suffix).rstrip("/")
    count_base = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    sdk = _build_owned_client(
        base_url=count_base, api_key=api_key, auth_token=auth_token, timeout=timeout,
        http_client=http_client, extra_headers={"anthropic-beta": beta},
    )
    response = await sdk.messages.with_raw_response.count_tokens(**_input_count_body(model, patch))
    return response.http_response


def _input_count_body(model: str, patch: str) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": patch}], "system": "system"}


async def request_foundry_input_count(
    model: str, patch: str, *, base_url: str, api_key: str, auth_token: str | None,
    timeout: float, http_client_factory: Callable[[], httpx.AsyncClient],
) -> httpx.Response | None:
    """Send one prepared Foundry Claude count with the resource's captured credentials."""
    if "claude" not in model.lower() or not re.fullmatch(r"[a-zA-Z0-9_.-]+", model):
        raise ValueError("Foundry CountTokens requires a resolved Claude deployment")
    credential = api_key or auth_token
    if not credential or credential.startswith("oidc/") or not re.fullmatch(r"[!-~]+", credential):
        raise ValueError("Foundry CountTokens requires a captured API key or literal bearer")
    parts = urlsplit(base_url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None or parts.query or parts.fragment:
        raise ValueError("Foundry CountTokens requires a resolved HTTPS resource endpoint")

    path = parts.path.rstrip("/")
    if not path.endswith("/v1/messages"):
        if "/anthropic" not in path:
            path += "/anthropic"
        path += "/v1/messages"
    endpoint = urlunsplit((parts.scheme, parts.netloc, f"{path}/count_tokens", "", ""))
    headers = {"anthropic-version": _MESSAGES_VERSION, "anthropic-beta": _TOKEN_COUNTING_BETA}
    if api_key:
        headers.update({"x-api-key": api_key, "api-key": api_key})
    else:
        headers["Authorization"] = f"Bearer {credential}"
    for reconnect in (True, False):
        async with http_client_factory() as client:
            if not isinstance(client, httpx.AsyncClient):
                raise ValueError("Foundry CountTokens requires a request-owned HTTPX client")
            request = httpx.Request(
                "POST", endpoint, json=_input_count_body(model, patch), headers=headers,
                extensions={"timeout": httpx.Timeout(timeout).as_dict()},
            )
            try:
                return await client.send(request, auth=None, follow_redirects=False)
            except httpx.ConnectError:
                if not reconnect:
                    return None
            except (httpx.RequestError, OSError):
                return None
    return None


def _translate_sdk_error(error: BaseException) -> tuple[APIError, BaseException | None]:
    """Replace an SDK failure with a payload-free OpenAI error and transport cause."""
    import anthropic

    request = httpx.Request("POST", "/v1/messages")
    if isinstance(error, anthropic.APIStatusError):
        status = 500 if error.status_code < 400 else error.status_code
        if status in (408, 504):
            failure = APITimeoutError(request=request)
            failure.status_code = status
            return failure, None
        headers = error.response.headers
        response = httpx.Response(
            status, headers={"Retry-After": headers["retry-after"]} if retry_after_seconds(headers) else {},
            request=request,
        )
        error_type = _STATUS_ERRORS.get(status, BadRequestError if status < 500 else APIStatusError)
        message = "Anthropic Messages request failed"
        if status == 400 and "credit balance is too low" in error.message.lower():
            # Keep the review's existing actionable category without retaining the response.
            message += ": credit balance is too low"
        return error_type(message, response=response, body=None), None
    # The SDK client's transport errors reuse the httpx class names, so match them by name.
    cause = error.__cause__
    while cause is not None and "TransportError" not in {base.__name__ for base in type(cause).__mro__}:
        cause = cause.__cause__
    if cause is not None:
        kind = getattr(httpx, type(cause).__name__, None)
        kind = kind if isinstance(kind, type) and issubclass(kind, httpx.TransportError) else httpx.TransportError
        cause = kind("Anthropic Messages transport failed", request=request)
    timed_out = isinstance(error, anthropic.APITimeoutError)
    failure = (APITimeoutError if timed_out else APIConnectionError)(request=request)
    failure.status_code = 408 if timed_out else 500
    return failure, cause


async def complete_anthropic_messages(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    auth_token: str | None,
    extra_headers: Mapping[str, str] | None,
    http_client_factory: Callable[[], AsyncClient],
    tracing: AttemptTracing | None = None,
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Use the caller's async client and resolved credentials for plain text Messages."""
    import anthropic
    from langchain_anthropic import ChatAnthropic

    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt

    if route.provider != "anthropic" or route.transport_model != request.transport_model or not base_url:
        raise ValueError("Expected a resolved native Anthropic Messages route")
    if not request.messages:
        raise ValueError("Native Anthropic Messages requires a prepared text request")
    messages = []
    for message in request.messages:
        content = message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        elif message.get("role") != "system" or not isinstance(content, list) or not content or any(
            not isinstance(block, dict) or block.get("type") != "text"
            or not isinstance(block.get("text"), str) or block.keys() - {"type", "text", "cache_control"}
            for block in content
        ):
            raise ValueError("Native Anthropic Messages requires prepared text or system cache blocks")
        messages.append({**message, "content": content})
    if any(value is not None for value in (
        request.reasoning_effort, request.max_completion_tokens, request.seed, request.service_tier,
        request.extra_body_reasoning_effort, request.user, request.repetition_penalty,
        request.processing_mode, request.chat_template_kwargs, request.thinking_token_budget,
    )):
        raise ValueError("Unsupported prepared Anthropic options")
    if not api_key and (not auth_token or auth_token.startswith("oidc/")):
        raise ValueError("Native Anthropic Messages requires a captured API key or literal bearer")

    model = request.transport_model.removeprefix("anthropic/")
    max_tokens = request.max_tokens
    if max_tokens is None:
        if model not in ("claude-sonnet-4", "claude-sonnet-5", "claude-opus-4-6", "claude-opus-4-8"):
            raise ValueError("Native Anthropic Messages requires a prepared output cap for this model")
        max_tokens = _DEFAULT_MAX_TOKENS

    if request.cache_control_injection_points:
        try:
            _insert_cache_points(messages, request.cache_control_injection_points)
        except TypeError as error:
            raise APIError(str(error), request=httpx.Request("POST", request.model), body=None) from None

    class ReconnectingAnthropicChatModel(ChatAnthropic):
        async def _acreate(self, payload):
            raw = await super()._acreate(payload)
            try:
                parsed = await raw.parse()
            except (TypeError, ValueError, RecursionError):
                parsed = None
            if not hasattr(parsed, "model_dump"):
                request = httpx.Request("POST", "/v1/messages")
                raise InternalServerError(
                    "Invalid Anthropic Messages response", response=httpx.Response(500, request=request), body=None,
                )
            if getattr(parsed, "usage", None) is None:
                raise APIError("Anthropic Messages response lacks usage", request=httpx.Request("POST", "/v1/messages"),
                               body=None)
            return raw

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            for reconnect in (True, False):
                try:
                    return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
                except (anthropic.APIStatusError, anthropic.APIConnectionError) as error:
                    failure, cause = _translate_sdk_error(error)
                if not (reconnect and isinstance(cause, httpx.ConnectError)):
                    break
            raise failure from cause

    chat_model = ReconnectingAnthropicChatModel
    opened = False
    if request.streaming:
        from pr_agent.algo.ai_handlers.providers._anthropic_streaming import (
            AnthropicStreamingChatModel,
            estimate_missing_anthropic_stream_usage,
        )

        class ReconnectingStreamingChatModel(AnthropicStreamingChatModel):
            async def _acreate(self, payload):
                nonlocal opened
                raw = await super()._acreate(payload)
                opened = True
                return raw

            async def _astream(self, *args, **kwargs):
                nonlocal opened
                for reconnect in (True, False):
                    opened = False
                    response_parts: list[str] = []
                    try:
                        async with aclosing(super()._astream(*args, **kwargs)) as stream:
                            async for chunk in stream:
                                response_parts.append(chunk.text)
                                if self._received_delta and not chunk.message.response_metadata.get("usage"):
                                    usage = estimate_missing_anthropic_stream_usage(
                                        messages, "".join(response_parts), self._unmetered_reasoning,
                                    )
                                    if usage is not None:
                                        chunk.message.response_metadata["usage"] = usage
                                        chunk.message.usage_metadata = {
                                            **usage, "total_tokens": usage["input_tokens"] + usage["output_tokens"],
                                        }
                                yield chunk
                        return
                    except InterruptedStreamError:
                        raise
                    except Exception as error:
                        if opened:
                            # An opened stream that fails is an interrupted one, whatever the cause.
                            failure = InterruptedStreamError(
                                "Anthropic stream interrupted",
                                request=httpx.Request("POST", "/v1/messages"), body=None,
                            )
                            cause = None
                        elif isinstance(error, anthropic.APIStatusError | anthropic.APIConnectionError):
                            failure, cause = _translate_sdk_error(error)
                        else:
                            raise
                    if not (reconnect and isinstance(cause, httpx.ConnectError)):
                        break
                raise failure from cause

        chat_model = ReconnectingStreamingChatModel

    async def build_model(client):
        direct = base_url.rstrip("/") == "https://api.anthropic.com"
        if direct:
            # This request-owned client must use the captured credentials on the selected origin. The SDK
            # supplies the captured headers, so HTTPX must not merge in another identity.
            client.follow_redirects = False
            client.auth = None
            client.headers = {}
            client.params = {}
            client.cookies = {}
        sdk = _build_owned_client(
            base_url=base_url, api_key=api_key, auth_token=auth_token, timeout=request.timeout,
            extra_headers=extra_headers, http_client=client,
        )
        if direct:
            # SDK construction can otherwise inherit an unused credential from the environment.
            sdk.api_key = api_key or None
            sdk.auth_token = None if api_key else auth_token
        return chat_model(
            model=model, max_tokens=max_tokens, temperature=request.temperature,
            thinking=request.thinking, output_config=request.output_config,
            async_client=sdk, api_key="", auth_token=None, max_retries=0, anthropic_proxy=None,
            # The client timeout alone bounds a silent stream, as in the legacy request.
            **({"streaming": True, "stream_chunk_timeout": None} if request.streaming else {}),
        )

    credential = api_key or (auth_token or "" if request.streaming else "")
    try:
        return await complete_agent_attempt(
            request.model, messages, http_client_factory=http_client_factory, build_model=build_model,
            provider=route.provider if tracing is not None else None, tracing=tracing,
            temperature=request.temperature, streaming=request.streaming,
            estimate_cost=partial(estimate_anthropic_messages_cost, request, base_url, credential, extra_headers),
            cache_usage_key="usage",
        )
    except (anthropic.AuthenticationError, anthropic.RateLimitError) as error:
        retry_after = error.response.headers.get("retry-after")
        response = httpx.Response(
            error.status_code, headers={"Retry-After": retry_after} if retry_after is not None else {},
            request=httpx.Request(error.request.method, str(error.request.url)),
        )
        error_type = AuthenticationError if isinstance(error, anthropic.AuthenticationError) else RateLimitError
    raise error_type("Anthropic Messages request failed", response=response, body=None)
