"""Run one prepared native Anthropic Messages attempt."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

import httpx
from openai import APIError, AuthenticationError, RateLimitError

from pr_agent.log import get_logger

if TYPE_CHECKING:
    from httpx2 import AsyncClient
    from langchain_core.messages import UsageMetadata

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

_SONNET_DEFAULT_MAX_TOKENS = 128_000
_MESSAGES_VERSION = "2023-06-01"
_MAX_CACHE_BLOCKS = 4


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


async def complete_anthropic_messages(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    auth_token: str | None,
    extra_headers: Mapping[str, str] | None,
    http_client_factory: Callable[[], AsyncClient],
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
        if model not in ("claude-sonnet-4", "claude-sonnet-5"):
            raise ValueError("Native Anthropic Messages requires a prepared output cap for this model")
        max_tokens = _SONNET_DEFAULT_MAX_TOKENS

    if request.cache_control_injection_points:
        try:
            _insert_cache_points(messages, request.cache_control_injection_points)
        except TypeError as error:
            raise APIError(str(error), request=httpx.Request("POST", request.model), body=None) from None

    chat_model = ChatAnthropic
    if request.streaming:
        from pr_agent.algo.ai_handlers.providers._anthropic_streaming import AnthropicStreamingChatModel

        chat_model = AnthropicStreamingChatModel

    async def build_model(client):
        sdk = anthropic.AsyncAnthropic(
            base_url=base_url, api_key=api_key or None, auth_token=None if api_key else auth_token,
            webhook_key="", timeout=request.timeout, max_retries=0, http_client=client,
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
        return chat_model(
            model=model, max_tokens=max_tokens, temperature=request.temperature,
            thinking=request.thinking, output_config=request.output_config,
            async_client=sdk, api_key="", auth_token=None, max_retries=0, anthropic_proxy=None,
            **({"streaming": True} if request.streaming else {}),
        )

    try:
        return await complete_agent_attempt(
            request.model, messages, http_client_factory=http_client_factory, build_model=build_model,
        )
    except (anthropic.AuthenticationError, anthropic.RateLimitError) as error:
        retry_after = error.response.headers.get("retry-after")
        response = httpx.Response(
            error.status_code, headers={"Retry-After": retry_after} if retry_after is not None else {},
            request=httpx.Request(error.request.method, str(error.request.url)),
        )
        error_type = AuthenticationError if isinstance(error, anthropic.AuthenticationError) else RateLimitError
    raise error_type("Anthropic Messages request failed", response=response, body=None)
