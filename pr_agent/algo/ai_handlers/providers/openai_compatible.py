"""Build chat models for OpenAI-compatible endpoints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from httpx import AsyncClient
    from langchain_openai import ChatOpenAI

    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute


def build_openai_chat_model(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    http_async_client: AsyncClient,
    organization: str | None = None,
    project: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> ChatOpenAI:
    """Build a native Chat Completions model from a prepared request and owned credentials."""
    if route.transport not in ("openai", "vercel_ai_gateway") or route.transport_model != request.transport_model:
        raise ValueError("Expected a resolved OpenAI or Vercel chat route for the prepared model")
    # The SDK merges extra_body into the JSON request after building its standard parameters.
    extra_body = {
        name: value for name, value in (
            ("max_tokens", request.max_tokens), ("reasoning_effort", request.extra_body_reasoning_effort),
            ("repetition_penalty", request.repetition_penalty), ("processing_mode", request.processing_mode),
            ("chat_template_kwargs", request.chat_template_kwargs),
            ("thinking_token_budget", request.thinking_token_budget),
        ) if value is not None
    }
    return build_openai_compatible_model(
        model=request.transport_model.removeprefix(f"{route.transport}/"),
        base_url=base_url, api_key=api_key, http_async_client=http_async_client,
        timeout=request.timeout, temperature=request.temperature, reasoning_effort=request.reasoning_effort,
        streaming=request.streaming, organization=organization, project=project,
        default_headers=default_headers, extra_headers=extra_headers, extra_body=extra_body or None,
        max_completion_tokens=request.max_completion_tokens, seed=request.seed, service_tier=request.service_tier,
        user=request.user,
    )


def build_openai_compatible_model(
    *,
    model: str,
    base_url: str,
    api_key: str,
    http_async_client: AsyncClient,
    timeout: float | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    max_completion_tokens: int | None = None,
    seed: int | None = None,
    service_tier: str | None = None,
    user: str | None = None,
    extra_body: Mapping[str, object] | None = None,
    probe_max_tokens: int | None = None,
    organization: str | None = None,
    project: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str] | None = None,
    streaming: bool = False,
) -> ChatOpenAI:
    """Use Chat Completions with the caller's request-scoped HTTP client."""
    from langchain_openai import ChatOpenAI
    from openai import AsyncOpenAI, Omit

    from pr_agent.algo.ai_handlers.providers._openai_chat_completions import (
        OpenAIChatCompletionsClient,
        OpenAIStreamingChatModel,
    )

    client_class = OpenAIChatCompletionsClient if probe_max_tokens is None else AsyncOpenAI
    client = client_class(
        base_url=base_url,
        api_key=api_key,
        admin_api_key="",
        organization="",
        project="",
        webhook_secret="",
        http_client=http_async_client,
        timeout=timeout,
        max_retries=0,
    )
    # Even explicit default_headers are merged with OPENAI_CUSTOM_HEADERS by
    # the SDK constructor. Replace that layer on this request-owned instance.
    if not hasattr(client, "_custom_headers"):
        raise RuntimeError("The installed OpenAI SDK cannot isolate request headers")
    client._custom_headers = {}
    sdk_names = {name.lower(): name for name in client.default_headers}
    sdk_names["authorization"] = "Authorization"
    headers: dict[str, str | Omit] = {
        "openai-organization": organization if organization is not None else Omit(),
        "openai-project": project if project is not None else Omit(),
    }
    for layer in (default_headers or {}, extra_headers or {}):
        headers.update((name.lower(), value) for name, value in layer.items())
    client._custom_headers = {sdk_names.get(name, name): value for name, value in headers.items()}

    # An async credential keeps ChatOpenAI from creating a separate sync client.
    async def request_api_key() -> str:
        return api_key

    streaming = streaming and probe_max_tokens is None
    chat_class = OpenAIStreamingChatModel if streaming else ChatOpenAI
    return chat_class(
        model=model,
        base_url=base_url,
        api_key=request_api_key,
        openai_proxy=None,
        http_async_client=http_async_client,
        async_client=client.chat.completions,
        root_async_client=client,
        timeout=timeout,
        max_retries=0,
        use_responses_api=False,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        max_completion_tokens=max_completion_tokens,
        seed=seed,
        service_tier=service_tier,
        model_kwargs={"user": user} if user is not None else {},
        # The model's max_tokens option would be sent as max_completion_tokens.
        extra_body={"max_tokens": probe_max_tokens} if probe_max_tokens is not None else extra_body,
        **({"streaming": True, "stream_usage": True} if streaming else {}),
    )
