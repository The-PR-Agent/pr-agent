"""Run one native non-streaming OpenRouter Chat Completions request."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import httpx
from langchain_openrouter import ChatOpenRouter
from openrouter import OpenRouter
from openrouter.utils import RetryConfig

if TYPE_CHECKING:
    from langchain_core.messages import UsageMetadata

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute


class _OpenRouterHTTPClient:
    """Keep the prepared usage request and replay policy on the owned HTTP client."""

    def __init__(self, client: httpx.AsyncClient, headers: Mapping[str, str]):
        self._client = client
        self._headers = headers

    def build_request(self, method, url, *, content, headers, **kwargs) -> httpx.Request:
        payload = json.loads(content)
        # The SDK always serializes stream=false and no longer models the usage opt-in.
        payload.pop("stream", None)
        payload["usage"] = {"include": True}
        owned_headers = httpx.Headers(headers)
        owned_headers.update(self._headers)
        return self._client.build_request(
            method, url, content=json.dumps(payload).encode(), headers=owned_headers, **kwargs,
        )

    async def send(self, request: httpx.Request, *, stream: bool = False) -> httpx.Response:
        return await self._client.send(request, stream=stream, auth=None, follow_redirects=False)

    async def aclose(self) -> None:
        await self._client.aclose()


class _OpenRouterChatModel(ChatOpenRouter):
    def _create_chat_result(self, response):
        result = super()._create_chat_result(response)
        for generation in result.generations:
            metadata = generation.generation_info
            if metadata is not None and metadata.get("finish_reason") is None:
                metadata["finish_reason"] = "stop"
        return result


async def complete_openrouter_chat(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    extra_headers: Mapping[str, str] | None,
    http_client_factory: Callable[[], httpx.AsyncClient],
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Use the prepared OpenRouter model, controls, and captured request identity."""
    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt

    # Strip only the handler namespace so router-native slugs such as openrouter/auto survive.
    model = request.transport_model.removeprefix("openrouter/")
    if route.provider != "openrouter" or route.transport_model != request.transport_model or not (
        model.strip() and base_url and base_url.strip() and api_key and api_key.strip()
    ):
        raise ValueError("Expected a resolved OpenRouter Chat Completions route and API key")
    if request.streaming or not request.messages or any(
        message.get("role") not in ("system", "user") or not isinstance(message.get("content"), str)
        for message in request.messages
    ):
        raise ValueError("OpenRouter Chat Completions requires a prepared non-streaming text request")
    headers = httpx.Headers(extra_headers or {})
    if "authorization" in headers or any(value is not None for value in (
        request.reasoning_effort, request.max_completion_tokens, request.seed, request.service_tier,
        request.extra_body_reasoning_effort, request.repetition_penalty, request.processing_mode,
        request.chat_template_kwargs, request.thinking_token_budget, request.thinking, request.output_config,
        request.cache_control_injection_points,
    )):
        raise ValueError("Unsupported prepared OpenRouter options")

    timeout_ms = int(request.timeout * 1000) if request.timeout is not None else None
    with httpx.Client(trust_env=False) as sync_client:
        async def build_model(client):
            sdk = OpenRouter(
                api_key=api_key, server_url=base_url, timeout_ms=timeout_ms,
                client=sync_client, async_client=_OpenRouterHTTPClient(client, headers),
                retry_config=RetryConfig("none", None, False),
                http_referer="", x_open_router_title="", x_open_router_categories="",
                debug_logger=logging.Logger(__name__, level=logging.CRITICAL + 1),
            )
            return _OpenRouterChatModel(
                model=model, client=sdk, api_key=api_key, base_url=base_url, max_retries=0,
                app_url=None, app_title=None, session_id=None, streaming=False,
                temperature=request.temperature, max_tokens=request.max_tokens,
                reasoning=request.openrouter_reasoning, openrouter_provider=request.openrouter_provider,
                model_kwargs={"user": request.user} if request.user is not None else {},
            )

        return await complete_agent_attempt(
            request.model, request.messages, http_client_factory=http_client_factory, build_model=build_model,
        )
