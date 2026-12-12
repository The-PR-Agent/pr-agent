"""Run the prepared Gemini 2.5 Pro Developer API text request."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
from langchain_core.language_models import BaseChatModel
from pydantic import Field, SecretStr

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage, UsageMetadata
    from langchain_core.outputs import ChatResult

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

_MODEL = "gemini-2.5-pro"
_VERSION = "v1beta"
_BLOCKED_REASONS = frozenset({
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT",
})
_CONTENT_FILTER_REASONS = _BLOCKED_REASONS | {
    "LANGUAGE", "OTHER", "NO_IMAGE", "IMAGE_RECITATION", "IMAGE_OTHER", "ESCALATION",
}


class _GeminiDeveloperChat(BaseChatModel):
    http_client: httpx.AsyncClient = Field(exclude=True, repr=False)
    api_key: SecretStr = Field(exclude=True)
    base_url: str
    request_headers: dict[str, str] = Field(exclude=True, repr=False)
    timeout_ms: int | None
    generation_config: dict[str, object]

    @property
    def _llm_type(self) -> str:
        return "gemini-developer"

    def _generate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        raise NotImplementedError("Gemini Developer API uses an asynchronous request client")

    async def _agenerate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        from google.genai import Client, types
        from google.genai.models import _GenerateContentResponse_from_mldev
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_google_genai.chat_models import _response_to_result

        system, user = messages
        body = {
            "system_instruction": {"parts": [{"text": system.content}]},
            "contents": [{"role": "user", "parts": [{"text": user.content}]}],
            "generationConfig": self.generation_config,
        }
        options = types.HttpOptions(
            base_url=self.base_url,
            api_version=_VERSION,
            headers=self.request_headers,
            httpx_async_client=self.http_client,
            timeout=self.timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        with Client(vertexai=False, api_key=self.api_key.get_secret_value(), http_options=options) as client:
            async with client.aio as sdk:
                # Use the SDK transport without reserializing the prepared Developer API fields.
                response = await sdk._api_client.async_request("post", f"models/{_MODEL}:generateContent", body)
        data = json.loads(response.body)
        candidates = data.get("candidates") or []
        if "blockReason" in (data.get("promptFeedback") or {}) or (
            candidates and candidates[0].get("finishReason") in _BLOCKED_REASONS
        ):
            blocked = AIMessage(content="", response_metadata={"finish_reason": "content_filter"})
            return ChatResult(generations=[ChatGeneration(message=blocked)])
        parsed = _GenerateContentResponse_from_mldev(data)
        result = _response_to_result(types.GenerateContentResponse.model_validate(parsed))
        for generation in result.generations:
            metadata = generation.message.response_metadata
            info = generation.generation_info or {}
            reason = metadata.get("finish_reason") or info.get("finish_reason")
            if reason in ("MAX_TOKENS", "CONTINUATION"):
                normalized = "length"
            elif reason in _CONTENT_FILTER_REASONS:
                normalized = "content_filter"
            else:
                normalized = "stop"
            metadata["finish_reason"] = normalized
            generation.generation_info = {**info, "finish_reason": normalized}
        return result


async def complete_gemini_developer(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    extra_headers: Mapping[str, str] | None,
    http_client_factory: Callable[[], httpx.AsyncClient],
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Send one native Developer API attempt with its resolved API key."""
    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt

    path = urlsplit(base_url)
    if (
        route.provider != "gemini"
        or route.transport_model != request.transport_model
        or request.transport_model.removeprefix("gemini/") != _MODEL
        or path.scheme not in ("http", "https")
        or not path.hostname
        or path.query
        or path.fragment
        or not path.path.rstrip("/").endswith(f"/{_VERSION}")
    ):
        raise ValueError("Expected a resolved Gemini 2.5 Pro Developer API v1beta route")

    messages = request.messages or []
    if (
        request.streaming
        or [message.get("role") for message in messages] != ["system", "user"]
        or any(not isinstance(message.get("content"), str) or not message["content"] for message in messages)
        or request.reasoning_effort != "medium"
        or any(value is not None for value in (
            request.max_completion_tokens, request.seed, request.service_tier, request.extra_body_reasoning_effort,
            request.user, request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
            request.thinking_token_budget,
        ))
    ):
        raise ValueError("Gemini 2.5 Pro requires a prepared non-streaming text request with medium reasoning")

    headers = {name.lower(): value for name, value in (extra_headers or {}).items()}
    api_key = headers.pop("x-goog-api-key", api_key)
    if not api_key.strip() or "authorization" in headers:
        raise ValueError("Gemini Developer API requires API-key authentication")
    config: dict[str, object] = {"thinkingConfig": {"includeThoughts": True, "thinkingBudget": 2048}}
    if request.temperature is not None:
        config["temperature"] = request.temperature
    if request.max_tokens is not None:
        config["max_output_tokens"] = request.max_tokens

    async def build_model(http_client):
        return _GeminiDeveloperChat(
            http_client=http_client,
            api_key=SecretStr(api_key),
            base_url=base_url.rstrip("/").removesuffix(f"/{_VERSION}"),
            request_headers=headers,
            timeout_ms=int(request.timeout * 1000) if request.timeout is not None else None,
            generation_config=config,
        )

    return await complete_agent_attempt(
        request.model, messages, http_client_factory=http_client_factory, build_model=build_model,
    )
