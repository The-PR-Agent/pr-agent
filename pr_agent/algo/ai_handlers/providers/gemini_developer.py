"""Run a prepared Gemini Developer API text request."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from pydantic import Field, SecretStr

from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage, UsageMetadata
    from langchain_core.outputs import ChatResult

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

_GEMINI_25_PRO = "gemini-2.5-pro"
_GEMINI_3_MIN_THINKING_LEVEL = {
    "gemini-3-flash-preview": "minimal",
    "gemini-3.7-flash": "low",
    "gemini-3.8-flash": "low",
}
_BLOCKED_REASONS = frozenset({
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT",
})
_CONTENT_FILTER_REASONS = _BLOCKED_REASONS | {
    "LANGUAGE", "OTHER", "NO_IMAGE", "IMAGE_RECITATION", "IMAGE_OTHER", "ESCALATION",
}
_STATUS_ERRORS = {
    400: openai.BadRequestError,
    401: openai.AuthenticationError,
    403: openai.PermissionDeniedError,
    404: openai.NotFoundError,
    429: openai.RateLimitError,
    500: openai.InternalServerError,
    503: openai.APIStatusError,
}


def _redacted_request(request: httpx.Request) -> httpx.Request:
    url = request.url.copy_with(username="", password="", query=None, fragment=None)
    return httpx.Request(request.method, url)


class _GeminiDeveloperChat(BaseChatModel):
    http_client: httpx.AsyncClient = Field(exclude=True, repr=False)
    api_key: SecretStr = Field(exclude=True)
    base_url: str
    model_name: str
    api_version: str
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
        from google.genai.errors import APIError as GeminiAPIError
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
            api_version=self.api_version,
            headers=self.request_headers,
            httpx_async_client=self.http_client,
            timeout=self.timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        path = f"models/{self.model_name}:generateContent"
        failure = cause = None
        with Client(vertexai=False, api_key=self.api_key.get_secret_value(), http_options=options) as client:
            async with client.aio as sdk:
                # Use the SDK transport without reserializing the prepared Developer API fields.
                send = sdk._api_client.async_request
                try:
                    try:
                        response = await send("post", path, body)
                    except httpx.ConnectError:
                        # The legacy POST transport reconnected once before any response.
                        response = await send("post", path, body)
                except GeminiAPIError as error:
                    upstream = error.response
                    request = (
                        _redacted_request(upstream.request) if isinstance(upstream, httpx.Response)
                        else httpx.Request("POST", path)
                    )
                    status = error.code
                    details = error.details.get("error") if isinstance(error.details, dict) else None
                    body_code = details.get("code") if isinstance(details, dict) else None
                    if isinstance(error.message, str) and "API key not valid." in error.message:
                        status = 401
                    elif 500 <= status < 600 and body_code == 429:
                        status = 429
                    elif 200 <= status < 300:
                        status = 422
                    elif 300 <= status < 400:
                        status = 500
                    if status in (408, 504):
                        failure = openai.APITimeoutError(request=request)
                        failure.status_code = status
                    else:
                        default = openai.BadRequestError if status < 500 else openai.APIStatusError
                        error_type = openai.BadRequestError if status == 403 and body_code == 403 else (
                            _STATUS_ERRORS.get(status, default)
                        )
                        headers = upstream.headers if isinstance(upstream, httpx.Response) else {}
                        retry_after = {"Retry-After": headers["retry-after"]} if retry_after_seconds(headers) else {}
                        clean = httpx.Response(status, request=request, headers=retry_after)
                        failure = error_type("Gemini Developer API request failed", response=clean, body=None)
                except httpx.TransportError as error:
                    request = _redacted_request(error.request)
                    cause = type(error)("Gemini Developer API transport failed", request=request)
                    if isinstance(error, httpx.TimeoutException):
                        failure = openai.APITimeoutError(request=request)
                        failure.status_code = 408
                    else:
                        failure = openai.APIConnectionError(request=request)
                        failure.status_code = 500
        if failure is not None:
            raise failure from cause
        data = json.loads(response.body)
        candidates = data.get("candidates") or []
        if "blockReason" in (data.get("promptFeedback") or {}) or (
            candidates and candidates[0].get("finishReason") in _BLOCKED_REASONS
        ):
            blocked = AIMessage(content="", response_metadata={"finish_reason": "content_filter"})
            return ChatResult(generations=[ChatGeneration(message=blocked)])
        parsed = _GenerateContentResponse_from_mldev(data)
        payload = types.GenerateContentResponse.model_validate(parsed)
        candidates = payload.candidates or []
        for candidate in candidates:
            if candidate.content:
                candidate.content.parts = [part for part in candidate.content.parts or () if not part.thought]
        result = _response_to_result(payload)
        for candidate, generation in zip(candidates, result.generations, strict=False):
            parts = candidate.content.parts if candidate.content else None
            if parts and all(part.text is not None for part in parts):
                # LangChain trims the end of each text part. Preserve the exact visible text.
                visible_text = "".join(part.text or "" for part in parts)
                generation.message.content = visible_text
                generation.text = visible_text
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

    model = request.transport_model.removeprefix("gemini/")
    minimum_level = _GEMINI_3_MIN_THINKING_LEVEL.get(model)
    api_version = "v1beta" if model == _GEMINI_25_PRO else "v1alpha"
    path = urlsplit(base_url)
    if (
        route.provider != "gemini"
        or route.transport_model != request.transport_model
        or (model != _GEMINI_25_PRO and minimum_level is None)
        or path.scheme not in ("http", "https")
        or not path.hostname
        or path.query
        or path.fragment
        or not path.path.rstrip("/").endswith(f"/{api_version}")
    ):
        raise ValueError("Expected a supported Gemini Developer API model and version")

    effort = request.reasoning_effort
    thinking_config: dict[str, object]
    if minimum_level is None:
        allowed_efforts = {"medium"}
        thinking_config = {"includeThoughts": True, "thinkingBudget": 2048}
    else:
        allowed_efforts = {"none", minimum_level, "low", "medium", "high"}
        thinking_config = {
            "includeThoughts": effort != "none",
            "thinkingLevel": minimum_level if effort == "none" else effort,
        }
    messages = request.messages or []
    if (
        request.streaming
        or [message.get("role") for message in messages] != ["system", "user"]
        or any(not isinstance(message.get("content"), str) or not message["content"] for message in messages)
        or effort not in allowed_efforts
        or any(value is not None for value in (
            request.max_completion_tokens, request.seed, request.service_tier, request.extra_body_reasoning_effort,
            request.user, request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
            request.thinking_token_budget,
        ))
    ):
        raise ValueError("Gemini Developer API requires a prepared non-streaming text request with supported reasoning")

    headers = {name.lower(): value for name, value in (extra_headers or {}).items()}
    api_key = headers.pop("x-goog-api-key", api_key)
    if not api_key.strip() or "authorization" in headers:
        raise ValueError("Gemini Developer API requires API-key authentication")
    config: dict[str, object] = {"thinkingConfig": thinking_config}
    if request.temperature is not None:
        config["temperature"] = request.temperature
    if request.max_tokens is not None:
        config["max_output_tokens"] = request.max_tokens

    async def build_model(http_client):
        return _GeminiDeveloperChat(
            http_client=http_client,
            api_key=SecretStr(api_key),
            base_url=base_url.rstrip("/").removesuffix(f"/{api_version}"),
            model_name=model,
            api_version=api_version,
            request_headers=headers,
            timeout_ms=int(request.timeout * 1000) if request.timeout is not None else None,
            generation_config=config,
        )

    return await complete_agent_attempt(
        request.model, messages, http_client_factory=http_client_factory, build_model=build_model,
    )
