"""Run prepared text requests against a loopback Ollama /api/generate endpoint."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Mapping
from math import isfinite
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
    from pr_agent.telemetry.attempt_tracing import AttemptTracing

OLLAMA_MODEL = "ollama/qwen3.8:27b"
OLLAMA_DEFAULT_BASE = "http://localhost:11434"
_THINK_ON = frozenset({"low", "medium", "high"})
_UNSAFE_BASE = re.compile(r"[\x00-\x20\x7f-￿\\@?#]")
_LOOPBACK_AUTHORITY = re.compile(r"(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.]+)(?::[0-9]*)?")
_OPEN_TAG = re.compile(r"<(?:think|thinking|budget:thinking)>")
_CLOSE_TAG = re.compile(r"</(?:think|thinking|budget:thinking)>")
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_HEADER_VALUE = re.compile(r"[ -~]*")
# Credentials, framing and routing headers belong to the route, never to a configured header.
_OWNED_HEADERS = frozenset({
    "authorization", "proxy-authorization", "api-key", "x-api-key", "cookie", "host", "content-length",
    "content-type", "transfer-encoding", "connection",
})
_REPLY_ERRORS = {
    401: openai.AuthenticationError,
    403: openai.PermissionDeniedError,
    404: openai.NotFoundError,
    429: openai.RateLimitError,
    500: openai.InternalServerError,
}


def loopback_origin(base: object) -> str:
    """Return the validated http origin of a loopback Ollama endpoint, or raise before any client exists."""
    if not isinstance(base, str) or not base or len(base) > 256 or _UNSAFE_BASE.search(base):
        raise ValueError("Ollama AgentAIHandler requires a plain http loopback api_base")
    try:
        parts = urlsplit(base)
        port = parts.port
        host = parts.hostname
    except ValueError:
        raise ValueError("Ollama AgentAIHandler requires a plain http loopback api_base") from None
    if (
        parts.scheme != "http" or parts.path not in ("", "/") or port == 0
        or not host or not _LOOPBACK_AUTHORITY.fullmatch(parts.netloc)
    ):
        raise ValueError("Ollama AgentAIHandler requires a plain http loopback api_base")
    if host != "localhost":
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise ValueError("Ollama AgentAIHandler requires a loopback api_base host") from None
        if not address.is_loopback or getattr(address, "ipv4_mapped", None) is not None:
            raise ValueError("Ollama AgentAIHandler requires a loopback api_base host")
    return f"http://{parts.netloc}"


def capture_ollama_headers(request_headers: Mapping[str, object]) -> dict[str, str]:
    """Return configured request headers that the route may forward, or raise on any other form."""
    names = [name.lower() for name in request_headers if isinstance(name, str)]
    if (
        len(names) != len(request_headers) or len(set(names)) != len(names)
        or any(name in _OWNED_HEADERS for name in names)
        or not all(
            _HEADER_NAME.fullmatch(name) and isinstance(value, str) and _HEADER_VALUE.fullmatch(value)
            for name, value in request_headers.items()
        )
    ):
        raise ValueError("Ollama AgentAIHandler requires unique printable string headers and no credentials")
    return dict(request_headers)


def _failure_request(url: str) -> httpx.Request:
    return httpx.Request("POST", url)


def _status_failure(response: httpx.Response, request: httpx.Request) -> openai.APIError:
    """Map one non-success reply to the error class and retry shape of the legacy route."""
    status = response.status_code
    text = response.text
    clean = {"Retry-After": response.headers["retry-after"]} if retry_after_seconds(response.headers) else {}

    def reply(code: int) -> httpx.Response:
        return httpx.Response(code, request=request, headers=clean)

    if "no such file or directory" in text:
        return openai.BadRequestError("Ollama request failed", response=reply(400), body=None)
    if "Failed to establish a new connection" in text:
        return openai.APIStatusError("Ollama request failed", response=reply(503), body=None)
    if "Invalid response object from API" in text:
        return openai.BadRequestError("Ollama request failed", response=reply(400), body=None)
    if "Read timed out" in text or status in (408, 504):
        failure = openai.APITimeoutError(request=request)
        failure.status_code = 408
        return failure
    if status == 429 or (400 <= status < 500):
        error_type = _REPLY_ERRORS.get(status, openai.BadRequestError)
        return error_type("Ollama request failed", response=reply(status), body=None)
    if not text:
        # The legacy route kept no reply for an empty server error, so its retry is immediate.
        return openai.APIConnectionError(message="Ollama request failed", request=request)
    if status == 500:
        return openai.InternalServerError("Ollama request failed", response=reply(500), body=None)
    return openai.APIStatusError("Ollama request failed", response=reply(max(status, 500)), body=None)


def _invalid_reply(request: httpx.Request) -> openai.APIConnectionError:
    return openai.APIConnectionError(message="Invalid Ollama generate response", request=request)


def _valid_reply(data: object) -> bool:
    """Check the typed fields of one generate reply; the other fields are not read."""
    if not isinstance(data, dict):
        return False
    if any(
        name in data and (isinstance(data[name], bool) or not isinstance(data[name], int))
        for name in ("prompt_eval_count", "eval_count")
    ):
        return False
    message = data.get("message")
    return "message" not in data or (
        isinstance(message, dict) and ("content" not in message or isinstance(message["content"], str))
    )


def _prompt_text(messages: list[BaseMessage]) -> str:
    """Render the messages as the legacy Ollama prompt template does."""
    labels = {"system": "System", "human": "User"}
    return "".join(
        f"### {labels[message.type]}:\n{message.content}\n\n" for message in messages if message.content
    )


def _token_count(prompt: str) -> int:
    import tiktoken

    return len(tiktoken.get_encoding("cl100k_base").encode(prompt, disallowed_special=()))


def _visible_text(reply: str, thinking: object) -> str:
    if thinking:
        return reply
    opened = _OPEN_TAG.match(reply)
    closed = _CLOSE_TAG.search(reply, opened.end()) if opened else None
    return reply[closed.end():] if closed else reply


class _OllamaGenerateChat(BaseChatModel):
    http_client: httpx.AsyncClient = Field(exclude=True, repr=False)
    api_key: SecretStr | None = Field(exclude=True, repr=False)
    url: str = Field(exclude=True, repr=False)
    model_name: str
    request_headers: dict[str, str] = Field(exclude=True, repr=False)
    timeout: float | None
    options: dict[str, object]
    think: bool | None = None
    probe: bool = False

    @property
    def _llm_type(self) -> str:
        return "ollama-generate"

    def _generate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        raise NotImplementedError("Ollama uses an asynchronous request client")

    async def _agenerate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        prompt = _prompt_text(messages)
        body: dict[str, object] = {
            "model": self.model_name, "prompt": prompt, "images": [], "stream": False, "options": self.options,
        }
        if self.think is not None:
            body["think"] = self.think
        headers = dict(self.request_headers)
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value()}"
        request = _failure_request(self.url)
        failure = cause = response = None

        async def send() -> httpx.Response:
            return await self.http_client.post(
                self.url, json=body, headers=headers, timeout=self.timeout, auth=None, follow_redirects=False,
            )

        try:
            try:
                response = await send()
            except httpx.ConnectError:
                # The legacy POST transport reconnected once before any response.
                response = await send()
        except httpx.TransportError as error:
            cause = type(error)("Ollama transport failed", request=request)
            if isinstance(error, httpx.TimeoutException):
                failure = openai.APITimeoutError(request=request)
                failure.status_code = 408
            else:
                failure = openai.APIConnectionError(request=request)
                failure.status_code = 500
        except Exception:
            failure = _invalid_reply(request)
        if failure is None and not response.is_success:
            failure = _status_failure(response, request)
        if failure is not None:
            raise failure from cause
        try:
            data = response.json()
        except (ValueError, RecursionError):
            data = None
        if not _valid_reply(data):
            raise _invalid_reply(request)
        if self.probe:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])
        thinking = data.get("thinking")
        reply = data.get("response")
        if thinking and not isinstance(thinking, str):
            raise _invalid_reply(request)
        text = _visible_text(reply, thinking) if isinstance(reply, str) else ""
        prompt_tokens, completion_tokens = data.get("prompt_eval_count"), data.get("eval_count")
        message = data.get("message")
        if prompt_tokens is None:
            prompt_tokens = _token_count(prompt)
        if completion_tokens is None:
            content = message.get("content") if isinstance(message, dict) else None
            completion_tokens = len(content) if isinstance(content, str) else 0
        generated = AIMessage(
            content=text,
            usage_metadata={
                "input_tokens": prompt_tokens, "output_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            response_metadata={"finish_reason": "stop"},
        )
        return ChatResult(generations=[ChatGeneration(message=generated, generation_info={"finish_reason": "stop"})])


async def complete_ollama_generate(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    extra_headers: Mapping[str, str] | None,
    http_client_factory: Callable[[], httpx.AsyncClient],
    probe: bool = False,
    tracing: AttemptTracing | None = None,
) -> tuple[CompletionResult, UsageMetadata | None] | None:
    """Send a native Ollama completion or a single unrecorded Ollama probe."""
    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt, run_agent_attempt

    if (
        route.provider != "ollama" or route.transport != "ollama" or request.transport_model != OLLAMA_MODEL
        or route.transport_model != OLLAMA_MODEL
    ):
        raise ValueError("Expected a resolved Ollama route")
    origin = loopback_origin(base_url)
    if api_key and (not api_key.isascii() or not re.fullmatch(r"[!-~]+", api_key)):
        raise ValueError("Ollama AgentAIHandler requires a printable API key")
    headers = capture_ollama_headers(extra_headers or {})
    messages = request.messages or []
    roles = [message.get("role") for message in messages]
    effort = request.reasoning_effort
    if (
        request.streaming
        or roles not in ([["system"]] if probe else [["system", "user"], ["user"]])
        or any(not isinstance(message.get("content"), str) or not message["content"] for message in messages)
        or (request.temperature is not None and not isfinite(request.temperature))
        or (effort is not None and (probe or not isinstance(effort, str)))
        or any(value is not None for value in (
            request.max_completion_tokens, request.seed, request.service_tier, request.extra_body_reasoning_effort,
            request.user, request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
            request.thinking_token_budget, request.thinking, request.output_config,
            request.cache_control_injection_points, request.bedrock_model_id, request.openrouter_reasoning,
            request.openrouter_provider, request.bedrock_guardrail_config,
        ))
    ):
        raise ValueError("Ollama requires a prepared non-streaming text request")
    options: dict[str, object] = {}
    if request.temperature is not None:
        options["temperature"] = request.temperature
    if request.max_tokens is not None:
        options["num_predict"] = request.max_tokens

    async def build_model(http_client):
        return _OllamaGenerateChat(
            http_client=http_client, api_key=SecretStr(api_key) if api_key else None,
            url=f"{origin}/api/generate", model_name=OLLAMA_MODEL.removeprefix("ollama/"), request_headers=headers,
            timeout=request.timeout, options=options, probe=probe,
            think=None if effort is None else effort in _THINK_ON,
        )

    if probe:
        async with http_client_factory() as http_client:
            await run_agent_attempt(await build_model(http_client), messages)
        return None
    return await complete_agent_attempt(
        request.model, messages, http_client_factory=http_client_factory, build_model=build_model,
        provider=route.provider if tracing is not None else None, tracing=tracing,
        temperature=request.temperature, streaming=request.streaming,
    )
