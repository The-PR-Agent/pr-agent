"""Run one native OpenRouter Chat Completions request."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from contextlib import aclosing
from functools import partial
from typing import TYPE_CHECKING

import httpx
import openai
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_openrouter import ChatOpenRouter
from langchain_openrouter.chat_models import _create_usage_metadata, _strip_internal_kwargs
from openrouter import OpenRouter
from openrouter.errors import OpenRouterError
from openrouter.utils import RetryConfig
from openrouter.utils.eventstreaming import EventStreamAsync, stream_events_async
from tiktoken import get_encoding

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_results import normalize_finish_reason
from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds
from pr_agent.algo.run_details import read_positive_response_cost

if TYPE_CHECKING:
    from langchain_core.messages import UsageMetadata

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
    from pr_agent.telemetry.attempt_tracing import AttemptTracing


_STATUS_ERRORS = {
    400: openai.BadRequestError,
    401: openai.AuthenticationError,
    404: openai.NotFoundError,
    422: openai.BadRequestError,
    429: openai.RateLimitError,
}


def _response_error(status: int | str | None, headers: httpx.Headers | None = None) -> openai.APIError:
    request = httpx.Request("POST", "/chat/completions")
    retry_after = retry_after_seconds(headers)
    message = "OpenRouter request failed"
    # A 5xx code inside a successful response is not a rejected HTTP request.
    if type(status) is not int or (status >= 500 and status != 504 and headers is None):
        error = openai.APIError(message, request=request, body=None)
        error.status_code = status
        return error
    response = httpx.Response(
        status, request=request, headers={"Retry-After": str(retry_after)} if retry_after is not None else {},
    )
    if status in (408, 504):
        error = openai.APITimeoutError(request=request)
        error.status_code = status
        error.response = response
        return error
    return _STATUS_ERRORS.get(status, openai.APIStatusError)(message, response=response, body=None)


def _provider_status(error: object) -> int | str | None:
    status = error.get("code", 400) if isinstance(error, dict) else 400
    if type(status) is int or (
        isinstance(status, str) and len(status) == 3 and status.isascii() and status.isdecimal()
    ):
        return status
    return None


def _stream_interruption(status: int | str | None = 500) -> InterruptedStreamError:
    failure = InterruptedStreamError(
        "OpenRouter stream did not complete", request=httpx.Request("POST", "/chat/completions"), body=None,
    )
    failure.status_code = status
    return failure


def _stream_provider_error(error: object) -> openai.APIError:
    status = _provider_status(error) if isinstance(error, dict) else 500
    if type(status) is int and 400 <= status < 500 and status != 429:
        return _response_error(status)
    return _stream_interruption(status)


class _OpenRouterHTTPClient:
    """Keep the prepared usage request and replay policy on the owned HTTP client."""

    def __init__(self, client: httpx.AsyncClient, headers: Mapping[str, str], *, probe: bool = False):
        self._client = client
        self._headers = headers
        self._probe = probe

    def build_request(self, method, url, *, content, headers, **kwargs) -> httpx.Request:
        payload = json.loads(content)
        # The SDK always serializes stream=false and no longer models the usage opt-in.
        if payload.get("stream") is False:
            payload.pop("stream")
        payload["usage"] = {"include": True}
        owned_headers = httpx.Headers(headers)
        if payload.get("stream") is True:
            owned_headers["accept"] = "*/*"
        owned_headers.update(self._headers)
        return self._client.build_request(
            method, url, content=json.dumps(payload).encode(), headers=owned_headers, **kwargs,
        )

    async def send(self, request: httpx.Request, *, stream: bool = False) -> httpx.Response:
        response = None
        failure = cause = None
        try:
            try:
                response = await self._client.send(request, stream=stream, auth=None, follow_redirects=False)
            except httpx.ConnectError:
                # The legacy transport reconnects once if the connection fails before a response.
                response = await self._client.send(request, stream=stream, auth=None, follow_redirects=False)
        except httpx.TransportError as error:
            clean_request = httpx.Request("POST", "/chat/completions")
            if isinstance(error, httpx.TimeoutException):
                failure = _response_error(408)
            else:
                failure = openai.APIConnectionError(request=clean_request)
                failure.status_code = 500
                cause = type(error)("OpenRouter transport failed", request=clean_request)
        if response is None:
            assert failure is not None
            raise failure from cause

        if not response.is_success:
            if stream:
                await response.aclose()
            raise _response_error(response.status_code, response.headers)
        if stream:
            if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() == "text/event-stream":
                return response
            interrupted = None
            try:
                await response.aread()
            except (httpx.TransportError, httpx.DecodingError) as error:
                interrupted = 408 if isinstance(error, httpx.TimeoutException) else 500
            finally:
                await response.aclose()
            if interrupted is not None:
                raise _stream_interruption(interrupted)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        provider_error = payload.get("error") if isinstance(payload, dict) else None
        if stream:
            raise _stream_provider_error(provider_error) if provider_error else _response_error(400)
        if not isinstance(payload, dict):
            raise _response_error(response.status_code)
        if provider_error:
            raise _response_error(_provider_status(provider_error))
        if payload.get("choices") is None:
            raise _response_error(500)
        empty_probe = self._probe and payload["choices"] == []
        if empty_probe:
            # Legacy health checks accept an answered request with no choice. The graph needs an assistant message.
            payload["choices"] = [{
                "index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop",
            }]
        elif not payload["choices"]:
            raise _response_error(None)
        if not empty_probe and response.status_code == 200 and {"id", "system_fingerprint"} <= payload.keys():
            return response
        # Keep successful responses accepted by the prior transport when optional details are absent.
        payload.setdefault("id", "")
        payload.setdefault("system_fingerprint", None)
        headers = httpx.Headers(response.headers)
        headers.pop("content-encoding", None)
        headers.pop("content-length", None)
        return httpx.Response(200, request=request, headers=headers, json=payload)

    async def aclose(self) -> None:
        await self._client.aclose()


def _estimate_stream_usage(
    messages: list[dict], content: list[str], reasoning: list[str],
) -> UsageMetadata | None:
    """Rebuild usage for a text stream that ends without provider token counts."""
    try:
        encoding = get_encoding("cl100k_base")

        def count(text: str) -> int:
            # Match the legacy chunk size and bound the work of BPE on long runs of one character.
            return sum(
                len(encoding.encode(text[start:start + 1024], disallowed_special=()))
                for start in range(0, len(text), 1024)
            )

        input_tokens = 3 + sum(3 + count(message["role"]) + count(message["content"]) for message in messages)
        reasoning_tokens = count("".join(reasoning))
        output_tokens = count("".join(content)) + reasoning_tokens
    except Exception:
        # A missing offline tokenizer must not discard an otherwise complete answer.
        return None
    usage: UsageMetadata = {
        "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens,
    }
    if reasoning_tokens:
        usage["output_token_details"] = {"reasoning": reasoning_tokens}
    return usage


def _merge_stream_usage(previous: dict, report: dict) -> dict:
    """Keep previously reported counts and cost when later cumulative usage omits them."""
    # Parse each event so a malformed count causes the same-model retry even if a later event is valid.
    counts = _create_usage_metadata(report)
    merged = previous | {key: value for key, value in report.items() if value is not None and key != "total_tokens"}
    for key, alias in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        count = counts[alias]
        if report.get(key, report.get(alias)) is not None and (count > 0 or key not in previous):
            merged[key] = count
        elif key in previous:
            merged[key] = previous[key]
        merged.pop(alias, None)
    return merged


class _OpenRouterChatModel(ChatOpenRouter):
    stream_probe: bool = False

    def _create_chat_result(self, response):
        result = super()._create_chat_result(response)
        for generation in result.generations:
            metadata = generation.generation_info
            if metadata is not None and metadata.get("finish_reason") is None:
                metadata["finish_reason"] = "stop"
        return result

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        message_dicts, params = self._create_message_dicts(messages, stop)
        params.update(kwargs, stream=True, stream_options={"include_usage": True})
        _strip_internal_kwargs(params)
        sdk_stream = await self.client.chat.send_async(messages=message_dicts, **params)
        if not isinstance(sdk_stream, EventStreamAsync):
            raise _stream_interruption()

        finish = usage = failure = None
        saw_event = False
        content, reasoning = [], []
        # Keep the SDK request and SSE framing. Read each event before LangChain merges
        # chunks so the latest cumulative usage and cost replace the earlier reports.
        async with sdk_stream, aclosing(stream_events_async(sdk_stream.response, json.loads)) as events:
            try:
                async for event in events:
                    saw_event = True
                    data = event["data"]
                    if data == "[DONE]":
                        finish = finish or "stop"
                        break
                    if not isinstance(data, dict):
                        continue
                    if error := data.get("error"):
                        raise _stream_provider_error(error)
                    if isinstance(report := data.get("usage"), dict):
                        try:
                            usage = _merge_stream_usage(usage or {}, report)
                        except (AttributeError, ValueError, TypeError, OverflowError):
                            failure = _stream_interruption()
                            break
                    choices = data.get("choices")
                    if not choices:
                        continue
                    if not isinstance(choices, list) or not isinstance(choice := choices[0], dict):
                        raise _stream_interruption()
                    if isinstance(reason := choice.get("finish_reason"), str) and reason:
                        finish = reason
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    if not self.stream_probe and isinstance(thought := delta.get("reasoning"), str) and thought:
                        reasoning.append(thought)
                    if isinstance(text := delta.get("content"), str) and text:
                        if not self.stream_probe:
                            content.append(text)
                        chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
                        if run_manager:
                            await run_manager.on_llm_new_token(text, chunk=chunk)
                        yield chunk
            except httpx.TimeoutException:
                failure = _stream_interruption(408)
            except (httpx.ReadError, httpx.RemoteProtocolError):
                if not finish:
                    failure = _stream_interruption()
            except (httpx.TransportError, httpx.DecodingError):
                failure = _stream_interruption()
            except UnicodeError:
                failure = _response_error(400)
        if failure is not None:
            raise failure
        if not finish and (not self.stream_probe or saw_event):
            raise _stream_interruption()
        finish = normalize_finish_reason(finish)
        if finish not in ("length", "content_filter", "tool_calls", "function_call"):
            finish = "stop"
        if usage is not None:
            normalized_usage = _create_usage_metadata(usage)
        elif self.stream_probe:
            normalized_usage = None
        else:
            normalized_usage = _estimate_stream_usage(message_dicts, content, reasoning)
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", usage_metadata=normalized_usage),
            generation_info={"finish_reason": finish, "token_usage": usage},
        )


async def complete_openrouter_chat(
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
    """Use the prepared OpenRouter model and captured request identity, or run one unrecorded probe step."""
    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt, run_agent_attempt

    # Strip only the handler namespace so router-native slugs such as openrouter/auto survive.
    model = request.transport_model.removeprefix("openrouter/")
    if route.provider != "openrouter" or route.transport_model != request.transport_model or not (
        model.strip() and base_url and base_url.strip() and api_key and api_key.strip()
    ):
        raise ValueError("Expected a resolved OpenRouter Chat Completions route and API key")
    if not request.messages or any(
        message.get("role") not in ("system", "user") or not isinstance(message.get("content"), str)
        or (request.streaming and message.keys() - {"role", "content"})
        for message in request.messages
    ):
        raise ValueError("OpenRouter Chat Completions requires a prepared text request")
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
                client=sync_client, async_client=_OpenRouterHTTPClient(client, headers, probe=probe),
                retry_config=RetryConfig("none", None, False),
                http_referer="", x_open_router_title="", x_open_router_categories="",
                debug_logger=logging.Logger(__name__, level=logging.CRITICAL + 1),
            )
            return _OpenRouterChatModel(
                model=model, client=sdk, api_key=api_key, base_url=base_url, max_retries=0,
                app_url=None, app_title=None, session_id=None, streaming=request.streaming, stream_probe=probe,
                temperature=request.temperature, max_tokens=request.max_tokens,
                reasoning=request.openrouter_reasoning, openrouter_provider=request.openrouter_provider,
                model_kwargs={"user": request.user} if request.user is not None else {},
            )

        try:
            if probe:
                async with http_client_factory() as client:
                    await run_agent_attempt(await build_model(client), request.messages)
                return None
            return await complete_agent_attempt(
                request.model, request.messages, http_client_factory=http_client_factory, build_model=build_model,
                provider=route.provider if tracing is not None else None, tracing=tracing,
                temperature=request.temperature, streaming=request.streaming,
                estimate_cost=partial(read_positive_response_cost, None),
            )
        except OpenRouterError as error:
            failure = _response_error(error.status_code)
        raise failure
