"""Run prepared text requests for the Gemini Developer API and Vertex AI."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from pydantic import Field, SecretStr
from tiktoken import get_encoding

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds
from pr_agent.algo.ai_handlers.providers.gemini_developer_cost import estimate_gemini_developer_cost, gemini_cost_basis

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage, UsageMetadata
    from langchain_core.outputs import ChatResult

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.providers.vertex_adc import VertexAuthorizedUserADC
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
    from pr_agent.telemetry.attempt_tracing import AttemptTracing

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


def _invalid_gemini_response(*, status: int) -> openai.APIError:
    request = httpx.Request("POST", "/generateContent")
    if status == 500:
        error = openai.APIConnectionError(message="Invalid Gemini generation response", request=request)
        error.status_code = status
        return error
    return openai.BadRequestError(
        "Invalid Gemini generation response", response=httpx.Response(status, request=request), body=None,
    )


def _redacted_request(request: httpx.Request) -> httpx.Request:
    url = request.url.copy_with(username="", password="", query=None, fragment=None)
    return httpx.Request(request.method, url)


def _normalized_finish(reason: object) -> str:
    if reason in ("MAX_TOKENS", "CONTINUATION"):
        return "length"
    return "content_filter" if reason in _CONTENT_FILTER_REASONS else "stop"


def _status_failure(
    error: Exception, *, path: str, label: str, probe: bool, stream: bool = False,
) -> openai.APIError:
    """Translate an SDK status error, leaving a rejected stream open to a replay like the legacy stream."""
    upstream = error.response
    request = (
        _redacted_request(upstream.request) if isinstance(upstream, httpx.Response) else httpx.Request("POST", path)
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
    elif probe and (300 <= error.code < 400 or status == 502):
        failure = openai.APIConnectionError(message=f"{label} request failed", request=request)
        failure.status_code = error.code
    elif probe and status == 529:
        failure = openai.APIError(f"{label} request failed", request=request, body=None)
        failure.status_code = status
    elif stream and (status == 429 or status >= 500):
        # The legacy stream replays these once and without a delay, whatever the configured retries.
        failure = openai.APIError(f"{label} request failed", request=request, body=None)
        failure.status_code = status
    else:
        default = openai.BadRequestError if status < 500 else openai.APIStatusError
        error_type = openai.BadRequestError if status == 403 and body_code == 403 else (
            _STATUS_ERRORS.get(status, default)
        )
        headers = upstream.headers if isinstance(upstream, httpx.Response) else {}
        retry_after = {"Retry-After": headers["retry-after"]} if retry_after_seconds(headers) else {}
        clean = httpx.Response(status, request=request, headers=retry_after)
        failure = error_type(f"{label} request failed", response=clean, body=None)
    return failure


def _stream_interruption() -> InterruptedStreamError:
    return InterruptedStreamError(
        "Gemini stream did not complete", request=httpx.Request("POST", "/streamGenerateContent"), body=None,
    )


def _stream_usage(reported: object, system: str, user: str, text: str, thoughts: str) -> UsageMetadata | None:
    """Report the last streamed usage as the legacy stream does, or estimate it when the stream sent none."""
    if reported is None:
        try:
            encoding = get_encoding("cl100k_base")

            def count(value: str) -> int:
                # Bound the BPE work on long runs of one character, as the legacy count does.
                return sum(
                    len(encoding.encode(value[start:start + 1024], disallowed_special=()))
                    for start in range(0, len(value), 1024)
                )

            prompt = 3 + sum(3 + count(role) + count(content) for role, content in (("system", system), ("user", user)))
            completion = count(text) + count(thoughts)
        except Exception:
            # A missing offline tokenizer must not discard a complete answer.
            return None
        return {"input_tokens": prompt, "output_tokens": completion, "total_tokens": prompt + completion}
    if not isinstance(reported, dict):
        raise _stream_interruption()
    counts = [reported.get(name) or 0 for name in (
        "promptTokenCount", "candidatesTokenCount", "toolUsePromptTokenCount", "thoughtsTokenCount",
    )]
    if any(type(count) is not int for count in counts):
        raise _stream_interruption()
    prompt, candidates, tool_use, thoughts_count = counts
    # Candidates include the thoughts exactly when the reported total leaves no room for them.
    inclusive = prompt + candidates + tool_use == reported.get("totalTokenCount", 0)
    completion = candidates + (0 if inclusive else thoughts_count)
    usage: UsageMetadata = {
        "input_tokens": prompt + tool_use, "output_tokens": completion, "total_tokens": prompt + tool_use + completion,
    }
    cached = reported.get("cachedContentTokenCount")
    if type(cached) is int and cached > 0:
        usage["input_token_details"] = {"cache_read": cached}
    return usage


def _stream_cost_basis(served: str | None, reported: object) -> dict[str, object] | None:
    """Price only a settled stream with one served model; the nonstream basis and tariff apply unchanged."""
    from google.genai import types
    from google.genai.models import _GenerateContentResponse_from_mldev

    if served is None or not isinstance(reported, dict):
        return None
    try:
        payload = types.GenerateContentResponse.model_validate(
            _GenerateContentResponse_from_mldev({"modelVersion": served, "usageMetadata": reported})
        )
        return None if payload.usage_metadata is None else gemini_cost_basis(payload, reported)
    except (AttributeError, TypeError, ValueError):
        return None


class _GeminiChat(BaseChatModel):
    http_client: httpx.AsyncClient = Field(exclude=True, repr=False)
    api_key: SecretStr | None = Field(exclude=True)
    access_token: SecretStr | None = Field(exclude=True)
    vertex_project: str | None
    vertex_location: str | None
    base_url: str = Field(exclude=True, repr=False)
    model_name: str
    api_version: str
    request_headers: dict[str, str] = Field(exclude=True, repr=False)
    timeout: float | None
    generation_config: dict[str, object]
    probe: bool = False
    streaming: bool = False

    @property
    def _llm_type(self) -> str:
        return "vertex-gemini" if self.vertex_project else "gemini-developer"

    def _generate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        raise NotImplementedError("Gemini uses an asynchronous request client")

    @asynccontextmanager
    async def _request_sender(
        self, path: str, body: dict[str, object], *, stream: bool = False,
    ) -> AsyncIterator[Callable[[], Awaitable[object]]]:
        if self.access_token is not None:
            from google.genai.errors import APIError

            url = (
                f"{self.base_url}/{self.api_version}/projects/{self.vertex_project}/locations/{self.vertex_location}"
                f"/publishers/google/{path}"
            )
            headers = {**self.request_headers, "Authorization": f"Bearer {self.access_token.get_secret_value()}"}

            async def send_vertex():
                response = await self.http_client.post(url, json=body, headers=headers, timeout=self.timeout, auth=None)
                await APIError.raise_for_async_response(response)
                return response.text

            yield send_vertex
            return

        from google.genai import Client, errors, types

        options = types.HttpOptions(
            base_url=self.base_url,
            api_version=self.api_version,
            headers=self.request_headers,
            httpx_async_client=self.http_client,
            timeout=int(self.timeout * 1000) if self.timeout is not None else None,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        assert self.api_key is not None
        with Client(vertexai=False, api_key=self.api_key.get_secret_value(), http_options=options) as client:
            async with client.aio as sdk:
                async def send_developer():
                    # Use the SDK transport without reserializing the prepared wire fields.
                    response = await sdk._api_client.async_request("post", path, body)
                    return response.body

                if not stream:
                    yield send_developer
                    return

                opened: list[httpx.Response] = []

                async def stream_events(events):
                    async with aclosing(events):
                        try:
                            async for event in events:
                                yield event
                        except errors.UnknownApiResponseError:
                            # The legacy health probe treats a plain HTML success as an empty event stream.
                            if not opened:
                                raise
                            content_type = opened[-1].headers.get("content-type", "").partition(";")[0]
                            if content_type.lower() != "text/html":
                                raise

                async def send_stream():
                    events = await sdk._api_client.async_request_streamed("post", path, body)
                    return stream_events(events) if self.probe else events

                async def keep(response: httpx.Response) -> None:
                    opened.append(response)

                self.http_client.event_hooks["response"].append(keep)
                try:
                    yield send_stream
                finally:
                    # The SDK generators can leave a failed or abandoned response open until they are collected.
                    for response in opened:
                        await response.aclose()

    async def _astream_result(self, system: str, user: str, body: dict[str, object]) -> ChatResult:
        """Collect one Developer API text stream the way the legacy stream does."""
        from google.genai.errors import APIError as GeminiAPIError
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        path = f"models/{self.model_name}:streamGenerateContent?alt=sse"
        text: list[str] = []
        thoughts: list[str] = []
        served: str | None = None
        consistent_model = True
        finish = reported = failure = None
        candidate_seen = function_call_seen = opened = False
        events = usage_at = candidate_at = 0
        async with self._request_sender(path, body, stream=True) as send:
            try:
                try:
                    stream = await send()
                except httpx.ConnectError:
                    # The legacy stream reconnected once before any response.
                    stream = await send()
                opened = True
                async with aclosing(stream):
                    async for event in stream:
                        events += 1
                        data = json.loads(event.body)
                        if not isinstance(data, dict):
                            raise _stream_interruption()
                        if (version := data.get("modelVersion")) is not None:
                            if not isinstance(version, str) or (served is not None and served != version):
                                consistent_model = False
                            else:
                                served = version
                        if data.get("usageMetadata") is not None:
                            reported, usage_at = data["usageMetadata"], events
                        feedback = data.get("promptFeedback")
                        if isinstance(feedback, dict) and "blockReason" in feedback:
                            candidate_seen, finish = True, "SAFETY"
                        candidates = data.get("candidates")
                        if not candidates:
                            continue
                        if not isinstance(candidates, list) or not isinstance(candidate := candidates[0], dict):
                            raise _stream_interruption()
                        candidate_seen, candidate_at = True, events
                        if isinstance(reason := candidate.get("finishReason"), str) and reason:
                            finish = reason
                        content = candidate.get("content")
                        for part in (content.get("parts") if isinstance(content, dict) else None) or ():
                            if not isinstance(part, dict):
                                continue
                            if isinstance(part.get("functionCall"), dict):
                                function_call_seen = True
                            if isinstance(piece := part.get("text"), str):
                                (thoughts if part.get("thought") else text).append(piece)
            except InterruptedStreamError as error:
                failure = error
            except GeminiAPIError as error:
                failure = _status_failure(
                    error, path=path, label="Gemini Developer API", probe=self.probe, stream=True,
                )
            except httpx.TransportError as error:
                if opened:
                    failure = _stream_interruption()
                elif isinstance(error, httpx.TimeoutException):
                    failure = openai.APITimeoutError(request=_redacted_request(error.request))
                    failure.status_code = 408
                else:
                    failure = openai.APIConnectionError(request=_redacted_request(error.request))
                    failure.status_code = 500
            except Exception:
                if not opened:
                    raise
                failure = _stream_interruption()
        if failure is not None:
            raise failure
        # Legacy health accepts a successful response with no parsed events.
        if not candidate_seen and (not self.probe or events):
            raise _stream_interruption()
        visible = "".join(text)
        reason = "tool_calls" if function_call_seen else _normalized_finish(finish)
        usage = None if self.probe else _stream_usage(reported, system, user, visible, "".join(thoughts))
        metadata: dict[str, object] = {"finish_reason": reason}
        # The last usage must arrive with or after the last candidate and a finish, as the provider's final count.
        if (
            not self.probe and consistent_model and not function_call_seen
            and finish is not None and finish not in _BLOCKED_REASONS and usage_at >= candidate_at > 0
        ):
            if basis := _stream_cost_basis(served, reported):
                metadata["gemini_cost_basis"] = basis
        message = AIMessage(content=visible, usage_metadata=usage, response_metadata=metadata)
        return ChatResult(generations=[ChatGeneration(message=message, generation_info={"finish_reason": reason})])

    async def _agenerate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        from google.genai import types
        from google.genai.errors import APIError as GeminiAPIError
        from google.genai.models import _GenerateContentResponse_from_mldev, _GenerateContentResponse_from_vertex
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_google_genai.chat_models import _response_to_result

        system, user = messages
        body = {
            "system_instruction": {"parts": [{"text": system.content}]},
            "contents": [{"role": "user", "parts": [{"text": user.content}]}],
            "generationConfig": self.generation_config,
        }
        if self.streaming:
            return await self._astream_result(system.content, user.content, body)
        path = f"models/{self.model_name}:generateContent"
        vertex = self.access_token is not None
        label = "Vertex AI" if vertex else "Gemini Developer API"
        failure = cause = None
        async with self._request_sender(path, body) as send:
            try:
                try:
                    response_body = await send()
                except httpx.ConnectError:
                    # The legacy POST transport reconnected once before any response.
                    response_body = await send()
            except GeminiAPIError as error:
                failure = _status_failure(error, path=path, label=label, probe=self.probe)
            except httpx.TransportError as error:
                request = _redacted_request(error.request)
                cause = type(error)(f"{label} transport failed", request=request)
                if isinstance(error, httpx.TimeoutException):
                    failure = openai.APITimeoutError(request=request)
                    failure.status_code = 408
                else:
                    failure = openai.APIConnectionError(request=request)
                    failure.status_code = 500
        if failure is not None:
            raise failure from cause
        try:
            data = json.loads(response_body)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise _invalid_gemini_response(status=422)
        candidates = data.get("candidates") or []
        feedback = data.get("promptFeedback") or {}
        if not isinstance(candidates, list) or not isinstance(feedback, dict):
            raise _invalid_gemini_response(status=422)
        if any(not isinstance(candidate, dict) for candidate in candidates):
            raise _invalid_gemini_response(status=500)
        if "blockReason" in feedback or (
            candidates and candidates[0].get("finishReason") in _BLOCKED_REASONS
        ):
            blocked = AIMessage(content="", response_metadata={"finish_reason": "content_filter"})
            return ChatResult(generations=[ChatGeneration(message=blocked)])
        if (
            self.probe and vertex and data.get("candidates") == [] and "error" not in data
            and isinstance(data.get("usageMetadata"), dict)
        ):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])
        decode_response = _GenerateContentResponse_from_vertex if vertex else _GenerateContentResponse_from_mldev
        if "error" in data or not candidates or (not vertex and not isinstance(data.get("usageMetadata"), dict)):
            raise _invalid_gemini_response(status=422)
        try:
            parsed = decode_response(data)
            payload = types.GenerateContentResponse.model_validate(parsed)
        except (AttributeError, TypeError, ValueError):
            payload = None
        if payload is None:
            raise _invalid_gemini_response(status=422)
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
            normalized = _normalized_finish(reason)
            metadata["finish_reason"] = normalized
            generation.generation_info = {**info, "finish_reason": normalized}
            if not vertex and payload.usage_metadata is not None:
                metadata["gemini_cost_basis"] = gemini_cost_basis(payload, data["usageMetadata"])
        return result


async def complete_gemini(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    auth_token: str | None,
    vertex_project: str | None,
    vertex_location: str | None,
    vertex_adc_snapshot: Mapping[str, object] | None,
    vertex_adc: VertexAuthorizedUserADC | None,
    extra_headers: Mapping[str, str] | None,
    http_client_factory: Callable[[], httpx.AsyncClient],
    probe: bool = False,
    tracing: AttemptTracing | None = None,
) -> tuple[CompletionResult, UsageMetadata | None] | None:
    """Send a native Gemini completion or a single unrecorded Gemini probe."""
    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt, run_agent_attempt

    vertex = route.transport == "vertex_ai"
    priced_base_url = None
    provider = "vertex_ai" if vertex else "gemini"
    model = request.transport_model.removeprefix(f"{provider}/")
    if route.provider != provider or route.transport_model != request.transport_model:
        raise ValueError("Expected a resolved Gemini route")

    path = urlsplit(base_url)
    invalid_base = path.scheme not in ("http", "https") or not path.hostname or path.query or path.fragment
    headers = {name.lower(): value for name, value in (extra_headers or {}).items()}
    minimum_level = _GEMINI_3_MIN_THINKING_LEVEL.get(model)
    get_adc_bearer = None
    if vertex:
        api_version = "v1"
        adc_project = None
        if model != _GEMINI_25_PRO or (
            base_url and (invalid_base or path.username is not None or path.path.rstrip("/") not in ("", "/v1"))
        ):
            raise ValueError("Expected a Gemini 2.5 Pro Vertex AI v1 route")
        if vertex_adc_snapshot is not None:
            from pr_agent.algo.ai_handlers.providers.vertex_adc import prepare_captured_vertex_adc

            if vertex_adc is not None or auth_token is not None:
                raise ValueError("Vertex AI requires one captured ADC source or a resolved bearer token")
            get_adc_bearer, adc_project = prepare_captured_vertex_adc(vertex_adc_snapshot, vertex_project)
        if vertex_adc is not None:
            if auth_token is not None:
                raise ValueError("Vertex AI requires one captured ADC source or a resolved bearer token")
            get_adc_bearer, adc_project = vertex_adc.bearer_token, vertex_adc.project
        if adc_project is not None:
            if vertex_project is not None and vertex_project != adc_project:
                raise ValueError("Captured Vertex ADC does not match the requested resource project")
            vertex_project = adc_project
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", vertex_project or "") or not re.fullmatch(
            r"[a-z][a-z0-9-]*", vertex_location or ""
        ):
            raise ValueError("Vertex AI requires a resolved project and location")
        if api_key or headers.keys() & {"authorization", "x-goog-api-key"} or (
            get_adc_bearer is None and (not auth_token or not auth_token.strip())
        ):
            raise ValueError("Vertex AI requires a resolved bearer token")
        if not base_url:
            if vertex_location == "global":
                base_url = "https://aiplatform.googleapis.com"
            elif "-" in vertex_location:
                base_url = f"https://{vertex_location}-aiplatform.googleapis.com"
            else:
                base_url = f"https://aiplatform.{vertex_location}.rep.googleapis.com"
        base_url = base_url.rstrip("/").removesuffix(f"/{api_version}")
    else:
        base_url = base_url.rstrip("/")
        api_version = path.path.rstrip("/").rsplit("/", 1)[-1]
        if (
            (model != _GEMINI_25_PRO and minimum_level is None)
            or invalid_base
            or api_version not in ("v1", "v1alpha", "v1beta")
            or not base_url.endswith(f"/{api_version}")
        ):
            raise ValueError("Expected a supported Gemini Developer API model and version")
        api_key = headers.pop("x-goog-api-key", api_key)
        if (
            not api_key.strip() or auth_token is not None or "authorization" in headers
            or vertex_adc is not None or vertex_adc_snapshot is not None
        ):
            raise ValueError("Gemini Developer API requires API-key authentication")
        priced_base_url = base_url
        # Keep the separator so the SDK preserves the complete path prefix.
        base_url = base_url.removesuffix(api_version)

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
        (request.streaming and vertex)
        or [message.get("role") for message in messages] != ["system", "user"]
        or any(not isinstance(message.get("content"), str) or not message["content"] for message in messages)
        or (effort is not None if probe else effort not in allowed_efforts)
        or any(value is not None for value in (
            request.max_completion_tokens, request.seed, request.service_tier, request.extra_body_reasoning_effort,
            request.user, request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
            request.thinking_token_budget,
        ))
    ):
        raise ValueError("Gemini requires a prepared text request with supported reasoning, streamed only on Developer")

    config: dict[str, object] = {} if probe else {"thinkingConfig": thinking_config}
    if request.temperature is not None:
        config["temperature"] = request.temperature
    if request.max_tokens is not None:
        config["max_output_tokens"] = request.max_tokens

    direct = not vertex and base_url == "https://generativelanguage.googleapis.com/"

    async def build_model(http_client):
        if direct or request.streaming:
            # This request-owned client must send the captured key only to the selected first-party origin.
            http_client.follow_redirects = False
            http_client.auth = None
            if direct:
                # The SDK supplies the captured headers and query. HTTPX must not merge in another identity.
                http_client.headers = {}
                http_client.params = {}
                http_client.cookies = {}
            else:
                for name in ("authorization", "proxy-authorization", "x-goog-api-key", "x-goog-user-project"):
                    http_client.headers.pop(name, None)
        try:
            bearer = await get_adc_bearer() if get_adc_bearer is not None else auth_token
        except Exception:
            # The legacy path reports any credential refresh failure as a connection error with one retry.
            raise openai.APIConnectionError(
                message="Vertex AI credential refresh failed", request=httpx.Request("POST", "/token"),
            ) from None
        return _GeminiChat(
            http_client=http_client,
            api_key=SecretStr(api_key) if api_key else None,
            access_token=SecretStr(bearer) if bearer else None,
            vertex_project=vertex_project if vertex else None,
            vertex_location=vertex_location if vertex else None,
            base_url=base_url,
            model_name=model,
            api_version=api_version,
            request_headers=headers,
            timeout=request.timeout,
            generation_config=config,
            probe=probe,
            streaming=request.streaming,
        )

    if probe:
        async with http_client_factory() as http_client:
            await run_agent_attempt(await build_model(http_client), messages)
        return None

    return await complete_agent_attempt(
        request.model, messages, http_client_factory=http_client_factory, build_model=build_model,
        provider=route.provider if tracing is not None else None, tracing=tracing,
        temperature=request.temperature, streaming=request.streaming,
        estimate_cost=None if vertex else partial(estimate_gemini_developer_cost, request, route, priced_base_url),
    )
