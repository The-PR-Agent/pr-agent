"""Preserve the legacy Chat Completions response contract."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import aclosing
from contextvars import ContextVar
from json import JSONDecodeError
from traceback import walk_tb
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar

import httpx
from anyio import BrokenResourceError, EndOfStream
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import _create_usage_metadata
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncAzureOpenAI,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from openai._legacy_response import LegacyAPIResponse
from openai.types.chat import ChatCompletion
from pydantic import TypeAdapter
from tiktoken import get_encoding

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_results import normalize_finish_reason
from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds
from pr_agent.telemetry.model_attempt import mark_first_chunk

if TYPE_CHECKING:
    from openai import AsyncStream, Stream
    from openai._models import FinalRequestOptions

_ResponseT = TypeVar("_ResponseT")
type ChatStatusProvider = Literal[
    "openai", "azure", "vercel_ai_gateway", "mistral", "deepseek", "xai", "together_ai", "fireworks_ai", "cerebras",
]
_CANONICAL_FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}
_FILTER_FINISH_REASONS = {
    "refusal", "ERROR_TOXIC", "RECITATION", "LANGUAGE", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT",
    "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "NO_IMAGE", "IMAGE_RECITATION", "IMAGE_OTHER",
    "ESCALATION", "sensitive", "content_filtered",
}


def _chat_finish_reason(reason: object) -> str:
    if isinstance(reason, str):
        if reason in _FILTER_FINISH_REASONS:
            return "content_filter"
        if reason == "TOOL_CALL":
            return "tool_calls"
        normalized = normalize_finish_reason(reason)
        if normalized in _CANONICAL_FINISH_REASONS:
            return normalized
    return "stop"


def _chat_response_error(
    message: str, response: httpx.Response, status_error: type[BadRequestError | InternalServerError] | None = None,
) -> APIError:
    request = httpx.Request("POST", "/chat/completions")
    if status_error is None:
        return APIError(message, request=request, body=None)
    clean_response = httpx.Response(response.status_code, request=request)
    return status_error(message, response=clean_response, body=None)


def _classify_openai_status_error(error: APIStatusError, provider: ChatStatusProvider) -> type[APIStatusError]:
    body = error.body if isinstance(error.body, dict) else {}
    nested = body.get("error")
    payload = nested if isinstance(nested, dict) else body
    # Inspect the full body here because SDK versions format error messages differently.
    text = f"{error.message} {body!r}"
    lower_text = text.casefold()
    if provider == "azure":
        if "Internal server error" in text:
            return InternalServerError
        if "DeploymentNotFound" in text:
            return NotFoundError
        inner = payload.get("innererror") or payload.get("inner_error")
        if (isinstance(inner, dict) and inner.get("code") == "ResponsibleAIPolicyViolation") or any(
            marker in lower_text for marker in (
                "content_policy_violation", "responsibleaipolicyviolation", "content_filter_policy",
                "your request was rejected as a result of our safety system",
                "the response was filtered due to the prompt triggering azure openai's content management",
                "your task failed as a result of our safety system", "the model produced invalid content",
            )
        ):
            return BadRequestError
        if payload.get("code") == "invalid_encrypted_content" or "could not be verified" in text:
            return BadRequestError
        if "Connection error" in text:
            # Preserve the delayed retry used by the legacy Azure connection classification.
            return InternalServerError
        return APIStatusError

    if payload.get("code") == "cyber_policy":
        return BadRequestError
    if re.search(r"rate[\s_-]*limit", lower_text) or "service tier capacity exceeded" in lower_text:
        return RateLimitError
    if (
        "string_above_max_length" not in lower_text
        and not ("invalid 'user'" in lower_text and "string too long" in lower_text)
        and any(phrase in lower_text for phrase in (
            "exceed context limit", "maximum context length is", "exceeds the model's maximum context length",
            "model's maximum context limit", "is longer than the model's context length",
            "input tokens exceed the configured limit", "prompt is too long",
        ))
    ):
        return BadRequestError
    invalid_request = "invalid_request_error" in text
    if invalid_request and "model_not_found" in text:
        return NotFoundError
    if error.status_code != 403 and "A timeout occurred" in text:
        # Preserve validation-status retries when timeout wording precedes a generic size error.
        return APIStatusError
    if (
        (invalid_request and "content_policy_violation" in text)
        or ("Invalid prompt" in text and "violating our usage policy" in text)
        or "request was rejected as a result of the safety system" in lower_text
        or "invalid_encrypted_content" in text or "could not be verified" in text
        or (invalid_request and "Incorrect API key provided" not in text)
    ):
        return BadRequestError
    if ("Web server is returning an unknown error" in text
            or "The server had an error processing your request." in text):
        return InternalServerError
    if "Request too large" in text:
        return RateLimitError
    return APIStatusError


def _redacted_openai_status_error(
    error: APIStatusError, provider: ChatStatusProvider, *,
    endpoint: Literal["/chat/completions", "/responses"] = "/chat/completions",
) -> APIError:
    message = "OpenAI Responses request failed" if endpoint == "/responses" else "Chat Completions request failed"
    detail = error.message.casefold()
    status = error.status_code
    error_type = type(error)
    if provider == "vercel_ai_gateway":
        if status in (408, 504):
            return APITimeoutError(request=httpx.Request("POST", endpoint))
        if status >= 500 and not error.response.content:
            return APIError(message, request=httpx.Request("POST", endpoint), body=None)
    if provider in ("mistral", "deepseek", "xai", "together_ai", "fireworks_ai", "cerebras"):
        classified = _classify_openai_status_error(error, provider)
        # The legacy mapping for these providers considers provider text before the HTTP status.
        if classified is RateLimitError or (provider == "cerebras" and status == 429):
            error_type, status = RateLimitError, 429
        elif (classified is BadRequestError and status not in (401, 404)) or status == 422:
            error_type = BadRequestError
        elif status in (408, 504):
            return APITimeoutError(request=httpx.Request("POST", endpoint))
        elif status >= 500 and not error.response.content:
            return APIError(message, request=httpx.Request("POST", endpoint), body=None)
    if status == 403:
        error_type = _classify_openai_status_error(error, provider)
        if error_type is RateLimitError:
            # The pinned direct OpenAI route uses a synthetic 429 for provider rate-limit replies.
            status = 429
        elif error_type is InternalServerError:
            status = 500
        if "connection error" in detail:
            message += ": connection error"
        if any(phrase in detail for phrase in ("authentication error", "invalid api key", "invalid x-api-key")):
            message += ": authentication error"
        if error_type is not RateLimitError and any(phrase in detail for phrase in ("rate limit", "too many requests")):
            message += ": rate limit"
        if error.code == "context_length_exceeded" or any(phrase in detail for phrase in (
            "maximum context length", "input is too long", "too many tokens",
        )):
            message += ": maximum context length exceeded"
    elif (
        provider == "openai" and (
            (endpoint == "/responses" and status in (408, 409, 413, 429, 500, 502, 503, 504))
            or (status == 503 and error.response.request.url == "https://api.openai.com/v1/chat/completions")
        )
        and error.type == "invalid_request_error" and _classify_openai_status_error(error, provider) is BadRequestError
    ):
        # A validation envelope is terminal for this model even if its HTTP status is normally retryable.
        error_type = BadRequestError
    elif provider in ("openai", "vercel_ai_gateway") and status in (400, 409, 413):
        # Some validation envelopes are rate limits, including capacity and size messages.
        classified = _classify_openai_status_error(error, provider)
        if classified is RateLimitError:
            error_type, status = RateLimitError, 429
        elif provider == "vercel_ai_gateway" and status == 413:
            if classified is not BadRequestError and error.code != "context_length_exceeded":
                return APIError(message, request=httpx.Request("POST", endpoint), body=None)
            error_type = BadRequestError
        elif classified is BadRequestError and "Request too large" in f"{error.message} {error.body!r}":
            # A terminal invalid request or context-limit marker takes precedence over a size message.
            error_type = BadRequestError
    if error.code == "insufficient_quota" or any(phrase in detail for phrase in (
        "credit balance is too low", "insufficient credits", "insufficient balance", "insufficient_quota",
    )):
        message += ": insufficient_quota"

    if isinstance(error, BadRequestError) or (
        error_type is BadRequestError
        and (
            endpoint == "/responses"
            or provider in ("mistral", "deepseek", "xai", "together_ai", "fireworks_ai", "cerebras")
            or status in (409, 413)
        )
    ):
        # Preserve the fixed LangChain markers without adding a reviewer reason for a different phrase.
        if error.code == "context_length_exceeded" or "context_length_exceeded" in str(error):
            message += ": context_length_exceeded"
        else:
            overflow = next((phrase for phrase in (
                "Input tokens exceed the configured limit", "prompt is too long", "ContextWindowExceededError",
            ) if phrase in error.message), None)
            if overflow:
                message += f": {overflow}"
            if any(phrase in detail for phrase in ("maximum context length", "input is too long", "too many tokens")):
                message += ": maximum context length exceeded"
    elif "exceeds the context window" in str(error):
        # LangChain wraps this as an API error without a response status, so retry is immediate.
        message += ": exceeds the context window"

    retry_after = retry_after_seconds(error.response.headers)
    response = httpx.Response(
        status, request=httpx.Request("POST", endpoint),
        headers={"Retry-After": str(retry_after)} if retry_after is not None else {},
    )
    return error_type(message, response=response, body=None)


class OpenAIChatCompletionsClient(AsyncOpenAI):
    """Inspect complete Chat Completions before LangChain converts the choices."""

    _chat_status_provider: ChatStatusProvider | None = None
    _direct_streaming = False
    _isolated_transport = False

    async def _send_request(self, request: httpx.Request, *, stream: bool, **kwargs) -> httpx.Response:
        if self._direct_streaming or self._isolated_transport or self._chat_status_provider in (
            "vercel_ai_gateway", "mistral", "deepseek", "xai", "together_ai", "fireworks_ai", "cerebras",
        ):
            kwargs.update(auth=None, follow_redirects=False)
        try:
            try:
                return await super()._send_request(request, stream=stream, **kwargs)
            except httpx.ConnectError:
                if self._chat_status_provider not in ("mistral", "deepseek", "xai", "together_ai", "fireworks_ai"):
                    raise
            # The legacy Mistral, DeepSeek, xAI, Together and Fireworks transports open one fresh connection first.
            return await super()._send_request(request, stream=stream, **kwargs)
        except (BrokenResourceError, EndOfStream):
            if self._chat_status_provider is None or (stream and not self._direct_streaming):
                raise
        raise APIConnectionError(request=httpx.Request("POST", "/chat/completions"))

    async def request(self, cast_to, options, *, stream=False, stream_cls=None):
        try:
            return await super().request(cast_to, options, stream=stream, stream_cls=stream_cls)
        except APIStatusError as error:
            if (self._chat_status_provider is None or error.response.is_success
                    or (stream and not self._direct_streaming)
                    or not self._is_chat_completion(ChatCompletion if stream else cast_to, error.response)):
                raise
            if self._direct_streaming and error.status_code == 504:
                failure = APITimeoutError(request=httpx.Request("POST", "/chat/completions"))
                failure.status_code = 504
            elif (
                self._direct_streaming and not error.response.content
                and (error.status_code == 500 or (error.status_code > 500 and self._chat_status_provider == "azure"))
                and retry_after_seconds(error.response.headers) is None
            ):
                failure = _stream_interruption(error.status_code)
            else:
                failure = _redacted_openai_status_error(error, self._chat_status_provider)
        # Raise outside the SDK exception context, which also holds the original HTTPX exchange.
        raise failure

    @staticmethod
    def _is_chat_completion(cast_to: type, response: httpx.Response) -> bool:
        return (
            cast_to is ChatCompletion and response.request.method == "POST"
            and response.request.url.path.endswith("/chat/completions")
        )

    async def _process_response(
        self, *, cast_to: type[_ResponseT], options: FinalRequestOptions, response: httpx.Response,
        stream: bool, stream_cls: type[Stream[Any]] | type[AsyncStream[Any]] | None, retries_taken: int = 0,
    ) -> _ResponseT:
        validate = not stream and response.is_success and self._is_chat_completion(cast_to, response)
        try:
            result = await super()._process_response(
                cast_to=cast_to, options=options, response=response, stream=stream,
                stream_cls=stream_cls, retries_taken=retries_taken,
            )
            if not validate:
                return result
            # ChatOpenAI uses the raw wrapper. Parse once here and leave its cached result and headers intact.
            parsed = result.parse() if isinstance(result, LegacyAPIResponse) else result
            if not isinstance(parsed, str):
                return result
        except (JSONDecodeError, UnicodeDecodeError):
            if not validate:
                raise
        raise _chat_response_error("Invalid Chat Completions response", response)

    def _process_response_data(
        self, *, data: object, cast_to: type[_ResponseT], response: httpx.Response,
    ) -> _ResponseT:
        # Streaming uses the SDK's ChatCompletionChunk type.
        if self._is_chat_completion(cast_to, response):
            data = self._normalize_chat_completion(data, response)
            if self._chat_status_provider == "vercel_ai_gateway":
                _validate_text_content(data, response, "Vercel")
        return super()._process_response_data(data=data, cast_to=cast_to, response=response)

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        if not isinstance(data, dict):
            raise _chat_response_error("Invalid Chat Completions response", response, InternalServerError)
        error = data.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            if error.get("message") or code is not None:
                error_type = InternalServerError if type(code) is int and code >= 500 else BadRequestError
                raise _chat_response_error("Error in Chat Completions response", response, error_type)
            data = {key: value for key, value in data.items() if key != "error"}
        elif error is not None and error != "":
            raise _chat_response_error("Error in Chat Completions response", response, BadRequestError)
        choices = data.get("choices")
        if not isinstance(choices, list):
            raise _chat_response_error("Invalid choices in Chat Completions response", response, InternalServerError)
        if not choices:
            raise _chat_response_error("No choices in model response", response)
        if any(not isinstance(choice, dict) or not isinstance(choice.get("message"), dict) for choice in choices):
            raise _chat_response_error("Invalid message in Chat Completions response", response, InternalServerError)
        return {
            **data,
            "choices": [{**choice, "finish_reason": _chat_finish_reason(choice.get("finish_reason"))}
                        for choice in choices],
        }


class MistralChatCompletionsClient(OpenAIChatCompletionsClient):
    """Keep verified text usage before the OpenAI SDK coerces provider fields."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        from pr_agent.algo.ai_handlers.providers.mistral_chat_cost import (
            MISTRAL_STANDARD_TEXT_COUNTS,
            mistral_standard_text_counts,
        )
        from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS

        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        usage = parsed.get("usage")
        if isinstance(usage, dict):
            actual_url = str(response.request.url)
            direct_url = f"{COMPATIBLE_CHAT_BASE_URLS['mistral']}/chat/completions"
            counts = mistral_standard_text_counts(usage) if actual_url == direct_url else None
            parsed["usage"] = {**usage, MISTRAL_STANDARD_TEXT_COUNTS: counts}
        return parsed


class OpenAIProbeCompletionsClient(OpenAIChatCompletionsClient):
    """Represent a successful probe with no choices as an empty agent message."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        if isinstance(data, dict) and data.get("choices") == []:
            data = {
                **data,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
            }
        return OpenAIChatCompletionsClient._normalize_chat_completion(data, response)


def _validate_text_content(data: dict, response: httpx.Response, provider: str) -> None:
    if isinstance(data["choices"][0]["message"].get("content"), list):
        raise _chat_response_error(f"Invalid {provider} chat message content", response)


class VercelProbeCompletionsClient(OpenAIProbeCompletionsClient):
    """Apply Vercel's text-only response validation to health probes."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        parsed = OpenAIProbeCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Vercel")
        return parsed


class DeepSeekChatCompletionsClient(OpenAIChatCompletionsClient):
    """Accept only text content, and count the DeepSeek cache hits the legacy usage records."""

    async def _send_request(self, request: httpx.Request, *, stream: bool, **kwargs) -> httpx.Response:
        from pr_agent.algo.ai_handlers.providers.deepseek_chat_cost import DEEPSEEK_SEND_WINDOW, utc_second

        sent = utc_second()
        response = await super()._send_request(request, stream=stream, **kwargs)
        response.extensions[DEEPSEEK_SEND_WINDOW] = (sent, utc_second())
        return response

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        from pr_agent.algo.ai_handlers.providers.deepseek_chat_cost import (
            DEEPSEEK_SEND_WINDOW,
            DEEPSEEK_TEXT_USAGE,
            deepseek_text_usage,
        )
        from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS

        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "DeepSeek")
        usage = parsed.get("usage")
        if isinstance(usage, dict):
            direct_url = f"{COMPATIBLE_CHAT_BASE_URLS['deepseek']}/chat/completions"
            window = response.extensions.get(DEEPSEEK_SEND_WINDOW)
            counts = deepseek_text_usage(parsed, window) if str(response.request.url) == direct_url else None
            parsed["usage"] = {**usage, DEEPSEEK_TEXT_USAGE: counts}
            if usage.get("cache_read_input_tokens") is None:
                parsed["usage"]["cache_read_input_tokens"] = usage.get("prompt_cache_hit_tokens")
        return parsed


class DeepSeekProbeCompletionsClient(OpenAIProbeCompletionsClient):
    """Apply DeepSeek's text-only response validation to health probes."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        parsed = OpenAIProbeCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "DeepSeek")
        return parsed


class XAIChatCompletionsClient(OpenAIChatCompletionsClient):
    """Accept only text content, as the legacy xAI response handling does."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "xAI")
        return parsed


class XAIProbeCompletionsClient(OpenAIProbeCompletionsClient):
    """Apply xAI's text-only response validation to health probes."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        parsed = OpenAIProbeCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "xAI")
        return parsed


class TogetherChatCompletionsClient(OpenAIChatCompletionsClient):
    """Accept only text content, as the legacy Together AI response handling does."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS
        from pr_agent.algo.ai_handlers.providers.together_chat_cost import (
            TOGETHER_MUSE_TEXT_COUNTS,
            together_muse_text_counts,
        )

        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Together AI")
        usage = parsed.get("usage")
        if isinstance(usage, dict):
            direct_url = f"{COMPATIBLE_CHAT_BASE_URLS['together_ai']}/chat/completions"
            counts = together_muse_text_counts(parsed) if str(response.request.url) == direct_url else None
            parsed["usage"] = {**usage, TOGETHER_MUSE_TEXT_COUNTS: counts}
        return parsed


class TogetherProbeCompletionsClient(OpenAIProbeCompletionsClient):
    """Apply Together AI's text-only response validation to health probes."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        parsed = OpenAIProbeCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Together AI")
        return parsed


def _fireworks_completion_data(data: object, response: httpx.Response) -> object:
    # A successful HTTP reply is parsed as a completion by the legacy transport.
    if response.is_success and isinstance(data, dict) and "error" in data:
        return {key: value for key, value in data.items() if key != "error"}
    return data


class FireworksChatCompletionsClient(OpenAIChatCompletionsClient):
    """Accept only text content, as the legacy Fireworks AI response handling does."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        data = _fireworks_completion_data(data, response)
        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Fireworks AI")
        return parsed


class FireworksProbeCompletionsClient(OpenAIProbeCompletionsClient):
    """Apply Fireworks AI's text-only response validation to health probes."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        data = _fireworks_completion_data(data, response)
        if isinstance(data, dict) and data.get("choices") is None:
            data = {**data, "choices": []}
        parsed = OpenAIProbeCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Fireworks AI")
        return parsed


def _cerebras_completion_data(data: object, response: httpx.Response) -> object:
    # The legacy transport raises a reply's error object, classified by its code, even under a successful status.
    error = data.get("error") if response.is_success and isinstance(data, dict) else None
    if isinstance(error, dict) and (error.get("message") or error.get("code") is not None):
        code = error.get("code")
        number = type(code) in (int, float)
        if (number and code == 429) or re.search(r"rate[\s_-]*limit", str(error.get("message")), re.IGNORECASE):
            reply = httpx.Response(429, request=httpx.Request("POST", "/chat/completions"))
            raise RateLimitError("Error in Chat Completions response", response=reply, body=None)
        if number and code in (408, 504):
            raise APITimeoutError(request=httpx.Request("POST", "/chat/completions"))
        terminal = code is None or (number and code in (400, 401, 422))
        status_error = BadRequestError if terminal else InternalServerError
        raise _chat_response_error("Error in Chat Completions response", response, status_error)
    return data


class CerebrasChatCompletionsClient(OpenAIChatCompletionsClient):
    """Accept only text content, as the legacy Cerebras response handling does."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        from pr_agent.algo.ai_handlers.providers.cerebras_chat_cost import (
            CEREBRAS_STANDARD_TEXT_COUNTS,
            cerebras_standard_text_counts,
        )
        from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS

        data = _cerebras_completion_data(data, response)
        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Cerebras")
        usage = parsed.get("usage")
        if isinstance(usage, dict):
            direct_url = f"{COMPATIBLE_CHAT_BASE_URLS['cerebras']}/chat/completions"
            counts = cerebras_standard_text_counts(parsed) if str(response.request.url) == direct_url else None
            parsed["usage"] = {**usage, CEREBRAS_STANDARD_TEXT_COUNTS: counts}
        return parsed


class CerebrasProbeCompletionsClient(OpenAIProbeCompletionsClient):
    """Apply Cerebras's text-only response validation to health probes."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        data = _cerebras_completion_data(data, response)
        parsed = OpenAIProbeCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Cerebras")
        return parsed


class BedrockMantleChatCompletionsClient(OpenAIChatCompletionsClient):
    """Fix the Mantle failure messages and details, and keep the legacy single reconnect."""

    _STATUS_ERRORS = {401: AuthenticationError, 403: PermissionDeniedError, 404: NotFoundError, 429: RateLimitError}

    def __init__(self, **options):
        # Without this hook the SDK would send through the unsanitized request path.
        if not hasattr(AsyncOpenAI, "_send_request"):
            raise RuntimeError("The installed OpenAI SDK cannot isolate Bedrock Mantle failures")
        client = options.get("http_client")
        if not isinstance(client, httpx.AsyncClient):
            raise ValueError("Bedrock Mantle requires a request-owned HTTPX client")
        super().__init__(**options)
        origin = self.base_url.scheme, self.base_url.netloc

        async def keep_origin(request: httpx.Request) -> None:
            if (request.url.scheme, request.url.netloc) != origin:
                raise httpx.RequestError("Bedrock Mantle redirect leaves the configured origin", request=request)

        client.event_hooks["request"].insert(0, keep_origin)

    async def _send_request(self, request: httpx.Request, *, stream: bool, **kwargs) -> httpx.Response:
        failure = cause = None
        clean = httpx.Request("POST", "/chat/completions")
        kwargs.update(auth=None, follow_redirects=True)
        try:
            try:
                response = await super()._send_request(request, stream=stream, **kwargs)
            except httpx.ConnectError:
                # The legacy transport opens one fresh connection before any response.
                response = await super()._send_request(request, stream=stream, **kwargs)
        except (httpx.RequestError, OSError) as error:
            kind = type(error) if isinstance(error, httpx.RequestError) else httpx.RequestError
            cause = kind("Bedrock Mantle transport failed", request=clean)
            timed_out = isinstance(error, httpx.TimeoutException)
            failure = (APITimeoutError if timed_out else APIConnectionError)(request=clean)
        else:
            if not response.is_success:
                await response.aclose()
                status = response.status_code
                if status in (408, 504):
                    failure = APITimeoutError(request=clean)
                else:
                    # The legacy transport reports a 500 as 503 and an unresolved redirect as a server failure.
                    status = {500: 503}.get(status, 500 if status < 400 else status)
                    error_type = self._STATUS_ERRORS.get(status, BadRequestError if status < 500 else APIStatusError)
                    retry_after = retry_after_seconds(response.headers) and response.headers["retry-after"]
                    failure = error_type(
                        "Bedrock Mantle request failed", body=None,
                        response=httpx.Response(status, request=clean, headers={"Retry-After": retry_after}
                                                if retry_after else {}),
                    )
        if failure is not None:
            raise failure from cause
        return response

    async def _process_response(self, **kwargs):
        try:
            return await super()._process_response(**kwargs)
        except APIError:
            failure = APIError(
                "Invalid Chat Completions response", request=httpx.Request("POST", "/chat/completions"), body=None,
            )
        raise failure


class BedrockMantleProbeCompletionsClient(BedrockMantleChatCompletionsClient):
    """Accept any successful JSON answer, as the legacy probe does, and let transport and status failures through."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        if not isinstance(data, dict):
            raise _chat_response_error("Invalid Chat Completions response", response, InternalServerError)
        message = {"role": "assistant", "content": ""}
        return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


class AzureChatCompletionsClient(OpenAIChatCompletionsClient, AsyncAzureOpenAI):
    """Use Azure's classic deployment and authentication with the shared chat parser."""


class AzureProbeCompletionsClient(OpenAIProbeCompletionsClient, AzureChatCompletionsClient):
    """Use Azure's classic deployment and authentication with the probe's empty-choices contract."""


class OpenAIStreamingChatModel(ChatOpenAI):
    """Require a finished stream and keep the last provider usage report."""

    AZURE_PROBE: ClassVar[bool] = False

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs,
    ) -> AsyncIterator[ChatGenerationChunk]:
        reason = None
        usage = None
        interrupted_by = None
        received_chunk = False
        try:
            async with aclosing(super()._astream(messages, stop, run_manager, **kwargs)) as stream:
                async for chunk in stream:
                    received_chunk = True
                    if chunk.generation_info and (finish := chunk.generation_info.pop("finish_reason", None)):
                        # LiteLLM preserves the upstream reason on a delta carrying text.
                        reason = finish if chunk.text else _chat_finish_reason(finish)
                    if isinstance(chunk.message, AIMessageChunk) and chunk.message.usage_metadata is not None:
                        usage = chunk.message.usage_metadata
                        chunk.message.usage_metadata = None
                    yield chunk
        except (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
            if not reason or isinstance(exc, httpx.ReadTimeout):
                interrupted_by = type(exc)
        except APIConnectionError as exc:
            if not self.AZURE_PROBE or (read_error := _stream_read_error(exc)) is None:
                raise
            if not reason or not isinstance(read_error, httpx.ReadError | httpx.RemoteProtocolError):
                interrupted_by = type(read_error)
        if interrupted_by is not None:
            request = httpx.Request("POST", "/chat/completions")
            message = "Connection interrupted while reading the stream"
            raise InterruptedStreamError(message, request=request, body=None) from interrupted_by(
                message, request=request,
            )
        if not reason and (not self.AZURE_PROBE or received_chunk):
            raise InterruptedStreamError(
                "Stream ended before a finish reason was received",
                request=httpx.Request("POST", self.model_name),
                body=None,
            )
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", usage_metadata=usage),
            generation_info={"finish_reason": reason or "stop"},
        )


class AzureStreamingProbeChatModel(OpenAIStreamingChatModel):
    """Treat an empty successful Azure stream as healthy, matching the legacy probe."""

    AZURE_PROBE: ClassVar[bool] = True


_COUNT = TypeAdapter(int)
_RESPONSE_ID = re.compile(r"chatcmpl-[A-Za-z0-9]{1,119}")
_STREAM_RESPONSE_ID: ContextVar[list[str | None] | None] = ContextVar("stream_response_id", default=None)


def _stream_interruption(status: int = 500) -> InterruptedStreamError:
    failure = InterruptedStreamError(
        "Stream did not complete", request=httpx.Request("POST", "/chat/completions"), body=None,
    )
    failure.status_code = status
    return failure


def _merge_stream_usage(previous: dict, report: dict) -> dict:
    """Keep earlier counts and cost when a later cumulative report omits them."""
    merged = previous | {
        key: value for key, value in report.items()
        if value is not None and key not in ("total_tokens", "cost", "response_cost")
    }
    if type(cost := report.get("cost")) in (int, float) and 0 <= cost < float("inf"):
        merged["cost"] = cost
    for key in ("prompt_tokens", "completion_tokens"):
        count = _COUNT.validate_python(report.get(key)) if report.get(key) is not None else None
        if count is not None and (count > 0 or key not in previous):
            merged[key] = count
        elif key in previous:
            merged[key] = previous[key]
    return merged


def _estimate_stream_usage(messages: list[dict], text: str) -> dict | None:
    """Rebuild usage for a stream that ends without provider token counts."""
    try:
        encoding = get_encoding("o200k_base")

        def count(value: str) -> int:
            return sum(
                len(encoding.encode(value[start:start + 1024], disallowed_special=()))
                for start in range(0, len(value), 1024)
            )

        prompt = 3 + sum(3 + count(message["role"]) + count(message["content"]) for message in messages)
        completion = count(text)
    except Exception:
        return None
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def _stream_read_error(exc: BaseException | None) -> httpx.TransportError | None:
    """Find the HTTPX error the SDK wrapped while reading an already open stream."""
    while exc is not None:
        if isinstance(exc, httpx.TransportError):
            frames = (frame.f_code.co_name for frame, _ in walk_tb(exc.__traceback__))
            return exc if "_iter_events" in frames else None
        exc = exc.__cause__
    return None


class OpenAIDirectStreamingChatModel(OpenAIStreamingChatModel):
    """Report the raw provider usage and refuse a malformed stream as an interrupted one."""

    # LiteLLM reports a rate-limit error event before any text as a 429 for OpenAI, and as a 500 for Azure.
    RATE_LIMIT_EVENT_STATUS: ClassVar[int] = 429
    RETAIN_RESPONSE_ID: ClassVar[bool] = True  # the verified first-party route reports its provider response id

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        # Inspect the wire ID even if LangChain drops the chunk without a generation.
        if (captured := _STREAM_RESPONSE_ID.get()) is not None and (raw_id := chunk.get("id")) is not None:
            valid_id = raw_id if isinstance(raw_id, str) and _RESPONSE_ID.fullmatch(raw_id) else ""
            captured[0] = valid_id if captured[0] in (None, valid_id) else ""
        report = chunk.get("usage")
        choices = chunk.get("choices") or []
        if choices and isinstance(choice := choices[0], dict):
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), list):
                raise _stream_interruption()
            if delta is None and isinstance(report, dict):
                chunk = {**chunk, "choices": [{**choice, "delta": {}}, *choices[1:]]}
        generation = super()._convert_chunk_to_generation_chunk({**chunk, "usage": None}, default_chunk_class, None)
        if generation is not None:
            seen = {key: chunk.get(key) for key in ("usage", "model") if chunk.get(key) is not None}
            if reason := (generation.generation_info or {}).get("finish_reason"):
                seen["finish"] = reason if generation.text else _chat_finish_reason(reason)
            generation.generation_info = {**(generation.generation_info or {}), "_seen": seen}
        return generation

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        usage: dict | None = None
        seen: dict = {}
        response_id: list[str | None] = [None]  # "" marks a malformed or conflicting ID
        text: list[str] = []
        pending = None
        failure = 0
        cut = False
        try:
            async with aclosing(super()._astream(messages, stop, run_manager, **kwargs)) as stream:
                while True:
                    token = _STREAM_RESPONSE_ID.set(response_id if self.RETAIN_RESPONSE_ID else None)
                    try:
                        chunk = await anext(stream, None)
                    finally:
                        _STREAM_RESPONSE_ID.reset(token)
                    if chunk is None:
                        break
                    info = chunk.generation_info or {}
                    report = info.pop("_seen", None) or {}
                    seen = {key: value for key, value in report.items() if key != "usage"} | seen
                    if isinstance(report.get("usage"), dict):
                        usage = _merge_stream_usage(usage or {}, report["usage"])
                        _create_usage_metadata(usage)
                    info.pop("model_name", None)
                    info.pop("service_tier", None)
                    text.append(chunk.text)
                    if pending is None:
                        mark_first_chunk()  # before the lookahead holds this chunk back
                    else:
                        yield pending
                    pending = chunk
        except InterruptedStreamError as exc:
            # LiteLLM reports an interrupted stream as a retryable 500, or 408 for a read timeout.
            exc.status_code = 408 if isinstance(exc.__cause__, httpx.ReadTimeout) else 500
            raise
        except APIConnectionError as exc:
            # The SDK wraps a read failure of an open stream, which the base adapter only sees as raw HTTPX errors.
            if (read_error := _stream_read_error(exc)) is None:
                raise
            tolerated = seen.get("finish") and isinstance(read_error, httpx.ReadError | httpx.RemoteProtocolError)
            failure = 408 if isinstance(read_error, httpx.ReadTimeout) else 0 if tolerated else 500
            cut = True
        except APIStatusError:
            raise
        except APIError as exc:
            error_code = exc.body.get("code") if isinstance(exc.body, dict) else None
            failure = self.RATE_LIMIT_EVENT_STATUS if error_code in (429, "429") and not any(text) else 500
        except (httpx.TransportError, TypeError, AttributeError, ValueError):
            failure = 500
        if failure:
            raise _stream_interruption(failure)
        if cut and pending is not None:
            yield pending
        if usage is not None:
            usage = {"prompt_tokens": 0, "completion_tokens": 0} | usage
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        else:
            usage = _estimate_stream_usage(self._get_request_payload(messages, stop=stop)["messages"], "".join(text))
        meta = {"finish_reason": seen.get("finish") if cut else (pending.generation_info or {}).get("finish_reason")}
        meta["model_name"] = seen.get("model")
        meta["id"] = response_id[0] or None  # once, so the chunks' metadata merge never concatenates it
        if usage:
            meta["token_usage"] = usage
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="", usage_metadata=_create_usage_metadata(usage) if usage else None,
            ),
            generation_info={key: value for key, value in meta.items() if value is not None},
        )


class AzureStreamingChatModel(OpenAIDirectStreamingChatModel):
    """Stream Azure Chat Completions with the direct OpenAI parsing and Azure's LiteLLM error statuses."""

    RATE_LIMIT_EVENT_STATUS: ClassVar[int] = 500
    RETAIN_RESPONSE_ID: ClassVar[bool] = False
