"""Preserve the legacy Chat Completions response contract."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import aclosing
from json import JSONDecodeError
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import httpx
from anyio import BrokenResourceError, EndOfStream
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI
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

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_results import normalize_finish_reason
from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds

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
        endpoint == "/responses" and provider == "openai" and status in (408, 409, 413, 429, 500, 502, 503, 504)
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

    async def _send_request(self, request: httpx.Request, *, stream: bool, **kwargs) -> httpx.Response:
        if self._chat_status_provider in (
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
            if stream or self._chat_status_provider is None:
                raise
        raise APIConnectionError(request=httpx.Request("POST", "/chat/completions"))

    async def request(self, cast_to, options, *, stream=False, stream_cls=None):
        try:
            return await super().request(cast_to, options, stream=stream, stream_cls=stream_cls)
        except APIStatusError as error:
            if (self._chat_status_provider is None or stream or error.response.is_success
                    or not self._is_chat_completion(cast_to, error.response)):
                raise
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

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> dict:
        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "DeepSeek")
        usage = parsed.get("usage")
        if isinstance(usage, dict) and usage.get("cache_read_input_tokens") is None:
            parsed["usage"] = {**usage, "cache_read_input_tokens": usage.get("prompt_cache_hit_tokens")}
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
        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Together AI")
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
        data = _cerebras_completion_data(data, response)
        parsed = OpenAIChatCompletionsClient._normalize_chat_completion(data, response)
        _validate_text_content(parsed, response, "Cerebras")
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
        try:
            async with aclosing(super()._astream(messages, stop, run_manager, **kwargs)) as stream:
                async for chunk in stream:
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
        if interrupted_by is not None:
            request = httpx.Request("POST", "/chat/completions")
            message = "Connection interrupted while reading the stream"
            raise InterruptedStreamError(message, request=request, body=None) from interrupted_by(
                message, request=request,
            )
        if not reason:
            raise InterruptedStreamError(
                "Stream ended before a finish reason was received",
                request=httpx.Request("POST", self.model_name),
                body=None,
            )
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", usage_metadata=usage),
            generation_info={"finish_reason": reason},
        )
