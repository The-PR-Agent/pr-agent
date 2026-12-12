"""Preserve the legacy Chat Completions response contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing
from json import JSONDecodeError
from typing import TYPE_CHECKING, Any, TypeVar

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI
from openai import APIError, AsyncAzureOpenAI, AsyncOpenAI, BadRequestError, InternalServerError
from openai._legacy_response import LegacyAPIResponse
from openai.types.chat import ChatCompletion

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_results import normalize_finish_reason

if TYPE_CHECKING:
    from openai import AsyncStream, Stream
    from openai._models import FinalRequestOptions

_ResponseT = TypeVar("_ResponseT")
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


class OpenAIChatCompletionsClient(AsyncOpenAI):
    """Inspect complete Chat Completions before LangChain converts the choices."""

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
        return super()._process_response_data(data=data, cast_to=cast_to, response=response)

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> object:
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


class OpenAIProbeCompletionsClient(OpenAIChatCompletionsClient):
    """Represent a successful probe with no choices as an empty agent message."""

    @staticmethod
    def _normalize_chat_completion(data: object, response: httpx.Response) -> object:
        if isinstance(data, dict) and data.get("choices") == []:
            data = {
                **data,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
            }
        return OpenAIChatCompletionsClient._normalize_chat_completion(data, response)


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
