"""Adapt the prepared text-only OpenAI Responses route to ChatOpenAI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import openai
from langchain_openai import ChatOpenAI
from openai.types.responses import Response

from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds

if TYPE_CHECKING:
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.outputs import ChatResult


class AzureResponsesClient(openai.AsyncAzureOpenAI):
    """Apply the native Responses failure contract on the owned Azure client."""

    def __init__(self, **options):
        if not hasattr(openai.AsyncAzureOpenAI, "_send_request"):
            raise RuntimeError("Azure Responses requires an OpenAI SDK with request boundary hooks")
        if not isinstance(options.get("http_client"), httpx.AsyncClient):
            raise ValueError("Azure Responses requires a request-owned HTTPX client")
        super().__init__(**options)

    @staticmethod
    def _failure(status: int, headers: httpx.Headers | None = None) -> openai.APIError:
        request = httpx.Request("POST", "/responses")
        if status in (408, 504):
            return openai.APITimeoutError(request=request)
        retry_after = retry_after_seconds(headers)
        response = httpx.Response(status, request=request, headers={
            "Retry-After": str(retry_after),
        } if retry_after is not None else {})
        error_type = {
            400: openai.BadRequestError, 401: openai.AuthenticationError, 404: openai.NotFoundError,
            422: openai.BadRequestError, 429: openai.RateLimitError,
        }.get(status, openai.APIStatusError)
        return error_type("Azure Responses request failed", response=response, body=None)

    async def _send_request(self, request: httpx.Request, *, stream: bool, **kwargs) -> httpx.Response:
        kwargs.update(auth=None, follow_redirects=False)
        try:
            try:
                response = await super()._send_request(request, stream=stream, **kwargs)
            except httpx.ConnectError:
                # The legacy transport reconnects once before the model retry policy.
                response = await super()._send_request(request, stream=stream, **kwargs)
        except httpx.TimeoutException:
            failure = self._failure(408)
        except (httpx.RequestError, OSError):
            failure = self._failure(500)
        else:
            if response.is_success:
                return response
            await response.aclose()
            failure = self._failure(response.status_code, response.headers)
        raise failure

    async def _process_response(self, **kwargs):
        try:
            payload = kwargs["response"].json()
            if isinstance(payload, dict) and payload.get("error") is None:
                # Azure can omit the unused tool fields and optional usage breakdowns.
                envelope = {"parallel_tool_calls": False, "tool_choice": "none", "tools": [], **payload}
                if isinstance(usage := envelope.get("usage"), dict):
                    details = usage.get("input_tokens_details")
                    envelope["usage"] = {"output_tokens_details": {"reasoning_tokens": 0}, **usage}
                    if details is None or isinstance(details, dict):
                        envelope["usage"]["input_tokens_details"] = {
                            "cached_tokens": 0, "cache_write_tokens": 0, **(details or {}),
                        }
                Response.model_validate(envelope, strict=True)
                return await super()._process_response(**kwargs)
        except (TypeError, ValueError):
            pass
        raise self._failure(200)


class OpenAIResponsesChatModel(ChatOpenAI):
    """Keep the request and finish reasons used by the legacy Responses route."""

    def _get_request_payload(self, input_: LanguageModelInput, *, stop=None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = payload["input"]
        roles = [message.get("role") for message in messages]
        if roles not in (["system", "user"], ["user"]) or any(
            not isinstance(message.get("content"), str) for message in messages
        ):
            raise ValueError("Expected a text-only Responses request with one user message")
        if roles[0] == "system":
            instructions = messages.pop(0)["content"]
            if instructions:
                payload["instructions"] = instructions
        messages[0]["content"] = [{"type": "input_text", "text": messages[0]["content"]}]
        payload.pop("stream", None)
        return payload

    async def _agenerate(self, *args, **kwargs) -> ChatResult:
        result = None
        try:
            result = await super()._agenerate(*args, **kwargs)
            metadata = result.generations[0].message.response_metadata
            incomplete_reason = (metadata.get("incomplete_details") or {}).get("reason")
        except Exception as error:
            # LangChain attaches the live HTTPX exchange when it cannot read a received response.
            if isinstance(error, openai.APIError) or not (
                result is not None or isinstance(getattr(error, "response", None), httpx.Response)
            ):
                raise
            result = None
        if result is None:
            response = httpx.Response(200, request=httpx.Request("POST", "/responses"))
            raise openai.APIStatusError("OpenAI Responses request failed", response=response, body=None)
        if incomplete_reason == "content_filter":
            metadata["finish_reason"] = "content_filter"
        elif incomplete_reason is not None or metadata.get("status") == "incomplete":
            metadata["finish_reason"] = "length"
        else:
            metadata["finish_reason"] = "stop"
        return result
