"""Adapt the prepared text-only OpenAI Responses route to ChatOpenAI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import openai
from anyio import BrokenResourceError, EndOfStream
from langchain_openai import ChatOpenAI
from openai.types.responses import Response

from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds
from pr_agent.algo.ai_handlers.providers.openai_chat_cost import read_responses_cost_usage

try:
    import httpx2
except ImportError:
    httpx2 = httpx

if TYPE_CHECKING:
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.outputs import ChatResult


class _ResponsesTransport:
    """Keep authentication, reconnects and sanitized failures at the HTTP boundary."""

    _operation: str
    _client_types = (httpx.AsyncClient,)

    def __init__(self, **options):
        if not hasattr(super(), "_send_request"):
            raise RuntimeError(f"{self._operation} requires an OpenAI SDK with request boundary hooks")
        client = options.get("http_client")
        if not isinstance(client, self._client_types):
            raise ValueError(f"{self._operation} requires a request-owned HTTPX client")
        # Keep HTTPX protocol defaults and let the SDK supply request headers and query parameters.
        client.headers = {}
        client.params = {}
        client.cookies = {}
        super().__init__(**options)

    def _failure(self, status: int, headers: httpx.Headers | None = None) -> openai.APIError:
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
        return error_type(f"{self._operation} request failed", response=response, body=None)

    def _status_failure(self, response: httpx.Response) -> openai.APIError:
        return self._failure(response.status_code, response.headers)

    async def _send_request(self, request: httpx.Request, *, stream: bool, **kwargs) -> httpx.Response:
        kwargs.update(auth=None, follow_redirects=False)
        try:
            try:
                response = await super()._send_request(request, stream=stream, **kwargs)
            except (httpx.ConnectError, httpx2.ConnectError):
                # The legacy transport reconnects once before the model retry policy.
                response = await super()._send_request(request, stream=stream, **kwargs)
        except (BrokenResourceError, EndOfStream):
            failure = openai.APIConnectionError(request=httpx.Request("POST", "/responses"))
        except (httpx.TimeoutException, httpx2.TimeoutException):
            failure = self._failure(408)
        except (httpx.RequestError, httpx2.RequestError, OSError):
            failure = self._failure(500)
        else:
            if response.is_success:
                return response
            await response.aclose()
            failure = self._status_failure(response)
        raise failure


class OpenAIResponsesClient(_ResponsesTransport, openai.AsyncOpenAI):
    """Use the captured direct Responses identity and retry classification."""

    _operation = "OpenAI Responses"
    _client_types = (httpx.AsyncClient, httpx2.AsyncClient)

    _cost_usage: dict | None = None
    response_probe = False

    async def _process_response(self, **kwargs):
        self._cost_usage = None
        response = kwargs["response"]
        payload = None
        if self.response_probe or str(response.request.url) == "https://api.openai.com/v1/responses":
            try:
                payload = response.json()
            except (TypeError, ValueError, RecursionError):
                pass
            else:
                self._cost_usage = read_responses_cost_usage(payload)
        if self.response_probe and not (
            isinstance(payload, dict) and payload.get("error") is None and payload.get("output")
        ):
            raise self._failure(200)
        return await super()._process_response(**kwargs)

    def _status_failure(self, response: httpx.Response) -> openai.APIError:
        from pr_agent.algo.ai_handlers.providers._openai_chat_completions import _redacted_openai_status_error

        failure = _redacted_openai_status_error(
            self._make_status_error_from_response(response), "openai", endpoint="/responses",
        )
        if response.status_code in (408, 504) and not isinstance(failure, openai.BadRequestError):
            return self._failure(response.status_code)
        return failure


class AzureResponsesClient(_ResponsesTransport, openai.AsyncAzureOpenAI):
    """Apply the native Responses failure contract on the owned Azure client."""

    _operation = "Azure Responses"
    response_probe = False

    async def _process_response(self, **kwargs):
        try:
            payload = kwargs["response"].json()
            if (
                isinstance(payload, dict) and payload.get("error") is None
                and (not self.response_probe or payload.get("output"))
            ):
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

    response_probe: bool = False

    def _get_request_payload(self, input_: LanguageModelInput, *, stop=None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = payload["input"]
        roles = [message.get("role") for message in messages]
        if self.response_probe:
            if roles != ["system"] or not isinstance(text := messages[0].get("content"), str):
                raise ValueError("Expected one system message for a Responses probe")
            payload["input"] = [{"type": "message", "role": "system", "content": [
                {"type": "input_text", "text": text},
            ]}]
            payload["max_output_tokens"] = max(16, payload.get("max_output_tokens") or 0)
            payload.pop("stream", None)
            return payload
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
                result is not None or isinstance(getattr(error, "response", None), (httpx.Response, httpx2.Response))
            ):
                raise
            result = None
        if result is None:
            response = httpx.Response(200, request=httpx.Request("POST", "/responses"))
            raise openai.APIStatusError("OpenAI Responses request failed", response=response, body=None)
        if isinstance(self.root_async_client, OpenAIResponsesClient) and self.root_async_client._cost_usage is not None:
            metadata["openai_responses_cost_usage"] = self.root_async_client._cost_usage
        if incomplete_reason == "content_filter":
            metadata["finish_reason"] = "content_filter"
        elif incomplete_reason is not None or metadata.get("status") == "incomplete":
            metadata["finish_reason"] = "length"
        else:
            metadata["finish_reason"] = "stop"
        return result
