"""Perform one native Bedrock Runtime Converse request with captured SigV4 credentials."""

from __future__ import annotations

from asyncio import wait_for
from collections.abc import Callable
from typing import TYPE_CHECKING

import httpx
import openai
from botocore.awsrequest import AWSRequest
from botocore.eventstream import EventStreamBuffer, ParserError
from botocore.loaders import Loader
from botocore.model import ServiceModel
from botocore.parsers import EventStreamJSONParser, ResponseParserError
from botocore.serialize import create_serializer
from langchain_aws.chat_models.bedrock_converse import _messages_to_bedrock, _parse_response
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds
from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import BedrockSigV4Credentials, _sign_converse_request

if TYPE_CHECKING:
    from langchain_core.messages import UsageMetadata

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
    from pr_agent.telemetry.attempt_tracing import AttemptTracing

_LOADER = Loader(extra_search_paths=[Loader.BUILTIN_DATA_PATH], include_default_search_paths=False)
_SERVICE = ServiceModel(_LOADER.load_service_model("bedrock-runtime", "service-2"))
_CONVERSE = _SERVICE.operation_model("Converse")
_CONVERSE_STREAM = _SERVICE.operation_model("ConverseStream")
_CONVERSE_STREAM_EVENT = _CONVERSE_STREAM.output_shape.members["stream"]
_CONVERSE_EVENT_ERRORS = {
    name: status for name, shape in _CONVERSE_STREAM_EVENT.members.items()
    if (status := shape.metadata.get("error", {}).get("httpStatusCode")) is not None
}
_STATUS_ERRORS = {
    401: openai.AuthenticationError,
    403: openai.PermissionDeniedError,
    404: openai.NotFoundError,
    429: openai.RateLimitError,
}


def _converse_response_error(response: httpx.Response) -> openai.APIError:
    request = httpx.Request("POST", "/converse")
    status = response.status_code
    retry_after = retry_after_seconds(response.headers)
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
    # Legacy Bedrock maps a redirect to a connection failure and a 500 to service unavailable.
    mapped_status = 500 if status < 400 else (503 if status == 500 else status)
    clean_response = httpx.Response(mapped_status, request=request, headers=headers)
    message = "Bedrock Converse request failed"
    if status in (408, 504):
        error = openai.APITimeoutError(request=request)
    elif status < 400:
        error = openai.APIConnectionError(request=request)
    elif status >= 500 and status not in (500, 502, 503):
        error = openai.APIError(message, request=request, body=None)
    else:
        default = openai.BadRequestError if status < 500 else openai.APIStatusError
        error_type = _STATUS_ERRORS.get(status, default)
        if status in (400, 403) and "The security token included in the request is invalid" in response.text:
            error_type = openai.AuthenticationError
        return error_type(message, response=clean_response, body=None)
    error.status_code = mapped_status
    error.response = clean_response
    return error


def _stream_interruption(status: int) -> InterruptedStreamError:
    error = InterruptedStreamError(
        "Bedrock ConverseStream did not complete", request=httpx.Request("POST", "/converse-stream"), body=None,
    )
    error.status_code = status
    return error


async def _read_converse_stream(response: httpx.Response) -> AIMessage:
    buffer = EventStreamBuffer()
    parser = EventStreamJSONParser()
    text_parts, metadata, finish_reason = [], {}, None
    pending = frame_count = 0
    interrupted = None
    try:
        async for part in response.aiter_bytes():
            pending += len(part)
            buffer.add_data(part)
            for frame in buffer:
                frame_count += 1
                pending -= frame.prelude.total_length
                record = frame.to_response_dict()
                event_type = frame.headers.get(":exception-type") or frame.headers.get(":event-type")
                status = _CONVERSE_EVENT_ERRORS.get(event_type, record["status_code"])
                if status != 200:
                    error = _converse_response_error(httpx.Response(status))
                    if status == 429 or status >= 500:
                        raise _stream_interruption(error.status_code)
                    raise error
                parsed = parser.parse(record, _CONVERSE_STREAM_EVENT)
                if delta := parsed.get("contentBlockDelta"):
                    if isinstance(visible := delta.get("delta", {}).get("text"), str):
                        text_parts.append(visible)
                elif stop := parsed.get("messageStop"):
                    finish_reason = stop.get("stopReason")
                elif fields := parsed.get("metadata"):
                    metadata.update(fields)
    except (httpx.ReadError, httpx.RemoteProtocolError):
        if not finish_reason:
            interrupted = 500
        pending = 0
    except httpx.TimeoutException:
        interrupted = 408
    except (httpx.TransportError, ParserError, ResponseParserError):
        interrupted = 500
    if interrupted is not None:
        raise _stream_interruption(interrupted)
    if pending or not frame_count:
        raise _stream_interruption(502)
    if not finish_reason:
        raise _stream_interruption(500)

    text = "".join(text_parts)
    if "usage" not in metadata:
        return AIMessage(content=text, response_metadata={"stopReason": finish_reason})
    return _parse_response({
        **metadata, "stopReason": finish_reason, "output": {"message": {"content": [{"text": text}]}},
    })


class _BedrockConverseChatModel(BaseChatModel):
    model_id: str
    base_url: str
    timeout: float | None
    streaming: bool
    temperature: float | None
    max_tokens: int | None
    guardrail_config: dict[str, str] | None = None
    credentials: BedrockSigV4Credentials = Field(exclude=True, repr=False)
    http_client: httpx.AsyncClient = Field(exclude=True, repr=False)

    @property
    def _llm_type(self) -> str:
        return "amazon_bedrock_converse_chat"

    def _generate(self, messages, stop=None, **kwargs):
        raise NotImplementedError("Bedrock Converse requires an async call")

    async def _agenerate(self, messages, stop=None, **kwargs) -> ChatResult:
        bedrock_messages, system = _messages_to_bedrock(messages, provider="anthropic", model_id=self.model_id)
        inference = {
            key: value for key, value in (("temperature", self.temperature), ("maxTokens", self.max_tokens))
            if value is not None
        }
        params = {"modelId": self.model_id, "messages": bedrock_messages, "inferenceConfig": inference}
        if system:
            params["system"] = system
        if self.guardrail_config is not None:
            params["guardrailConfig"] = self.guardrail_config
            # Only the final user turn is marked for assessment, as in the captured request.
            for message in reversed(bedrock_messages):
                if message["role"] != "user":
                    break
                message["content"] = [
                    {"guardContent": {"text": {"text": block["text"]}}} for block in message["content"]
                ]
        operation = _CONVERSE_STREAM if self.streaming else _CONVERSE
        serialized = create_serializer(_SERVICE.metadata["protocol"]).serialize_to_request(params, operation)
        url = self.base_url.rstrip("/") + serialized["url_path"]

        async def send(credentials: BedrockSigV4Credentials) -> httpx.Response:
            signed = AWSRequest(
                method=serialized["method"], url=url, data=serialized["body"], headers=serialized["headers"],
            )
            _sign_converse_request(signed, credentials)
            http_request = self.http_client.build_request(
                serialized["method"], url, content=serialized["body"], headers=dict(signed.headers),
                timeout=self.timeout,
            )
            try:
                return await self.http_client.send(
                    http_request, stream=self.streaming, auth=None, follow_redirects=False,
                )
            except httpx.ConnectError:
                # Match the legacy immediate reconnect before any response has arrived.
                return await self.http_client.send(
                    http_request, stream=self.streaming, auth=None, follow_redirects=False,
                )

        failure = cause = None
        try:
            identity = await self.credentials.for_attempt()
            response = await send(identity)
            if response.status_code in (401, 403):
                fallback = self.credentials.fallback_after_rejection(identity)
                if fallback is not None:
                    await response.aclose()
                    response = await send(fallback)
        except httpx.TransportError as error:
            request = httpx.Request("POST", "/converse")
            cause = type(error)("Bedrock Converse transport failed", request=request)
            if isinstance(error, httpx.TimeoutException):
                failure = openai.APITimeoutError(request=request)
                failure.status_code = 408
            else:
                failure = openai.APIConnectionError(request=request)
                failure.status_code = 500
        if failure is not None:
            raise failure from cause
        if self.streaming:
            try:
                if response.status_code != 200:
                    try:
                        await wait_for(response.aread(), timeout=5.0)
                    except (httpx.RequestError, httpx.StreamError, TimeoutError):
                        error_response = httpx.Response(response.status_code, headers=response.headers)
                    else:
                        error_response = response
                    raise _converse_response_error(error_response)
                message = await _read_converse_stream(response)
            finally:
                await response.aclose()
        else:
            if not response.is_success:
                raise _converse_response_error(response)
            try:
                payload = response.json()
            except (ValueError, RecursionError):
                payload = None
            if not isinstance(payload, dict):
                request = httpx.Request("POST", "/converse")
                raise openai.BadRequestError(
                    "Invalid Bedrock Converse response", response=httpx.Response(400, request=request), body=None,
                )
            if self.guardrail_config is not None:
                # Trace assessments may include unmasked prompt and response content.
                payload.pop("trace", None)
            try:
                message = _parse_response(payload)
            except (AttributeError, KeyError, TypeError, ValueError):
                message = None
            if message is None:
                raise openai.APIError(
                    "Invalid Bedrock Converse response", request=httpx.Request("POST", "/converse"), body=None,
                )
        message.response_metadata.setdefault("finish_reason", message.response_metadata.get("stopReason"))
        message.response_metadata["model_provider"] = "bedrock_converse"
        return ChatResult(generations=[ChatGeneration(message=message)])


async def complete_bedrock_converse(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    credentials: BedrockSigV4Credentials,
    http_client_factory: Callable[[], httpx.AsyncClient],
    tracing: AttemptTracing | None = None,
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Run the prepared Claude text route without constructing AWS session clients."""
    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt

    prefix = "bedrock/converse/"
    if route.provider != "bedrock" or route.transport_model != request.transport_model or not (
        request.transport_model.startswith(prefix) and base_url
    ):
        raise ValueError("Expected a resolved Bedrock Runtime Converse route")
    if not credentials.region or (
        credentials.role is None and not (credentials.access_key_id and credentials.secret_access_key)
    ):
        raise ValueError("Bedrock Converse requires a captured region, access key, and secret key")
    if not request.messages or any(
        message.get("role") not in ("system", "user") or not isinstance(message.get("content"), str)
        for message in request.messages
    ):
        raise ValueError("Bedrock Converse requires a prepared text request")
    guardrail = request.bedrock_guardrail_config
    if guardrail is not None and (
        request.streaming or not isinstance(guardrail, dict)
        or set(guardrail) != {"guardrailIdentifier", "guardrailVersion", "trace"}
        or not all(isinstance(value, str) and value.strip() for value in guardrail.values())
        or guardrail["trace"] not in ("enabled", "enabled_full", "disabled")
    ):
        raise ValueError("Expected a complete Bedrock guardrail for non-streaming Converse")
    supported = {"guardrailConfig"} if guardrail is not None else set()
    if set(request.bedrock_nontext_options) - supported or any(value is not None for value in (
        request.thinking, request.output_config, request.reasoning_effort, request.max_completion_tokens,
        request.seed, request.service_tier, request.extra_body_reasoning_effort, request.user,
        request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
        request.thinking_token_budget, request.cache_control_injection_points,
    )):
        raise ValueError("Unsupported prepared Bedrock Converse options")
    model_id = request.bedrock_model_id or request.transport_model.removeprefix(prefix)
    model_name = model_id
    if model_id.startswith("arn:"):
        arn = model_id.split(":", 5)
        if len(arn) != 6 or arn[2] != "bedrock" or arn[3] != credentials.region:
            raise ValueError("Bedrock Converse signing region must match the prepared ARN")
        model_name = arn[5].partition("/")[2]
    if model_name != "anthropic.claude-3-5-sonnet-20240620-v1:0":
        raise ValueError("Bedrock Converse requires the prepared Claude 3.5 Sonnet model")

    async def build_model(client):
        return _BedrockConverseChatModel(
            model_id=model_id, base_url=base_url, timeout=request.timeout, temperature=request.temperature,
            streaming=request.streaming, max_tokens=request.max_tokens, credentials=credentials,
            http_client=client, disable_streaming=True, guardrail_config=guardrail,
        )

    result, usage = await complete_agent_attempt(
        request.model, request.messages, http_client_factory=http_client_factory, build_model=build_model,
        provider=route.provider if tracing is not None else None, tracing=tracing,
        temperature=request.temperature, streaming=request.streaming,
    )
    if guardrail is not None and result.finish_reason == "content_filter":
        raise ValueError(
            f"Bedrock guardrail {guardrail['guardrailIdentifier']} (version {guardrail['guardrailVersion']}) "
            f"blocked the {request.model} request"
        )
    return result, usage
