"""Perform one native Bedrock Runtime Converse request with captured SigV4 credentials."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx
import openai
from botocore.auth import SIGV4_TIMESTAMP, SigV4Auth, get_current_datetime
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from botocore.loaders import Loader
from botocore.model import ServiceModel
from botocore.serialize import create_serializer
from langchain_aws.chat_models.bedrock_converse import _messages_to_bedrock, _parse_response
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds

if TYPE_CHECKING:
    from langchain_core.messages import UsageMetadata

    from pr_agent.algo.ai_handlers.completion_results import CompletionResult
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

_LOADER = Loader(extra_search_paths=[Loader.BUILTIN_DATA_PATH], include_default_search_paths=False)
_SERVICE = ServiceModel(_LOADER.load_service_model("bedrock-runtime", "service-2"))
_CONVERSE = _SERVICE.operation_model("Converse")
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


@dataclass(frozen=True)
class BedrockSigV4Credentials:
    region: str
    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str | None = field(default=None, repr=False)


def _sign_converse_request(request: AWSRequest, credentials: BedrockSigV4Credentials) -> None:
    identity = Credentials(credentials.access_key_id, credentials.secret_access_key, credentials.session_token)
    signer = SigV4Auth(identity, "bedrock", credentials.region)
    request.context["timestamp"] = get_current_datetime().strftime(SIGV4_TIMESTAMP)
    # SigV4Auth.add_auth also logs the canonical request, including the session token.
    signer._modify_request_before_signing(request)
    canonical = signer.canonical_request(request)
    signature = signer.signature(signer.string_to_sign(request, canonical), request)
    signer._inject_signature_to_request(request, signature)


class _BedrockConverseChatModel(BaseChatModel):
    model_id: str
    base_url: str
    timeout: float | None
    temperature: float | None
    max_tokens: int | None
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
        serialized = create_serializer(_SERVICE.metadata["protocol"]).serialize_to_request(params, _CONVERSE)
        url = self.base_url.rstrip("/") + serialized["url_path"]
        signed = AWSRequest(
            method=serialized["method"], url=url, data=serialized["body"], headers=serialized["headers"],
        )
        _sign_converse_request(signed, self.credentials)
        http_request = self.http_client.build_request(
            serialized["method"], url, content=serialized["body"], headers=dict(signed.headers), timeout=self.timeout,
        )
        failure = cause = None
        try:
            try:
                response = await self.http_client.send(http_request, auth=None, follow_redirects=False)
            except httpx.ConnectError:
                # Match the legacy immediate reconnect before any response has arrived.
                response = await self.http_client.send(http_request, auth=None, follow_redirects=False)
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
        if not response.is_success:
            raise _converse_response_error(response)
        message = _parse_response(response.json())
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
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Run the prepared Claude text route without constructing AWS session clients."""
    from pr_agent.algo.ai_handlers.agent_ai_handler import complete_agent_attempt

    prefix = "bedrock/converse/"
    if route.provider != "bedrock" or route.transport_model != request.transport_model or not (
        request.transport_model.startswith(prefix) and base_url
    ):
        raise ValueError("Expected a resolved Bedrock Runtime Converse route")
    if not all((credentials.region, credentials.access_key_id, credentials.secret_access_key)):
        raise ValueError("Bedrock Converse requires a captured region, access key, and secret key")
    if request.streaming or not request.messages or any(
        message.get("role") not in ("system", "user") or not isinstance(message.get("content"), str)
        for message in request.messages
    ):
        raise ValueError("Bedrock Converse requires a prepared non-streaming text request")
    if request.bedrock_nontext_options or any(value is not None for value in (
        request.thinking, request.output_config, request.reasoning_effort, request.max_completion_tokens,
        request.seed, request.service_tier, request.extra_body_reasoning_effort, request.user,
        request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
        request.thinking_token_budget,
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
            max_tokens=request.max_tokens, credentials=credentials, http_client=client, disable_streaming=True,
        )

    return await complete_agent_attempt(
        request.model, request.messages, http_client_factory=http_client_factory, build_model=build_model,
    )
