"""Run verified non-streaming OpenAI and Azure text Completions through LangChain."""

from __future__ import annotations

import re
from collections.abc import Mapping
from math import isfinite
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from openai import APIConnectionError, APIError, APIStatusError, AsyncAzureOpenAI, AsyncOpenAI, Omit
from openai.types import Completion, CompletionChoice
from pydantic import ConfigDict, Field

from pr_agent.algo.ai_handlers.completion_retry import retry_after_seconds
from pr_agent.algo.ai_handlers.providers._openai_chat_completions import _chat_finish_reason
from pr_agent.algo.ai_handlers.providers.openai_compatible import (
    _AZURE_DEFAULT_API_VERSION,
    _AZURE_V1_API_VERSIONS,
    TEXT_COMPLETION_TRANSPORTS,
    _set_request_headers,
)

if TYPE_CHECKING:
    from langchain_core.callbacks import AsyncCallbackManagerForLLMRun

    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

_OPENAI_MODEL = "text-completion-openai/gpt-3.5-turbo-instruct"
_OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_AZURE_DEPLOYMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class OpenAITextCompletionsChatModel(BaseChatModel):
    """Send chat messages as the legacy text-completion prompt through one owned SDK client."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    client: Any = Field(exclude=True, repr=False)
    model_name: str
    label: str
    azure: bool
    temperature: int | float
    max_tokens: int | None = None
    seed: int | None = None
    request_headers: Mapping[str, str | Omit] | None = Field(default=None, exclude=True, repr=False)

    @property
    def _llm_type(self) -> str:
        return "openai-text-completions"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("OpenAI text completions run asynchronously only")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if stop or kwargs:
            raise ValueError("Unsupported OpenAI text completion options")
        if not messages or any(not isinstance(message.content, str) for message in messages):
            raise ValueError("OpenAI text completions require text messages")
        texts = [message.content for message in messages]
        # LiteLLM sends one string for a single or Azure prompt and a list of strings for several OpenAI messages.
        prompt = "".join(texts) if self.azure else texts[0] if len(texts) == 1 else texts
        options = {"max_tokens": self.max_tokens, "seed": self.seed}
        request = httpx.Request("POST", "/completions")
        failure = cause = None
        try:
            raw = await self.client.completions.with_raw_response.create(
                model=self.model_name, prompt=prompt, temperature=self.temperature,
                extra_headers=self.request_headers or None,
                **{name: value for name, value in options.items() if value is not None},
            )
        except APIStatusError as error:
            retry_after = retry_after_seconds(error.response.headers)
            headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
            response = httpx.Response(error.status_code, request=request, headers=headers)
            failure = type(error)("Text Completions request failed", response=response, body=None)
        except APIConnectionError as error:
            failure = type(error)(request=request)
            if isinstance(transport := error.__cause__, httpx.RequestError):
                cause = type(transport)("Text Completions transport failed", request=request)
        except APIError:
            failure = APIError("Text Completions request failed", request=request, body=None)
        if failure is not None:
            raise failure from cause
        try:
            response = raw.parse()
        except ValueError:
            response = None
        if not isinstance(response, Completion) or not isinstance(response.choices, list):
            raise APIError("Invalid Text Completions response", request=request, body=None)
        if not response.choices:
            raise APIError(f"No choices in model response from {self.label}", request=request, body=None)
        choice = response.choices[0]
        if not isinstance(choice, CompletionChoice) or not isinstance(choice.text, str | None):
            raise APIError("Invalid Text Completions response", request=request, body=None)

        metadata: dict[str, Any] = {
            "model_name": self.model_name, "model_provider": "openai", "finish_reason": _chat_finish_reason(
                choice.finish_reason),
        }
        usage_metadata = None
        if response.usage is not None:
            usage = response.usage.model_dump() if hasattr(response.usage, "model_dump") else None
            if not isinstance(usage, dict):
                raise APIError("Invalid Text Completions response", request=request, body=None)
            metadata["token_usage"] = usage
            counts = [value if type(value) is int else 0 for value in (
                usage.get(name) for name in ("prompt_tokens", "completion_tokens", "total_tokens"))]
            usage_metadata = UsageMetadata(
                input_tokens=counts[0], output_tokens=counts[1], total_tokens=counts[2] or counts[0] + counts[1],
            )
        message = AIMessage(content=choice.text or "", response_metadata=metadata, usage_metadata=usage_metadata)
        return ChatResult(generations=[ChatGeneration(message=message)])


def build_openai_text_completions_model(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    http_async_client: httpx.AsyncClient,
    organization: str | None = None,
    project: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str | Omit] | None = None,
    api_version: str | None = None,
    azure_ad_token: str | None = None,
    azure_oidc: object | None = None,
) -> OpenAITextCompletionsChatModel:
    """Build the verified legacy text-completion route or reject every unverified request shape."""
    azure = route.transport == "azure_text"
    if route.transport not in TEXT_COMPLETION_TRANSPORTS or route.provider != ("azure" if azure else "openai"):
        raise ValueError("Expected a resolved OpenAI or Azure text completion route")
    if azure:
        model = request.transport_model.removeprefix("azure_text/")
        valid_model = (
            request.transport_model.startswith("azure_text/") and _AZURE_DEPLOYMENT.fullmatch(model)
            and route.transport_model in (request.transport_model, model)
        )
    else:
        model = request.transport_model.removeprefix("text-completion-openai/")
        valid_model = request.transport_model == route.transport_model == _OPENAI_MODEL
    if not valid_model:
        raise ValueError("Unsupported OpenAI or Azure text completion model")
    if azure_ad_token is not None or azure_oidc is not None:
        raise ValueError("Azure text completions require a literal API key")
    if not api_key.strip() or not api_key.isascii() or api_key == "dummy_key":  # Legacy missing-key sentinel.
        raise ValueError("Text completions require a captured API key")
    if request.streaming or not request.messages or any(
        set(message) != {"role", "content"} or message["role"] not in ("system", "user")
        or not isinstance(message["content"], str) for message in request.messages
    ):
        raise ValueError("Text completions require a prepared non-streaming text request")
    temperature, max_tokens, seed, timeout = request.temperature, request.max_tokens, request.seed, request.timeout
    if (
        request.bedrock_nontext_options
        or any(value is not None for value in (
            request.reasoning_effort, request.max_completion_tokens, request.service_tier,
            request.extra_body_reasoning_effort, request.user, request.repetition_penalty, request.processing_mode,
            request.chat_template_kwargs, request.thinking_token_budget, request.thinking, request.output_config,
            request.cache_control_injection_points, request.bedrock_model_id, request.openrouter_reasoning,
            request.openrouter_provider,
        ))
        or isinstance(temperature, bool) or not isinstance(temperature, int | float) or not isfinite(temperature)
        or any(value is not None and (isinstance(value, bool) or not isinstance(value, int))
               for value in (max_tokens, seed))
        or (max_tokens is not None and max_tokens <= 0)
        or isinstance(timeout, bool) or not isinstance(timeout, int | float) or not isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("Unsupported prepared text completion options")

    base_url = base_url or ("" if azure else _OPENAI_DEFAULT_BASE_URL)
    try:
        endpoint = urlsplit(base_url)
    except ValueError:
        raise ValueError("Invalid endpoint for text completions") from None
    if (
        endpoint.scheme not in ("https", "http") or not endpoint.hostname or endpoint.username is not None
        or endpoint.password is not None or endpoint.query or endpoint.fragment
        or f".{endpoint.hostname.rstrip('.')}".endswith(".gateway.ai.cloudflare.com")
    ):
        raise ValueError("Expected a direct HTTP endpoint for text completions")

    client_options = {
        "api_key": api_key, "admin_api_key": "", "organization": "", "project": "", "webhook_secret": "",
        "http_client": http_async_client, "timeout": float(timeout), "max_retries": 0,
    }
    request_headers = None
    if azure:
        api_version = api_version or _AZURE_DEFAULT_API_VERSION
        if api_version in _AZURE_V1_API_VERSIONS:
            raise ValueError("Azure text completions require a dated API version")
        # Match Azure's direct deployment URLs as well as resource endpoints.
        target = {"base_url" if "/openai/deployments" in base_url else "azure_endpoint": base_url}
        client = AsyncAzureOpenAI(**target, **client_options, api_version=api_version)
        # Older SDKs fill the unused Entra token from the environment.
        client._azure_ad_token = None
        client.api_key = api_key
        sdk_names = _set_request_headers(client, organization, project, default_headers or {})
        request_headers = {sdk_names.get(name.lower(), name.lower()): value for name, value in (
            extra_headers or {}).items()}
    else:
        if api_version is not None:
            raise ValueError("Azure credentials require an Azure route")
        client = AsyncOpenAI(base_url=base_url, **client_options)
        _set_request_headers(client, organization, project, default_headers or {}, extra_headers or {})
    return OpenAITextCompletionsChatModel(
        client=client, model_name=model, label=request.model, azure=azure, temperature=temperature,
        max_tokens=max_tokens, seed=seed, request_headers=request_headers,
    )
